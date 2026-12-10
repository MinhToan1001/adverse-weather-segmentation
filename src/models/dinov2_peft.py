"""Matched-parameter DINOv2-ViT-S/14 + Freq-Rein PEFT segmentation model (~26M params).

Combines two 2024 DGSS paradigms at the EXACT same ~26-27M parameter budget as
SegFormer-B2 (27.36M) and DeepLabV3+ ResNet50 (26.70M):
1. Rein-style low-rank learnable token refinement (CVPR 2024) on a frozen
   self-supervised DINOv2-ViT-S/14 backbone (22.06M frozen, preventing
   catastrophic forgetting of LVD-142M weather/night semantic invariance).
2. Haar Wavelet Frequency Adaptation gates (inspired by FADA, NeurIPS 2024)
   decoupling low-frequency scene structure (LL) from high-frequency
   weather/illumination variations (LH, HL, HH) at 4 multi-scale tap layers.
3. Multi-scale FPN + SegFormer-style MLP decoder producing standard 19-class
   logits with identical save_pretrained/load_checkpoint safetensors interface.
"""
import json
import math
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model
from transformers.modeling_outputs import SemanticSegmenterOutput

from src.data.labels import CLASS_NAMES
from src.research.semshade import haar_dwt_2d, haar_idwt_2d


MODEL_TYPE = "project_dinov2_s_rein"
DEFAULT_BACKBONE = "facebook/dinov2-small"
TAP_LAYERS = (2, 5, 8, 11)


class ReinLayerAdapter(nn.Module):
    """Low-rank instance-conditioned token refinement (Rein, CVPR 2024)."""

    def __init__(self, embed_dim=384, num_tokens=48, rank=16):
        super().__init__()
        self.scale = embed_dim ** -0.5
        self.tokens_a = nn.Parameter(torch.randn(num_tokens, rank) * 0.02)
        self.tokens_b = nn.Parameter(torch.randn(rank, embed_dim) * 0.02)
        self.mlp_delta = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim),
        )
        # Zero-init final projection so PEFT starts at exact frozen DINOv2 identity.
        nn.init.zeros_(self.mlp_delta[-1].weight)
        nn.init.zeros_(self.mlp_delta[-1].bias)

    def forward(self, tokens):
        # tokens: B x N x C (patch tokens only, excluding CLS)
        learned = self.tokens_a @ self.tokens_b  # M x C
        attn = torch.matmul(tokens, learned.t()) * self.scale  # B x N x M
        attn = F.softmax(attn, dim=-1)
        context = torch.matmul(attn, learned)  # B x N x C
        return tokens + self.mlp_delta(context)


class HaarFrequencyGate(nn.Module):
    """Haar DWT low/high-frequency gating adapter (FADA-inspired, NeurIPS 2024)."""

    def __init__(self, channels=384, reduction=8):
        super().__init__()
        hidden = max(16, channels // reduction)
        self.low_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        self.high_proj = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels * 3, 1, bias=True),
        )
        nn.init.zeros_(self.low_proj[-1].weight)
        nn.init.zeros_(self.low_proj[-1].bias)
        nn.init.zeros_(self.high_proj[-1].weight)
        nn.init.zeros_(self.high_proj[-1].bias)

    def forward(self, feat_map):
        if min(feat_map.shape[-2:]) < 2:
            return feat_map
        orig_dtype = feat_map.dtype
        ll, lh, hl, hh, orig_hw = haar_dwt_2d(feat_map.float())
        ll_adj = ll + self.low_proj(ll)
        hf_cat = torch.cat((lh, hl, hh), dim=1)
        hf_adj = hf_cat + self.high_proj(hf_cat)
        lh_a, hl_a, hh_a = hf_adj.chunk(3, dim=1)
        out = haar_idwt_2d(ll_adj, lh_a, hl_a, hh_a, orig_hw)
        return out.to(orig_dtype)


class MultiScaleViTDecoder(nn.Module):
    """4-scale FPN + SegFormer-style MLP fusion head for ViT patch features."""

    def __init__(self, in_dim=384, decoder_dim=256, num_labels=19, dropout=0.1):
        super().__init__()
        # Multi-scale spatial adapters on the 4 tap layers (2, 5, 8, 11).
        self.scale_ops = nn.ModuleList([
            # Layer 2 -> 4x spatial upsample (high-res edge/texture scale)
            nn.Sequential(
                nn.ConvTranspose2d(in_dim, decoder_dim, kernel_size=2, stride=2, bias=False),
                nn.GroupNorm(16, decoder_dim),
                nn.GELU(),
                nn.ConvTranspose2d(decoder_dim, decoder_dim, kernel_size=2, stride=2, bias=False),
                nn.GroupNorm(16, decoder_dim),
                nn.GELU(),
            ),
            # Layer 5 -> 2x spatial upsample
            nn.Sequential(
                nn.ConvTranspose2d(in_dim, decoder_dim, kernel_size=2, stride=2, bias=False),
                nn.GroupNorm(16, decoder_dim),
                nn.GELU(),
            ),
            # Layer 8 -> 1x native patch grid
            nn.Sequential(
                nn.Conv2d(in_dim, decoder_dim, kernel_size=1, bias=False),
                nn.GroupNorm(16, decoder_dim),
                nn.GELU(),
            ),
            # Layer 11 -> 0.5x global context scale
            nn.Sequential(
                nn.Conv2d(in_dim, decoder_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(16, decoder_dim),
                nn.GELU(),
            ),
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * 4, decoder_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, decoder_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, decoder_dim),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(decoder_dim, num_labels, kernel_size=1)

    def forward(self, feature_maps):
        projected = [op(f) for op, f in zip(self.scale_ops, feature_maps)]
        target_hw = projected[0].shape[-2:]
        aligned = [
            p if p.shape[-2:] == target_hw else F.interpolate(p, size=target_hw, mode="bilinear", align_corners=False)
            for p in projected
        ]
        fused = self.fuse(torch.cat(aligned, dim=1))
        return self.classifier(fused)


class DINOv2SRein(nn.Module):
    """Frozen DINOv2-ViT-S/14 + Freq-Rein PEFT + MultiScale Decoder (~26M total)."""

    def __init__(
        self,
        num_labels=19,
        pretrained=False,
        backbone_id=DEFAULT_BACKBONE,
        freeze_backbone=True,
        rein_tokens=48,
        rein_rank=16,
        decoder_dim=256,
        use_haar_gate=True,
        backbone_config=None,
    ):
        super().__init__()
        if num_labels != 19:
            raise ValueError("DINOv2SRein requires 19 Cityscapes classes")
        if pretrained:
            self.backbone = Dinov2Model.from_pretrained(backbone_id)
        else:
            cfg = Dinov2Config(**backbone_config) if backbone_config is not None else Dinov2Config(
                hidden_size=384,
                num_hidden_layers=12,
                num_attention_heads=6,
                mlp_ratio=4,
                patch_size=14,
                image_size=518,
            )
            self.backbone = Dinov2Model(cfg)

        bcfg = self.backbone.config
        embed_dim = int(bcfg.hidden_size)
        num_layers = int(bcfg.num_hidden_layers)
        self.patch_size = int(bcfg.patch_size)
        self.tap_layers = tuple(
            min(num_layers - 1, max(0, round(idx * (num_layers - 1) / 11)))
            for idx in TAP_LAYERS
        )
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        self.rein_adapters = nn.ModuleList(
            ReinLayerAdapter(embed_dim=embed_dim, num_tokens=rein_tokens, rank=rein_rank)
            for _ in range(num_layers)
        )
        self.use_haar_gate = bool(use_haar_gate)
        self.freq_gates = (
            nn.ModuleList(HaarFrequencyGate(channels=embed_dim) for _ in self.tap_layers)
            if self.use_haar_gate
            else None
        )
        self.decode_head = MultiScaleViTDecoder(
            in_dim=embed_dim, decoder_dim=decoder_dim, num_labels=num_labels
        )

        self.config = SimpleNamespace(
            model_type=MODEL_TYPE,
            backbone_id=backbone_id,
            backbone_config=bcfg.to_dict(),
            num_labels=num_labels,
            semantic_loss_ignore_index=255,
            freeze_backbone=self.freeze_backbone,
            rein_tokens=int(rein_tokens),
            rein_rank=int(rein_rank),
            decoder_dim=int(decoder_dim),
            use_haar_gate=self.use_haar_gate,
            id2label=dict(enumerate(CLASS_NAMES)),
            label2id={name: i for i, name in enumerate(CLASS_NAMES)},
        )

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def is_head_parameter(self, name):
        return name.startswith(("decode_head.", "rein_adapters.", "freq_gates."))

    def _pad_to_patch(self, x):
        h, w = x.shape[-2:]
        ps = self.patch_size
        pad_h = (ps - h % ps) % ps
        pad_w = (ps - w % ps) % ps
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, (h, w)

    def forward(
        self,
        pixel_values,
        labels=None,
        output_hidden_states=False,
        return_dict=True,
        patch_transform=None,
        post_tap_transform=None,
    ):
        x, orig_hw = self._pad_to_patch(pixel_values)
        b, _, h, w = x.shape
        gh, gw = h // self.patch_size, w // self.patch_size

        # Dinov2Embeddings natively interpolates positional encodings for arbitrary patch-aligned HxW.
        hidden = self.backbone.embeddings(x)
        num_prefix = 1 + int(getattr(self.backbone.config, "num_register_tokens", 0))
        tap_to_stage = {layer_idx: tap_i for tap_i, layer_idx in enumerate(self.tap_layers)}
        collected = {}
        for idx, layer in enumerate(self.backbone.encoder.layer):
            layer_out = layer(hidden)
            hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            # Apply Rein token refinement to patch tokens (preserving CLS/register tokens).
            prefix_tok = hidden[:, :num_prefix, :]
            patch_tok = self.rein_adapters[idx](hidden[:, num_prefix:, :])
            if patch_transform is not None and idx in tap_to_stage:
                stage_idx = tap_to_stage[idx]
                fmap = patch_tok.transpose(1, 2).reshape(b, -1, gh, gw)
                fmap = patch_transform(stage_idx, fmap)
                patch_tok = fmap.flatten(2).transpose(1, 2).contiguous()
            hidden = torch.cat((prefix_tok, patch_tok), dim=1)
            if idx in tap_to_stage:
                collected[idx] = patch_tok

        tapped_maps = []
        for tap_i, layer_idx in enumerate(self.tap_layers):
            tokens = self.backbone.layernorm(collected[layer_idx])
            fmap = tokens.transpose(1, 2).reshape(b, -1, gh, gw).contiguous()
            if post_tap_transform is not None:
                fmap = post_tap_transform(tap_i, fmap)
            if self.freq_gates is not None:
                fmap = self.freq_gates[tap_i](fmap)
            tapped_maps.append(fmap)

        logits = self.decode_head(tapped_maps)
        # If padded, crop logits back proportionally to unpadded region.
        target_lh = max(1, round(orig_hw[0] / 4))
        target_lw = max(1, round(orig_hw[1] / 4))
        if (h, w) != orig_hw:
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            logits = logits[:, :, : orig_hw[0], : orig_hw[1]]
            logits = F.interpolate(logits, size=(target_lh, target_lw), mode="bilinear", align_corners=False)

        loss = None
        if labels is not None:
            up = F.interpolate(logits.float(), size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(up, labels, ignore_index=255)

        hidden_out = tuple(tapped_maps) if output_hidden_states else None
        return SemanticSegmenterOutput(loss=loss, logits=logits, hidden_states=hidden_out)

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        cfg_dict = dict(vars(self.config))
        cfg_dict["id2label"] = {str(k): v for k, v in cfg_dict["id2label"].items()}
        (directory / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        state = {k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()}
        save_file(state, str(directory / "model.safetensors"))

    @classmethod
    def from_pretrained(cls, directory):
        directory = Path(directory)
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != MODEL_TYPE or cfg.get("num_labels") != 19:
            raise ValueError("Incompatible DINOv2SRein checkpoint config")
        model = cls(
            num_labels=19,
            pretrained=False,
            backbone_id=cfg.get("backbone_id", DEFAULT_BACKBONE),
            freeze_backbone=cfg.get("freeze_backbone", True),
            rein_tokens=cfg.get("rein_tokens", 48),
            rein_rank=cfg.get("rein_rank", 16),
            decoder_dim=cfg.get("decoder_dim", 256),
            use_haar_gate=cfg.get("use_haar_gate", True),
            backbone_config=cfg.get("backbone_config"),
        )
        state = load_file(str(directory / "model.safetensors"))
        info = model.load_state_dict(state, strict=True)
        if info.missing_keys or info.unexpected_keys:
            raise ValueError("DINOv2SRein checkpoint loading mismatch")
        return model
