"""Frozen ViT foundation backbone + Rein adapters + lightweight multi-level head.

Pipeline for a B×3×H×W ImageNet-normalized image (the shared data contract):
1. Re-normalize for the backbone (CLIP uses its own mean/std) and resize to a
   multiple of the patch size so the token grid covers the whole image.
2. Run the frozen transformer layer by layer. After every layer, Rein adds a
   small learned refinement (Wei et al., "Stronger, Fewer, & Superior:
   Harnessing Vision Foundation Models for Domain Generalized Semantic
   Segmentation", CVPR 2024, arXiv:2312.04265). Implemented here from the
   paper's equations; no code from the authors' repository is included.
3. Optionally (training only) replace the channel mean/std of low-level patch
   tokens with text-optimized styles (idea of PØDA, Fahes et al., ICCV 2023,
   arXiv:2212.03241, adapted from ResNet feature maps to ViT tokens).
4. Four intermediate layers → simple feature pyramid (ViTDet-style) → all-MLP
   fusion (SegFormer-style) → 19-class logits at stride 4 of the input.

Only Rein, the head and the style bank are stored in checkpoints; the frozen
backbone is re-downloaded and verified against its recorded SHA-256.
"""
import json
import math
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_outputs import SemanticSegmenterOutput

MODEL_TYPE = 'project_foundation_segmenter'
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
BACKBONES = {
    'dinov2_vitb14': dict(repo='facebook/dinov2-base', family='dinov2', mean=IMAGENET_MEAN, std=IMAGENET_STD),
    'clip_vitb16': dict(repo='openai/clip-vit-base-patch16', family='clip', mean=CLIP_MEAN, std=CLIP_STD),
}
ADAPTERS = ('none', 'rein')


def default_config(backbone, adapter='rein', **overrides):
    if backbone not in BACKBONES or adapter not in ADAPTERS:
        raise ValueError(f'Unknown backbone/adapter: {backbone}/{adapter}')
    config = dict(model_type=MODEL_TYPE, num_labels=19, semantic_loss_ignore_index=255,
        backbone=backbone, adapter=adapter, out_indices=[3, 6, 9, 12],
        rein=dict(tokens=100, rank=16, scale_init=1e-3), head_channels=256,
        text_styles=dict(enabled=False, count=0, layer=1, probability=0.5),
        backbone_revision=None, backbone_sha256=None, tiny_backbone=None)
    config.update(overrides)
    return config


# ----------------------------------------------------------------------------- backbone
def download_backbone(name, *, revision=None):
    """Fetch config + weights once; return the local folder, commit and weight hash."""
    from huggingface_hub import snapshot_download
    from src.utils.artifacts import sha256_file
    common = ['config.json', 'tokenizer*', 'vocab.json', 'merges.txt', 'special_tokens_map.json', 'preprocessor_config.json']
    folder = Path(snapshot_download(BACKBONES[name]['repo'], revision=revision,
                                    allow_patterns=common + ['model.safetensors']))
    weights = folder/'model.safetensors'
    if not weights.is_file():
        # Some official repos (e.g. openai/clip-vit-base-patch16) ship only the PyTorch pickle;
        # Transformers loads it with torch.load(weights_only=True) on torch>=2.6.
        folder = Path(snapshot_download(BACKBONES[name]['repo'], revision=revision,
                                        allow_patterns=common + ['pytorch_model.bin']))
        weights = folder/'pytorch_model.bin'
    if not weights.is_file():
        raise ValueError(f'{name}: no model weights found in {folder}')
    return folder, folder.name, sha256_file(weights)


def load_transformer(config):
    """Return the frozen vision transformer modules for a pretrained or tiny QA backbone."""
    family = BACKBONES[config['backbone']]['family']
    tiny = config.get('tiny_backbone')
    if family == 'dinov2':
        from transformers import Dinov2Config, Dinov2Model
        if tiny:
            model = Dinov2Model(Dinov2Config(**tiny))
        else:
            folder, revision, digest = download_backbone(config['backbone'], revision=config.get('backbone_revision'))
            _check_pin(config, revision, digest)
            model = Dinov2Model.from_pretrained(folder, attn_implementation='sdpa')
        return dict(family=family, embeddings=model.embeddings, layers=model.encoder.layer,
            pre_norm=nn.Identity(), post_norm=model.layernorm, projection=None,
            patch=model.config.patch_size, width=model.config.hidden_size)
    from transformers import CLIPModel, CLIPConfig
    if tiny:
        model = CLIPModel(CLIPConfig(text_config=tiny['text'], vision_config=tiny['vision'], projection_dim=tiny['projection_dim']))
    else:
        folder, revision, digest = download_backbone(config['backbone'], revision=config.get('backbone_revision'))
        _check_pin(config, revision, digest)
        model = CLIPModel.from_pretrained(folder, attn_implementation='sdpa')
    vision = model.vision_model
    return dict(family=family, embeddings=vision.embeddings, layers=vision.encoder.layers,
        pre_norm=vision.pre_layrnorm, post_norm=vision.post_layernorm, projection=model.visual_projection,
        patch=vision.config.patch_size, width=vision.config.hidden_size)


def _check_pin(config, revision, digest):
    """First build records the download; every later build must get identical weights."""
    if config.get('backbone_sha256') is None:
        config['backbone_revision'], config['backbone_sha256'] = revision, digest
    elif config['backbone_sha256'] != digest:
        raise ValueError('Backbone weights differ from the pinned SHA-256; refusing to mix backbones')


class FrozenViT(nn.Module):
    """Layer-by-layer frozen ViT so adapters/styles can act between layers."""

    def __init__(self, config):
        super().__init__()
        parts = load_transformer(config)
        self.family, self.patch, self.width = parts['family'], parts['patch'], parts['width']
        self.embeddings, self.layers = parts['embeddings'], parts['layers']
        self.pre_norm, self.post_norm, self.projection = parts['pre_norm'], parts['post_norm'], parts['projection']
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        spec = BACKBONES[config['backbone']]
        scale = torch.tensor(IMAGENET_STD)/torch.tensor(spec['std'])
        shift = (torch.tensor(IMAGENET_MEAN) - torch.tensor(spec['mean']))/torch.tensor(spec['std'])
        # Shared pipeline is ImageNet-normalized; convert affinely to the backbone's own statistics.
        self.register_buffer('input_scale', scale.view(1, 3, 1, 1), persistent=False)
        self.register_buffer('input_shift', shift.view(1, 3, 1, 1), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        for module in (self.embeddings, self.layers, self.pre_norm, self.post_norm):
            module.eval()  # Frozen: no dropout / drop-path in the backbone.
        return self

    def embed(self, pixel_values):
        x = pixel_values*self.input_scale + self.input_shift
        h, w = (math.ceil(s/self.patch)*self.patch for s in x.shape[-2:])
        if (h, w) != tuple(x.shape[-2:]):
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        tokens = self.embeddings(x) if self.family == 'dinov2' else self.embeddings(x, interpolate_pos_encoding=True)
        return self.pre_norm(tokens), (h//self.patch, w//self.patch)

    def layer(self, index, tokens):
        out = self.layers[index](tokens) if self.family == 'dinov2' else self.layers[index](tokens, None, None)
        return out[0] if isinstance(out, tuple) else out

    def image_embedding(self, tokens):
        """CLIP image embedding from final tokens (used only by text-style optimization)."""
        if self.projection is None:
            raise ValueError('Text-driven styles need a CLIP backbone')
        return self.projection(self.post_norm(tokens[:, 0]))


# ----------------------------------------------------------------------------- Rein
class Rein(nn.Module):
    """Per layer: f ← f + s·MLP_f(Softmax(f·Tᵀ/√c)[:, :, 1:]·MLP_T(T[1:]) + f), with T = A·B low-rank tokens.

    The first token acts as an attention sink without contributing a refinement,
    as described in the paper. MLP_T/MLP_f are shared across layers; tokens and
    the scale are per layer. A small initial scale keeps the start close to the
    frozen backbone.
    """

    def __init__(self, layers, width, tokens=100, rank=16, scale_init=1e-3, patch=16):
        super().__init__()
        bound = math.sqrt(6./(3*patch*patch + width))
        self.token_a = nn.Parameter(torch.empty(layers, tokens, rank).uniform_(-bound, bound))
        self.token_b = nn.Parameter(torch.empty(layers, rank, width).uniform_(-bound, bound))
        self.token_to_feature = nn.Linear(width, width)
        self.delta_to_feature = nn.Linear(width, width)
        self.scale = nn.Parameter(torch.full((layers,), float(scale_init)))

    def forward(self, features, layer):
        tokens = self.token_a[layer] @ self.token_b[layer]
        attention = torch.einsum('bnc,mc->bnm', features, tokens)*features.shape[-1]**-.5
        attention = attention.softmax(-1)
        delta = torch.einsum('bnm,mc->bnc', attention[..., 1:], self.token_to_feature(tokens[1:]))
        return features + self.scale[layer]*self.delta_to_feature(delta + features)


# ----------------------------------------------------------------------------- head
def norm(channels):
    return nn.GroupNorm(32 if channels % 32 == 0 else 1, channels)


class PyramidHead(nn.Module):
    """Four ViT levels → strides p/4, p/2, p, 2p maps → project, upsample to 1/4, fuse, classify."""

    def __init__(self, width, channels=256, num_labels=19):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(4))
        self.project = nn.ModuleList(nn.Sequential(nn.Conv2d(width, channels, 1), norm(channels)) for _ in range(4))
        up = lambda: nn.ConvTranspose2d(channels, channels, 2, stride=2)
        self.resample = nn.ModuleList([
            nn.Sequential(up(), norm(channels), nn.GELU(), up()),
            up(), nn.Identity(), nn.MaxPool2d(2, ceil_mode=True)])
        self.fuse = nn.Sequential(nn.Conv2d(4*channels, channels, 1, bias=False), norm(channels), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), norm(channels), nn.GELU(), nn.Dropout2d(.1))
        self.classifier = nn.Conv2d(channels, num_labels, 1)

    def forward(self, levels, grid, output_size):
        maps = []
        for tokens, layer_norm, resample, project in zip(levels, self.norms, self.resample, self.project):
            x = layer_norm(tokens[:, 1:]).transpose(1, 2).reshape(tokens.shape[0], -1, *grid)
            x = resample(project(x))
            maps.append(F.interpolate(x, size=output_size, mode='bilinear', align_corners=False))
        return self.classifier(self.fuse(torch.cat(maps, 1)))


# ----------------------------------------------------------------------------- styles
def adain_tokens(tokens, mean, std, eps=1e-5):
    """Give patch tokens (not CLS) the target per-channel mean/std; computed in float32."""
    cls, patches = tokens[:, :1], tokens[:, 1:].float()
    mu, sigma = patches.mean(1, keepdim=True), patches.std(1, keepdim=True) + eps
    styled = (patches - mu)/sigma*std.unsqueeze(1) + mean.unsqueeze(1)
    return torch.cat([cls, styled.to(tokens.dtype)], 1)


# ----------------------------------------------------------------------------- model
class FoundationSegmenter(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get('model_type') != MODEL_TYPE or config.get('num_labels') != 19:
            raise ValueError('Require a 19-class foundation segmenter config')
        self.config_dict = config
        self.backbone = FrozenViT(config)
        depth = len(self.backbone.layers)
        indices = config['out_indices']
        if len(indices) != 4 or not all(1 <= i <= depth for i in indices) or indices != sorted(indices):
            raise ValueError('out_indices must be four increasing 1-based layer numbers')
        self.rein = Rein(depth, self.backbone.width, patch=self.backbone.patch, **config['rein']) if config['adapter'] == 'rein' else None
        self.head = PyramidHead(self.backbone.width, config['head_channels'], 19)
        styles = config['text_styles']
        if styles['enabled'] and (self.backbone.family != 'clip' or styles['count'] < 1 or not 1 <= styles['layer'] < depth):
            raise ValueError('Text styles need a CLIP backbone, a non-empty bank and an early layer')
        self.register_buffer('style_mean', torch.zeros(styles['count'], self.backbone.width))
        self.register_buffer('style_std', torch.ones(styles['count'], self.backbone.width))

    @property
    def config(self):
        """Duck-typed like Transformers configs for shared code (num_labels, ignore index)."""
        from types import SimpleNamespace
        return SimpleNamespace(**self.config_dict)

    def set_style_bank(self, mean, std):
        if mean.shape != self.style_mean.shape or std.shape != self.style_std.shape or not (std > 0).all():
            raise ValueError('Style bank shape/positivity mismatch')
        self.style_mean.copy_(mean); self.style_std.copy_(std)

    def is_head_parameter(self, name):
        return name.startswith('head.')

    def features(self, pixel_values, style_mask=None, style_index=None):
        tokens, grid = self.backbone.embed(pixel_values)
        levels, wanted = [], set(self.config_dict['out_indices'])
        style_layer = self.config_dict['text_styles']['layer']
        for i in range(len(self.backbone.layers)):
            tokens = self.backbone.layer(i, tokens)
            if self.rein is not None:
                tokens = self.rein(tokens, i)
            if style_mask is not None and i + 1 == style_layer and style_mask.any():
                styled = adain_tokens(tokens, self.style_mean[style_index], self.style_std[style_index])
                tokens = torch.where(style_mask.view(-1, 1, 1), styled, tokens)
            if i + 1 in wanted:
                levels.append(tokens)
        return levels, grid

    def forward(self, pixel_values, labels=None):
        style_mask = style_index = None
        styles = self.config_dict['text_styles']
        if self.training and styles['enabled']:
            batch = pixel_values.shape[0]
            style_mask = torch.rand(batch, device=pixel_values.device) < styles['probability']
            style_index = torch.randint(styles['count'], (batch,), device=pixel_values.device)
        frozen_only = self.rein is None and style_mask is None
        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen_only):
            levels, grid = self.features(pixel_values, style_mask, style_index)
        if frozen_only:
            levels = [x.detach() for x in levels]
        size = (pixel_values.shape[-2]//4, pixel_values.shape[-1]//4)
        logits = self.head(levels, grid, size)
        loss = None
        if labels is not None:
            native = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
            loss = F.cross_entropy(native, labels, ignore_index=255)
        return SemanticSegmenterOutput(loss=loss, logits=logits)

    # -- checkpoint I/O compatible with src.training.checkpoints (config.json + model.safetensors)
    def trainable_state(self):
        keep = {n for n, p in self.named_parameters() if p.requires_grad} | {'style_mean', 'style_std'}
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items() if k in keep}

    def save_pretrained(self, directory):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        (directory/'config.json').write_text(json.dumps(self.config_dict, indent=2) + '\n', encoding='utf-8')
        save_file(self.trainable_state(), str(directory/'model.safetensors'))

    @classmethod
    def from_pretrained(cls, directory):
        directory = Path(directory)
        model = cls(json.loads((directory/'config.json').read_text(encoding='utf-8')))
        state = load_file(str(directory/'model.safetensors'))
        expected = set(model.trainable_state())
        if set(state) != expected:
            raise ValueError(f'Checkpoint tensors mismatch: missing {sorted(expected - set(state))[:5]}, '
                             f'unexpected {sorted(set(state) - expected)[:5]}')
        model.load_state_dict(state, strict=False)
        return model


def parameter_report(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        rein=sum(p.numel() for p in model.rein.parameters()) if model.rein is not None else 0,
        head=sum(p.numel() for p in model.head.parameters()))
