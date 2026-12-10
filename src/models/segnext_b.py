# Adapted from OpenMMLab's MMSegmentation (https://github.com/open-mmlab/mmsegmentation)
# and the SegNeXt authors (https://github.com/Visual-Attention-Network/SegNeXt).
# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegNeXt-B with MSCAN-B and LightHam, adapted to the project's model API.

Architecture: Guo et al., NeurIPS 2022 (arXiv:2209.08575). Encoder parameter
names match OpenMMLab's converted ImageNet checkpoint, so weights can be
loaded strictly without depending on MMCV, MMEngine or MMSegmentation.
"""

from argparse import Namespace
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import StochasticDepth
from transformers.modeling_outputs import SemanticSegmenterOutput

from src.utils.artifacts import sha256_file


ENCODER_FILENAME = 'mscan_b_20230227-3ab7d230.pth'
ENCODER_URL = f'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segnext/{ENCODER_FILENAME}'
ENCODER_HASH = '3ab7d2301876e41fdd3950e59cdce44e18ebcc36a4cf7a4f5f0817d14f381c9b'
ENCODER_WIDTHS = (64, 128, 320, 512)
ENCODER_DEPTHS = (3, 3, 12, 3)
ENCODER_MLP_RATIOS = (8, 8, 4, 4)
DECODER_WIDTH = 512


@dataclass
class SegNeXtConfig:
    model_type: str = 'project_segnext_b'
    num_labels: int = 19
    semantic_loss_ignore_index: int = 255


class OverlapPatchEmbedding(nn.Module):
    def __init__(self, input_channels, channels):
        super().__init__()
        self.proj = nn.Conv2d(input_channels, channels, 3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, image):
        return self.norm(self.proj(image))


class Stem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(3, channels // 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(channels // 2), nn.GELU(),
            nn.Conv2d(channels // 2, channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, image):
        return self.proj(image)


class MultiScaleAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.branch_count = 3
        for index, width in enumerate((7, 11, 21)):
            padding = width // 2
            self.add_module(f'conv{index}_1', nn.Conv2d(
                channels, channels, (1, width), padding=(0, padding), groups=channels))
            self.add_module(f'conv{index}_2', nn.Conv2d(
                channels, channels, (width, 1), padding=(padding, 0), groups=channels))
        self.conv3 = nn.Conv2d(channels, channels, 1)

    def forward(self, features):
        local = self.conv0(features)
        multi_scale = local
        for index in range(self.branch_count):
            horizontal = getattr(self, f'conv{index}_1')
            vertical = getattr(self, f'conv{index}_2')
            multi_scale = multi_scale + vertical(horizontal(local))
        return features * self.conv3(multi_scale)


class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj_1 = nn.Conv2d(channels, channels, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = MultiScaleAttention(channels)
        self.proj_2 = nn.Conv2d(channels, channels, 1)

    def forward(self, features):
        projected = self.activation(self.proj_1(features))
        return features + self.proj_2(self.spatial_gating_unit(projected))


class ConvolutionalMLP(nn.Module):
    def __init__(self, channels, ratio):
        super().__init__()
        hidden = channels * ratio
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, features):
        return self.fc2(self.act(self.dwconv(self.fc1(features))))


class MSCANBlock(nn.Module):
    def __init__(self, channels, ratio, drop_probability):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(channels)
        self.attn = SpatialAttention(channels)
        self.norm2 = nn.BatchNorm2d(channels)
        self.mlp = ConvolutionalMLP(channels, ratio)
        self.drop_path = StochasticDepth(drop_probability, mode='row')
        self.layer_scale_1 = nn.Parameter(torch.full((channels,), 0.01))
        self.layer_scale_2 = nn.Parameter(torch.full((channels,), 0.01))

    def forward(self, features):
        attended = self.attn(self.norm1(features)) * self.layer_scale_1[None, :, None, None]
        features = features + self.drop_path(attended)
        projected = self.mlp(self.norm2(features)) * self.layer_scale_2[None, :, None, None]
        return features + self.drop_path(projected)


class MSCANB(nn.Module):
    def __init__(self):
        super().__init__()
        rates = iter(torch.linspace(0, 0.1, sum(ENCODER_DEPTHS)).tolist())
        input_channels = 3
        for stage, (channels, depth, ratio) in enumerate(
                zip(ENCODER_WIDTHS, ENCODER_DEPTHS, ENCODER_MLP_RATIOS), start=1):
            patch_embed = Stem(channels) if stage == 1 else OverlapPatchEmbedding(input_channels, channels)
            setattr(self, f'patch_embed{stage}', patch_embed)
            setattr(self, f'block{stage}', nn.Sequential(*(
                MSCANBlock(channels, ratio, next(rates)) for _ in range(depth))))
            setattr(self, f'norm{stage}', nn.LayerNorm(channels))
            input_channels = channels

    def forward(self, image):
        features = []
        for stage in range(1, len(ENCODER_WIDTHS) + 1):
            patch_embed = getattr(self, f'patch_embed{stage}')
            blocks = getattr(self, f'block{stage}')
            normalization = getattr(self, f'norm{stage}')
            image = blocks(patch_embed(image))
            image = normalization(image.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
            features.append(image)
        return features

    def load_imagenet(self):
        cache = Path(torch.hub.get_dir()) / 'checkpoints'
        checkpoint = cache / ENCODER_FILENAME
        if not checkpoint.is_file():
            cache.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(ENCODER_URL, str(checkpoint), hash_prefix=ENCODER_HASH)
        if sha256_file(checkpoint) != ENCODER_HASH:
            raise ValueError(f'Invalid MSCAN-B ImageNet checkpoint hash: {checkpoint}')
        # The published weights package bundles its training arguments as metadata.
        with torch.serialization.safe_globals([Namespace]):
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = state.get('state_dict', state)
        expected_keys = self.state_dict().keys()
        filtered = {}
        for name, tensor in state.items():
            name = name.removeprefix('module.').removeprefix('backbone.')
            if name in expected_keys:
                filtered[name] = tensor
        self.load_state_dict(filtered, strict=True)


class Hamburger(nn.Module):
    """Low-rank spatial context from non-negative matrix factorization."""

    def __init__(self, channels, rank=16):
        super().__init__()
        self.rank = rank
        self.ham_in = nn.Conv2d(channels, channels, 1)
        self.ham_out = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                                     nn.GroupNorm(32, channels))
        # Repeated evaluation must agree for a given image across all arms.
        generator = torch.Generator(device='cpu').manual_seed(0)
        bases = torch.rand(1, channels, rank, generator=generator)
        self.register_buffer('eval_bases', F.normalize(bases, dim=1), persistent=False)

    def factorize(self, features):
        # Multiplicative updates are intentionally float32 under AMP.
        with torch.autocast(device_type=features.device.type, enabled=False):
            batch, channels, _, _ = features.shape
            matrix = features.float().flatten(2)
            if self.training:
                bases = F.normalize(torch.rand(batch, channels, self.rank, device=matrix.device,
                                               dtype=matrix.dtype), dim=1)
            else:
                bases = self.eval_bases.expand(batch, -1, -1).float()
            transposed = matrix.transpose(1, 2)
            coefficients = (transposed @ bases).softmax(dim=-1)
            for _ in range(6 if self.training else 7):
                numerator = transposed @ bases
                denominator = coefficients @ (bases.transpose(1, 2) @ bases)
                coefficients = coefficients * numerator / (denominator + 1e-6)
                numerator = matrix @ coefficients
                denominator = bases @ (coefficients.transpose(1, 2) @ coefficients)
                bases = bases * numerator / (denominator + 1e-6)
            numerator = transposed @ bases
            denominator = coefficients @ (bases.transpose(1, 2) @ bases)
            coefficients = coefficients * numerator / (denominator + 1e-6)
            output = bases @ coefficients.transpose(1, 2)
            return output.reshape_as(features).to(features.dtype)

    def forward(self, features):
        matrix = F.relu(self.ham_in(features))
        context = self.ham_out(self.factorize(matrix))
        return F.relu(features + context)


def conv_gn_relu(input_channels, channels):
    return nn.Sequential(nn.Conv2d(input_channels, channels, 1, bias=False),
                         nn.GroupNorm(32, channels), nn.ReLU(inplace=True))


class LightHamHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.squeeze = conv_gn_relu(sum(ENCODER_WIDTHS[1:]), DECODER_WIDTH)
        self.hamburger = Hamburger(DECODER_WIDTH)
        self.align = conv_gn_relu(DECODER_WIDTH, DECODER_WIDTH)
        self.dropout = nn.Dropout2d(0.1)
        self.classifier = nn.Conv2d(DECODER_WIDTH, 19, 1)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, features):
        resolution = features[0].shape[-2:]
        multiscale = [features[0], *(F.interpolate(x, size=resolution, mode='bilinear', align_corners=False)
                                     for x in features[1:])]
        combined = self.squeeze(torch.cat(multiscale, dim=1))
        decoded = self.align(self.hamburger(combined))
        return self.classifier(self.dropout(decoded)), decoded


class SegNeXtB(nn.Module):
    """SegNeXt-B RGB segmenter with optional encoder and decoder features."""

    def __init__(self, config=None, imagenet_encoder=False):
        super().__init__()
        self.config = config or SegNeXtConfig()
        if self.config != SegNeXtConfig():
            raise ValueError('Expected the SegNeXt-B architecture with 19 classes and ignore index 255')
        self.encoder = MSCANB()
        if imagenet_encoder:
            self.encoder.load_imagenet()
        self.decode_head = LightHamHead()

    def forward(self, pixel_values, labels=None, return_features=False):
        encoded = self.encoder(pixel_values)
        logits, decoded = self.decode_head(encoded[1:])
        loss = None
        if labels is not None:
            native = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
            loss = F.cross_entropy(native, labels, ignore_index=self.config.semantic_loss_ignore_index)
        features = (encoded[0], decoded) if return_features else None
        return SemanticSegmenterOutput(loss=loss, logits=logits, hidden_states=features)

    def is_head_parameter(self, name):
        return not name.startswith('encoder.')

    def save_pretrained(self, directory, **options):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        config = json.dumps(asdict(self.config), indent=2)
        (directory / 'config.json').write_text(config + '\n', encoding='utf-8')
        tensors = {name: value.detach().cpu().contiguous() for name, value in self.state_dict().items()}
        save_file(tensors, str(directory / 'model.safetensors'))

    @classmethod
    def from_pretrained(cls, directory, **options):
        directory = Path(directory)
        config = SegNeXtConfig(**json.loads((directory / 'config.json').read_text(encoding='utf-8')))
        model = cls(config)
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model
