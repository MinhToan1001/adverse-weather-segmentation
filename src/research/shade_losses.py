"""SHADE SC/RC loss kernels for a future B2 adaptation, not a full baseline.

Independent implementation of ECCV 2022 Eq.1/2 and class-purity filtering.
Reference: https://github.com/HeliosZhao/SHADE/blob/master/loss.py
The caller must supply features from a frozen ImageNet encoder for RC; a source
segmentation checkpoint is not an interchangeable retrospective reference.
CE/weighted CE remain owned by the shared trainer. No target data is accepted.
"""
import torch
import torch.nn.functional as F

from src.research.paired_style import js_consistency


REFERENCE_CLASSES = (6, 7, 11, 12, 13, 14, 15, 16, 17, 18)


def _validate_labels(labels):
    if labels.ndim != 3 or labels.dtype not in (torch.int32, torch.int64):
        raise ValueError('Need BxHxW integer trainIds')
    if not (((labels >= 0) & (labels < 19)) | (labels == 255)).all():
        raise ValueError('Need trainIds 0..18 or void255')


def style_consistency(clean_logits, style_logits, labels):
    _validate_labels(labels)
    if (clean_logits.ndim != 4 or style_logits.ndim != 4
            or clean_logits.shape[:2] != style_logits.shape[:2]
            or clean_logits.shape[:2] != (labels.shape[0], 19)):
        raise ValueError('Need aligned Bx19xHxW logits')
    return js_consistency(clean_logits, style_logits, labels)


@torch.no_grad()
def reference_mask(labels, feature_size, min_ratio=.75, classes=REFERENCE_CLASSES):
    """Keep dominant-class cells with >=75% occupancy; void competes as a class.

    Match the official integer pooling geometry. Do not silently interpolate
    labels or erase small mixed objects with nearest-neighbor sampling.
    """
    _validate_labels(labels)
    if not 0 < min_ratio <= 1 or not classes or any(c not in range(19) for c in classes):
        raise ValueError('Invalid purity threshold or class selection')
    height, width = labels.shape[-2:]
    h, w = feature_size
    if min(h, w) < 1 or height % h or width % w or height//h != width//w:
        raise ValueError('RC needs equal integer downsampling along both axes')
    factor = height//h
    # Pool one class at a time to avoid a full-resolution int64 one-hot tensor.
    ratios = torch.cat([F.avg_pool2d((labels == c)[:, None].float(), factor)
                        for c in (*range(19), 255)], 1)
    occupancy, dominant = ratios.max(1)
    selected = torch.zeros_like(dominant, dtype=torch.bool)
    for cls in classes:
        selected |= dominant == cls
    return selected & (occupancy >= min_ratio)


def retrospection_consistency(clean_features, style_features, reference_clean, labels,
                              min_ratio=.75, classes=REFERENCE_CLASSES):
    """Mean feature MSE across BOTH views and selected locations.

    This reduction matches concatenating the two views in the official loss
    helper. Its scale is half the sum-of-views notation in paper Eq.2; keep the
    reduction/coefficient explicit when constructing the adapted training recipe.
    Reference features are always detached, even if the caller forgot no_grad.
    """
    if (clean_features.ndim != 4 or clean_features.shape != style_features.shape
            or clean_features.shape != reference_clean.shape
            or clean_features.shape[0] != labels.shape[0]):
        raise ValueError('Need aligned clean, styled and reference BxCxHxW features')
    mask=reference_mask(labels, clean_features.shape[-2:], min_ratio, classes)
    if not mask.any():
        return (clean_features.float().sum() + style_features.float().sum())*0.
    reference=reference_clean.detach().float()
    first=(clean_features.float()-reference).square().mean(1)
    second=(style_features.float()-reference).square().mean(1)
    return .5*(first[mask].mean()+second[mask].mean())
