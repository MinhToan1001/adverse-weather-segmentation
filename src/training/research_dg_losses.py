"""Source-only training objectives for paired Cityscapes views."""

import torch
import torch.nn.functional as F


def _feature_labels(clean_features, styled_features, labels):
    if clean_features.ndim != 4 or clean_features.shape != styled_features.shape:
        raise ValueError('Require aligned BxCxHxW clean and styled features')
    if clean_features.device != styled_features.device:
        raise ValueError('Clean and styled features must share a device')
    if labels is None:
        return None
    if (labels.ndim != 3 or labels.shape[0] != clean_features.shape[0]
            or labels.device != clean_features.device):
        raise ValueError('Require BxHxW labels on the same device as the features')
    if labels.shape[-2:] == clean_features.shape[-2:]:
        return labels.long()
    resized = F.interpolate(labels[:, None].float(), clean_features.shape[-2:], mode='nearest-exact')
    return resized[:, 0].long()


def _channel_covariance(features, mask, count):
    values = features.float().flatten(2)
    mean = (values * mask).sum(dim=2, keepdim=True) / count
    centered = (values - mean) * mask
    variance = centered.square().sum(dim=2, keepdim=True) / count
    normalized = centered * (variance + 1e-6).rsqrt()
    return (normalized @ normalized.transpose(1, 2)) / count


def covariance_alignment(clean_features, styled_features, labels=None):
    """Match normalized channel covariance within each aligned pair of views.

    Padding and void pixels are excluded when labels are provided. Fewer than
    two valid sites contribute zero. The caller may detach the reference view.
    """
    target = _feature_labels(clean_features, styled_features, labels)
    with torch.autocast(device_type=clean_features.device.type, enabled=False):
        if target is None:
            mask = torch.ones_like(clean_features[:, :1].flatten(2), dtype=torch.float32)
        else:
            mask = ((0 <= target) & (target < 19)).flatten(1)[:, None].float()
        support = mask.sum(dim=2, keepdim=True)
        count = support.clamp_min(1)
        clean = _channel_covariance(clean_features, mask, count)
        styled = _channel_covariance(styled_features, mask, count)
        valid = (support[:, 0, 0] >= 2).float()
        difference = (clean - styled).abs().mean(dim=(1, 2))
        return (difference * valid).sum() / valid.sum().clamp_min(1)


def semantic_contrast(clean_features, styled_features, labels, *, generator=None):
    """Contrast styled pixels against class-labelled clean pixels at training time.

    Use up to 32 sites per present class. Each sampled site has a corresponding
    positive from the paired view. Other same-class sites are also positive.
    Average the loss by class so frequent classes do not dominate small ones.
    """
    target = _feature_labels(clean_features, styled_features, labels)
    if target is None:
        raise ValueError('Semantic contrast requires segmentation labels')
    flat_target = target.flatten()
    candidates = torch.where((0 <= flat_target) & (flat_target < 19))[0]
    if candidates.numel() < 2:
        return styled_features.float().sum() * 0.0

    # Shuffle sites, then group by class while retaining their shuffled order.
    generator_device = clean_features.device if generator is None else generator.device
    shuffle = torch.randperm(candidates.numel(), device=generator_device, generator=generator)
    shuffled = candidates[shuffle.to(candidates.device)]
    shuffled_classes = flat_target[shuffled]
    grouped = torch.argsort(shuffled_classes, stable=True)
    class_counts = torch.bincount(shuffled_classes, minlength=19)
    offsets = class_counts.cumsum(0) - class_counts
    group_starts = offsets[shuffled_classes[grouped]]
    positions = torch.arange(grouped.numel(), device=grouped.device)
    selected = shuffled[grouped[positions - group_starts < 32]]
    classes = flat_target[selected]

    with torch.autocast(device_type=clean_features.device.type, enabled=False):
        spatial_size = target.shape[-2] * target.shape[-1]
        batch_indices, pixel_indices = selected // spatial_size, selected % spatial_size
        clean_pixels = clean_features.flatten(2).transpose(1, 2)[batch_indices, pixel_indices]
        styled_pixels = styled_features.flatten(2).transpose(1, 2)[batch_indices, pixel_indices]
        clean = F.normalize(clean_pixels.float(), dim=1, eps=1e-6)
        styled = F.normalize(styled_pixels.float(), dim=1, eps=1e-6)
        logits = styled @ clean.transpose(0, 1) / 0.1
        positive = classes[:, None] == classes[None, :]
        positive_count = positive.sum(1)
        positive_average = (logits * positive).sum(1) / positive_count
        per_anchor = logits.logsumexp(1) - positive_average
        # A one-class batch provides no negatives for contrastive learning.
        if torch.unique(classes).numel() == 1:
            return per_anchor.sum() * 0.0
        class_weight = positive_count.reciprocal()
        return (per_anchor * class_weight).sum() / class_weight.sum()
