"""SHADE SC/RC loss kernels for a future B2 adaptation, not a full baseline.

Independent implementation of ECCV 2022 Eq.1/2 and class-purity filtering.
Reference: https://github.com/HeliosZhao/SHADE/blob/master/loss.py
The caller must supply features from a frozen ImageNet encoder for RC; a source
segmentation checkpoint is not an interchangeable retrospective reference.
CE/weighted CE remain owned by the shared trainer. No target data is accepted.
"""
import torch
from torch import nn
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


def ema_style_consistency(
    teacher_logits, student_logits, labels, *, temperature=1.0, class_balanced=False, conf_threshold=0.0
):
    """Asymmetric KL from detached EMA teacher (clean view) to student (styled view)."""
    _validate_labels(labels)
    if (
        teacher_logits.ndim != 4
        or student_logits.ndim != 4
        or teacher_logits.shape[:2] != student_logits.shape[:2]
        or teacher_logits.shape[:2] != (labels.shape[0], 19)
    ):
        raise ValueError("Need aligned Bx19xHxW teacher/student logits")
    size = labels.shape[-2:]
    t = float(temperature)
    teacher_raw = F.interpolate(teacher_logits.detach().float(), size, mode="bilinear", align_corners=False)
    student_raw = F.interpolate(student_logits.float(), size, mode="bilinear", align_corners=False)
    log_p_t = F.log_softmax(teacher_raw / t, dim=1)
    log_p_s = F.log_softmax(student_raw / t, dim=1)
    kl_map = (log_p_t.exp() * (log_p_t - log_p_s)).sum(dim=1) * (t * t)

    valid = labels != 255
    if float(conf_threshold) > 0.0:
        teacher_conf = F.softmax(teacher_raw, dim=1).max(dim=1).values
        valid = valid & (teacher_conf >= float(conf_threshold))
    if not valid.any():
        return kl_map.sum() * 0.0
    if not class_balanced:
        return kl_map[valid].mean()

    v_lbl = labels[valid].long()
    v_kl = kl_map[valid]
    counts = torch.bincount(v_lbl, minlength=19).to(v_kl.dtype)
    sums = torch.zeros(19, dtype=v_kl.dtype, device=v_kl.device).scatter_add_(0, v_lbl, v_kl)
    present = counts > 0
    return (sums[present] / counts[present]).mean()


def cosine_retrospection_consistency(
    clean_features, style_features, reference_clean, labels, min_ratio=0.75, classes=REFERENCE_CLASSES
):
    """Scale-invariant cosine RC suited to LayerNorm Transformers & frozen VFMs."""
    if (
        clean_features.ndim != 4
        or clean_features.shape != style_features.shape
        or clean_features.shape != reference_clean.shape
        or clean_features.shape[0] != labels.shape[0]
    ):
        raise ValueError("Need aligned clean, styled and reference BxCxHxW features")
    mask = reference_mask(labels, clean_features.shape[-2:], min_ratio, classes)
    if not mask.any():
        return (clean_features.float().sum() + style_features.float().sum()) * 0.0
    ref = F.normalize(reference_clean.detach().float(), dim=1, eps=1e-6)
    c_norm = F.normalize(clean_features.float(), dim=1, eps=1e-6)
    s_norm = F.normalize(style_features.float(), dim=1, eps=1e-6)
    first = 1.0 - (c_norm * ref).sum(dim=1)
    second = 1.0 - (s_norm * ref).sum(dim=1)
    return 0.5 * (first[mask].mean() + second[mask].mean())


class VFMRelationalRetrospection(nn.Module):
    """Optional training-only VFM-anchored relational retrospection (0 inference overhead)."""

    def __init__(self, student_dim=512, teacher_dim=384, affinity_weight=0.5, pool_hw=(16, 32)):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Conv2d(student_dim, teacher_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, teacher_dim),
            nn.GELU(),
            nn.Conv2d(teacher_dim, teacher_dim, kernel_size=1, bias=True),
        )
        self.affinity_weight = float(affinity_weight)
        self.pool_hw = tuple(pool_hw)

    def _align_one(self, student_feat, teacher_feat, valid_mask):
        proj = self.projector(student_feat.float())
        if proj.shape[-2:] != teacher_feat.shape[-2:]:
            proj = F.interpolate(proj, size=teacher_feat.shape[-2:], mode="bilinear", align_corners=False)
        s_norm = F.normalize(proj, dim=1)
        t_norm = F.normalize(teacher_feat.detach().float(), dim=1)

        cos_map = 1.0 - (s_norm * t_norm).sum(dim=1)
        if valid_mask is not None:
            v = F.interpolate(valid_mask[:, None].float(), size=cos_map.shape[-2:], mode="nearest")[:, 0].bool()
            dense_loss = cos_map[v].mean() if v.any() else cos_map.sum() * 0.0
        else:
            dense_loss = cos_map.mean()

        if self.affinity_weight <= 0:
            return dense_loss

        ph = min(self.pool_hw[0], s_norm.shape[-2])
        pw = min(self.pool_hw[1], s_norm.shape[-1])
        s_tok = F.normalize(F.adaptive_avg_pool2d(s_norm, (ph, pw)).flatten(2), dim=1)
        t_tok = F.normalize(F.adaptive_avg_pool2d(t_norm, (ph, pw)).flatten(2), dim=1)
        s_aff = torch.bmm(s_tok.transpose(1, 2), s_tok)
        t_aff = torch.bmm(t_tok.transpose(1, 2), t_tok)
        rel_loss = (s_aff - t_aff).square().mean()
        return dense_loss + self.affinity_weight * rel_loss

    def forward(self, clean_student, styled_student, clean_vfm, labels=None):
        valid = (labels != 255) if labels is not None else None
        loss_clean = self._align_one(clean_student, clean_vfm, valid)
        loss_styled = self._align_one(styled_student, clean_vfm, valid)
        return 0.5 * (loss_clean + loss_styled)
