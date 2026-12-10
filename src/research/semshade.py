"""SemSHADE v3.1 dynamic feature hallucination: Global SHM, Smooth CC-SHM & Gentle Haar Wavelet Mix.

Supports ALL 3 matched-parameter (~26.5M-27.4M) architecture families with ZERO extra test params:
1. SegFormer-B2 (`forward_segformer_with_shm`): hooks encoder stage LayerNorms.
2. DINOv2-S/14 + Freq-Rein (`forward_dinov2_with_shm`): hooks post-LayerNorm multi-scale tap maps
   (BEFORE trainable Freq-Gates & Decoder, preserving 100% of frozen LVD-142M attention geometry!).
3. DeepLabV3+ ResNet-50 (`forward_deeplab_with_shm`): hooks ResNet encoder layer1/layer2 outputs.

v3.1 Calibrated Stability Improvements (fixing v3.0 over-regularization & boundary shortcuts):
- Gentle style blending (`blend_range=(0.15, 0.40)`) & stochastic application (`apply_prob=0.5`).
- Soft spatially-blurred optical-group blending in CC-SHM (eliminates sharp GT-mask edges in features).
- Exact zero-sum affine extrapolation + bounded FP16 casting (zero NaN/Inf overflow).
- Gentle Haar high-frequency perturbation (`hf_scale_range=(0.82, 1.18)`).
"""
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from src.data.augmentations.optical_weather import CLASS_TO_GROUP


_CLASS_TO_GROUP_CACHE = {}


def _class_to_group_tensor(device):
    key = str(device)
    if key not in _CLASS_TO_GROUP_CACHE:
        _CLASS_TO_GROUP_CACHE[key] = torch.as_tensor(CLASS_TO_GROUP, dtype=torch.long, device=device)
    return _CLASS_TO_GROUP_CACHE[key]


def haar_dwt_2d(x):
    """Exact orthonormal 2D Haar DWT: BxCxHxW -> (LL, LH, HL, HH) at H/2 x W/2."""
    h, w = x.shape[-2:]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 + x01 - x10 - x11)
    hl = 0.5 * (x00 - x01 + x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh, (h, w)


def haar_idwt_2d(ll, lh, hl, hh, orig_hw):
    """Exact inverse 2D Haar DWT restoring original HxW."""
    b, c, hh_s, ww_s = ll.shape
    out = torch.empty((b, c, hh_s * 2, ww_s * 2), dtype=ll.dtype, device=ll.device)
    out[:, :, 0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
    out[:, :, 0::2, 1::2] = 0.5 * (ll + lh - hl - hh)
    out[:, :, 1::2, 0::2] = 0.5 * (ll - lh + hl - hh)
    out[:, :, 1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
    return out[:, :, : orig_hw[0], : orig_hw[1]]


def haar_frequency_perturb(features, *, hf_scale_range=(0.82, 1.18), mix_prob=0.35, rng=None):
    """Gently perturb high-frequency weather/texture subbands while preserving LL structure."""
    if features.ndim != 4 or min(features.shape[-2:]) < 4:
        return features
    orig_dtype = features.dtype
    ll, lh, hl, hh, orig_hw = haar_dwt_2d(features.float())
    b = features.shape[0]
    gen = rng if rng is not None else np.random.default_rng()

    perm = torch.randperm(b, device=features.device) if b > 1 else torch.arange(b, device=features.device)
    new_hf = []
    for sub in (lh, hl, hh):
        scale = float(gen.uniform(*hf_scale_range))
        if b > 1 and float(gen.random()) < mix_prob:
            lam = float(gen.uniform(0.10, 0.25))
            sub_out = ((1.0 - lam) * sub + lam * sub[perm].detach()) * scale
        else:
            sub_out = sub * scale
        new_hf.append(sub_out)
    reconstructed = haar_idwt_2d(ll, new_hf[0], new_hf[1], new_hf[2], orig_hw)
    if orig_dtype == torch.float16:
        reconstructed = reconstructed.clamp(-1e4, 1e4)
    return reconstructed.to(orig_dtype)


def global_moments(feature, labels):
    """Compute per-channel (mu, sigma) over valid pixels for one CxHxW map."""
    valid = F.interpolate((labels != 255)[None, None].float(), feature.shape[-2:], mode="nearest")[0, 0].bool()
    if not valid.any():
        vals = feature.float().flatten(1)
    else:
        vals = feature.float()[:, valid]
    mu = vals.mean(dim=1)
    sigma = (vals - mu[:, None]).square().mean(dim=1).clamp_min(1e-6).sqrt()
    return mu, sigma


def group_moments(feature, labels, min_cells=8):
    """Compute per-optical-group (4 x C) channel moments for one CxHxW feature map."""
    h, w = feature.shape[-2:]
    lbl_small = F.interpolate(labels[None, None].float(), (h, w), mode="nearest")[0, 0].long()
    valid = lbl_small != 255
    gmap = _class_to_group_tensor(feature.device)[lbl_small.clamp(0, 255)]
    g_mu, g_sigma = global_moments(feature, labels)

    mus, sigmas, present = [], [], []
    feat_f = feature.float()
    for gid in range(4):
        mask = valid & (gmap == gid)
        if int(mask.sum()) >= min_cells:
            vals = feat_f[:, mask]
            mu = vals.mean(dim=1)
            sig = (vals - mu[:, None]).square().mean(dim=1).clamp_min(1e-6).sqrt()
            mus.append(mu)
            sigmas.append(sig)
            present.append(True)
        else:
            mus.append(g_mu)
            sigmas.append(g_sigma)
            present.append(False)
    return torch.stack(mus, dim=0), torch.stack(sigmas, dim=0), present, gmap


class OnlineStyleBank:
    """Dynamic FIFO bank storing live encoder channel statistics per stage.

    Supports both:
    - Global SHADE SHM (mode='global_shm'): 1 global bank per stage
    - Smooth SemSHADE CC-SHM (mode='cc_shm'): 4 optical-group banks with spatially blurred blending
    """

    def __init__(self, stages=(0,), capacity=256, dirichlet_alpha=0.25, extrapolate=0.10):
        self.stages = tuple(stages)
        self.capacity = int(capacity)
        self.alpha = float(dirichlet_alpha)
        self.extrapolate = float(extrapolate)
        self.global_bank = {s: deque(maxlen=self.capacity) for s in self.stages}
        self.group_banks = {s: [deque(maxlen=self.capacity) for _ in range(4)] for s in self.stages}

    @torch.no_grad()
    def update_global(self, stage, mu, sigma):
        entry = torch.cat((mu.detach().float(), sigma.detach().float()), dim=0)
        if bool(torch.isfinite(entry).all()):
            self.global_bank[stage].append(entry)

    @torch.no_grad()
    def update_groups(self, stage, mus, sigmas, present):
        for gid in range(4):
            if present[gid]:
                entry = torch.cat((mus[gid].detach().float(), sigmas[gid].detach().float()), dim=0)
                if bool(torch.isfinite(entry).all()):
                    self.group_banks[stage][gid].append(entry)

    def _sample_from_queue(self, queue, device, rng, sample_k=16):
        if len(queue) < 2:
            return None
        pool = list(queue)
        if len(pool) > sample_k:
            idxs = rng.choice(len(pool), size=sample_k, replace=False)
            chosen = torch.stack([pool[int(i)] for i in idxs], dim=0).to(device)
        else:
            chosen = torch.stack(pool, dim=0).to(device)
        k = len(chosen)
        w_convex = rng.dirichlet(np.full(k, self.alpha)).astype(np.float32)
        if self.extrapolate > 0 and k >= 2:
            # Exact zero-sum affine extrapolation around centroid (1/k): sum(w_mu) == 1.0 ALWAYS.
            eps = float(rng.uniform(0.0, self.extrapolate))
            w_mu = (1.0 + eps) * w_convex - eps / float(k)
            sig_scale = float(rng.uniform(1.0 - self.extrapolate, 1.0 + self.extrapolate))
        else:
            w_mu = w_convex
            sig_scale = 1.0
        w_mu_t = torch.from_numpy(w_mu).to(device)
        w_sig_t = torch.from_numpy(w_convex).to(device)
        mu_bank, sig_bank = chosen.chunk(2, dim=1)
        target_mu = (w_mu_t[:, None] * mu_bank).sum(dim=0)
        target_sig = ((w_sig_t[:, None] * sig_bank).sum(dim=0) * sig_scale).clamp_min(1e-3)
        return target_mu, target_sig

    @staticmethod
    def _safe_cast(tensor, dtype):
        if dtype == torch.float16:
            return tensor.clamp(-1e4, 1e4).to(dtype)
        return tensor.to(dtype)

    def hallucinate_global(self, feature, label, stage, rng, blend_range=(0.15, 0.40)):
        mu, sigma = global_moments(feature, label)
        self.update_global(stage, mu, sigma)
        sampled = self._sample_from_queue(self.global_bank[stage], feature.device, rng)
        mu_d, sig_d = mu.detach(), sigma.detach()
        if sampled is None:
            noise_scale = 0.12
            target_mu = mu_d + torch.randn_like(mu_d).clamp(-2.0, 2.0) * (sig_d * noise_scale)
            target_sig = (sig_d * (1.0 + torch.randn_like(sig_d).clamp(-1.5, 1.5) * noise_scale)).clamp_min(1e-3)
        else:
            target_mu, target_sig = sampled
        lam = float(rng.uniform(*blend_range))
        new_mu = (1.0 - lam) * mu_d + lam * target_mu.detach()
        new_sig = (1.0 - lam) * sig_d + lam * target_sig.detach()
        scale = (new_sig / sig_d.clamp_min(1e-3)).clamp(0.4, 2.5)
        out = (feature.float() - mu_d[:, None, None]) * scale[:, None, None] + new_mu[:, None, None]
        return self._safe_cast(out, feature.dtype)

    def hallucinate_cc_shm(self, feature, label, stage, rng, blend_range=(0.15, 0.40)):
        """Smooth optical-group style hallucination (CC-SHM v3.1, spatially feathered)."""
        mus, sigmas, present, gmap = group_moments(feature, label)
        self.update_groups(stage, mus, sigmas, present)
        feat_f = feature.float()
        c, h, w = feat_f.shape

        # Build spatially smoothed soft group weights (4 x H x W) so no sharp GT seam appears in features.
        one_hot = torch.stack([(gmap == gid).float() for gid in range(4)], dim=0)
        if min(h, w) >= 4:
            soft_w = F.avg_pool2d(one_hot[None], kernel_size=5, stride=1, padding=2)[0]
            soft_w = soft_w / soft_w.sum(dim=0, keepdim=True).clamp_min(1e-6)
        else:
            soft_w = one_hot

        acc = torch.zeros_like(feat_f)
        for gid in range(4):
            wg = soft_w[gid : gid + 1]  # 1 x H x W
            if not present[gid]:
                acc = acc + wg * feat_f
                continue
            sampled = self._sample_from_queue(self.group_banks[stage][gid], feature.device, rng)
            mu_g, sig_g = mus[gid].detach(), sigmas[gid].detach()
            if sampled is None:
                scale_n = 0.14 if gid in (0, 1) else 0.10
                t_mu = mu_g + torch.randn_like(mu_g).clamp(-2.0, 2.0) * (sig_g * scale_n)
                t_sig = (sig_g * (1.0 + torch.randn_like(sig_g).clamp(-1.5, 1.5) * scale_n)).clamp_min(1e-3)
            else:
                t_mu, t_sig = sampled
            lam = float(rng.uniform(*blend_range))
            new_mu = (1.0 - lam) * mu_g + lam * t_mu.detach()
            new_sig = (1.0 - lam) * sig_g + lam * t_sig.detach()
            ratio = (new_sig / sig_g.clamp_min(1e-3)).clamp(0.4, 2.5)
            styled_g = (feat_f - mu_g[:, None, None]) * ratio[:, None, None] + new_mu[:, None, None]
            acc = acc + wg * styled_g
        return self._safe_cast(acc, feature.dtype)


def _apply_stage_shm(maps, labels, style_bank, stage_idx, *, mode, blend_range, apply_prob, use_haar, is_first, rng):
    if float(rng.random()) > float(apply_prob):
        # Still update the live bank cleanly without perturbing this batch.
        with torch.no_grad():
            for f, y in zip(maps, labels):
                if mode == "global_shm":
                    mu, sig = global_moments(f, y)
                    style_bank.update_global(stage_idx, mu, sig)
                else:
                    mus, sigs, pres, _ = group_moments(f, y)
                    style_bank.update_groups(stage_idx, mus, sigs, pres)
        return maps
    if mode == "global_shm":
        changed = torch.stack(
            [style_bank.hallucinate_global(f, y, stage_idx, rng, blend_range=blend_range) for f, y in zip(maps, labels)],
            dim=0,
        )
    else:
        changed = torch.stack(
            [style_bank.hallucinate_cc_shm(f, y, stage_idx, rng, blend_range=blend_range) for f, y in zip(maps, labels)],
            dim=0,
        )
    if use_haar and is_first:
        changed = haar_frequency_perturb(changed, rng=rng)
    if not torch.isfinite(changed).all():
        raise RuntimeError("Non-finite feature after SHM perturbation")
    return changed


def forward_segformer_with_shm(
    model,
    pixel_values,
    labels,
    style_bank,
    *,
    mode="cc_shm",
    stages=(0,),
    use_haar=True,
    blend_range=(0.15, 0.40),
    apply_prob=1.0,
    seed=42,
):
    """Run SegFormer forward with exception-safe style & Haar hooks (+0 test params)."""
    if mode not in ("global_shm", "cc_shm"):
        raise ValueError("mode must be global_shm or cc_shm")
    if getattr(model, "_style_forward_active", False):
        raise ValueError("Nested style forwards on one model are unsupported")

    encoder = model.segformer.encoder
    rng = np.random.default_rng(int(seed))
    geometries = {}
    handles = []

    def make_geo_hook(stage_idx):
        def _capture(module, inputs, output):
            _, h, w = output
            geometries[stage_idx] = (h, w)
        return _capture

    def make_style_hook(stage_idx):
        channels = model.config.hidden_sizes[stage_idx]

        def _transform(module, inputs, output):
            h, w = geometries[stage_idx]
            b = pixel_values.shape[0]
            maps = output.transpose(1, 2).reshape(b, channels, h, w)
            changed = _apply_stage_shm(
                maps,
                labels,
                style_bank,
                stage_idx,
                mode=mode,
                blend_range=blend_range,
                apply_prob=apply_prob,
                use_haar=use_haar,
                is_first=(stage_idx == stages[0]),
                rng=rng,
            )
            return changed.flatten(2).transpose(1, 2).contiguous()

        return _transform

    model._style_forward_active = True
    try:
        for stage_idx in stages:
            handles.append(encoder.patch_embeddings[stage_idx].register_forward_hook(make_geo_hook(stage_idx)))
            handles.append(encoder.layer_norm[stage_idx].register_forward_hook(make_style_hook(stage_idx)))
        return model(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
    finally:
        for h in handles:
            h.remove()
        del model._style_forward_active


def forward_dinov2_with_shm(
    model,
    pixel_values,
    labels,
    style_bank,
    *,
    mode="cc_shm",
    stages=(0,),
    use_haar=True,
    blend_range=(0.15, 0.40),
    apply_prob=1.0,
    seed=42,
):
    """Run DINOv2SRein forward with post-LayerNorm tap SHM/CC-SHM & Haar (preserves frozen LVD-142M!)."""
    if mode not in ("global_shm", "cc_shm"):
        raise ValueError("mode must be global_shm or cc_shm")
    if getattr(model, "_style_forward_active", False):
        raise ValueError("Nested style forwards on one model are unsupported")

    ps = int(model.patch_size)
    h, w = labels.shape[-2:]
    pad_h = (ps - h % ps) % ps
    pad_w = (ps - w % ps) % ps
    aligned_labels = F.pad(labels, (0, pad_w, 0, pad_h), mode="constant", value=255) if (pad_h or pad_w) else labels

    stage_set = set(stages)
    rng = np.random.default_rng(int(seed))

    def _post_tap_transform(stage_idx, maps):
        if stage_idx not in stage_set:
            return maps
        return _apply_stage_shm(
            maps,
            aligned_labels,
            style_bank,
            stage_idx,
            mode=mode,
            blend_range=blend_range,
            apply_prob=apply_prob,
            use_haar=use_haar,
            is_first=(stage_idx == stages[0]),
            rng=rng,
        )

    model._style_forward_active = True
    try:
        return model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
            post_tap_transform=_post_tap_transform,
        )
    finally:
        del model._style_forward_active


def forward_deeplab_with_shm(
    model,
    pixel_values,
    labels,
    style_bank,
    *,
    mode="cc_shm",
    stages=(0,),
    use_haar=True,
    blend_range=(0.15, 0.40),
    apply_prob=1.0,
    seed=42,
):
    """Run DeepLabV3+ ResNet-50 forward with exception-safe ResNet layer1/layer2 SHM & Haar (+0 params)."""
    if mode not in ("global_shm", "cc_shm"):
        raise ValueError("mode must be global_shm or cc_shm")
    if getattr(model, "_style_forward_active", False):
        raise ValueError("Nested style forwards on one model are unsupported")

    stage_modules = {
        0: model.encoder.layer1,
        1: model.encoder.layer2,
    }
    rng = np.random.default_rng(int(seed))
    handles = []

    def make_hook(stage_idx):
        def _transform(module, inputs, output):
            return _apply_stage_shm(
                output,
                labels,
                style_bank,
                stage_idx,
                mode=mode,
                blend_range=blend_range,
                apply_prob=apply_prob,
                use_haar=use_haar,
                is_first=(stage_idx == stages[0]),
                rng=rng,
            )

        return _transform

    model._style_forward_active = True
    try:
        for stage_idx in stages:
            if stage_idx not in stage_modules:
                raise ValueError(f"Unsupported DeepLab SHM stage {stage_idx}; choose from (0, 1)")
            handles.append(stage_modules[stage_idx].register_forward_hook(make_hook(stage_idx)))
        return model(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
    finally:
        for h in handles:
            h.remove()
        del model._style_forward_active
