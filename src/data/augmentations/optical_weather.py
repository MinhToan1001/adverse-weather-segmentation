"""Source-only mask-free physically-grounded adverse-weather augmentation (SemSHADE v3.1).

Addresses the Global-Style Fallacy observed on Cityscapes -> ACDC WITHOUT GT-mask boundary leakage:
1. Night luminance polarity inversion using purely image-derived soft upper-frame sky cues
   (no GT mask edge seams -> eliminates the v3.0 Night-Sky boundary shortcut!).
2. Snow surface-selective lower-frame brightening + overcast cool tone (mask-free).
3. Horizon-weighted atmospheric fog scattering and wet-road rain overcast perturbations.
4. General photometric / color-temperature variation.

Zero target data and zero ground-truth boundary leakage during synthesis.
"""
import math
import random

import numpy as np
from PIL import Image, ImageFilter

# 4 physically grounded radiometric groups over Cityscapes 19 trainIds (used by CC-SHM feature stats):
# 0: sky (non-luminous at night; overcast white in fog/snow)
# 1: ground (road=0, sidewalk=1, terrain=9 -> snow cover / wet reflections)
# 2: structures (building=2, wall=3, fence=4, vegetation=8 -> dark silhouettes / lit facades)
# 3: foreground & lights (pole=5, tl=6, ts=7, person=11, rider=12, vehicles=13..18)
OPTICAL_GROUPS = (
    (10,),
    (0, 1, 9),
    (2, 3, 4, 8),
    (5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18),
)

CLASS_TO_GROUP = np.full(256, 2, dtype=np.int64)
for _gid, _classes in enumerate(OPTICAL_GROUPS):
    for _cid in _classes:
        CLASS_TO_GROUP[_cid] = _gid


def _fast_blur_field(field_2d, radius_frac=0.05):
    """Smooth a 2D [0,1] float field via low-res bilinear downsample + blur (fast & seamless)."""
    h, w = field_2d.shape
    small_w = max(8, w // 8)
    small_h = max(8, h // 8)
    rad = max(1.0, min(small_h, small_w) * float(radius_frac) * 2.5)
    img = Image.fromarray(np.rint(np.clip(field_2d, 0.0, 1.0) * 255.0).astype(np.uint8))
    blurred = (
        img.resize((small_w, small_h), Image.Resampling.BILINEAR)
        .filter(ImageFilter.GaussianBlur(radius=rad))
        .resize((w, h), Image.Resampling.BILINEAR)
    )
    return np.asarray(blurred, dtype=np.float32) / 255.0


def soft_group_masks(mask_np, blur_radius=5.0):
    """Build 4 soft-feathered spatial weight maps summing to 1 (retained for analysis utilities)."""
    h, w = mask_np.shape
    group_ids = CLASS_TO_GROUP[mask_np]
    fast_blur = blur_radius > 0 and min(h, w) >= 128
    small_hw = (max(16, w // 4), max(16, h // 4)) if fast_blur else None
    maps = []
    for gid in range(4):
        binary = (group_ids == gid).astype(np.uint8) * 255
        if fast_blur:
            blurred = (
                Image.fromarray(binary)
                .resize(small_hw, Image.Resampling.BILINEAR)
                .filter(ImageFilter.GaussianBlur(radius=max(0.75, blur_radius / 4.0)))
                .resize((w, h), Image.Resampling.BILINEAR)
            )
            weight = np.asarray(blurred, dtype=np.float32) / 255.0
        elif blur_radius > 0:
            blurred = Image.fromarray(binary).filter(ImageFilter.GaussianBlur(radius=blur_radius))
            weight = np.asarray(blurred, dtype=np.float32) / 255.0
        else:
            weight = binary.astype(np.float32) / 255.0
        maps.append(weight)
    stacked = np.stack(maps, axis=0)
    denom = np.maximum(stacked.sum(axis=0, keepdims=True), 1e-6)
    return stacked / denom


def _estimate_sky_prior(x, yy, rng):
    """Purely image-based smooth upper-bright sky weight (ZERO ground-truth mask access)."""
    lum = 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]
    med = float(np.median(lum))
    thr = min(0.58, med + 0.03)
    bright_cue = np.clip((lum - thr) / 0.20, 0.0, 1.0)
    horizon = rng.uniform(0.46, 0.62)
    upper_ramp = np.clip((horizon - yy) / 0.28, 0.0, 1.0)
    raw = upper_ramp * (0.25 + 0.75 * bright_cue)
    return _fast_blur_field(raw, radius_frac=0.05)


def _estimate_ground_prior(yy, rng):
    """Smooth lower-frame horizontal surface prior (ZERO ground-truth mask access)."""
    start_y = rng.uniform(0.45, 0.60)
    return np.clip((yy - start_y) / 0.28, 0.0, 1.0)


def _illumination_pools(h, w, rng, count=3):
    """Spatially non-uniform artificial streetlamp/headlight pools on lower/mid scene."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    field = np.full((h, w), rng.uniform(0.42, 0.65), dtype=np.float32)
    for _ in range(count):
        cx = rng.uniform(0.05, 0.95)
        cy = rng.uniform(0.32, 0.95)
        sx = rng.uniform(0.14, 0.34)
        sy = rng.uniform(0.12, 0.30)
        amp = rng.uniform(0.35, 0.85)
        gauss = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        field += amp * gauss
    return np.clip(field, 0.28, 1.50)


class OpticalGroupWeatherAug:
    """Mask-free physically-grounded adverse-weather perturbation for SemSHADE v3.1 training."""

    MODES = ("night", "snow", "fog", "rain", "photometric")
    DEFAULT_PROBS = (0.30, 0.20, 0.15, 0.15, 0.20)

    def __init__(self, probs=DEFAULT_PROBS, feather_radius=5.0):
        probs = tuple(float(p) for p in probs)
        if len(probs) != len(self.MODES) or any(p < 0 for p in probs) or abs(sum(probs) - 1.0) > 1e-5:
            raise ValueError("Need 5 nonnegative mode probabilities summing to 1")
        self.probs = probs
        self.feather_radius = float(feather_radius)

    def _choose_mode(self, rng):
        draw = rng.random()
        acc = 0.0
        for mode, p in zip(self.MODES, self.probs):
            acc += p
            if draw < acc:
                return mode
        return self.MODES[-1]

    def apply(self, image, mask, seed, epoch, index, mode=None):
        if image.mode != "RGB":
            raise ValueError("OpticalGroupWeatherAug expects RGB image")
        if mask is not None and (mask.height, mask.width) != (image.height, image.width):
            raise ValueError("Image and mask geometry must match")

        rng = random.Random(f"semshade-opt-v31:{seed}:{epoch}:{index}")
        np_rng = np.random.default_rng(rng.getrandbits(64))
        chosen = mode if mode in self.MODES else self._choose_mode(rng)

        x = np.asarray(image, dtype=np.float32) / 255.0
        h, w = x.shape[:2]
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

        if chosen == "night":
            # Mask-free sky polarity inversion: smooth image-based upper-bright darkening.
            w_sky = _estimate_sky_prior(x, yy, rng)[:, :, None]
            sky_exp = rng.uniform(0.04, 0.15)
            sky_gamma = rng.uniform(1.7, 2.6)
            sky_tint = np.array(
                [rng.uniform(0.68, 0.95), rng.uniform(0.78, 1.02), rng.uniform(0.92, 1.22)],
                dtype=np.float32,
            )
            sky_out = np.clip((x ** sky_gamma) * sky_exp * sky_tint, 0.0, 1.0)

            pools = _illumination_pools(h, w, rng, count=rng.randint(2, 4))[:, :, None]
            if rng.random() < 0.72:
                cast = np.array(
                    [rng.uniform(1.04, 1.26), rng.uniform(0.88, 1.04), rng.uniform(0.62, 0.84)],
                    dtype=np.float32,
                )
            else:
                cast = np.array(
                    [rng.uniform(0.88, 1.02), rng.uniform(0.94, 1.05), rng.uniform(1.00, 1.18)],
                    dtype=np.float32,
                )

            scene_exp = rng.uniform(0.28, 0.56)
            scene_gamma = rng.uniform(1.12, 1.58)
            scene_out = (x ** scene_gamma) * scene_exp * pools * cast
            out = w_sky * sky_out + (1.0 - w_sky) * scene_out

            # Soft specular highlight bloom on naturally bright non-sky light sources (no GT mask).
            lum = 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]
            bright = np.clip((lum - 0.82) / 0.18, 0.0, 1.0) * (1.0 - w_sky[:, :, 0])
            if bright.max() > 0.08:
                bloom = _fast_blur_field(bright, radius_frac=0.04)
                out = out + rng.uniform(0.10, 0.26) * bloom[:, :, None] * cast

            # Moderate low-light read + shot sensor noise.
            read_std = rng.uniform(0.004, 0.015)
            shot_std = rng.uniform(0.008, 0.025)
            out = out + np_rng.normal(0.0, 1.0, out.shape).astype(np.float32) * (
                read_std + shot_std * np.sqrt(np.clip(out, 0.0, 1.0))
            )

        elif chosen == "snow":
            # Mask-free lower-frame patchy snow albedo + cool desaturated overcast scene.
            xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
            patch = 0.55 + 0.45 * np.sin((xx * rng.uniform(2.5, 6.0) + rng.random()) * math.pi) * np.cos(
                (yy * rng.uniform(2.0, 4.5) + rng.random()) * math.pi
            )
            patch = np.clip(patch, 0.15, 1.0)
            w_ground = _estimate_ground_prior(yy, rng)
            w_sky = _estimate_sky_prior(x, yy, rng)

            snow_color = np.array(
                [rng.uniform(0.78, 0.92), rng.uniform(0.82, 0.95), rng.uniform(0.86, 0.98)],
                dtype=np.float32,
            )
            lum = (0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2])[:, :, None]
            desat = rng.uniform(0.20, 0.45)
            cool = np.array(
                [rng.uniform(0.92, 0.99), rng.uniform(0.96, 1.02), rng.uniform(1.02, 1.10)],
                dtype=np.float32,
            )
            base_cool = ((1.0 - desat) * x + desat * lum) * cool

            ground_alpha = (rng.uniform(0.18, 0.42) * w_ground * patch)[:, :, None]
            sky_alpha = (rng.uniform(0.25, 0.52) * w_sky)[:, :, None]
            veil = rng.uniform(0.03, 0.10)
            total_alpha = np.clip(ground_alpha + sky_alpha + veil, 0.0, 0.65)
            out = base_cool * (1.0 - total_alpha) + snow_color * total_alpha
            out = out + np_rng.normal(0.0, rng.uniform(0.003, 0.010), out.shape).astype(np.float32)

        elif chosen == "fog":
            # Purely geometric horizon-weighted atmospheric scattering (zero GT mask access).
            horizon_y = rng.uniform(0.36, 0.54)
            dist_proxy = np.exp(-((yy - horizon_y) ** 2) / rng.uniform(0.09, 0.22))
            base_veil = rng.uniform(0.18, 0.48)
            veil = np.clip(base_veil * (0.38 + 0.72 * dist_proxy), 0.0, 0.72)[:, :, None]
            airlight = np.array([rng.uniform(0.72, 0.90)] * 3, dtype=np.float32)
            out = x * (1.0 - veil) + airlight * veil

        elif chosen == "rain":
            # Mask-free cool overcast + smooth lower-frame wet-surface reflection sheen.
            cool = np.array(
                [rng.uniform(0.86, 0.97), rng.uniform(0.90, 0.99), rng.uniform(0.95, 1.06)],
                dtype=np.float32,
            )
            w_ground = _estimate_ground_prior(yy, rng)[:, :, None]
            road_vblur = np.asarray(image.filter(ImageFilter.BoxBlur(rng.uniform(0.8, 2.0))), dtype=np.float32) / 255.0
            refl_mix = rng.uniform(0.12, 0.28) * w_ground
            darkened = (x ** rng.uniform(1.06, 1.32)) * rng.uniform(0.70, 0.94) * cool
            out = (1.0 - refl_mix) * darkened + refl_mix * road_vblur * cool
            out = out + np_rng.normal(0.0, rng.uniform(0.003, 0.012), out.shape).astype(np.float32)

        else:
            # Moderate general photometric & color-temperature perturbation.
            brightness = rng.uniform(0.65, 1.35)
            contrast = rng.uniform(0.65, 1.35)
            gamma = rng.uniform(0.70, 1.55)
            sat = rng.uniform(0.55, 1.45)
            cast = np.array([rng.uniform(0.88, 1.12) for _ in range(3)], dtype=np.float32)
            mean = x.mean(axis=(0, 1), keepdims=True)
            out = (x - mean) * contrast + mean
            out = np.clip(out, 0.0, 1.0) ** gamma * brightness * cast
            lum = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2])[:, :, None]
            out = lum + (out - lum) * sat
            out = out + np_rng.normal(0.0, rng.uniform(0.0, 0.012), out.shape).astype(np.float32)

        result = Image.fromarray(np.rint(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8))
        if chosen in ("rain", "fog", "photometric") and rng.random() < 0.25:
            result = result.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
        return result, chosen
