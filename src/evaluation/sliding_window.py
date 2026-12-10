"""Aspect-preserving sliding-window inference for zero-letterbox native evaluation.

Eliminates both:
1. Artificial 57px letterbox gray bars when evaluating 16:9 ACDC/BDD100K on 2:1 canvases.
2. Train-test scale mismatch observed in DG-02 (whole-image 768x1536 drop).

Standard in SegFormer, DAFormer, SHADE, Rein, FADA and VLTSeg benchmarks.
"""
import math

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.data.preprocessing import ImagePreprocessor


def _tile_starts(total, window, stride):
    if total <= window:
        return [0]
    starts = list(range(0, total - window + 1, stride))
    if starts[-1] != total - window:
        starts.append(total - window)
    return starts


@torch.inference_mode()
def _sliding_window_single(
    model,
    rgb_image,
    *,
    device,
    window_hw=(512, 1024),
    stride_hw=(384, 512),
    short_edge=768,
    tile_batch_size=4,
    amp=False,
    preprocessor=None,
):
    """Run one single-scale aspect-preserving sliding-window pass -> (1, 19, H_orig, W_orig)."""
    if preprocessor is None:
        preprocessor = ImagePreprocessor(window_hw)
    orig_w, orig_h = rgb_image.size
    wh, ww = int(window_hw[0]), int(window_hw[1])
    sh, sw = int(stride_hw[0]), int(stride_hw[1])

    # Resize keeping exact native aspect ratio so min(H, W) == short_edge.
    if short_edge is not None and short_edge > 0:
        scale = float(short_edge) / float(min(orig_h, orig_w))
        res_h = max(wh, int(round(orig_h * scale)))
        res_w = max(ww, int(round(orig_w * scale)))
        # Preserve exact aspect ratio if one side was clamped up to window size.
        if res_h == wh and orig_h * scale < wh:
            scale = wh / orig_h
            res_w = max(ww, int(round(orig_w * scale)))
        if res_w == ww and orig_w * scale < ww:
            scale = ww / orig_w
            res_h = max(wh, int(round(orig_h * scale)))
        resized = rgb_image.resize((res_w, res_h), Image.Resampling.BILINEAR)
    else:
        res_w, res_h = orig_w, orig_h
        resized = rgb_image
        if res_h < wh or res_w < ww:
            scale = max(wh / res_h, ww / res_w)
            res_w, res_h = int(math.ceil(res_w * scale)), int(math.ceil(res_h * scale))
            resized = rgb_image.resize((res_w, res_h), Image.Resampling.BILINEAR)

    tensor = preprocessor.to_tensor(resized)  # 3 x res_h x res_w
    ys = _tile_starts(res_h, wh, sh)
    xs = _tile_starts(res_w, ww, sw)
    coords = [(y, x) for y in ys for x in xs]

    logits_sum = torch.zeros((1, 19, res_h, res_w), dtype=torch.float32, device=device)
    counts = torch.zeros((1, 1, res_h, res_w), dtype=torch.float32, device=device)

    use_amp = bool(amp) and str(device).startswith("cuda")
    for start in range(0, len(coords), tile_batch_size):
        batch_coords = coords[start : start + tile_batch_size]
        tiles = torch.stack(
            [tensor[:, y : y + wh, x : x + ww] for y, x in batch_coords],
            dim=0,
        ).to(device)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(pixel_values=tiles).logits
        else:
            out = model(pixel_values=tiles).logits
        out = F.interpolate(out.float(), size=(wh, ww), mode="bilinear", align_corners=False)
        for i, (y, x) in enumerate(batch_coords):
            logits_sum[:, :, y : y + wh, x : x + ww] += out[i : i + 1]
            counts[:, :, y : y + wh, x : x + ww] += 1.0

    averaged = logits_sum / counts.clamp_min(1.0)
    if (res_h, res_w) != (orig_h, orig_w):
        averaged = F.interpolate(averaged, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    return averaged


@torch.inference_mode()
def sliding_window_logits(
    model,
    rgb_image,
    *,
    device,
    window_hw=(512, 1024),
    stride_hw=(384, 512),
    short_edge=768,
    tile_batch_size=4,
    amp=False,
    preprocessor=None,
    tta_scales=None,
    tta_flip=False,
):
    """Run aspect-preserving sliding-window inference with optional Multi-Scale + Flip TTA."""
    scales = tuple(float(s) for s in tta_scales) if tta_scales else (1.0,)
    if scales == (1.0,) and not tta_flip:
        return _sliding_window_single(
            model,
            rgb_image,
            device=device,
            window_hw=window_hw,
            stride_hw=stride_hw,
            short_edge=short_edge,
            tile_batch_size=tile_batch_size,
            amp=amp,
            preprocessor=preprocessor,
        )

    base_short = short_edge if (short_edge is not None and short_edge > 0) else min(rgb_image.size)
    acc = None
    n_views = 0
    for sc in scales:
        sc_edge = max(int(round(base_short * sc)), min(int(window_hw[0]), int(window_hw[1])))
        logits = _sliding_window_single(
            model,
            rgb_image,
            device=device,
            window_hw=window_hw,
            stride_hw=stride_hw,
            short_edge=sc_edge,
            tile_batch_size=tile_batch_size,
            amp=amp,
            preprocessor=preprocessor,
        )
        acc = logits if acc is None else (acc + logits)
        n_views += 1
        if tta_flip:
            flipped = rgb_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            f_logits = _sliding_window_single(
                model,
                flipped,
                device=device,
                window_hw=window_hw,
                stride_hw=stride_hw,
                short_edge=sc_edge,
                tile_batch_size=tile_batch_size,
                amp=amp,
                preprocessor=preprocessor,
            )
            acc = acc + torch.flip(f_logits, dims=[-1])
            n_views += 1
    return acc / float(n_views)
