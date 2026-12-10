"""Source-only Rare-Class Sampling (DAFormer-style RCS) for Cityscapes train.

Computes class pixel frequencies strictly from source train masks (zero target
access) and samples images smoothly with temperature-controlled weights:
    P(c) = exp((1 - f_c) / T) / sum_k exp((1 - f_k) / T)
so rare classes (rider, motorcycle, bicycle, truck, bus, train, traffic_light)
receive balanced exposure without starving common classes.
"""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Sampler

from src.data.preparation import resolve_data_path
from src.utils.artifacts import sha256_file, write_json


def build_rcs_index(manifest_path, items, cache_path=None, min_pixels=500):
    """Build or load cached per-class image index from source train masks only."""
    manifest_sha = sha256_file(manifest_path)
    if cache_path is not None and Path(cache_path).is_file():
        cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        if cached.get("manifest_sha256") == manifest_sha and cached.get("min_pixels") == min_pixels:
            return cached

    if any(r["domain"] not in ("cityscapes", "synthetic") or r["split"] != "train" for r in items):
        raise ValueError("RCS index strictly accepts source train rows only")

    pixel_counts = np.zeros(19, dtype=np.int64)
    class_to_indices = {str(c): [] for c in range(19)}
    for idx, row in enumerate(items):
        with Image.open(resolve_data_path(row["mask"])) as opened:
            arr = np.asarray(opened, dtype=np.uint8)
        counts = np.bincount(arr.ravel(), minlength=256)[:19]
        pixel_counts += counts
        for c in range(19):
            if int(counts[c]) >= min_pixels:
                class_to_indices[str(c)].append(idx)

    # Fallback: if a rare class has fewer than min_pixels in all images, accept >0.
    for c in range(19):
        if not class_to_indices[str(c)]:
            for idx, row in enumerate(items):
                with Image.open(resolve_data_path(row["mask"])) as opened:
                    arr = np.asarray(opened, dtype=np.uint8)
                if (arr == c).any():
                    class_to_indices[str(c)].append(idx)

    payload = {
        "manifest_sha256": manifest_sha,
        "min_pixels": int(min_pixels),
        "n_images": len(items),
        "pixel_counts": pixel_counts.tolist(),
        "class_to_indices": class_to_indices,
        "target_data_access": "none",
    }
    if cache_path is not None:
        write_json(cache_path, payload)
    return payload


class RareClassSampler(Sampler):
    """Deterministic epoch-indexed sampler mixing RCS and uniform source draws."""

    def __init__(self, rcs_index, temperature=0.05, rcs_prob=0.75, seed=42):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("RCS temperature must be positive")
        if not 0.0 <= rcs_prob <= 1.0:
            raise ValueError("rcs_prob must be in [0, 1]")
        self.n_images = int(rcs_index["n_images"])
        self.class_to_indices = {
            int(k): list(v) for k, v in rcs_index["class_to_indices"].items() if v
        }
        if not self.class_to_indices:
            raise ValueError("RCS index has no populated semantic classes")

        present_classes = sorted(self.class_to_indices)
        counts = np.asarray(rcs_index["pixel_counts"], dtype=np.float64)[present_classes]
        freqs = counts / max(counts.sum(), 1.0)
        logits = (1.0 - freqs) / float(temperature)
        logits -= logits.max()
        weights = np.exp(logits)
        self.classes = present_classes
        self.class_probs = weights / weights.sum()
        self.rcs_prob = float(rcs_prob)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n_images

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 104729 * self.epoch)
        uniform_perm = rng.permutation(self.n_images)
        indices = []
        for i in range(self.n_images):
            if rng.random() < self.rcs_prob:
                chosen_cls = int(rng.choice(self.classes, p=self.class_probs))
                pool = self.class_to_indices[chosen_cls]
                indices.append(int(pool[int(rng.integers(0, len(pool)))]))
            else:
                indices.append(int(uniform_perm[i]))
        return iter(indices)
