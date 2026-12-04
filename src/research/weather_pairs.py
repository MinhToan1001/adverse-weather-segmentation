"""Deterministic source-only scenes/pairs, without changing the shared dataset."""
import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.validation import read_manifest
from src.data.preparation import resolve_data_path
from src.data.preprocessing import ImagePreprocessor
from src.data.augmentations.weather import WeatherGenerator


def scene_key(row):
    stem = Path(row['image']).name.removesuffix('_leftImg8bit.png')
    parts = stem.rsplit('_', 2)
    if len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
        raise ValueError('Need canonical Cityscapes city_sequence_frame filenames')
    return '_'.join(parts[:2])


def local_seed(seed, *values):
    value = ':'.join(map(str, (seed, *values)))
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], 'little') % (2**63 - 1)


def split_scenes(rows, fit_count=128, holdout_count=64, seed=42):
    """Split recording groups BEFORE subsampling; never admit val or target rows.

    Holdout means unseen by basis/adapter fitting, not unseen by the source B0
    checkpoint, which was already trained on the full Cityscapes training set.
    """
    if min(fit_count, holdout_count) < 1:
        raise ValueError('Need positive fit and holdout counts')
    if any(r['domain'] != 'cityscapes' or r['split'] != 'train' for r in rows):
        raise ValueError('Pilot accepts Cityscapes train only, never ACDC or val')
    names = [Path(r['image']).name for r in rows]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate source image')
    groups = sorted({scene_key(r) for r in rows})
    if len(groups) < 2:
        raise ValueError('Need at least two recording groups')
    rng = random.Random(seed)
    rng.shuffle(groups)
    # Reserve groups until sufficient holdout rows exist, preserving fit quota.
    held = set()
    for group in groups:
        held.add(group)
        holdout = [r for r in rows if scene_key(r) in held]
        fit = [r for r in rows if scene_key(r) not in held]
        if (len(holdout) >= holdout_count and len(fit) >= fit_count
                and (fit_count == 1 or len({scene_key(r) for r in fit}) >= 2)):
            break
    else:
        raise ValueError('Cannot satisfy disjoint recording-group quotas')
    fit, holdout = sorted(fit, key=lambda r: r['image']), sorted(holdout, key=lambda r: r['image'])
    rng.shuffle(fit)
    rng.shuffle(holdout)
    chosen = fit[:fit_count]
    if fit_count > 1 and len({scene_key(r) for r in chosen}) == 1:
        chosen[-1] = next(r for r in fit if scene_key(r) != scene_key(chosen[0]))
    return chosen, holdout[:holdout_count]


def read_source(manifest):
    rows = read_manifest(manifest)
    # Validate ALL rows before any image/feature can be opened.
    if any(r['domain'] != 'cityscapes' or r['split'] != 'train' for r in rows):
        raise ValueError('Need Cityscapes train manifest')
    return rows


class PairedWeatherScenes(Dataset):
    """One clean scene and a fixed panel of aligned K1 views.

    Phase 1 excludes fog: no depth is guessed. Effects are applied to the
    aspect-fitted RGB canvas, before normalization. Padded pixels are ignored.
    No claim of physical calibration or real-world realism is made.
    """

    def __init__(self, rows, image_size=(256, 512), conditions=('night', 'rain', 'snow'),
                 severities=(1, 3, 5), seed=42):
        if any(r['domain'] != 'cityscapes' or r['split'] != 'train' for r in rows):
            raise ValueError('Paired scenes are source train only')
        if (not conditions or len(set(conditions)) != len(conditions)
                or any(c not in ('night', 'rain', 'snow') for c in conditions)):
            raise ValueError('Pilot supports distinct night/rain/snow, excludes metric fog')
        if (not severities or len(set(severities)) != len(severities)
                or any(isinstance(s, bool) or not isinstance(s, int) or s not in range(1, 6) for s in severities)):
            raise ValueError('Choose distinct severity presets 1..5')
        self.rows, self.preprocessor = rows, ImagePreprocessor(image_size)
        self.views = [(c, s) for c in conditions for s in severities]
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(resolve_data_path(row['image'])) as opened:
            original_size = opened.size
            clean = self.preprocessor.fit_image(opened.convert('RGB'))
        with Image.open(resolve_data_path(row['mask'])) as opened:
            labels = np.asarray(opened)
            if opened.size != original_size or labels.ndim != 2 or not np.isin(labels, [*range(19), 255]).all():
                raise ValueError('Need aligned integer 19-class trainId labels, ignore255')
            top, left, height, width = self.preprocessor.fit_box(original_size)
            canvas = Image.new('L', self.preprocessor.size[::-1], 255)
            canvas.paste(opened.convert('L').resize((width, height), Image.Resampling.NEAREST), (left, top))
            labels = torch.from_numpy(np.asarray(canvas, dtype=np.int64).copy())
            if not (labels != 255).any():
                raise ValueError('Pilot scene has no valid semantic pixels')
        generator = WeatherGenerator()
        views, metadata = [], []
        for condition, severity in self.views:
            sample = generator.apply(clean, condition, severity,
                                     seed=local_seed(self.seed, Path(row['image']).name, condition, severity))
            views.append(self.preprocessor.to_tensor(sample.image))
            metadata.append(sample.metadata)
        return dict(clean=self.preprocessor.to_tensor(clean), weather=views, labels=labels,
                    metadata=metadata, image=Path(row['image']).name, group=scene_key(row))
