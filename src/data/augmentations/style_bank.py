"""Bounded RGB statistics transfer between Cityscapes fit images."""

import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from src.data.preparation import resolve_data_path
from src.data.validation import read_manifest
from src.utils.artifacts import sha256_file


def color_summary(rgb):
    lower, median, upper = np.quantile(rgb.reshape(-1, 3), [0.1, 0.5, 0.9], axis=0)
    return median, np.maximum(upper - lower, 0.05)


def build_style_bank(fit_manifest):
    rows = read_manifest(fit_manifest)
    entries = []
    for row in rows:
        image = resolve_data_path(row['image'])
        if row['domain'] != 'cityscapes' or row['split'] != 'train' or image.parts[-4:-2] != ('leftImg8bit', 'train'):
            raise ValueError('DG-04 style bank only accepts Cityscapes fit images')
        with Image.open(image) as source:
            proxy = source.convert('RGB').resize((128, 64), Image.Resampling.BILINEAR)
        median, span = color_summary(np.asarray(proxy, dtype=np.float32) / 255)
        entries.append({'image': '/'.join(image.parts[-4:]), 'median': median.tolist(), 'span': span.tolist()})
    return {'fit_manifest_sha256': sha256_file(fit_manifest), 'target_data_access': 'none', 'entries': entries}


class StyleBank:
    def __init__(self, baseline_style, recipe, bank):
        self.baseline_style = baseline_style
        self.strength = recipe['strength']
        self.contrast_clip = recipe['contrast_clip']
        self.shift = recipe['median_shift_limit']
        entries = bank['entries']
        cities = [Path(entry['image']).parent.name for entry in entries]
        self.cities = cities
        self.donors = {city: [i for i, other in enumerate(cities) if other != city] for city in set(cities)}
        if len(self.donors) < 2:
            raise ValueError('DG-04 requires fit images from at least two cities')
        self.medians = np.array([item['median'] for item in entries], dtype=np.float32)
        self.spans = np.array([item['span'] for item in entries], dtype=np.float32)

    def donor_index(self, seed, epoch, index):
        rng = random.Random(f'dg04-donor:{seed}:{epoch}:{index}')
        return rng.choice(self.donors[self.cities[index]])

    def apply(self, image, seed, epoch, index):
        image = self.baseline_style.apply(image, seed, epoch, index)
        pixels = np.asarray(image, dtype=np.float32) / 255
        median, span = color_summary(pixels[::4, ::4])
        donor = self.donor_index(seed, epoch, index)
        gain = np.clip(self.spans[donor] / span, *self.contrast_clip)
        shift = np.clip(self.medians[donor] - median, -self.shift, self.shift)
        output = pixels + self.strength * ((pixels - median) * (gain - 1) + shift)
        return Image.fromarray(np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8))


def read_style_bank(path, fit_manifest, fit_rows):
    bank = json.loads(Path(path).read_text(encoding='utf-8'))
    expected_images = ['/'.join(resolve_data_path(row['image']).parts[-4:]) for row in fit_rows]
    entries = bank['entries']
    if (bank.get('target_data_access') != 'none' or bank.get('fit_manifest_sha256') != sha256_file(fit_manifest)
            or [item['image'] for item in entries] != expected_images):
        raise ValueError('Style bank is not bound to the ordered Cityscapes fit manifest')
    for key, minimum in (('median', 0), ('span', 0.05)):
        values = np.asarray([item[key] for item in entries], dtype=np.float64)
        if values.shape != (len(fit_rows), 3) or not np.isfinite(values).all() or (values < minimum).any() or (values > 1).any():
            raise ValueError(f'Invalid style bank {key}')
    return bank
