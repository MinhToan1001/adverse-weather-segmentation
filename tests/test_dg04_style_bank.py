import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest

from src.data.augmentations.style_bank import build_style_bank
from src.data.preparation import write_manifest
from src.experiments.dg_v2 import DG04_ARM, compose, validate
from src.training.dg_v2 import V2Dataset


def test_style_bank_changes_only_the_paired_rgb_view_and_is_fit_bound(tmp_path):
    fit, dev = tmp_path / 'fit.csv', tmp_path / 'dev.csv'
    rows = []
    for city, rgb in [('alpha', (70, 100, 120)), ('beta', (190, 140, 60)), ('dev', (50, 50, 50))]:
        image = tmp_path / 'leftImg8bit/train' / city / f'{city}_leftImg8bit.png'
        mask = tmp_path / 'gtFine/train' / city / f'{city}_gtFine_labelTrainIds.png'
        image.parent.mkdir(parents=True)
        mask.parent.mkdir(parents=True)
        Image.new('RGB', (48, 32), rgb).save(image)
        Image.new('L', (48, 32), 0).save(mask)
        rows.append(dict(image=str(image), mask=str(mask), domain='cityscapes', split='train'))
    write_manifest(rows[:2], fit)
    write_manifest(rows[2:], dev)
    bank = build_style_bank(fit)
    artifact = tmp_path / 'bank.json'
    artifact.write_text(json.dumps(bank), encoding='utf-8')
    assert [Path(row['image']).parent.name for row in bank['entries']] == ['alpha', 'beta']
    expected = compose('segformer_b2', 'baseline', fit, dev, None, tmp_path / 'baseline')
    candidate = compose('segformer_b2', DG04_ARM, fit, dev, None, tmp_path / 'candidate', style_bank=artifact)
    validate(candidate, qa=True)
    first, second = V2Dataset(expected, training=True), V2Dataset(candidate, training=True)
    state = random.getstate()
    try:
        random.seed(42)
        before = first[0]
        random.seed(42)
        after = second[0]
    finally:
        random.setstate(state)
    assert np.array_equal(before['pixel_values'], after['pixel_values'])
    assert np.array_equal(before['labels'], after['labels'])
    assert not np.array_equal(before['styled_pixel_values'], after['styled_pixel_values'])
    artifact.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='frozen style bank'):
        validate(candidate, qa=True)
