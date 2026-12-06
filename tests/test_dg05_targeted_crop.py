import random

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.preparation import write_manifest
from src.experiments.dg_v2 import DG05_ARM, compose, validate
from src.training.dg_v2 import V2Dataset


def test_targeted_crop_fallback_preserves_baseline_crop_and_rng(tmp_path):
    fit, dev = (tmp_path / name for name in ('fit.csv', 'dev.csv'))
    rgb = np.random.default_rng(2).integers(0, 256, (60, 120, 3), dtype=np.uint8)
    for manifest, city in ((fit, 'alpha'), (dev, 'beta')):
        folder = tmp_path / city
        folder.mkdir()
        image, mask = folder / 'rgb.png', folder / 'mask.png'
        Image.fromarray(rgb).save(image)
        Image.new('L', (120, 60), 0).save(mask)
        write_manifest([dict(image=str(image), mask=str(mask), domain='cityscapes', split='train')], manifest)

    control, candidate = [compose('segformer_b2', arm, fit, dev, None, tmp_path / arm)
                          for arm in ('baseline', DG05_ARM)]
    for cfg in (control, candidate):
        cfg['data']['image_size'] = [32, 64]
    validate(candidate, qa=True)
    datasets = [V2Dataset(cfg, training=True) for cfg in (control, candidate)]

    previous_state = random.getstate()
    try:
        random.seed(42)
        baseline = datasets[0][0]
        baseline_state = random.getstate()
        random.seed(42)
        cropped = datasets[1][0]
        assert random.getstate() == baseline_state
    finally:
        random.setstate(previous_state)
    assert cropped['crop_class_id'] == -1
    assert torch.equal(cropped['labels'], baseline['labels'])
    assert torch.equal(cropped['pixel_values'], baseline['pixel_values'])
    assert torch.equal(cropped['styled_pixel_values'], baseline['styled_pixel_values'])

    candidate['data']['augment']['class_aware_crop']['target_class_ids'] = [10]
    with pytest.raises(ValueError, match='declared targeted crop policy'):
        validate(candidate, qa=True)
