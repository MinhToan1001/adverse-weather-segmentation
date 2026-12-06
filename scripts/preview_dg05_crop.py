"""Show paired crops from real Cityscapes train examples before running DG-05."""

from copy import deepcopy
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.data.labels import CLASS_NAMES, PALETTE
from src.training.dg_v2 import V2Dataset
from src.utils.artifacts import write_json


def preview_targeted_crop(cfg, output):
    control = deepcopy(cfg)
    control['arm'] = 'baseline'
    options = control['data']['augment'].pop('class_aware_crop')
    baseline, candidate = (V2Dataset(item, training=True) for item in (control, cfg))
    targets = options['target_class_ids']

    examples = {}
    seed = cfg['seed']
    rng_state = random.getstate()
    try:
        for idx in random.Random(seed).sample(range(len(candidate)), min(128, len(candidate))):
            random.seed(seed + idx)
            selected = candidate[idx]
            label = selected['crop_class_id']
            if label in examples or not selected['crop_constraint_met']:
                continue
            random.seed(seed + idx)
            regular = baseline[idx]
            before, after = [int((item['labels'] == label).sum()) for item in (regular, selected)]
            if after > before:
                examples[label] = (idx, before, after, regular, selected)
            if len(examples) == len(targets):
                break
    finally:
        random.setstate(rng_state)
    if not examples:
        return

    fig, axes = plt.subplots(len(examples), 4, figsize=(13, 2.5 * len(examples)), squeeze=False, layout='constrained')
    evidence = []
    for panels, (label, (idx, before, after, regular, selected)) in zip(axes, examples.items()):
        name = CLASS_NAMES[label]
        evidence.append({'image': candidate.items[idx]['image'], 'class': name, 'baseline_pixels': before, 'dg05_pixels': after})
        for item, (rgb_panel, label_panel), title, count in zip((regular, selected), (panels[:2], panels[2:]),
                                                               ('Crop baseline', 'Crop DG-05'), (before, after)):
            labels = item['labels'].numpy()
            rgb = item['pixel_values'].numpy().transpose(1, 2, 0)
            rgb_panel.imshow(np.clip(rgb * candidate.std + candidate.mean, 0, 1))
            rgb_panel.set_title(title)
            mask = np.full((*labels.shape, 3), 35, dtype=np.uint8)
            mask[labels == label] = PALETTE[label]
            label_panel.imshow(mask)
            label_panel.set_title(f'{name} · {count:,} px')
        for panel in panels:
            panel.axis('off')
    fig.savefig(output / 'dg05_crop_preview.png', dpi=130)
    plt.close(fig)
    write_json(output / 'dg05_crop_preview.json', evidence)
