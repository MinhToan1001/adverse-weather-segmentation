"""Predeclared foundation-model matrix on the DG-v2 source split; compose and validate configs."""
import json
from pathlib import Path

import yaml

from src.data.validation import read_manifest
from src.experiments.dg_v2 import CORRUPTIONS, city, verify_reference_split
from src.foundation.model import default_config

ROOT = Path(__file__).resolve().parents[2]
POLICY_FILE = ROOT/'configs/foundation/foundation.yaml'
PROTOCOL = 'cityscapes_groupdev_foundation_v1'
SELECTION = dict(metric='0.5_clean_plus_0.5_mean_corruptions', target_data_access='none')


def policy():
    data = yaml.safe_load(POLICY_FILE.read_text(encoding='utf-8'))
    if data['protocol'] != PROTOCOL or data['target_data_access'] != 'none':
        raise ValueError('Foundation policy must stay source-only')
    if sorted(a for g in data['groups'].values() for a in g) != sorted(data['arms']):
        raise ValueError('Every arm belongs to exactly one group')
    return data


def compose(arm, fit, dev, output, seed=42, style_bank=None, qa_backbones=None):
    rules = policy()
    if arm not in rules['arms']:
        raise ValueError('Unknown foundation arm: ' + str(arm))
    spec = rules['arms'][arm]
    processing = yaml.safe_load((ROOT/'configs/preprocessing/shared_512.yaml').read_text(encoding='utf-8'))
    styles = dict(enabled=False, count=0, layer=rules['text_styles']['layer'], probability=rules['text_styles']['probability'])
    if spec['text_styles']:
        if style_bank is None:
            raise ValueError('Text-style arm needs its source-only style bank first')
        meta = json.loads((Path(style_bank)/'styles.json').read_text(encoding='utf-8'))
        styles.update(enabled=True, count=meta['count'])
    model = default_config(spec['backbone'], spec['adapter'], text_styles=styles)
    if qa_backbones:  # CPU QA only: {backbone: {tiny_backbone, out_indices, head_channels}}
        model.update(qa_backbones[spec['backbone']])
    return dict(experiment_protocol=PROTOCOL, protocol='source_only', arm=arm, seed=seed,
        experiment=f'foundation-{arm}-seed{seed}', output_dir=str(output),
        model=model, style_bank=str(style_bank) if style_bank else None,
        data=dict(train_manifest=str(fit), val_manifest=str(dev), image_size=processing['image_size'],
            preprocessing=processing['preprocessing'], augment=dict(min_scale=.5, max_scale=2., horizontal_flip=.5)),
        # Same baseline appearance policy as DG-v2 "baseline": paired RGB style, no expanded weather.
        v2=dict(expanded_style=False, pair_probability=.5, corruptions=list(CORRUPTIONS)),
        train=dict(rules['train']), loss=dict(name='ce'), selection=dict(SELECTION))


def validate(cfg, qa=False):
    if cfg.get('experiment_protocol') != PROTOCOL or cfg.get('protocol') != 'source_only':
        raise ValueError('Foundation runs are a separate source-only protocol')
    if cfg.get('selection') != SELECTION or cfg['loss'] != dict(name='ce'):
        raise ValueError('Selection rule / loss changed from the declared matrix')
    rules = policy()
    spec = rules['arms'].get(cfg['arm'])
    model = cfg['model']
    if spec is None or model['backbone'] != spec['backbone'] or model['adapter'] != spec['adapter'] \
            or model['text_styles']['enabled'] != spec['text_styles']:
        raise ValueError('Model does not match the predeclared arm')
    fit, dev = read_manifest(cfg['data']['train_manifest']), read_manifest(cfg['data']['val_manifest'])
    if any(r['domain'] != 'cityscapes' or r['split'] != 'train' for r in fit + dev):
        raise ValueError('Fit and dev must both come from Cityscapes train')
    if {city(r) for r in fit} & {city(r) for r in dev}:
        raise ValueError('Source fit/dev cities overlap')
    if not qa:
        if model.get('tiny_backbone') or cfg['train'] != rules['train'] or cfg['data']['image_size'] != [512, 1024]:
            raise ValueError('Production runs use the pretrained backbone and the declared recipe')
        verify_reference_split(fit, dev)
    return fit, dev
