"""Fixed Cityscapes-only factorial design for the three-model study."""
from pathlib import Path

import yaml

from src.experiments.config import compose_experiment
from src.experiments.protocol import RESEARCH_DG_PROTOCOL
from src.models.registry import RESEARCH_MODEL_NAMES


RESEARCH_EPOCHS = 20
RECIPES = Path(__file__).resolve().parents[2] / 'configs' / 'dg'
STRATEGIES = {
    's0': 'Shared baseline',
    's1': 'Encoder covariance alignment',
    's2': 'Decoder semantic contrast',
    's3': 'Covariance alignment and semantic contrast',
}


def compose_research(model, strategy, data, output, seed=42):
    if model not in RESEARCH_MODEL_NAMES or strategy not in STRATEGIES:
        raise ValueError('Choose one declared model and strategy for the DG study')
    settings = yaml.safe_load((RECIPES / 'research.yaml').read_text(encoding='utf-8'))
    source_style = yaml.safe_load((RECIPES / 'paired_source.yaml').read_text(encoding='utf-8'))['source_style']
    cfg = compose_experiment(model, 'source', data, output, loss='ce_dice', seed=seed)
    cfg['train']['drop_last'] = False
    cfg.update(
        experiment=f'dg-research-{model}-{strategy}-seed{seed}',
        experiment_protocol=RESEARCH_DG_PROTOCOL,
        training_policy='dg_feature_study_20e',
        selection={'metric': 'cityscapes_val_miou', 'target_data_access': 'none'},
        research_dg={**settings, 'strategy': strategy, 'source_style': source_style},
    )
    return cfg
