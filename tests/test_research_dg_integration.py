import math
import json
import zipfile

import pytest
import torch

from src.experiments.dg_research import FOLLOW_UPS, STRATEGIES, compose_research, supports_strategy
from src.models.registry import build_model, load_checkpoint, RESEARCH_MODEL_NAMES
from src.training.dg import paired_batch
from src.training.losses import SegmentationLoss
from src.training.research_dg import backward_feature_batch, validate_feature_settings


def _config(model, strategy, path):
    data = dict(source_train_manifest='train.csv', source_monitor_manifest='val.csv')
    return compose_research(model, strategy, data, path)


def test_research_recipe_controls_all_strategies(tmp_path):
    configs = [_config(model, strategy, tmp_path) for model in RESEARCH_MODEL_NAMES for strategy in STRATEGIES
               if supports_strategy(model, strategy)]
    first = configs[0]
    for cfg in configs:
        assert cfg['train'] == first['train']
        assert cfg['data'] == first['data']
        assert cfg['loss'] == {'name': 'ce_dice', 'dice_weight': .5}
        assert cfg['train']['epochs'] == 20 and cfg['train']['drop_last'] is False
        validate_feature_settings(cfg['research_dg'])
        for key, value in cfg['research_dg'].items():
            if key not in ('strategy', *FOLLOW_UPS):
                assert value == first['research_dg'][key]


@pytest.mark.parametrize('name', RESEARCH_MODEL_NAMES)
def test_paired_research_objectives_backpropagate_with_an_odd_final_batch(name, tmp_path):
    torch.manual_seed(42)
    model = build_model({'model': {'name': name, 'initialization': 'random'}}).train()
    pixels = torch.randn(1, 3, 64, 96)
    batch = dict(pixel_values=pixels, styled_pixel_values=pixels * .55 + .05,
                 labels=torch.arange(96).expand(1, 64, -1).div(24, rounding_mode='floor'))
    batch['labels'] = batch['labels'].clone()
    batch['labels'][:, :8] = 255
    criterion = SegmentationLoss('ce_dice', dice_weight=.5)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    settings = _config(name, 's0', tmp_path)['research_dg']
    step = next(index for index in range(100) if paired_batch(settings, 42, 0, index))

    for strategy in ('s0', 's1', 's2', 's3'):
        model.zero_grad(set_to_none=True)
        result = backward_feature_batch(model, batch, criterion, scaler, 1, torch.device('cpu'),
                                        {**settings, 'strategy': strategy}, 42, 0, step)
        assert result['paired'] and math.isfinite(result['objective'])
        assert (result['covariance'] is not None) == (strategy in {'s1', 's3'})
        assert (result['contrast'] is not None) == (strategy in {'s2', 's3'})
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters() if parameter.requires_grad)


@pytest.mark.parametrize('name', ('segformer_b2', 'segnext_b'))
def test_followups_backpropagate_with_both_backbones(name, tmp_path, monkeypatch):
    from src.foundation import model as foundation
    from src.training.research_teacher import DINOv2Teacher

    build_teacher = foundation.load_transformer
    tiny = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                intermediate_size=64, image_size=28, patch_size=14)
    monkeypatch.setattr(foundation, 'load_transformer',
                        lambda config: build_teacher(dict(config, tiny_backbone=tiny)))
    device = torch.device('cpu')
    model = build_model({'model': {'name': name, 'initialization': 'random'}}).train()
    pixels = torch.rand(2, 3, 64, 96) * .6
    pixels[1] += .35
    labels = torch.randint(0, 19, (2, 64, 96))
    labels[:, :, :24] = 255
    batch = dict(pixel_values=pixels, styled_pixel_values=pixels * .7, labels=labels)
    criterion = SegmentationLoss('ce_dice')
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    for strategy in FOLLOW_UPS:
        settings = _config(name, strategy, tmp_path)['research_dg']
        step = next(index for index in range(100) if paired_batch(settings, 42, 0, index))
        if strategy == 's4':
            settings['s4']['probability'] = 1.0
        state = torch.random.get_rng_state()
        teacher = DINOv2Teacher(settings['s5'], device) if strategy == 's5' else None
        assert torch.equal(state, torch.random.get_rng_state())
        model.zero_grad(set_to_none=True)
        report = backward_feature_batch(model, batch, criterion, scaler, 1, device, settings, 42, 0, step,
                                        teacher=teacher, rgb_stats=([0.485, .456, .406], [.229, .224, .225]))
        assert report['paired'] and math.isfinite(report['objective'])
        if teacher is None:
            assert report['fourier']
            single = {key: value[:1] for key, value in batch.items()}
            result = backward_feature_batch(model, single, criterion, scaler, 1, device, settings, 42, 0, step)
            assert 'fourier' not in result and math.isfinite(result['objective'])
        else:
            assert math.isfinite(report['distillation']) and report['distillation'] > 0
            assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)


def test_segnext_registry_checkpoint_roundtrip(tmp_path):
    model = build_model({'model': {'name': 'segnext_b'}}).eval()
    pixels = torch.randn(1, 3, 64, 96)
    with torch.inference_mode():
        expected = model(pixels).logits
    model.save_pretrained(tmp_path)
    reloaded = load_checkpoint(tmp_path, 'segnext_b').eval()
    with torch.inference_mode():
        output = reloaded(pixels, return_features=True)
    assert torch.equal(output.logits, expected)
    assert len(output.hidden_states) == 2
    assert output.logits.shape[1] == 19


def test_research_runner_restores_committed_epoch_from_zip(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from scripts import run_dg_research
    from src.training import train
    from src.training.checkpoints import save_transactional

    class TinyCheckpoint:
        def save_pretrained(self, path):
            (path / 'config.json').write_text('{}', encoding='utf-8')
            save_file({'weight': torch.ones(1)}, path / 'model.safetensors')

    workspace = tmp_path / 'job'
    workspace.mkdir()
    config = workspace / 'train.yaml'
    config.write_text('{}', encoding='utf-8')
    run_dir = workspace / 'run'
    archive = tmp_path / 'result.zip'
    monkeypatch.setattr(run_dg_research, 'prepare', lambda *args: config)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    seen = []

    def simulate_train(args, on_epoch_committed):
        seen.append(args)
        epoch = len(seen)
        state = dict(config={}, epoch=epoch, global_step=epoch, best_epoch=1)
        model = TinyCheckpoint()
        save_transactional(model, run_dir / 'last', state)
        if epoch == 1:
            save_transactional(model, run_dir / 'best', state)
        for name in ('history.jsonl', 'resources.jsonl'):
            with (run_dir / name).open('a', encoding='utf-8') as log:
                log.write(json.dumps(dict(epoch=epoch, optimizer_updates=1, epoch_seconds=1)) + '\n')
        assert on_epoch_committed(epoch, run_dir)

    from scripts import plot_research_run
    monkeypatch.setattr(plot_research_run, 'plot', lambda path: None)
    monkeypatch.setattr(train, 'main', simulate_train)
    args = (tmp_path / 'city', workspace, archive, 'segnext_b', 's3')
    run_dg_research.run(*args, stop_after=1)
    workspace.rename(tmp_path / 'previous_live_workspace')
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(workspace)
        assert json.loads(zipped.read('status.json'))['completed_epochs'] == 1
    run_dg_research.run(*args, stop_after=2)
    assert seen[1][-2:] == ['--resume', str(run_dir / 'last')]
    with zipfile.ZipFile(archive) as zipped:
        assert json.loads(zipped.read('status.json'))['completed_epochs'] == 2
        assert 'run/last/model.safetensors' in zipped.namelist()
        assert all('last.previous' not in name for name in zipped.namelist())
