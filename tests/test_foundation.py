"""CPU QA for the foundation track with tiny random DINOv2/CLIP backbones (no downloads)."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from src.data.preparation import write_manifest
from src.foundation.experiment import compose, policy, validate
from src.foundation.model import FoundationSegmenter, adain_tokens, default_config, parameter_report
from src.foundation.text_styles import optimize_batch

TINY = {
    'dinov2_vitb14': dict(out_indices=[1, 2, 3, 4], head_channels=32, rein=dict(tokens=8, rank=4, scale_init=1e-3),
        tiny_backbone=dict(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
            image_size=28, patch_size=14)),
    'clip_vitb16': dict(out_indices=[1, 2, 3, 4], head_channels=32, rein=dict(tokens=8, rank=4, scale_init=1e-3),
        tiny_backbone=dict(projection_dim=16,
            text=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64),
            vision=dict(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                image_size=32, patch_size=16))),
}


def tiny_model(backbone='dinov2_vitb14', adapter='rein', styles=0, seed=0, layer=1):
    torch.manual_seed(seed)
    config = default_config(backbone, adapter, **deepcopy(TINY[backbone]),
        text_styles=dict(enabled=styles > 0, count=styles, layer=layer, probability=1.))
    return FoundationSegmenter(config)


@pytest.mark.parametrize('backbone', list(TINY))
@pytest.mark.parametrize('size', [(64, 128), (60, 124)])
def test_logits_cover_the_input_at_stride_four(backbone, size):
    model = tiny_model(backbone).eval()
    out = model(pixel_values=torch.randn(2, 3, *size))
    assert out.logits.shape == (2, 19, size[0]//4, size[1]//4)
    assert torch.isfinite(out.logits).all()


@pytest.mark.parametrize('backbone', list(TINY))
def test_only_rein_and_head_learn(backbone):
    model = tiny_model(backbone).train()
    labels = torch.randint(0, 19, (2, 64, 128))
    model(pixel_values=torch.randn(2, 3, 64, 128), labels=labels).loss.backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert all(p.grad is not None for p in model.rein.parameters())
    assert all(p.grad is not None for n, p in model.head.named_parameters())
    report = parameter_report(model)
    assert report['trainable'] == report['rein'] + report['head'] < report['total']


def test_rein_starts_close_to_the_frozen_backbone():
    with_rein, frozen = tiny_model(adapter='rein').eval(), tiny_model(adapter='none').eval()
    frozen.backbone.load_state_dict(with_rein.backbone.state_dict())
    x = torch.randn(1, 3, 56, 112)
    with torch.no_grad():
        a, _ = with_rein.features(x); b, _ = frozen.features(x)
    assert max(float((p - q).abs().max()) for p, q in zip(a, b)) < 0.05


def test_frozen_arm_does_not_backpropagate_into_the_backbone():
    model = tiny_model(adapter='none').train()
    levels, _ = model.features(torch.randn(1, 3, 56, 112))
    out = model(pixel_values=torch.randn(1, 3, 56, 112))
    assert out.logits.requires_grad and model.rein is None


def test_checkpoint_keeps_only_trainable_tensors_and_round_trips(tmp_path):
    model = tiny_model('clip_vitb16', styles=3).eval()
    model.set_style_bank(torch.randn(3, 32), torch.rand(3, 32) + .5)
    model.save_pretrained(tmp_path)
    stored = load_file(str(tmp_path/'model.safetensors'))
    assert not any(k.startswith('backbone.') for k in stored) and 'style_mean' in stored
    # The tiny backbone is rebuilt randomly; copy it, as a pretrained download would be identical.
    loaded = FoundationSegmenter.from_pretrained(tmp_path)
    loaded.backbone.load_state_dict(model.backbone.state_dict())
    x = torch.randn(1, 3, 64, 128)
    with torch.no_grad():
        assert torch.equal(model(pixel_values=x).logits, loaded.eval()(pixel_values=x).logits)


def test_adain_sets_patch_statistics_and_keeps_cls():
    tokens = torch.randn(2, 11, 8)
    mean, std = torch.randn(2, 8), torch.rand(2, 8) + .5
    styled = adain_tokens(tokens, mean, std)
    assert torch.equal(styled[:, :1], tokens[:, :1])
    assert torch.allclose(styled[:, 1:].mean(1), mean, atol=1e-5)
    assert torch.allclose(styled[:, 1:].std(1), std, atol=1e-3)


def test_text_styles_act_only_in_training():
    model = tiny_model('clip_vitb16', styles=2)
    model.set_style_bank(torch.randn(2, 32)*3, torch.rand(2, 32) + 2)
    x = torch.randn(1, 3, 64, 128)
    plain = tiny_model('clip_vitb16', styles=0)
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith('style_')}, strict=False)
    with torch.no_grad():
        assert torch.equal(model.eval()(pixel_values=x).logits, plain.eval()(pixel_values=x).logits)
        assert not torch.allclose(model.train()(pixel_values=x).logits, plain.train()(pixel_values=x).logits)


def test_text_styles_require_clip():
    with pytest.raises(ValueError, match='CLIP'):
        tiny_model('dinov2_vitb14', styles=2)


def test_style_optimization_moves_clip_embedding_towards_text():
    model = tiny_model('clip_vitb16', adapter='none', styles=0)
    text = torch.randn(16)
    _, std, history = optimize_batch(model.backbone, torch.randn(2, 3, 64, 128), text, layer=1, steps=30, lr=.1)
    assert history[-1] < history[0] and (std > 0).all()


def test_policy_groups_cover_the_four_arms():
    rules = policy()
    assert rules['groups'] == {'dinov2': ['dinov2_frozen', 'dinov2_rein'], 'clip': ['clip_rein', 'clip_rein_text']}
    assert rules['target_data_access'] == 'none'


def test_foundation_eval_selects_only_completed_best_from_zip(tmp_path):
    from zipfile import ZipFile
    from scripts.evaluate_foundation import candidates
    from src.foundation.experiment import PROTOCOL

    bundle = tmp_path / 'foundation_dinov2_seed42.zip'
    arms = ['dinov2_frozen', 'dinov2_rein']
    with ZipFile(bundle, 'w') as result:
        result.writestr('suite_plan.json', json.dumps(dict(protocol=PROTOCOL, group='dinov2', arms=arms,
                                                         seed=42, epochs=20, target_data_access='none')))
        result.writestr('suite_status.json', json.dumps(dict(protocol=PROTOCOL, group='dinov2',
            target_data_access='none', jobs=[dict(arm=arms[0], epochs=20, best_epoch=18),
                                              dict(arm=arms[1], epochs=4, best_epoch=4)])))
        run = 'jobs/dinov2_frozen/run/'
        result.writestr(run + 'history.jsonl', '\n'.join(json.dumps(dict(epoch=epoch,
            selection_score=.8 if epoch == 18 else .7 if epoch % 2 == 0 else None)) for epoch in range(1, 21)))
        result.writestr(run + 'best/checkpoint.json', json.dumps(dict(epoch=18, best_epoch=18,
                                                                     files={'config.json': 'config', 'model.safetensors': 'model'})))
        result.writestr(run + 'last/checkpoint.json', json.dumps(dict(epoch=20, best_epoch=18)))
        result.writestr(run + 'best/config.json', json.dumps(default_config(
            'dinov2_vitb14', 'none', backbone_revision='pinned', backbone_sha256='verified')))
    seed, checked = candidates(bundle)
    assert seed == 42 and list(checked) == [arms[0]]
    assert checked[arms[0]]['best_epoch'] == 18
    with pytest.raises(ValueError, match='has not finished'):
        candidates(bundle, arms[1])
    with pytest.raises(ValueError, match='does not belong'):
        candidates(bundle, 'clip_rein')


def test_shared_evaluator_scores_foundation_checkpoint_at_native_size(tmp_path):
    from pathlib import Path
    from shutil import copyfile
    from src.data.validation import read_manifest
    from src.evaluation.runner import evaluate

    _, source_val = source_split(tmp_path)
    validation = tmp_path / 'val.csv'
    rows = read_manifest(source_val)
    for row in rows:
        row['split'] = 'val'
        for key in ('image', 'mask'):
            original = Path(row[key])
            target = original.parents[2] / 'val' / original.parent.name / original.name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(original, target)
            row[key] = str(target)
    write_manifest(rows, validation)
    checkpoint = tmp_path / 'checkpoint'
    tiny_model().save_pretrained(checkpoint)
    report = evaluate(checkpoint, 'foundation', validation, tmp_path / 'report', canvas=(32, 64),
                      device='cpu', expected_counts={'cityscapes': 2}, expected_split='val')
    assert report['n_images'] == 2 and len(report['per_class_iou']) == 19


# ----------------------------------------------------------------------------- trainer QA
def source_split(tmp_path):
    rows = {'fit': [], 'dev': []}
    rng = np.random.default_rng(0)
    for role, city, count in [('fit', 'aachen', 4), ('dev', 'bremen', 2)]:
        for i in range(count):
            name = f'{city}_{i:06d}_000019'
            image = tmp_path/'leftImg8bit/train'/city/f'{name}_leftImg8bit.png'
            mask = tmp_path/'gtFine/train'/city/f'{name}_gtFine_labelTrainIds.png'
            image.parent.mkdir(parents=True, exist_ok=True); mask.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 255, (32, 64, 3), dtype=np.uint8)).save(image)
            Image.fromarray(rng.integers(0, 19, (32, 64), dtype=np.uint8)).save(mask)
            rows[role].append(dict(image=str(image), mask=str(mask), domain='cityscapes', split='train'))
    for role in rows:
        write_manifest(rows[role], tmp_path/f'{role}.csv')
    return tmp_path/'fit.csv', tmp_path/'dev.csv'


def qa_config(tmp_path, arm, out, style_bank=None):
    fit, dev = source_split(tmp_path) if not (tmp_path/'fit.csv').exists() else (tmp_path/'fit.csv', tmp_path/'dev.csv')
    cfg = compose(arm, fit, dev, out, style_bank=style_bank, qa_backbones=TINY)
    cfg['_qa'] = True
    cfg['data']['image_size'] = [32, 64]
    cfg['train'].update(epochs=2, batch_size=2, gradient_accumulation_steps=1, num_workers=0, amp=False,
        warmup_steps=1, dev_eval_every=2)
    return cfg


def test_production_validation_rejects_tiny_backbones(tmp_path):
    cfg = qa_config(tmp_path, 'dinov2_rein', tmp_path/'run')
    with pytest.raises(ValueError, match='Production'):
        validate(cfg, qa=False)
    validate(cfg, qa=True)


def test_text_arm_needs_its_style_bank(tmp_path):
    fit, dev = source_split(tmp_path)
    with pytest.raises(ValueError, match='style bank'):
        compose('clip_rein_text', fit, dev, tmp_path/'run', qa_backbones=TINY)


def test_trainer_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    from src.foundation import train as trainer
    # Identical random tiny backbone in every build, standing in for the same pretrained download.
    original = trainer.FoundationSegmenter.__init__
    def seeded(self, config):
        torch.manual_seed(123); original(self, config)
    monkeypatch.setattr(trainer.FoundationSegmenter, '__init__', seeded)
    torch.set_num_threads(1)
    a = qa_config(tmp_path, 'dinov2_rein', tmp_path/'continuous')
    trainer.train_epoch_run(a, qa=True)
    b = qa_config(tmp_path, 'dinov2_rein', tmp_path/'resumed')
    trainer.train_epoch_run(b, stop_after=1, qa=True)
    # Epoch 1 has no dev pass: a provisional best/ must exist so the run can recover.
    assert (tmp_path/'resumed/best/checkpoint.json').is_file()
    trainer.train_epoch_run(b, qa=True)
    left = load_file(str(tmp_path/'continuous/last/model.safetensors'))
    right = load_file(str(tmp_path/'resumed/last/model.safetensors'))
    assert left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)
    history = [json.loads(line) for line in (tmp_path/'continuous/history.jsonl').read_text().splitlines()]
    assert history[0]['selection_score'] is None and history[1]['selection_score'] is not None
    best = json.loads((tmp_path/'continuous/best/checkpoint.json').read_text())
    assert best['epoch'] == 2


def test_text_arm_end_to_end_bank_then_training(tmp_path):
    import yaml
    from src.foundation import train as trainer
    from src.foundation.text_styles import build_style_bank, load_style_bank
    fit, _ = source_split(tmp_path)
    model = tiny_model('clip_vitb16', adapter='rein', styles=0, layer=policy()['text_styles']['layer'])
    processing = yaml.safe_load(open('configs/preprocessing/shared_512.yaml'))['preprocessing']
    bank = tmp_path/'bank'
    build_style_bank(model, ['driving at night', 'driving in fog'], torch.randn(2, 16), fit, processing, bank,
        images_per_prompt=2, batch_size=2, steps=3, lr=.1, image_size=(32, 64))
    mean, std, meta = load_style_bank(bank)
    assert mean.shape == (4, 32) and meta['target_data_access'].startswith('none')
    with pytest.raises(ValueError, match='Not enough'):
        build_style_bank(model, ['a', 'b'], torch.randn(2, 16), fit, processing, tmp_path/'bank2', images_per_prompt=3)
    cfg = qa_config(tmp_path, 'clip_rein_text', tmp_path/'run', style_bank=bank)
    cfg['train'].update(epochs=1, dev_eval_every=1)
    assert cfg['model']['text_styles'] == dict(enabled=True, count=4, layer=3, probability=.5)
    trainer.train_epoch_run(cfg, qa=True)
    saved = load_file(str(tmp_path/'run/best/model.safetensors'))
    assert torch.equal(saved['style_mean'], mean)


def test_kaggle_notebooks_are_current_and_bundle_has_markers(tmp_path, monkeypatch):
    import zipfile
    from pathlib import Path
    from scripts import build_foundation_notebooks as builder
    root = Path(builder.ROOT)
    notebook_dir = root / 'notebooks' / 'foundation'
    names = [record[0] for record in builder.NOTEBOOKS.values()] + [builder.EVAL_NOTEBOOK]
    expected = {name: (notebook_dir / name).read_text(encoding='utf-8') for name in names}
    monkeypatch.setattr(builder, 'BUNDLE', tmp_path/'code.zip')
    monkeypatch.setattr(builder, 'ROOT', root)
    written = {}
    original = Path.write_text
    def capture(self, text, *args, **kwargs):
        if self.parent == notebook_dir:
            written[self.name] = text; return len(text)
        return original(self, text, *args, **kwargs)
    monkeypatch.setattr(Path, 'write_text', capture)
    builder.build()
    assert written == expected
    names = set(zipfile.ZipFile(tmp_path/'code.zip').namelist())
    assert {'scripts/run_foundation_suite.py', 'scripts/evaluate_foundation.py', 'src/foundation/model.py', 'configs/foundation/foundation.yaml',
            'configs/dg_v2/splits/fit.csv', 'configs/dg_v2/splits/dev.csv'} <= names


@pytest.mark.parametrize('extracted', [False, True])
def test_notebook_resume_restores_frozen_source_plus_reference_splits(tmp_path, extracted):
    """Regression: a result's source.zip has only .py/.yaml/.json, so resume failed with
    'Stale or missing suite code'. The notebook must add the hash-checked split CSVs."""
    import zipfile
    from pathlib import Path
    from scripts import build_foundation_notebooks as builder
    from src.experiments.run_support import fingerprints, snapshot_source
    snapshot = tmp_path/'source.zip'
    snapshot_source(snapshot, fingerprints())  # Exactly what run_foundation_suite stores
    assert 'configs/dg_v2/splits/fit.csv' not in zipfile.ZipFile(snapshot).namelist()
    bundle = tmp_path/'code.zip'
    with zipfile.ZipFile(bundle, 'w') as z:
        for name in ('scripts/run_foundation_suite.py', 'src/foundation/model.py', 'configs/foundation/foundation.yaml',
                     'configs/dg_v2/splits/fit.csv', 'configs/dg_v2/splits/dev.csv'):
            z.write(name, name)
    code = bundle
    if extracted:  # Kaggle usually unzips uploaded datasets
        code = tmp_path/'code'; zipfile.ZipFile(bundle).extractall(code)
    namespace = {}
    exec(Path('scripts/kaggle_bootstrap.py').read_text() + builder.restore_code(), namespace)
    with pytest.raises(ValueError, match='Stale'):  # The original failure
        namespace['copy_source'](snapshot, tmp_path/'old_repo')
    repo = tmp_path/'repo'
    namespace['restore_resume_source'](snapshot, code, repo)
    for name in ('configs/dg_v2/splits/fit.csv', 'configs/dg_v2/splits/dev.csv', 'src/foundation/train.py'):
        assert (repo/name).read_bytes() == Path(name).read_bytes()
    assert namespace['MARKERS'][-1] == 'configs/dg_v2/splits/dev.csv'  # Fresh-run check unchanged
    namespace['SPLIT_SHA256']['configs/dg_v2/splits/dev.csv'] = 'other'
    with pytest.raises(ValueError, match='Reference split'):
        namespace['restore_resume_source'](snapshot, code, tmp_path/'repo2')
