"""Research-mechanism QA: pairs, held groups, basis transfer, gradients and resume."""
from copy import deepcopy
import json
import time
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch
from safetensors.torch import load_file

from src.models.legacy.segformer_b0 import SegFormerB0
from src.research.weather_drift import (ARMS, DecoderDriftPilot, DriftAdapter,
    DriftScatter, captured_energy, random_basis, sample_vectors)
from src.research.weather_pairs import PairedWeatherScenes, scene_key, split_scenes
from scripts.run_weather_drift import (cache_scenes, commit_epoch, comparison,
    diagnose_holdout, estimate_bases, export_review, restore_epoch, train_control, train_epoch)


@pytest.fixture(autouse=True)
def fast_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def scene_rows(tmp_path, count=8):
    rows = []
    for i in range(count):
        city = 'qa'
        name = f'{city}_{i:06d}_000019'
        image = tmp_path/'leftImg8bit/train'/city/(name+'_leftImg8bit.png')
        mask = tmp_path/'gtFine/train'/city/(name+'_gtFine_labelTrainIds.png')
        image.parent.mkdir(parents=True, exist_ok=True)
        mask.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(i)
        Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)).save(image)
        labels = np.tile(np.arange(96, dtype=np.uint8)//6, (64, 1))
        labels[:4] = 255
        Image.fromarray(labels).save(mask)
        rows.append(dict(image=str(image), mask=str(mask), domain='cityscapes', split='train'))
    return rows


def test_group_split_is_disjoint_deterministic_and_rejects_target(tmp_path):
    rows = scene_rows(tmp_path)
    a, b = split_scenes(rows, 4, 2, 42)
    assert (a, b) == split_scenes(rows, 4, 2, 42)
    assert not {scene_key(r) for r in a} & {scene_key(r) for r in b}
    for bad in [dict(rows[0], domain='night'), dict(rows[0], split='val')]:
        with pytest.raises(ValueError, match='Cityscapes train'):
            split_scenes([bad, *rows[1:]], 4, 2)
    with pytest.raises(ValueError, match='Duplicate'):
        split_scenes([*rows, rows[0]], 4, 2)


def test_pairs_share_mask_and_reproduce_without_global_rng(tmp_path):
    rows = scene_rows(tmp_path, 1)
    dataset = PairedWeatherScenes(rows, (64, 96), ('night', 'rain'), (1, 5))
    state = torch.get_rng_state().clone()
    before_numpy = np.random.get_state()
    first, second = dataset[0], dataset[0]
    assert torch.equal(torch.get_rng_state(), state)
    assert np.array_equal(np.random.get_state()[1], before_numpy[1])
    assert torch.equal(first['labels'], second['labels'])
    assert len(first['weather']) == 4
    assert all(torch.equal(a, b) for a, b in zip(first['weather'], second['weather']))
    assert first['clean'].shape == first['weather'][0].shape
    assert (first['labels'] == 255).any()
    with pytest.raises(ValueError, match='excludes metric fog'):
        PairedWeatherScenes(rows, conditions=('fog',))


def test_streaming_uncentered_basis_recovers_known_direction_and_zero_energy():
    direction = torch.tensor([1., 2., 3., 4.])
    values = torch.arange(1., 101.)[:, None]*direction[None]
    stat = DriftScatter(4)
    stat.update(values[:40]); stat.update(values[40:])
    basis, report = stat.fit(1)
    assert report['captured_energy'] == pytest.approx(1., abs=1e-7)
    assert abs(float(basis[:, 0] @ (direction/direction.norm()))) == pytest.approx(1., abs=1e-6)
    assert captured_energy(values.double().T @ values.double(), basis) == pytest.approx(1., abs=1e-6)
    zero = DriftScatter(4)
    zero.update(torch.zeros(5, 4))
    _, report = zero.fit(2)
    assert report['captured_energy'] is None
    with pytest.raises(ValueError, match='Nonfinite'):
        stat.update(torch.full((1, 4), float('nan')))


def test_pixel_sampling_drops_void_and_keeps_correspondence():
    clean = torch.arange(24.).reshape(2, 3, 4)
    labels = torch.zeros(6, 8, dtype=torch.long)
    labels[:2] = 255
    first, second = sample_vectors(clean, clean+7, labels, 100, 42)
    assert len(first) == 8
    assert torch.equal(second-first, torch.full_like(first, 7))
    assert torch.equal(first, sample_vectors(clean, clean+7, labels, 100, 42)[0])


def test_identity_gradients_and_spatial_gate_learn_after_first_update():
    module = DriftAdapter(random_basis(8, 3, 42), gated=True)
    values = torch.randn(2, 8, 4, 6)
    assert torch.equal(module(values), values)
    opt = torch.optim.AdamW(module.parameters(), lr=.01)
    for step in range(2):
        opt.zero_grad()
        (module(values)-values-1).square().mean().backward()
        assert module.coefficients[-1].weight.grad.abs().sum() > 0
        if step:
            assert module.coefficients[0].weight.grad.abs().sum() > 0
            assert module.gate.weight.grad.abs().sum() > 0
        opt.step()


def make_pilot_cache(tmp_path):
    torch.manual_seed(12)
    base = SegFormerB0().eval().requires_grad_(False)
    rows = scene_rows(tmp_path/'data', 6)
    datasets = [PairedWeatherScenes(r, (64, 96), ('night',), (3,)) for r in (rows[:4], rows[4:])]
    fit, held = [cache_scenes(base, ds, tmp_path/'cache'/name, torch.device('cpu'), 'plan')
                 for name, ds in zip(('fit', 'holdout'), datasets)]
    bases, reports = estimate_bases(fit, base.config.hidden_sizes, (0, 1), 4, 32, 42)
    return base, datasets, fit, held, bases, reports


def test_cache_hash_basis_transfer_and_matched_initialization(tmp_path):
    base, datasets, fit, held, bases, reports = make_pilot_cache(tmp_path)
    diagnosis = diagnose_holdout(held, bases, base.config.hidden_sizes, (0, 1), 32, 42)
    assert set(diagnosis) == {'night/severity3/stage1', 'night/severity3/stage2'}
    assert all(0 <= v <= 1.000001 for item in diagnosis.values() for v in item['captured_energy'].values())
    tensors = load_file(fit[0]['path'])
    features = tuple(tensors[f'clean.{s}'][None] for s in range(4))
    with torch.no_grad():
        expected = base.decode_head(features)
        for arm in ARMS:
            model = DecoderDriftPilot(base.decode_head, base.config.hidden_sizes, bases, arm).eval()
            assert torch.equal(model(features), expected)
    models = [DecoderDriftPilot(base.decode_head, base.config.hidden_sizes, bases, a)
              for a in ('random', 'shuffled', 'paired')]
    assert len({sum(p.numel() for p in m.parameters() if p.requires_grad) for m in models}) == 1
    assert all(torch.equal(models[0].adapters['0'].coefficients[0].weight,
                           m.adapters['0'].coefficients[0].weight) for m in models[1:])
    global_gate, spatial_gate = [DecoderDriftPilot(base.decode_head, base.config.hidden_sizes, bases, a)
                                for a in ('paired_global_gate', 'paired_gated')]
    assert all(torch.equal(value, spatial_gate.state_dict()[key]) for key, value in global_gate.state_dict().items())
    assert sum(p.numel() for p in global_gate.parameters() if p.requires_grad) == sum(
        p.numel() for p in spatial_gate.parameters() if p.requires_grad)
    path = tmp_path/'cache/fit/0000.safetensors'
    # safetensors may keep memory mappings open on Windows. Tamper the seal to
    # exercise checksum rejection without overwriting an actively mapped file.
    seal = path.with_suffix('.json')
    metadata = json.loads(seal.read_text())
    metadata['sha256'] = '0'*64
    seal.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='checksum'):
        cache_scenes(base, datasets[0], path.parent, torch.device('cpu'), 'plan')


def test_resume_matches_uninterrupted_updates_and_rejects_corruption(tmp_path):
    base, _, fit, held, bases, _ = make_pilot_cache(tmp_path)
    model = DecoderDriftPilot(base.decode_head, base.config.hidden_sizes, bases, 'paired')
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    first = train_epoch(model, fit, optimizer, 'cpu', 1, 42, .01)
    folder = tmp_path/'resume'; folder.mkdir()
    commit_epoch(model, optimizer, folder, 1, first, 'plan')
    resumed = DecoderDriftPilot(base.decode_head, base.config.hidden_sizes, bases, 'paired')
    opt2 = torch.optim.AdamW([p for p in resumed.parameters() if p.requires_grad], lr=1e-3)
    assert restore_epoch(resumed, opt2, folder, 'plan', 'cpu') == 1
    train_epoch(model, fit, optimizer, 'cpu', 2, 42, .01)
    train_epoch(resumed, fit, opt2, 'cpu', 2, 42, .01)
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match='plan changed'):
        restore_epoch(resumed, opt2, folder, 'other-plan', 'cpu')
    (folder/'epoch001/model.safetensors').write_bytes(b'tamper')
    with pytest.raises(ValueError, match='checksum'):
        restore_epoch(resumed, opt2, folder, 'plan', 'cpu')


def test_all_controls_finish_export_confusions_and_explicit_contrasts(tmp_path):
    base, _, fit, held, bases, _ = make_pilot_cache(tmp_path)
    settings = dict(stages=[0, 1], seed=42, epochs=1, lr=1e-3, weight_decay=.01,
                    identity_weight=.01, arms=list(ARMS))
    for arm in ARMS:
        assert train_control(base, bases, fit, held, tmp_path, arm, settings, 'plan',
                             torch.device('cpu'), time.monotonic()+120)
    result = comparison(tmp_path, settings, 'plan')
    assert result['complete'] and len(result['contrasts']) == 8
    hashes = {json.loads((tmp_path/'controls'/a/'initial.json').read_text())['decoder_sha256'] for a in ARMS}
    assert len(hashes) == 1
    initial_path = tmp_path/'controls/paired/initial.json'
    original = initial_path.read_text()
    changed = json.loads(original)
    changed['decoder_sha256'] = 'tampered-initialization'
    initial_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='Unmatched decoder initialization'):
        comparison(tmp_path, settings, 'plan')
    initial_path.write_text(original)
    with zipfile.ZipFile(export_review(tmp_path)) as archive:
        assert 'comparison.json' in archive.namelist()
        assert all(not n.startswith('cache/') for n in archive.namelist())
        assert not any(n.endswith(('.pt', '.safetensors')) for n in archive.namelist())


def test_reference_rejects_nonbaseline_before_loading_weights(monkeypatch, tmp_path):
    import scripts.k2_results as results
    from scripts.run_weather_drift import load_reference
    monkeypatch.setattr(results, 'summarize', lambda _: dict(arm='k2', complete=True))
    with pytest.raises(ValueError, match='plain B0'):
        load_reference(tmp_path/'not-opened.zip', tmp_path/'reference')


def test_notebook_has_valid_cells_and_no_target_training():
    import ast
    path = __import__('pathlib').Path(__file__).resolve().parents[1]/'notebooks/09_weather_drift_pilot.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            ast.parse(source)
            assert 'ACDC_ROOT' not in source
    assert "PHASE = 'diagnose'" in ''.join(notebook['cells'][1]['source'])
