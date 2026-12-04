"""Source-only frozen-encoder pilot. Not a full Cityscapes/ACDC benchmark.

diagnose: estimate paired/shuffled/random/clean-PCA bases, test on held groups.
controls: fixed-horizon decoder-side adapter ablations, matched cached views.
No target root or target evaluation option exists in this pilot.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time
import zipfile

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from src.research.weather_drift import (ARMS, DecoderDriftPilot, DriftScatter,
    captured_energy, random_basis, sample_vectors)
from src.research.weather_pairs import (PairedWeatherScenes, local_seed, read_source,
                                        scene_key, split_scenes)
from src.evaluation.metrics import confusion_matrix, scores
from src.utils.artifacts import sha256_file, write_json


PROTOCOL = 'weather_drift_frozen_encoder_pilot_v1'
ROOT = Path(__file__).resolve().parents[1]
SCOPE = ('Exploratory frozen-encoder, decoder-side source pilot at reduced resolution; '
         'holdout groups are unseen by basis/adapter fitting but NOT by the source B0; '
         'not Cityscapes val500, not ACDC, not a real-weather improvement claim')


def load_reference(source, destination):
    """Accept only a completed audited source B0 result; never unpickle a ZIP."""
    from scripts.k2_results import ResultFiles, summarize
    from src.models.registry import load_checkpoint
    summary = summarize(source)
    if summary['arm'] != 'baseline' or not summary['complete']:
        raise ValueError('Need the completed plain B0 source-only baseline bundle')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with ResultFiles(source) as files:
        import yaml
        cfg = yaml.safe_load(files.read('train.yaml'))
        if (cfg.get('protocol', 'source_only') != 'source_only' or
                cfg.get('model', {}).get('initialization') != 'imagenet_encoder' or
                cfg.get('model', {}).get('checkpoint') or cfg['model']['name'] != 'segformer_b0'):
            raise ValueError('Reference must be plain B0 from source-only ImageNet initialization')
        reference_names = []
        for split, count in [('train', 2975), ('val', 500)]:
            rows = list(csv.DictReader(io.StringIO(files.read(f'data/cityscapes_{split}.csv').decode())))
            if len(rows) != count or any(r['domain'] != 'cityscapes' or r['split'] != split for r in rows):
                raise ValueError('Reference source provenance requires Cityscapes train2975/val500')
            if split == 'train':
                reference_names = sorted(Path(r['image'].replace('\\', '/')).name for r in rows)
        for name in ('config.json', 'model.safetensors'):
            (destination/name).write_bytes(files.read('run/best/'+name))
    model = load_checkpoint(destination, 'segformer_b0').eval()
    model.requires_grad_(False)
    return model, dict(weights_sha256=summary['checkpoint_sha256'],
                       config_sha256=summary['config_sha256'],
                       reference_plan_sha256=summary['plan_sha256'],
                       reference_seed=summary['seed'], reference_epochs=summary['completed_epochs'],
                       reference_recipe=summary['recipe'],
                       source_train_images=reference_names, target_training=False)


def source_snapshot(out):
    paths = sorted(p for folder in ('src', 'scripts', 'configs') for p in (ROOT/folder).rglob('*')
                   if p.suffix in ('.py', '.yaml') and '__pycache__' not in p.parts)
    paths += sorted(p for p in (ROOT/'third_party').rglob('*') if p.is_file())
    paths += [ROOT/name for name in ('THIRD_PARTY_NOTICES.md', 'requirements.txt', 'pyproject.toml')
              if (ROOT/name).is_file()]
    hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}
    if not (out/'source.zip').exists():
        with zipfile.ZipFile(out/'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                archive.write(path, path.relative_to(ROOT).as_posix())
    return hashes


def dataset_identity(rows):
    from src.data.preparation import resolve_data_path
    return [dict(image=Path(r['image']).name, group=scene_key(r),
                 rgb_sha256=sha256_file(resolve_data_path(r['image'])),
                 mask_sha256=sha256_file(resolve_data_path(r['mask']))) for r in rows]


def cache_scenes(model, dataset, destination, device, plan_hash):
    """FP32 encoder features, one atomic file per scene. Reuse only hashed files."""
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    for i in range(len(dataset)):
        row = dataset.rows[i]
        path = destination/f'{i:04d}.safetensors'
        seal = path.with_suffix('.json')
        key = dict(plan_sha256=plan_hash, image=Path(row['image']).name)
        if seal.exists():
            metadata = json.loads(seal.read_text())
            if any(metadata[k] != v for k, v in key.items()) or sha256_file(path) != metadata['sha256']:
                raise ValueError('Cache checksum/plan mismatch: '+str(path))
            entries.append(dict(path=str(path), **metadata))
            continue
        sample = dataset[i]
        tensors = {'labels': sample['labels']}
        with torch.inference_mode():
            for view, image in [('clean', sample['clean'])] + [
                    (f'weather{j}', image) for j, image in enumerate(sample['weather'])]:
                output = model.segformer(image[None].to(device), output_hidden_states=True, return_dict=True)
                for stage, feature in enumerate(output.hidden_states):
                    tensors[f'{view}.{stage}'] = feature[0].float().cpu().contiguous()
        temporary = path.with_suffix('.partial.safetensors')
        save_file(tensors, str(temporary))
        temporary.replace(path)
        metadata = dict(key, group=sample['group'], weather=sample['metadata'], sha256=sha256_file(path))
        write_json(seal, metadata)
        entries.append(dict(path=str(path), **metadata))
        print(f'[cache] {destination.name} {i+1}/{len(dataset)} {sample["image"]}', flush=True)
    return entries


def read_features(tensors, view, device='cpu'):
    return tuple(tensors[f'{view}.{s}'][None].to(device) for s in range(4))


def estimate_bases(entries, channels, stages, rank, pixels, seed):
    if len({e['group'] for e in entries}) < 2:
        raise ValueError('Shuffled-pair control needs at least two fit recording groups')
    scatters = {kind: {s: DriftScatter(channels[s], center=kind == 'clean_pca') for s in stages}
                for kind in ('paired', 'shuffled', 'clean_pca')}
    for i, entry in enumerate(entries):
        tensors = load_file(entry['path'])
        # Deliberately wrong scene from ANOTHER recording; same spatial shape.
        partner = next(e for e in entries[i+1:]+entries[:i+1] if e['group'] != entry['group'])
        wrong = load_file(partner['path'])
        for s in stages:
            clean = tensors[f'clean.{s}']
            clean_rows, _ = sample_vectors(clean, clean, tensors['labels'], pixels, local_seed(seed, i, s, 'pca'))
            scatters['clean_pca'][s].update(clean_rows)
            for j in range(len(entry['weather'])):
                degraded = tensors[f'weather{j}.{s}']
                sampling_seed = local_seed(seed, i, j, s)
                # Both controls use EXACTLY the same indices/pixel count. The
                # only intervention is which scene supplies the clean feature.
                labels = tensors['labels'].clone()
                labels[wrong['labels'] == 255] = 255
                first, second = sample_vectors(clean, degraded, labels, pixels, sampling_seed)
                scatters['paired'][s].update(first - second)
                first, second = sample_vectors(wrong[f'clean.{s}'], degraded, labels, pixels, sampling_seed)
                scatters['shuffled'][s].update(first - second)
    bases, reports = {}, {}
    for kind, stages_scatter in scatters.items():
        for s, scatter in stages_scatter.items():
            bases[f'{kind}.{s}'], reports[f'{kind}.{s}'] = scatter.fit(rank)
    for s in stages:
        bases[f'random.{s}'] = random_basis(channels[s], rank, local_seed(seed, s, 'random'))
    return bases, reports


def diagnose_holdout(entries, bases, channels, stages, pixels, seed):
    stats = {}
    for i, entry in enumerate(entries):
        tensors = load_file(entry['path'])
        for j, weather in enumerate(entry['weather']):
            key = f'{weather["condition"]}/severity{weather["severity"]}'
            for s in stages:
                first, second = sample_vectors(tensors[f'clean.{s}'], tensors[f'weather{j}.{s}'],
                    tensors['labels'], pixels, local_seed(seed, i, j, s, 'holdout'))
                stats.setdefault((key, s), DriftScatter(channels[s])).update(first-second)
    return {f'{key}/stage{s+1}': dict(pixels=stat.count, total_energy=float(stat.gram.trace()),
                captured_energy={kind: captured_energy(stat.gram, bases[f'{kind}.{s}'])
                                 for kind in ('paired', 'shuffled', 'random', 'clean_pca')})
            for (key, s), stat in stats.items()}


def _ce(logits, labels):
    logits = F.interpolate(logits, labels.shape[-2:], mode='bilinear', align_corners=False)
    if not (labels != 255).any():
        return logits.sum()*0
    return F.cross_entropy(logits, labels, ignore_index=255)


def train_epoch(model, entries, optimizer, device, epoch, seed, identity_weight):
    # All arms: decoder BN statistics/dropout fixed; affine/decoder weights learn.
    # Freezing the encoder alone does not freeze decoder BatchNorm buffers.
    model.eval()
    order = [(i, j) for i, e in enumerate(entries) for j in range(len(e['weather']))]
    generator = torch.Generator().manual_seed(local_seed(seed, epoch, 'order'))
    order = [order[k] for k in torch.randperm(len(order), generator=generator).tolist()]
    totals = dict(ce_clean=0., ce_weather=0., identity=0., objective=0., updates=len(order))
    last_i, tensors = None, None
    for i, j in order:
        if last_i != i:
            tensors = load_file(entries[i]['path'])
            last_i = i
        labels = tensors['labels'][None].to(device)
        clean = read_features(tensors, 'clean', device)
        weather = clean if model.arm == 'clean' else read_features(tensors, f'weather{j}', device)
        optimizer.zero_grad(set_to_none=True)
        # Sequential backward has the same .5/.5 view weighting with less VRAM.
        logits, changed = model(clean, return_features=True)
        identity = model.clean_identity_loss(clean, changed)
        clean_ce = _ce(logits, labels)
        (.5*clean_ce + identity_weight*identity).backward()
        weather_ce = _ce(model(weather), labels)
        (.5*weather_ce).backward()
        optimizer.step()
        values = dict(ce_clean=float(clean_ce.detach()), ce_weather=float(weather_ce.detach()),
                      identity=float(identity.detach()))
        values['objective'] = .5*(values['ce_clean']+values['ce_weather'])+identity_weight*values['identity']
        for key, value in values.items():
            if not math.isfinite(value):
                raise ValueError('Nonfinite pilot loss')
            totals[key] += value
    return {k: v/len(order) if k != 'updates' else v for k, v in totals.items()}


@torch.inference_mode()
def evaluate(model, entries, device, destination=None):
    model.eval()
    matrices, image_matrices, feature_error = {}, {}, {}
    for entry in entries:
        tensors = load_file(entry['path'])
        labels = tensors['labels'].to(device)
        views = [('clean', 'clean')] + [(f'weather{j}', f'{w["condition"]}/severity{w["severity"]}')
                    for j, w in enumerate(entry['weather'])]
        for view, key in views:
            features = read_features(tensors, view, device)
            logits, changed = model(features, return_features=True)
            prediction = F.interpolate(logits, labels.shape, mode='bilinear', align_corners=False).argmax(1)[0]
            matrix = confusion_matrix(prediction, labels).cpu()
            matrices[key] = matrices.get(key, torch.zeros_like(matrix)) + matrix
            image_matrices[f'{entry["image"]}/{key}'] = matrix.numpy()
            if view != 'clean':
                for s in model.stages:
                    target = tensors[f'clean.{s}'][None].to(device)
                    valid = F.interpolate((labels != 255)[None, None].float(), target.shape[-2:], mode='nearest')
                    weight = valid.sum()*target.shape[1]
                    error_key = key+f'/stage{s+1}'
                    value = feature_error.setdefault(error_key, [0., 0., 0.])
                    value[0] += float(((features[s]-target).square()*valid).sum())
                    value[1] += float(((changed[s]-target).square()*valid).sum())
                    value[2] += float(weight)
    for condition in ('night', 'rain', 'snow'):
        parts = [v for k, v in matrices.items() if k.startswith(condition+'/')]
        if parts:
            matrices[condition] = sum(parts, torch.zeros_like(parts[0]))
    parts = [v for k, v in matrices.items() if '/severity' in k]
    matrices['all_weather'] = sum(parts, torch.zeros_like(parts[0]))
    if destination is not None:
        import numpy as np
        np.savez_compressed(destination, **image_matrices)
    return dict(scope=SCOPE, scores={k: scores(v) for k, v in matrices.items()},
                feature_mse={k: dict(before=v[0]/v[2] if v[2] else None,
                                     after=v[1]/v[2] if v[2] else None)
                             for k, v in feature_error.items()})


def commit_epoch(model, optimizer, directory, epoch, record, plan_hash):
    """Immutable generations; commit JSON moves last, never a half-written pair."""
    folder = directory/f'epoch{epoch:03d}'
    folder.mkdir(exist_ok=True)
    weights, state = folder/'model.safetensors', folder/'optimizer.pt'
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(weights))
    torch.save(optimizer.state_dict(), state)
    write_json(folder/'record.json', record)
    seal = dict(epoch=epoch, plan_sha256=plan_hash,
                files={p.name: sha256_file(p) for p in (weights, state, folder/'record.json')})
    write_json(directory/'last.json', seal)


def restore_epoch(model, optimizer, directory, plan_hash, device):
    path = directory/'last.json'
    if not path.exists():
        return 0
    seal = json.loads(path.read_text())
    if seal['plan_sha256'] != plan_hash:
        raise ValueError('Pilot resume plan changed')
    folder = directory/f'epoch{seal["epoch"]:03d}'
    if any(sha256_file(folder/name) != digest for name, digest in seal['files'].items()):
        raise ValueError('Pilot checkpoint checksum mismatch')
    model.load_state_dict(load_file(str(folder/'model.safetensors'), device=str(device)), strict=True)
    # Own plain optimizer state only; no arbitrary code or NumPy RNG pickle.
    optimizer.load_state_dict(torch.load(folder/'optimizer.pt', map_location=device, weights_only=True))
    return seal['epoch']


def train_control(reference, bases, fit, holdout, out, arm, settings, plan_hash, device, deadline):
    directory = out/'controls'/arm
    directory.mkdir(parents=True, exist_ok=True)
    model = DecoderDriftPilot(reference.decode_head, reference.config.hidden_sizes, bases,
                             arm, settings['stages'], settings['seed']).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=settings['lr'], weight_decay=settings['weight_decay'])
    completed = restore_epoch(model, optimizer, directory, plan_hash, device)
    if not (directory/'initial.json').exists():
        import numpy as np
        digest = hashlib.sha256()
        for name, value in sorted(model.decoder.state_dict().items()):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes())
        write_json(directory/'initial.json', dict(decoder_sha256=digest.hexdigest(),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            cached_head_parameters=sum(p.numel() for p in model.parameters()),
            frozen_encoder_parameters=sum(p.numel() for p in reference.segformer.parameters()),
            total_parameters=sum(p.numel() for p in model.parameters()) +
                             sum(p.numel() for p in reference.segformer.parameters()),
            adapter_trainable_parameters=sum(p.numel() for p in model.adapters.parameters() if p.requires_grad),
            encoder_frozen=True, decoder_batchnorm_stats_frozen=True, decoder_dropout=False,
            scope=SCOPE, arm=arm, plan_sha256=plan_hash))
    durations = []
    for epoch in range(completed+1, settings['epochs']+1):
        # Stop only BETWEEN committed epochs; an individual epoch may overrun.
        if time.monotonic() + (max(durations) if durations else 0) >= deadline:
            return False
        started = time.monotonic()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        train = train_epoch(model, fit, optimizer, device, epoch, settings['seed'], settings['identity_weight'])
        record = dict(epoch=epoch, train=train, seconds=time.monotonic()-started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
        commit_epoch(model, optimizer, directory, epoch, record, plan_hash)
        durations.append(record['seconds'])
        print(f'[control] {arm} epoch {epoch}/{settings["epochs"]} objective={train["objective"]:.5f}', flush=True)
    report = evaluate(model, holdout, device, directory/'per_image_confusions.npz')
    report.update(arm=arm, completed_epochs=settings['epochs'], selection='fixed final epoch; no target selection',
                  plan_sha256=plan_hash)
    write_json(directory/'evaluation.json', report)
    return True


def comparison(out, settings, plan_hash):
    reports = {arm: json.loads((out/'controls'/arm/'evaluation.json').read_text())
               for arm in settings['arms'] if (out/'controls'/arm/'evaluation.json').exists()}
    if any(r['plan_sha256'] != plan_hash for r in reports.values()):
        raise ValueError('Cannot compare different pilot plans')
    initial = {a: json.loads((out/'controls'/a/'initial.json').read_text()) for a in reports}
    if (any(r['plan_sha256'] != plan_hash for r in initial.values()) or
            len({r['decoder_sha256'] for r in initial.values()}) > 1):
        raise ValueError('Unmatched decoder initialization or pilot plan')
    for group in (('random', 'shuffled', 'paired'), ('paired_global_gate', 'paired_gated')):
        counts = {initial[a]['trainable_parameters'] for a in group if a in initial}
        if len(counts) > 1:
            raise ValueError('Unmatched trainable parameter counts in '+str(group))
    rows = {a: {k: r['scores'][k]['miou'] for k in ('clean', 'all_weather')} for a, r in reports.items()}
    contrasts = [ ('aug', 'clean', 'K1 under equal view/update budget'),
                  ('film', 'aug', 'statistics FiLM'),
                  ('paired', 'random', 'paired basis vs random: same rank and trainable parameter count'),
                  ('paired', 'shuffled', 'correct scene pairing: same rank and trainable parameter count'),
                  ('free', 'random', 'learning basis vs keeping identical random initialization fixed'),
                  ('paired', 'free', 'fixed drift basis vs learned basis: free has extra trainable basis parameters'),
                  ('paired_gated', 'paired', 'spatial gate: includes gate parameter overhead'),
                  ('paired_gated', 'paired_global_gate', 'spatial vs image-global gate: same trainable parameter count') ]
    deltas = [dict(treatment=a, control=b, question=q,
                   delta_pp={k: 100*(rows[a][k]-rows[b][k]) for k in ('clean', 'all_weather')})
              for a, b, q in contrasts if a in rows and b in rows]
    result = dict(protocol=PROTOCOL, scope=SCOPE, plan_sha256=plan_hash, seed=settings['seed'],
                  complete=len(reports)==len(settings['arms']), completed_arms=list(reports),
                  missing_arms=[a for a in settings['arms'] if a not in reports], miou=rows, contrasts=deltas,
                  control_audit=dict(common_decoder_initialization=True, equal_budget_groups_verified=True,
                                     parameters={a: {k: v for k, v in r.items() if 'parameters' in k}
                                                 for a, r in initial.items()}),
                  interpretation='One source pilot seed is exploratory; no significance or real-weather claim')
    write_json(out/'comparison.json', result)
    return result


def plot_reports(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    diagnosis = json.loads((out/'diagnosis.json').read_text())
    records = diagnosis['holdout']
    keys = list(records)
    fig, ax = plt.subplots(figsize=(12, 5))
    for kind in ('paired', 'shuffled', 'random', 'clean_pca'):
        ax.plot(range(len(keys)), [records[k]['captured_energy'][kind] for k in keys], marker='.', label=kind)
    ax.set(xticks=range(len(keys)), xticklabels=keys, ylabel='Held-group drift energy captured',
           title='Source-only basis diagnostic (not segmentation quality)', ylim=(0, 1.02))
    ax.tick_params(axis='x', labelrotation=85, labelsize=7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'basis_transfer.png', dpi=150)
    plt.close(fig)
    if (out/'comparison.json').exists():
        result = json.loads((out/'comparison.json').read_text())
        names = list(result['miou'])
        if names:
            fig, ax = plt.subplots(figsize=(11, 4))
            for offset, key in [(-.18, 'clean'), (.18, 'all_weather')]:
                ax.bar([i+offset for i in range(len(names))],
                       [100*result['miou'][a][key] for a in names], width=.36, label=key)
            ax.set(xticks=range(len(names)), xticklabels=names, ylabel='mIoU (%)',
                   title='Fixed-horizon source pilot; no ACDC evaluation')
            plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=9)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out/'control_comparison.png', dpi=150)
            plt.close(fig)


def export_review(out):
    """Small report ZIP, no RGB/masks/cache, optimizer state or model weights."""
    destination = out/'weather_drift_review.zip'
    temporary = out/'weather_drift_review.partial.zip'
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            relative = path.relative_to(out)
            if not path.is_file() or relative.parts[0] in ('cache', 'reference'):
                continue
            if path.suffix not in ('.json', '.png', '.csv', '.npz') or path.name == 'optimizer.pt':
                continue
            archive.write(path, relative.as_posix())
    temporary.replace(destination)
    return destination


def run(args):
    if (min(args.fit_scenes, args.holdout_scenes, args.rank, args.pixels, args.epochs) < 1
            or args.fit_scenes < 2 or args.lr <= 0 or args.identity_weight < 0
            or args.weight_decay < 0 or not 0 < args.session_hours <= 10):
        raise ValueError('Invalid pilot settings')
    if (not args.arms or len(set(args.arms)) != len(args.arms)
            or any(a not in ARMS for a in args.arms) or min(args.size) < 32):
        raise ValueError('Invalid arms or image size')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    started = time.monotonic()
    deadline = started + args.session_hours*3600
    rows = read_source(args.manifest)
    reference, identity = load_reference(args.reference, out/'reference')
    if sorted(Path(r['image']).name for r in rows) != identity['source_train_images']:
        raise ValueError('Pilot source image manifest differs from the reference Cityscapes training set')
    fit_rows, held_rows = split_scenes(rows, args.fit_scenes, args.holdout_scenes, args.seed)
    settings = dict(seed=args.seed, fit_scenes=args.fit_scenes, holdout_scenes=args.holdout_scenes,
                    rank=args.rank, stages=list(args.stages), pixels=args.pixels, size=list(args.size),
                    conditions=list(args.conditions), severities=list(args.severities), arms=list(args.arms),
                    epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay, identity_weight=args.identity_weight)
    channels = reference.config.hidden_sizes
    if any(s not in range(4) for s in args.stages) or not args.stages or len(set(args.stages)) != len(args.stages):
        raise ValueError('Distinct stage indices must be in 0..3')
    if args.rank > min(channels[s] for s in args.stages):
        raise ValueError('Rank exceeds selected stage channels')
    # Every plan field is stable across diagnose -> controls and interruption.
    plan = dict(protocol=PROTOCOL, scope=SCOPE, settings=settings, reference=identity,
                fit=dataset_identity(fit_rows), holdout=dataset_identity(held_rows),
                source_hashes=source_snapshot(out), target_data_access='none',
                adapter_location='decoder skips only; encoder feature coordinates fixed',
                cache_precision='float32', decoder_policy='train weights; freeze BN buffers and dropout')
    plan_path = out/'pilot_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError('Pilot plan changed; use a new workspace, preserve old results')
    else:
        write_json(plan_path, plan)
    plan_hash = sha256_file(plan_path)
    reference = reference.to(device)
    report_status = 'failed_preserve_outputs'
    try:
        datasets = [PairedWeatherScenes(r, args.size, args.conditions, args.severities, args.seed)
                    for r in (fit_rows, held_rows)]
        entries = [cache_scenes(reference, dataset, out/'cache'/name, device, plan_hash)
                   for name, dataset in zip(('fit', 'holdout'), datasets)]
        fit, held = entries
        write_json(out/'cache_index.json', dict(plan_sha256=plan_hash, fit=fit, holdout=held))
        bases, fitted = estimate_bases(fit, channels, args.stages, args.rank, args.pixels, args.seed)
        save_file(bases, str(out/'bases.safetensors'))
        diagnosis = dict(protocol=PROTOCOL, scope=SCOPE, plan_sha256=plan_hash, fit=fitted,
            holdout=diagnose_holdout(held, bases, channels, args.stages, args.pixels, args.seed),
            caveat='Captured feature energy is not semantic quality; paired basis may encode generator artifacts')
        write_json(out/'diagnosis.json', diagnosis)
        plot_reports(out)
        report_status = 'diagnosis_complete'
        if args.phase == 'controls':
            for arm in args.arms:
                if not train_control(reference, bases, fit, held, out, arm, settings, plan_hash, device, deadline):
                    report_status = 'session_checkpoint_ready'
                    break
            else:
                report_status = 'controls_complete'
            comparison(out, settings, plan_hash)
            plot_reports(out)
    finally:
        write_json(out/'status.json', dict(protocol=PROTOCOL, status=report_status, device=str(device),
                   elapsed_seconds=time.monotonic()-started, plan_sha256=plan_hash, scope=SCOPE))
        print('Review ZIP:', export_review(out), flush=True)
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True, help='Completed K2 plain-B0 source result ZIP/directory')
    p.add_argument('--manifest', required=True, help='Remounted Cityscapes train2975 trainId CSV')
    p.add_argument('--out', required=True)
    p.add_argument('--phase', choices=('diagnose', 'controls'), default='diagnose')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fit-scenes', type=int, default=64)
    p.add_argument('--holdout-scenes', type=int, default=32)
    p.add_argument('--size', type=int, nargs=2, default=[256, 512])
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--stages', type=int, nargs='+', default=[0, 1], help='Zero-based stage indices')
    p.add_argument('--pixels', type=int, default=512, help='Maximum sampled feature pixels per view/stage')
    p.add_argument('--conditions', nargs='+', default=['night', 'rain', 'snow'])
    p.add_argument('--severities', type=int, nargs='+', default=[1, 3, 5])
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--epochs', type=int, default=3, help='Fixed pilot horizon, never quality training claims')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--identity-weight', type=float, default=.01)
    p.add_argument('--session-hours', type=float, default=8.)
    p.add_argument('--cpu-threads', type=int, default=2)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
