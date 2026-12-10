"""Score the four audited SegFormer-B2 DG v2 checkpoints on official ACDC val."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile

from src.data.preparation import create_manifest, write_manifest
from src.utils.artifacts import sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'results/dg_v2_seed42/verification.json'
WEATHER_COUNTS = {'fog': 100, 'night': 106, 'rain': 100, 'snow': 100}
CANVAS = (512, 1024)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stage_checkpoints(inputs, out, audit):
    """Copy only the audited inference files from ZIPs or extracted suites."""
    candidates = {}
    for group, source in inputs.items():
        expected = audit['archives'][group]
        with ExitStack() as stack:
            if source.is_dir():
                def open_member(name):
                    return (source / name).open('rb')
            else:
                if source.stat().st_size != expected['bytes'] or sha256_file(source) != expected['sha256']:
                    raise ValueError(f'ZIP differs from the audited training result: {source}')
                open_member = stack.enter_context(ZipFile(source)).open
            for arm, run in audit['runs'].items():
                if run['group'] != group:
                    continue
                prefix = f'jobs/{arm}/run/best/'
                with open_member(prefix + 'checkpoint.json') as handle:
                    metadata = json.load(handle)
                files = {'config.json': audit['best_config_sha256'], 'model.safetensors': run['best_weights_sha256']}
                if metadata['epoch'] != run['best_epoch'] or any(metadata['files'][name] != digest for name, digest in files.items()):
                    raise ValueError(f'Unexpected best checkpoint for {arm}')
                checkpoint = out / 'checkpoints' / arm
                checkpoint.mkdir(parents=True, exist_ok=True)
                for name, digest in files.items():
                    path = checkpoint / name
                    if not path.is_file() or sha256_file(path) != digest:
                        with open_member(prefix + name) as src, path.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
                    if sha256_file(path) != digest:
                        raise ValueError(f'Checkpoint member differs from the audit: {arm}/{name}')
                candidates[arm] = {'epoch': run['best_epoch'], 'checksums': files}
        print(f'Checkpoint verification passed for {group}: {source.name}', flush=True)
    if set(candidates) != set(audit['runs']):
        raise ValueError('Expected all four audited runs')
    return candidates


def verify_evaluation(path, candidate, manifest_sha, device, *, canvas=CANVAS, expected_counts=WEATHER_COUNTS,
                      family='segformer'):
    state = read_json(path / 'run-state.json')
    metrics = path / 'metrics.json'
    expected = {
        'status': 'complete', 'family': family, 'manifest_sha256': manifest_sha,
        'checkpoint_sha256': candidate['checksums']['model.safetensors'],
        'config_sha256': candidate['checksums']['config.json'], 'n_images': sum(expected_counts.values()),
        'image_size': list(canvas), 'tta': False, 'dtype': 'float32', 'device': device,
    }
    if any(state.get(key) != value for key, value in expected.items()) or sha256_file(metrics) != state['metrics_sha256']:
        raise ValueError(f'Evaluation provenance mismatch: {path}')
    report = read_json(metrics)
    if {domain: values['n_images'] for domain, values in report['by_domain'].items()} != expected_counts:
        raise ValueError(f'Wrong evaluation domain counts: {path}')
    if len(report['per_class_iou']) != 19 or len(state['cache_sha256']) != expected['n_images']:
        raise ValueError(f'Incomplete evaluation metrics or confusion matrices: {path}')
    recorded = {name.replace('\\', '/'): digest for name, digest in state['cache_sha256'].items()}
    for index in range(expected['n_images']):
        cache = f'confusions/{index:04d}.npy'
        if sha256_file(path / cache) != recorded.get(cache):
            raise ValueError(f'Evaluation confusion matrix integrity error: {path / cache}')
    return report


def prepare(inputs, acdc_root, out, device):
    audit = read_json(AUDIT)
    rows = create_manifest(acdc_root / 'rgb_anon_trainvaltest', 'acdc', 'val', acdc_root / 'gt_trainval')
    if Counter(row['domain'] for row in rows) != WEATHER_COUNTS:
        raise ValueError('Expected the 406 pairs of official ACDC val')
    print(f'ACDC validation: {WEATHER_COUNTS}', flush=True)
    manifest = out / 'acdc-val.csv'
    if manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as handle:
            if list(csv.DictReader(handle)) != rows:
                raise ValueError('ACDC manifest changed. Use a new output directory.')
    else:
        write_manifest(rows, manifest)
    candidates = stage_checkpoints(inputs, out, audit)
    plan = {
        'protocol': audit['protocol'], 'seed': audit['seed'], 'scope': 'official-acdc-val',
        'counts': WEATHER_COUNTS, 'candidates': candidates, 'manifest_sha256': sha256_file(manifest),
        'device': device, 'image_size': list(CANVAS), 'tta': False, 'dtype': 'float32',
    }
    plan_path = out / 'evaluation-plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Evaluation plan changed. Use a new output directory.')
    write_json(plan_path, plan)
    return plan


def save_progress(out, path, complete_arms, report_dir=None):
    """Publish a ZIP atomically after each verified arm, without inference weights."""
    temporary = path.with_suffix('.partial.zip')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as bundle:
        for name in ('evaluation-plan.json', 'acdc-val.csv'):
            bundle.write(out / name, name)
        for arm in complete_arms:
            for file in sorted((out / 'evaluations' / arm).rglob('*')):
                if file.is_file():
                    bundle.write(file, file.relative_to(out).as_posix())
        if report_dir is not None:
            for file in sorted(report_dir.iterdir()):
                if file.is_file():
                    bundle.write(file, f'report/{file.name}')
    temporary.replace(path)


def attempt_dir(out, arm):
    attempts = out / 'attempts'
    attempts.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix=f'{arm}-', dir=attempts)) / arm


def restore_progress(out, path, plan):
    """Restore previously verified arms from a progress or final evaluation ZIP."""
    with ZipFile(path) as bundle:
        if (json.loads(bundle.read('evaluation-plan.json')) != plan or
                bundle.read('acdc-val.csv') != (out / 'acdc-val.csv').read_bytes()):
            raise ValueError('Resume ZIP belongs to a different evaluation plan or ACDC manifest')
        names = set(bundle.namelist())
        for arm, candidate in plan['candidates'].items():
            prefix = f'evaluations/{arm}/'
            destination = out / prefix
            if prefix + 'run-state.json' not in names or destination.exists():
                continue
            files = ['run-state.json', 'metrics.json', 'manifest.csv']
            files += [f'confusions/{i:04d}.npy' for i in range(sum(WEATHER_COUNTS.values()))]
            files += [f'panels/{weather}.png' for weather in WEATHER_COUNTS if prefix + f'panels/{weather}.png' in names]
            work = attempt_dir(out, arm)
            for name in files:
                file = work / name
                file.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(prefix + name) as source, file.open('wb') as target:
                    shutil.copyfileobj(source, target)
            verify_evaluation(work, candidate, plan['manifest_sha256'], plan['device'])
            work.rename(destination)
            print(f'Restored: {arm}', flush=True)


def run_evaluation(out, device, threads, progress_zip=None, resume_input=None):
    from src.evaluation.runner import evaluate
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available in this runtime')
    plan = read_json(out / 'evaluation-plan.json')
    manifest = out / 'acdc-val.csv'
    manifest_sha = sha256_file(manifest)
    if plan['device'] != device or plan['manifest_sha256'] != manifest_sha:
        raise ValueError('Prepared device or ACDC manifest changed')
    evaluations = out / 'evaluations'
    evaluations.mkdir(exist_ok=True)
    if resume_input is not None:
        restore_progress(out, resume_input, plan)

    reports = {}
    for arm, candidate in plan['candidates'].items():
        if (evaluations / arm).exists():
            reports[arm] = verify_evaluation(evaluations / arm, candidate, manifest_sha, device)

    for index, (arm, candidate) in enumerate(plan['candidates'].items(), start=1):
        destination = evaluations / arm
        if arm in reports:
            print(f'[{index}/4] {arm}: verified existing results', flush=True)
        else:
            checkpoint = out / 'checkpoints' / arm
            if any(sha256_file(checkpoint / name) != digest for name, digest in candidate['checksums'].items()):
                raise ValueError(f'Prepared checkpoint changed: {arm}')
            work = attempt_dir(out, arm)
            print(f'[{index}/4] {arm} — best epoch {candidate["epoch"]}', flush=True)
            evaluate(checkpoint, 'segformer', manifest, work, canvas=CANVAS, device=device,
                     expected_counts=WEATHER_COUNTS, expected_split='val')
            reports[arm] = verify_evaluation(work, candidate, manifest_sha, device)
            work.rename(destination)
        report = reports[arm]
        print(f'{arm}: mIoU {report["miou"]:.2%}, {report["evaluation_seconds"]:.1f} s', flush=True)
        if progress_zip is not None:
            save_progress(out, progress_zip, reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-input', '--baseline-zip', type=Path)
    parser.add_argument('--weather-input', '--weather-zip', type=Path)
    parser.add_argument('--acdc-root', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--phase', choices=('all', 'prepare', 'run'), default='all')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--progress-zip', type=Path)
    parser.add_argument('--resume-input', type=Path)
    args = parser.parse_args()

    if args.phase in ('all', 'prepare'):
        if any(path is None for path in (args.baseline_input, args.weather_input, args.acdc_root)):
            parser.error('Preparation requires both checkpoint Inputs and the ACDC root')
        inputs = {'baseline_weights': args.baseline_input, 'weather_weights': args.weather_input}
        prepare(inputs, args.acdc_root, args.out, args.device)
    if args.phase in ('all', 'run'):
        run_evaluation(args.out, args.device, args.threads, args.progress_zip, args.resume_input)


if __name__ == '__main__':
    main()
