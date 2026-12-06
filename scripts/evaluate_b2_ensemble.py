"""Compare a fixed Paired Delta / CE + Dice ensemble on ACDC validation."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from scripts.evaluate_dg04_acdc import AUDITS, EVIDENCE, manifest_identity, stage_checkpoint
from scripts.evaluate_dg_v2 import CANVAS, WEATHER_COUNTS, attempt_dir, read_json, save_progress, verify_evaluation
from scripts.summarize_dg_v2_acdc import write_csv
from src.data.labels import CLASS_NAMES
from src.data.preparation import create_manifest, write_manifest
from src.utils.artifacts import sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
PAIRED_RUN = 'jobs/paired_delta/run'
DICE_RUN = 'jobs/ce_dice/run'
LOSS_COMPARISON = ROOT / 'results/dg09_acdc_seed42'
TARGETS = ('rider', 'motorcycle', 'bicycle')
SCOPES = ('all', *WEATHER_COUNTS)


@contextmanager
def members(path):
    if path.is_dir():
        yield lambda name: (path / name).read_bytes()
    else:
        with ZipFile(path) as bundle:
            yield bundle.read


def discover(hint, mount, run, expected_hash=None):
    root = Path(hint) if hint is not None else mount

    def matching(path):
        try:
            with members(path) as read:
                state = json.loads(read(f'{run}/best/checkpoint.json'))
            return state['epoch'] == 18 and (expected_hash is None or state['files']['model.safetensors'] == expected_hash)
        except (OSError, KeyError, BadZipFile, ValueError):
            return False

    if matching(root):
        return root
    if root.is_dir():
        folders = [p.parents[4] for p in root.rglob('checkpoint.json') if p.as_posix().endswith(f'{run}/best/checkpoint.json')]
        archives = [p for p in root.rglob('*.zip') if matching(p)]
        found = sorted(set(archives + [p for p in folders if matching(p)]))
        if len(found) == 1:
            return found[0]
        raise ValueError(f'Expected one input for {run}; found {found}. Set the input path explicitly.')
    raise ValueError(f'No matching checkpoint for {run} at {root}')


def paired_audit(source):
    """Bind the weights to a completed source-selected Paired Delta run."""
    with members(source) as read:
        plan = json.loads(read('suite_plan.json'))
        config = json.loads(read(f'{PAIRED_RUN}/config.json'))
        history = [json.loads(line) for line in read(f'{PAIRED_RUN}/history.jsonl').splitlines() if line.strip()]
        best = json.loads(read(f'{PAIRED_RUN}/best/checkpoint.json'))
        last = json.loads(read(f'{PAIRED_RUN}/last/checkpoint.json'))
    if (plan.get('protocol') != 'b2_style_groupdev_v1' or plan.get('target_data_access') != 'none'
            or plan.get('seed') != 42 or 'paired_delta' not in plan.get('arms', [])
            or config['model']['name'] != 'segformer_b2' or config.get('seed') != 42
            or config.get('loss') != {'name': 'ce'} or config['style_method']['name'] != 'paired_delta'
            or config['data']['image_size'] != list(CANVAS) or config['train']['epochs'] != 20
            or [row['epoch'] for row in history] != list(range(1, 21)) or any(row.get('qa') for row in history)):
        raise ValueError('Use Toàn’s completed Paired Delta seed 42 training output')
    selected = max(history, key=lambda row: row['selection_score'])['epoch']
    if selected != best['epoch'] or selected != last['best_epoch'] or last['epoch'] != 20 or selected != 18:
        raise ValueError('Paired Delta must have all 20 epochs with epoch 18 selected on Cityscapes')
    return {'best_epoch': selected, 'best_config_sha256': best['files']['config.json'],
            'best_weights_sha256': best['files']['model.safetensors']}


def prepare(acdc_root, paired, dice, work):
    ref = read_json(EVIDENCE / 'acdc_baseline_reference.json')
    rows = create_manifest(acdc_root / 'rgb_anon_trainvaltest', 'acdc', 'val', acdc_root / 'gt_trainval')
    if Counter(row['domain'] for row in rows) != WEATHER_COUNTS or manifest_identity(rows) != ref['pair_ids_sha256']:
        raise ValueError('ACDC validation pairs differ from the verified baseline')
    candidates = {'paired_delta': stage_checkpoint(paired, work/'checkpoints/paired_delta', paired_audit(paired),
                                                   best_path=f'{PAIRED_RUN}/best'),
                  'dice': stage_checkpoint(dice, work/'checkpoints/dice', read_json(AUDITS['dg09']),
                                           best_path=f'{DICE_RUN}/best')}
    if candidates['paired_delta']['checksums']['model.safetensors'] == candidates['dice']['checksums']['model.safetensors']:
        raise ValueError('Select two different checkpoints')
    manifest = work/'acdc-val.csv'
    write_manifest(rows, manifest)
    plan = {'scope': 'official-acdc-val', 'image_size': list(CANVAS), 'device': 'cuda', 'dtype': 'float32', 'tta': False,
            'mixture': {'paired_delta': 0.5, 'dice': 0.5}, 'counts': WEATHER_COUNTS, 'checkpoints': candidates,
            'manifest_sha256': sha256_file(manifest), 'pair_ids_sha256': ref['pair_ids_sha256'],
            'baseline_metrics_sha256': ref['metrics_sha256'], 'dice_comparison_sha256': sha256_file(LOSS_COMPARISON/'per_class.csv')}
    plan_path = work/'evaluation-plan.json'
    if plan_path.is_file() and read_json(plan_path) != plan:
        raise ValueError('Input identity changed; start a fresh evaluation session')
    write_json(plan_path, plan)
    return rows, ref, plan


def verify_run(path, plan, *, ensemble):
    report = verify_evaluation(path, plan['checkpoints']['paired_delta'], plan['manifest_sha256'], 'cuda')
    state = read_json(path/'run-state.json')
    expected = plan['checkpoints']['dice']['checksums']
    if ensemble:
        if (state.get('ensemble') != 'equal_native_probability_mean'
                or state.get('secondary_checkpoint_sha256') != expected['model.safetensors']
                or state.get('secondary_config_sha256') != expected['config.json']):
            raise ValueError('The saved ensemble used a different mixture or checkpoint')
    elif state.get('ensemble') is not None:
        raise ValueError('Expected a single-model Paired Delta result')
    return report


def pool(work, arm, rows, expected_hist):
    counts = {domain: np.zeros((19, 19), dtype=np.int64) for domain in WEATHER_COUNTS}
    hist = sha256()
    for index, row in enumerate(rows):
        path = work/'evaluations'/arm/'confusions'/f'{index:04d}.npy'
        matrix = np.load(path, allow_pickle=False)
        counts[row['domain']] += matrix
        hist.update(matrix.sum(axis=1).astype('<i8').tobytes())
    if hist.hexdigest() != expected_hist:
        raise ValueError(f'Labels used by {arm} differ from those used by the baseline')
    return {'all': sum(counts.values()), **counts}


def metrics_for_class(matrix, i, iou):
    true = int(matrix[i].sum())
    predicted = int(matrix[:, i].sum())
    correct = int(matrix[i, i])
    return (iou, correct / true if true else None, correct / predicted if predicted else None)


def gate(name, baseline, ensemble, *, positive=False):
    if baseline is None or ensemble is None:
        status, delta = 'unavailable', None
    else:
        delta = 100 * (ensemble - baseline)
        status = 'drop' if delta < -1e-10 else 'no_gain' if positive and delta <= 1e-10 else 'pass'
    return {'metric': name, 'baseline': baseline, 'ensemble': ensemble, 'delta_pp': delta, 'status': status}


def summarize(work, rows, ref, reports):
    import torch
    from src.evaluation.metrics import scores

    arms = ('paired_delta', 'ensemble')
    pools = {arm: pool(work, arm, rows, ref['gt_histograms_sha256']) for arm in arms}
    with (LOSS_COMPARISON/'summary.csv').open(encoding='utf-8', newline='') as handle:
        dice_summary = {row['condition']: float(row['dg09']) for row in csv.DictReader(handle)}
    with (LOSS_COMPARISON/'per_class.csv').open(encoding='utf-8', newline='') as handle:
        prior_classes = {(row['condition'], row['class']): row for row in csv.DictReader(handle)}

    summary, classes, gates = [], [], []
    for domain in SCOPES:
        measured = {arm: scores(torch.from_numpy(pools[arm][domain])) for arm in arms}
        for arm in arms:
            recorded = reports[arm] if domain == 'all' else reports[arm]['by_domain'][domain]
            if any(measured[arm][key] != recorded[key] for key in ('miou', 'per_class_iou')):
                raise ValueError(f'Metrics and confusion matrices disagree for {arm}/{domain}')
        baseline = ref['scores'][domain]['miou']
        mixed = measured['ensemble']['miou']
        paired_miou = measured['paired_delta']['miou']
        dice_miou = dice_summary[domain]
        summary.append(dict(condition=domain, baseline=baseline, paired_delta=paired_miou,
                            dice=dice_miou, ensemble=mixed, delta_pp=100*(mixed-baseline),
                            delta_vs_best_single_pp=100*(mixed-max(paired_miou, dice_miou))))
        gates.append(gate(f'{domain}:mIoU', baseline, mixed, positive=domain == 'all'))
        for i, label in enumerate(CLASS_NAMES):
            prior = prior_classes[domain, label]
            row = {'condition': domain, 'class': label, 'support_pixels': int(pools['ensemble'][domain][i].sum())}
            if row['support_pixels'] != int(prior['ground_truth_pixels']):
                raise ValueError(f'Class support differs from the audited comparison: {domain}/{label}')
            for method in ('baseline', 'dice'):
                key = 'baseline' if method == 'baseline' else 'dg09'
                for metric in ('iou', 'recall', 'precision'):
                    value = prior[key if metric == 'iou' else f'{key}_{metric}']
                    row[f'{method}_{metric}'] = float(value) if value else None
            for arm in arms:
                stats = metrics_for_class(pools[arm][domain], i, measured[arm]['per_class_iou'][i])
                row.update({f'{arm}_{key}': value for key, value in zip(('iou', 'recall', 'precision'), stats)})
            old, new = row['baseline_iou'], row['ensemble_iou']
            row['iou_delta_pp'] = 100*(new-old) if old is not None and new is not None else None
            classes.append(row)
            guard = ('iou', 'recall', 'precision') if domain == 'night' and label in TARGETS else ('iou',) if domain == 'all' else ()
            if row['support_pixels']:
                for metric in guard:
                    gates.append(gate(f'{domain}:{label}:{metric}', row[f'baseline_{metric}'], row[f'ensemble_{metric}']))

    destination = work/'report'
    destination.mkdir(exist_ok=True)
    for name, records in [('summary.csv', summary), ('per_class.csv', classes), ('quality_gates.csv', gates)]:
        write_csv(destination/name, records)
    timing = [{'method': arm, 'evaluation_seconds': reports[arm]['evaluation_seconds'],
               'ms_per_image': 1000*reports[arm]['evaluation_seconds']/len(rows),
               'peak_allocated_mib': reports[arm]['peak_allocated_bytes']/2**20} for arm in arms]
    write_csv(destination/'timing.csv', timing)
    return Counter(row['status'] for row in gates)


def run(args):
    import torch
    from src.evaluation.runner import evaluate

    if not torch.cuda.is_available():
        raise RuntimeError('Chọn GPU T4 x2 trong Accelerator của phiên Kaggle')
    torch.set_num_threads(4)
    root = args.acdc or args.input_root
    candidates = {root, *(p.parent for p in root.rglob('rgb_anon_trainvaltest'))}
    acdc = sorted(p for p in candidates if (p/'rgb_anon_trainvaltest/rgb_anon').is_dir() and (p/'gt_trainval/gt').is_dir())
    if len(acdc) != 1:
        raise ValueError(f'Expected one ACDC dataset root, found {acdc}; set ACDC_ROOT explicitly')
    paired = discover(args.paired, args.input_root, PAIRED_RUN)
    dice = discover(args.dice, args.input_root, DICE_RUN, read_json(AUDITS['dg09'])['best_weights_sha256'])
    print('Paired Delta:', paired, '\nCE + Dice:', dice, '\nACDC:', acdc[0], flush=True)
    work = args.work
    rows, ref, plan = prepare(acdc[0], paired, dice, work)
    print('INPUT CHECK PASS: two epoch 18 checkpoints, 406 verified ACDC pairs, fixed 50/50', flush=True)
    if args.prepare_only:
        return

    reports = {}
    (work/'evaluations').mkdir(exist_ok=True)
    for arm in ('paired_delta', 'ensemble'):
        destination = work/'evaluations'/arm
        ensemble = arm == 'ensemble'
        if not destination.exists():
            attempt = attempt_dir(work, arm)
            print(f'EVALUATING {arm}', flush=True)
            evaluate(work/'checkpoints/paired_delta', 'segformer', work/'acdc-val.csv', attempt,
                     canvas=CANVAS, device='cuda', expected_counts=WEATHER_COUNTS, expected_split='val', warmup_samples=4,
                     secondary_checkpoint=work/'checkpoints/dice' if ensemble else None)
            verify_run(attempt, plan, ensemble=ensemble)
            attempt.rename(destination)
        reports[arm] = verify_run(destination, plan, ensemble=ensemble)
        save_progress(work, args.output, reports)
    status = summarize(work, rows, ref, reports)
    write_json(work/'report/verification.json', {**plan, 'status': 'COMPLETE', 'quality_gates': dict(status),
        'all_measured_gates_pass': status['pass'] == sum(status.values()),
        'timing_scope': 'Same GPU; includes data I/O, evaluation, cache and panels; excludes warmup.'})
    save_progress(work, args.output, reports, report_dir=work/'report')
    print('COMPLETE:', args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('/kaggle/input'))
    for name in ('acdc', 'paired', 'dice'):
        parser.add_argument(f'--{name}', type=Path)
    for name in ('work', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    run(parser.parse_args())
