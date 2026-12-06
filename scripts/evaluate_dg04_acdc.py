"""Score an audited DG follow-up checkpoint against the saved DG-v2 baseline."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np

from scripts.evaluate_dg_v2 import CANVAS, WEATHER_COUNTS, attempt_dir, read_json, save_progress, verify_evaluation
from scripts.summarize_dg_v2_acdc import write_csv
from src.data.labels import CLASS_NAMES
from src.data.preparation import create_manifest, write_manifest
from src.utils.artifacts import sha256_file, write_json


BEST = 'jobs/style_bank/run/best'
ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'results/dg04_style_bank_seed42'
ARMS = {'dg04': 'style_bank', 'dg05': 'targeted_crop', 'dg09': 'ce_dice'}
AUDITS = {'dg04': EVIDENCE / 'verification.json',
          'dg05': ROOT / 'results/dg05_targeted_crop_seed42/verification.json',
          'dg09': ROOT / 'results/dg09_ce_dice_seed42/verification.json'}
BASELINE_CLASS_CSV = ROOT / 'results/dg04_acdc_seed42/per_class.csv'
WEIGHTED_CE_REFERENCE = AUDITS['dg09'].with_name('weighted_ce_reference.json')
WITH_CLASS_RATES = ('dg05', 'dg09')


def manifest_identity(rows):
    ids = [[row['domain'], row['split'], *['/'.join(Path(row[key]).parts[-4:]) for key in ('image', 'mask')]]
           for row in rows]
    return sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def stage_checkpoint(source, destination, audit, *, best_path=BEST):
    checksums = {'config.json': audit['best_config_sha256'], 'model.safetensors': audit['best_weights_sha256']}
    with ExitStack() as stack:
        if source.is_file():
            bundle = stack.enter_context(ZipFile(source))

            def open_member(name):
                return bundle.open(f'{best_path}/{name}')
        else:
            best = source / best_path if (source / best_path).is_dir() else source

            def open_member(name):
                return (best / name).open('rb')

        with open_member('checkpoint.json') as handle:
            metadata = json.load(handle)
        if metadata['epoch'] != audit['best_epoch'] or any(metadata['files'].get(name) != h for name, h in checksums.items()):
            raise ValueError(f'Expected the audited best checkpoint at epoch {audit["best_epoch"]}')
        destination.mkdir(parents=True, exist_ok=True)
        for name, expected in checksums.items():
            target = destination / name
            if not target.is_file() or sha256_file(target) != expected:
                with open_member(name) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
            if sha256_file(target) != expected:
                raise ValueError(f'Checkpoint hash mismatch: {name}')
    return {'epoch': metadata['epoch'], 'checksums': checksums}


def prepare(acdc, source, out, *, ticket='dg04'):
    reference = read_json(EVIDENCE / 'acdc_baseline_reference.json')
    rows = create_manifest(acdc / 'rgb_anon_trainvaltest', 'acdc', 'val', acdc / 'gt_trainval')
    if Counter(row['domain'] for row in rows) != WEATHER_COUNTS or manifest_identity(rows) != reference['pair_ids_sha256']:
        raise ValueError('ACDC validation pairs differ from the verified baseline')
    manifest = out / 'acdc-val.csv'
    write_manifest(rows, manifest)
    arm = ARMS[ticket]
    candidate = stage_checkpoint(source, out / 'checkpoint', read_json(AUDITS[ticket]), best_path=f'jobs/{arm}/run/best')
    plan = {'scope': 'official-acdc-val', 'counts': WEATHER_COUNTS, 'candidates': {arm: candidate},
            'manifest_sha256': sha256_file(manifest), 'pair_ids_sha256': reference['pair_ids_sha256'],
            'baseline_weights_sha256': reference['weights_sha256'], 'baseline_metrics_sha256': reference['metrics_sha256'],
            'device': 'cuda', 'image_size': list(CANVAS), 'tta': False, 'dtype': 'float32'}
    if ticket == 'dg09':
        weighted = read_json(WEIGHTED_CE_REFERENCE)
        if weighted['baseline_metrics_sha256'] != reference['metrics_sha256']:
            raise ValueError('Weighted CE reference belongs to a different comparison cohort')
        plan['weighted_ce_metrics_sha256'] = weighted['metrics_sha256']
        plan['weighted_ce_weights_sha256'] = weighted['weights_sha256']
    write_json(out / 'evaluation-plan.json', plan)
    return rows, reference, plan


def summarize(rows, reference, result, report, destination, *, ticket='dg04'):
    import torch
    from src.evaluation.metrics import scores

    ground_truth = sha256()
    matrices = {key: np.zeros((19, 19), dtype=np.int64) for key in WEATHER_COUNTS}
    for index, row in enumerate(rows):
        matrix = np.load(result / 'confusions' / f'{index:04d}.npy', allow_pickle=False)
        matrices[row['domain']] += matrix
        ground_truth.update(matrix.sum(axis=1).astype('<i8').tobytes())
    if ground_truth.hexdigest() != reference['gt_histograms_sha256']:
        raise ValueError('ACDC label counts differ from the verified baseline')

    control_classes = {}
    if ticket in WITH_CLASS_RATES:
        with BASELINE_CLASS_CSV.open(encoding='utf-8', newline='') as handle:
            control_classes = {(row['condition'], row['label']): row for row in csv.DictReader(handle)}
    weighted = read_json(WEIGHTED_CE_REFERENCE)['scores'] if ticket == 'dg09' else None

    overall, classes = [], []
    for domain, matrix in {'all': sum(matrices.values()), **matrices}.items():
        measured = scores(torch.from_numpy(matrix))
        reported = report if domain == 'all' else report['by_domain'][domain]
        control = reference['scores'][domain]
        for key in ('miou', 'per_class_iou'):
            if measured[key] != reported[key]:
                raise ValueError(f'Confusion scores disagree for {domain}: {key}')
        summary = {'condition': domain, 'baseline': control['miou'], ticket: measured['miou'],
                   'delta_pp': 100 * (measured['miou'] - control['miou'])}
        if weighted is not None:
            weight_score = weighted[domain]['miou']
            summary.update(weighted_ce=weight_score, delta_vs_weighted_ce_pp=100 * (measured['miou'] - weight_score))
        overall.append(summary)
        for index, (name, old, new) in enumerate(zip(CLASS_NAMES, control['per_class_iou'], measured['per_class_iou'])):
            row = {'condition': domain, 'class': name, 'baseline': old, ticket: new,
                   'delta_pp': 100 * (new - old) if old is not None and new is not None else None}
            if control_classes:
                baseline = control_classes[domain, name]
                true_pixels = int(matrix[index, :].sum())
                if true_pixels != int(baseline['ground_truth_pixels']):
                    raise ValueError(f'Class label counts differ from the baseline: {domain}/{name}')
                predicted_pixels = int(matrix[:, index].sum())
                correct = int(matrix[index, index])
                row.update({'baseline_recall': baseline['baseline_recall'], f'{ticket}_recall': correct / true_pixels if true_pixels else None,
                            'baseline_precision': baseline['baseline_precision'], f'{ticket}_precision': correct / predicted_pixels if predicted_pixels else None,
                            'ground_truth_pixels': true_pixels})
            if weighted is not None:
                other = weighted[domain]['classes'][name]
                if other['ground_truth_pixels'] != row['ground_truth_pixels']:
                    raise ValueError(f'Class label counts differ from Weighted CE: {domain}/{name}')
                iou = other['iou']
                row.update(weighted_ce=iou, weighted_ce_recall=other['recall'], weighted_ce_precision=other['precision'],
                           delta_vs_weighted_ce_pp=100 * (new - iou) if new is not None and iou is not None else None)
            classes.append(row)

    destination.mkdir(exist_ok=True)
    write_csv(destination / 'summary.csv', overall)
    write_csv(destination / 'per_class.csv', classes)


def run(args):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('Choose a GPU accelerator')
    arm = ARMS[args.ticket]
    rows, reference, plan = prepare(args.acdc, args.checkpoint, args.work, ticket=args.ticket)
    candidate = plan['candidates'][arm]
    print(f'INPUT CHECK PASS: epoch {candidate["epoch"]}, 406 matching ACDC validation pairs', flush=True)
    if args.prepare_only:
        return
    torch.set_num_threads(4)
    from src.evaluation.runner import evaluate

    root = args.work
    result = root / 'evaluations' / arm
    result.parent.mkdir(exist_ok=True)
    if not result.exists():
        attempt = attempt_dir(root, arm)
        evaluate(root / 'checkpoint', 'segformer', root / 'acdc-val.csv', attempt, canvas=CANVAS,
                 device='cuda', expected_counts=WEATHER_COUNTS, expected_split='val')
        verify_evaluation(attempt, candidate, plan['manifest_sha256'], 'cuda')
        attempt.rename(result)
    report = verify_evaluation(result, candidate, plan['manifest_sha256'], 'cuda')
    tables = root / 'report'
    summarize(rows, reference, result, report, tables, ticket=args.ticket)
    write_json(tables / 'verification.json', {**plan, 'status': 'COMPLETE', 'gt_histograms_verified': len(rows),
                                             'metrics_sha256': sha256_file(result / 'metrics.json')})
    save_progress(root, args.output, (arm,), report_dir=tables)
    print('COMPLETE:', args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('acdc', 'checkpoint', 'work', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--ticket', choices=tuple(ARMS), default='dg04')
    parser.add_argument('--prepare-only', action='store_true')
    run(parser.parse_args())
