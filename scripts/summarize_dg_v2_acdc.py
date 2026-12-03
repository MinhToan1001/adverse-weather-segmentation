"""Verify complete ACDC evaluations and export comparable DG v2 results."""

import argparse
import csv
import math
from pathlib import Path

from scripts.evaluate_dg_v2 import read_json, verify_evaluation, WEATHER_COUNTS
from src.data.labels import CLASS_NAMES
from src.utils.artifacts import sha256_file, write_json


LABELS = {
    'baseline': 'Baseline', 'class_weights': 'Trọng số lớp',
    'weather_aug': 'Tăng cường thời tiết', 'weather_aug_class_weights': 'Thời tiết + trọng số lớp',
}
CONDITIONS = ('all', *WEATHER_COUNTS)
CONTRASTS = (
    ('weather_aug', 'baseline'), ('class_weights', 'baseline'),
    ('weather_aug_class_weights', 'weather_aug'), ('weather_aug_class_weights', 'class_weights'),
)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    positions = np.arange(len(CONDITIONS))
    colors = ['#627485', '#977028', '#237669', '#69549a']
    for index, ((arm, scores), color) in enumerate(zip(summary.items(), colors)):
        ax.bar(positions + (index - 1.5) * 0.19, [100 * scores[key] for key in CONDITIONS],
               width=0.18, color=color, label=LABELS[arm])
    ax.set_xticks(positions, ['Toàn tập', 'Sương mù', 'Đêm', 'Mưa', 'Tuyết'])
    ax.set_ylabel('mIoU (%)')
    ax.set_title('SegFormer-B2 DG v2 · ACDC validation (406 ảnh)')
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.22)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def summarize(root, out):
    import numpy as np
    import torch
    from src.evaluation.metrics import scores

    plan = read_json(root / 'evaluation-plan.json')
    manifest = root / 'acdc-val.csv'
    if sha256_file(manifest) != plan['manifest_sha256'] or plan['counts'] != WEATHER_COUNTS:
        raise ValueError('Evaluation differs from the official ACDC val plan')
    with manifest.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))

    table, classes, checksums = {}, [], {}
    for arm in LABELS:
        path = root / 'evaluations' / arm
        candidate = plan['candidates'][arm]
        report = verify_evaluation(path, candidate, plan['manifest_sha256'], plan['device'])
        table[arm] = {'arm': arm, 'best_epoch': candidate['epoch'], 'n_images': len(rows),
                      'evaluation_seconds': report['evaluation_seconds']}
        domain_confusion = {domain: np.zeros((19, 19), dtype=np.int64) for domain in WEATHER_COUNTS}
        for index, row in enumerate(rows):
            matrix = np.load(path / 'confusions' / f'{index:04d}.npy', allow_pickle=False)
            domain_confusion[row['domain']] += matrix
        all_confusions = {'all': sum(domain_confusion.values()), **domain_confusion}
        for scope, confusion in all_confusions.items():
            recomputed = scores(torch.from_numpy(confusion))
            recorded = report if scope == 'all' else report['by_domain'][scope]
            if not math.isclose(recomputed['miou'], recorded['miou'], rel_tol=0, abs_tol=1e-12) or recomputed['per_class_iou'] != recorded['per_class_iou']:
                raise ValueError(f'Confusion matrices disagree with reported metrics: {arm}/{scope}')
            table[arm][scope] = recomputed['miou']
            for class_id, (name, iou) in enumerate(zip(CLASS_NAMES, recomputed['per_class_iou'])):
                classes.append({'arm': arm, 'weather': scope, 'class_id': class_id, 'class': name, 'iou': iou,
                                'ground_truth_pixels': int(confusion[class_id, :].sum())})
        checksums[arm] = sha256_file(path / 'metrics.json')
        print(f'{arm}: {table[arm]["all"]:.2%}', flush=True)

    contrasts = [{'treatment': treatment, 'control': control,
                  **{f'{scope}_pp': 100 * (table[treatment][scope] - table[control][scope]) for scope in CONDITIONS}}
                 for treatment, control in CONTRASTS]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'summary.csv', list(table.values()))
    write_csv(out / 'per_class.csv', classes)
    write_csv(out / 'strategy_deltas.csv', contrasts)
    plot(table, out / 'comparison.png')
    write_json(out / 'verification.json', {**plan, 'status': 'COMPLETE', 'evaluations': len(table),
               'confusion_matrices_verified': sum(WEATHER_COUNTS.values()) * len(table), 'metrics_sha256': checksums})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
