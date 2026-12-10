"""Verify a foundation-suite result ZIP and export small, committable result tables.

Reads the ZIP in place (no extraction), checks CRCs and every recorded hash, recomputes the
selection score of each dev pass, and checks that best/last checkpoints agree with the logs.

    python -m scripts.verify_foundation outputs/kaggle/foundation_dinov2_seed42.zip \
        --out results/foundation_dinov2_seed42
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load as load_safetensors

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.data.labels import CLASS_NAMES  # noqa: E402

CORRUPTIONS = ('low_light', 'noise', 'haze')
CONDITIONS = ('clean',) + CORRUPTIONS
FIT_IMAGES, DEV_IMAGES = 2380, 595


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selection(dev):
    return 0.5 * dev['clean']['miou'] + 0.5 * sum(dev[c]['miou'] for c in CORRUPTIONS) / len(CORRUPTIONS)


class Archive:
    def __init__(self, path):
        import zipfile
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path)
        self.names = set(self.zip.namelist())

    def read(self, name):
        return self.zip.read(name)

    def json(self, name):
        return json.loads(self.read(name))

    def lines(self, name):
        return [json.loads(line) for line in self.read(name).decode().splitlines() if line.strip()]


def check(condition, message, failures):
    if not condition:
        failures.append(message)
    return condition


def verify_checkpoint(archive, folder, failures):
    meta = archive.json(f'{folder}/checkpoint.json')
    for name, digest in meta['files'].items():
        check(sha(archive.read(f'{folder}/{name}')) == digest, f'{folder}/{name} hash mismatch', failures)
    state = torch.load(io.BytesIO(archive.read(f'{folder}/training_state.pt')), map_location='cpu', weights_only=False)
    check(state['epoch'] == meta['epoch'] and state['best_epoch'] == meta['best_epoch']
          and state['global_step'] == meta['global_step'], f'{folder} state/meta disagree', failures)
    return meta, state, meta['files']['model.safetensors']


def verify_arm(archive, arm, init, failures):
    root = f'jobs/{arm}/run'
    history = archive.lines(f'{root}/history.jsonl')
    resources = archive.lines(f'{root}/resources.jsonl')
    epochs = [row['epoch'] for row in history]
    check(epochs == list(range(1, len(epochs) + 1)), f'{arm}: epochs not contiguous: {epochs}', failures)
    config = archive.json(f'{root}/config.json')
    planned = config['train']['epochs']
    check(len(history) == planned, f'{arm}: {len(history)}/{planned} epochs', failures)
    check(not any(row.get('qa') for row in history), f'{arm}: QA rows in history', failures)

    scored = []
    for row in history:
        if row['dev'] is None:
            check(row['selection_score'] is None, f'{arm} e{row["epoch"]}: score without dev', failures)
            continue
        recomputed = selection(row['dev'])
        check(math.isclose(recomputed, row['selection_score'], abs_tol=1e-12),
              f'{arm} e{row["epoch"]}: selection {row["selection_score"]} != {recomputed}', failures)
        for c in CONDITIONS:
            check(row['dev'][c]['n_images'] == DEV_IMAGES, f'{arm} e{row["epoch"]} {c}: n_images', failures)
        scored.append((recomputed, row['epoch']))
    every = config['train'].get('dev_eval_every', 1)
    expected_dev = sorted({e for e in range(every, planned + 1, every)} | {planned})
    check([e for _, e in scored] == expected_dev, f'{arm}: dev epochs {[e for _, e in scored]}', failures)
    best_score, best_epoch = max(scored, key=lambda item: (item[0], -item[1]))

    best_meta, best_state, best_hash = verify_checkpoint(archive, f'{root}/best', failures)
    last_meta, last_state, last_hash = verify_checkpoint(archive, f'{root}/last', failures)
    check(best_meta['epoch'] == best_epoch, f'{arm}: best checkpoint epoch {best_meta["epoch"]} != {best_epoch}', failures)
    check(math.isclose(best_state['best_miou'], best_score, abs_tol=1e-12), f'{arm}: best_miou mismatch', failures)
    check(last_meta['epoch'] == planned and last_meta['best_epoch'] == best_epoch, f'{arm}: last checkpoint', failures)
    check(last_meta['global_step'] == history[-1]['global_step'], f'{arm}: last global_step', failures)
    if best_epoch == planned:
        check(best_hash == last_hash, f'{arm}: best and last differ at the same epoch', failures)

    tensors = load_safetensors(archive.read(f'{root}/best/model.safetensors'))
    weights = {k: v for k, v in tensors.items() if not k.startswith('style_')}
    count = sum(v.numel() for v in weights.values())
    rein = sum(v.numel() for k, v in weights.items() if k.startswith('rein'))
    check(count == init['parameters']['trainable'], f'{arm}: trainable {count} != {init["parameters"]}', failures)
    check(rein == init['parameters']['rein'], f'{arm}: rein parameters {rein}', failures)
    check(any(k.startswith('backbone') for k in tensors) is False, f'{arm}: backbone weights in checkpoint', failures)
    check(init['target_data_access'] == 'none' and not init['qa'], f'{arm}: initialization flags', failures)

    best_row = history[best_epoch - 1]
    dev = {c: best_row['dev'][c]['miou'] for c in CONDITIONS}
    updates = sum(r['optimizer_updates'] for r in resources)
    return dict(
        arm=arm, status='VERIFIED_COMPLETE' if len(history) == planned else 'INCOMPLETE',
        epochs=len(history), best_epoch=best_epoch, best_selection_score=best_score, best_dev=dev,
        last_selection_score=scored[-1][0], dev_epochs=expected_dev,
        backbone=init['backbone'], backbone_revision=init['backbone_revision'],
        backbone_sha256=init['backbone_sha256'], parameters=init['parameters'],
        adapter=config['model']['adapter'], text_styles=config['model']['text_styles']['enabled'],
        initial_weights_sha256=sha(archive.read(f'{root}/initial/model.safetensors')),
        best_weights_sha256=best_hash, last_weights_sha256=last_hash,
        global_step=last_meta['global_step'], optimizer_updates=updates,
        recorded_epoch_hours=sum(r['epoch_seconds'] for r in resources) / 3600,
        recorded_train_hours=sum(r['train_seconds'] for r in resources) / 3600,
        peak_allocated_gib=max(r['peak_allocated_bytes'] for r in resources) / 2**30,
        loss_provenance=archive.json(f'{root}/loss_provenance.json'),
    ), history


def verify(zip_path):
    failures = []
    archive = Archive(zip_path)
    check(archive.zip.testzip() is None, 'CRC failure', failures)
    plan, status = archive.json('suite_plan.json'), archive.json('suite_status.json')
    check(status['status'] == 'suite_complete', f'status {status["status"]}', failures)
    check(plan['target_data_access'] == status['target_data_access'] == 'none', 'target data access', failures)

    source_ok = sum(check(sha(archive.read(f'source/{n}')) == h, f'source/{n} hash', failures)
                    for n, h in plan['source_hashes'].items())
    differs_from_repo = sorted(n for n, h in plan['source_hashes'].items()
                               if not (REPO/n).is_file() or sha((REPO/n).read_bytes()) != h)
    frozen_ok = sum(check(sha(archive.read(n)) == h, f'{n} frozen hash', failures) for n, h in plan['frozen_files'].items())

    def manifest(name):
        return list(csv.DictReader(io.StringIO(archive.read(name).decode())))
    fit, dev = manifest('data/fit.csv'), manifest('data/dev.csv')
    city = lambda row: Path(row['image']).parent.name  # noqa: E731
    check(len(fit) == FIT_IMAGES and len(dev) == DEV_IMAGES, f'manifest sizes {len(fit)}/{len(dev)}', failures)
    check(not ({city(r) for r in fit} & {city(r) for r in dev}), 'fit/dev share a city', failures)
    check(all(r['domain'] == 'cityscapes' for r in fit + dev), 'non-Cityscapes rows in manifests', failures)
    masks = sum(1 for n in archive.names if n.startswith('data/converted/') and n.endswith('.png'))

    runs, histories = {}, {}
    for arm in plan['arms']:
        init = archive.json(f'jobs/{arm}/run/initialization.json')
        runs[arm], histories[arm] = verify_arm(archive, arm, init, failures)
    pins = {(r['backbone_revision'], r['backbone_sha256']) for r in runs.values()}
    check(len(pins) == 1, 'arms use different backbone pins', failures)

    summary = {r['arm']: r for r in status['jobs']}
    for arm, run in runs.items():
        check(summary[arm]['best_epoch'] == run['best_epoch']
              and math.isclose(summary[arm]['selection_score'], run['best_selection_score'], abs_tol=1e-12),
              f'{arm}: suite_status disagrees', failures)

    data = archive.path.read_bytes()
    report = dict(
        protocol=plan['protocol'], group=plan['group'], seed=plan['seed'],
        status='ALL_RUNS_VERIFIED' if not failures else 'FAILED', failures=failures,
        archive=dict(file=archive.path.name, bytes=len(data), sha256=sha(data), entries=len(archive.names),
                     crc_verified=True, source_files_verified=source_ok, frozen_files_verified=frozen_ok,
                     source_files_changed_in_repo_since=differs_from_repo, converted_masks=masks,
                     fit_images=len(fit), dev_images=len(dev), status=status['status']),
        selection=plan['selection'], target_data_access=plan['target_data_access'], runs=runs)
    return report, histories


def export(report, histories, out, baseline_csv=REPO/'results/dg_v2_seed42/summary.csv'):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'verification.json').write_text(json.dumps(report, indent=2) + '\n')

    rows = []
    if Path(baseline_csv).exists():
        b2 = next(r for r in csv.DictReader(open(baseline_csv)) if r['arm'] == 'baseline')
        rows.append(dict(arm='segformer_b2_dg_v2_baseline', epochs=b2['epochs'], best_epoch=b2['best_epoch'],
                         selection_score=b2['selection_score'], **{c: b2[c] for c in CONDITIONS},
                         trainable_parameters='', recorded_epoch_hours=b2['recorded_epoch_hours']))
    for run in report['runs'].values():
        rows.append(dict(arm=run['arm'], epochs=run['epochs'], best_epoch=run['best_epoch'],
                         selection_score=run['best_selection_score'], **run['best_dev'],
                         trainable_parameters=run['parameters']['trainable'],
                         recorded_epoch_hours=run['recorded_epoch_hours']))
    with open(out/'summary.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)

    with open(out/'learning_curves.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['arm', 'epoch', 'train_loss', 'selection_score', *CONDITIONS])
        for arm, history in histories.items():
            for row in history:
                dev = row['dev'] or {}
                writer.writerow([arm, row['epoch'], row['train_loss'], row['selection_score'],
                                 *[dev[c]['miou'] if dev else '' for c in CONDITIONS]])

    with open(out/'per_class_dev.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['arm', 'condition', 'epoch', 'class_name', 'iou'])
        for arm, history in histories.items():
            epoch = report['runs'][arm]['best_epoch']
            for c in CONDITIONS:
                for name, iou in zip(CLASS_NAMES, history[epoch - 1]['dev'][c]['per_class_iou']):
                    writer.writerow([arm, c, epoch, name, iou])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('zip')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    report, histories = verify(args.zip)
    export(report, histories, args.out)
    print(json.dumps({k: report[k] for k in ('status', 'failures')}, indent=2))
    for run in report['runs'].values():
        print(run['arm'], run['best_epoch'], round(run['best_selection_score'], 4),
              {k: round(v, 4) for k, v in run['best_dev'].items()})
    raise SystemExit(0 if report['status'] == 'ALL_RUNS_VERIFIED' else 1)


if __name__ == '__main__':
    main()
