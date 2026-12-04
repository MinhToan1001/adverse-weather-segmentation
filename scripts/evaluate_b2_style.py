"""Evaluate a source-selected style checkpoint, without changing training or selection."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

from src.data.preparation import create_manifest, convert_label_ids, write_manifest
from src.utils.artifacts import records, sha256_file, write_json


COUNTS = {'official-city': {'cityscapes': 500},
          'official-acdc': {'fog': 100, 'night': 106, 'rain': 100, 'snow': 100}}


def find_tree(hint, input_root, name, required):
    base = Path(hint) if hint is not None else Path(input_root)
    candidates = {p.parent for p in base.rglob(name) if p.is_dir()}
    candidates.add(base)
    found = sorted(p.resolve() for p in candidates if all((p / r).is_dir() for r in required))
    if len(found) != 1:
        raise ValueError(f'Need one {name} tree under {base}; found {found}. Set its root explicitly.')
    return found[0]


def check_inputs(city, acdc=None, input_root='/kaggle/input'):
    """Paths/counts only: target pixels stay unopened until the best model is frozen."""
    city = Path(city).resolve()
    rgb = find_tree(acdc, input_root, 'rgb_anon',
                    [f'rgb_anon/{d}/val' for d in COUNTS['official-acdc']])
    gt = find_tree(acdc, input_root, 'gt',
                   [f'gt/{d}/val' for d in COUNTS['official-acdc']])
    city_images = sorted((city / 'leftImg8bit/val').rglob('*_leftImg8bit.png'))
    if len(city_images) != 500:
        raise ValueError(f'Cityscapes val needs 500 images, found {len(city_images)}')
    for image in city_images:
        stem = image.name.replace('_leftImg8bit.png', '_gtFine_')
        folder = city / 'gtFine/val' / image.parent.name
        if not any((folder / (stem + suffix)).is_file() for suffix in ('labelTrainIds.png', 'labelIds.png')):
            raise ValueError(f'Missing Cityscapes val mask for {image}')
    rows = create_manifest(rgb, 'acdc', 'val', mask_root=gt)
    if Counter(r['domain'] for r in rows) != COUNTS['official-acdc']:
        raise ValueError('ACDC val counts differ')
    return dict(city=str(city), acdc_rgb=str(rgb), acdc_gt=str(gt),
                counts=COUNTS, check_scope='metadata only; no target pixels decoded')


def freeze_best(root, arm):
    """Check commits/hashes and select from source dev before opening target pixels."""
    root = Path(root)
    plan = json.loads((root / 'suite_plan.json').read_text())
    baseline = arm == 'baseline' and plan.get('protocol') == 'cityscapes_groupdev_dg_v2'
    if (plan.get('protocol') not in ('b2_style_groupdev_v1', 'cityscapes_groupdev_dg_v2') or arm not in plan['arms']
            or plan.get('target_data_access') != 'none'):
        raise ValueError('Need a source-only style suite')
    run = root / 'jobs' / arm / 'run'
    history = records(run / 'history.jsonl')
    if len(history) != 20 or [r['epoch'] for r in history] != list(range(1, 21)) or any(r.get('qa') for r in history):
        raise ValueError('Finish all 20 production epochs before final evaluation')
    best = max(history, key=lambda r: r['selection_score'])
    cfg = json.loads((run / 'config.json').read_text())
    if (cfg['model']['name'] != 'segformer_b2'
            or (baseline and (cfg.get('arm') != 'baseline' or cfg.get('style_method')))
            or (not baseline and cfg.get('style_method', {}).get('name') != arm)
            or cfg['train']['epochs'] != 20 or cfg.get('_qa')):
        raise ValueError('Wrong model/method/horizon')
    for name in ('best', 'last'):
        folder = run / name
        commit = json.loads((folder / 'checkpoint.json').read_text())
        if commit.get('schema') != 1 or set(commit['files']) != {'config.json', 'model.safetensors', 'training_state.pt'}:
            raise ValueError('Invalid checkpoint commit')
        if commit['epoch'] != (best['epoch'] if name == 'best' else 20) or commit['best_epoch'] != best['epoch']:
            raise ValueError('Checkpoint epoch differs from source selection')
        for file, expected in commit['files'].items():
            if sha256_file(folder / file) != expected:
                raise ValueError('Checkpoint checksum mismatch: ' + file)
    frozen = dict(arm=arm, best_epoch=best['epoch'], source_selection_score=best['selection_score'],
                  weights_sha256=sha256_file(run / 'best/model.safetensors'),
                  config_sha256=sha256_file(run / 'best/config.json'),
                  training_config_sha256=sha256_file(run / 'config.json'),
                  history_sha256=sha256_file(run / 'history.jsonl'),
                  selection='source dev only; no target feedback', image_size=cfg['data']['image_size'],
                  dtype='float32', tta=False)
    marker = root / 'evaluation/frozen_best.json'
    if marker.exists() and json.loads(marker.read_text()) != frozen:
        raise ValueError('Preserve the frozen evaluation identity')
    write_json(marker, frozen)
    return frozen


def manifests(root, inputs):
    root = Path(root)
    city = Path(inputs['city'])
    # Keep converted dataset pixels outside the evaluation/share ZIP.
    converted = root.parent / 'evaluation_converted' / 'converted'
    for image in sorted((city / 'leftImg8bit/val').rglob('*_leftImg8bit.png')):
        name = image.name.replace('_leftImg8bit.png', '_gtFine_labelTrainIds.png')
        source = city / 'gtFine/val' / image.parent.name / name
        dest = converted / 'gtFine/val' / image.parent.name / name
        if source.is_file():
            # Manifest paths can mix existing trainIds and converted raw IDs.
            continue
        if not dest.exists():
            convert_label_ids(source.with_name(name.replace('labelTrainIds', 'labelIds')), dest)
    rows = []
    for image in sorted((city / 'leftImg8bit/val').rglob('*_leftImg8bit.png')):
        name = image.name.replace('_leftImg8bit.png', '_gtFine_labelTrainIds.png')
        mask = city / 'gtFine/val' / image.parent.name / name
        if not mask.is_file(): mask = converted / 'gtFine/val' / image.parent.name / name
        rows.append(dict(image=str(image), mask=str(mask), domain='cityscapes', split='val'))
    target = create_manifest(inputs['acdc_rgb'], 'acdc', 'val', mask_root=inputs['acdc_gt'])
    result = {}
    for scope, items in [('official-city', rows), ('official-acdc', target)]:
        path = root / 'manifests' / (scope + '.csv')
        if Counter(r['domain'] for r in items) != COUNTS[scope]: raise ValueError('Incomplete val split')
        write_manifest(items, path)
        result[scope] = path
    return result


def completed(out, frozen, manifest, counts):
    out = Path(out)
    if not out.exists(): return False
    marker = out / 'run-state.json'
    if not marker.exists(): return False
    state = json.loads(marker.read_text())
    if state.get('status') != 'complete': return False
    if (state['checkpoint_sha256'] != frozen['weights_sha256'] or state['config_sha256'] != frozen['config_sha256']
            or state['manifest_sha256'] != sha256_file(manifest) or state['image_size'] != frozen['image_size']
            or state['dtype'] != 'float32' or state['tta'] is not False):
        raise ValueError('Completed evaluation identity changed')
    if sha256_file(out / 'metrics.json') != state['metrics_sha256']: raise ValueError('Metrics changed')
    metrics = json.loads((out / 'metrics.json').read_text())
    if ({d: m['n_images'] for d, m in metrics['by_domain'].items()} != counts
            or metrics['n_images'] != sum(counts.values()) or len(state['cache_sha256']) != sum(counts.values())):
        raise ValueError('Incomplete evaluation cache')
    for name, checksum in state['cache_sha256'].items():
        file = (out / name).resolve()
        if not file.is_relative_to(out.resolve()) or sha256_file(file) != checksum:
            raise ValueError('Confusion cache changed')
    return True


def report(root, arm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.data.labels import CLASS_NAMES
    root = Path(root); rows = []; classes = []
    for scope in COUNTS:
        path = root / scope / 'metrics.json'
        if not path.exists() or json.loads((root / scope / 'run-state.json').read_text()).get('status') != 'complete':
            continue
        metrics = json.loads(path.read_text())
        for domain, values in [('all', metrics), *metrics['by_domain'].items()]:
            rows.append(dict(arm=arm, scope=scope, domain=domain, n_images=values['n_images'], miou=values['miou']))
            for index, value in enumerate(values['per_class_iou']):
                classes.append(dict(arm=arm, scope=scope, domain=domain, class_id=index,
                                    class_name=CLASS_NAMES[index], iou=value))
    for name, data in [('summary.csv', rows), ('per_class.csv', classes)]:
        if data:
            with (root / name).open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    if rows:
        plotted = [r for r in rows if r['domain'] != 'cityscapes']
        fig, ax = plt.subplots(figsize=(9, 4))
        labels = [('Cityscapes val' if r['scope'] == 'official-city' else 'ACDC val')
                  if r['domain'] == 'all' else r['domain'] for r in plotted]
        bars = ax.bar(labels, [100*r['miou'] for r in plotted]); ax.set_ylim(0, 100)
        ax.bar_label(bars, fmt='%.2f'); ax.set_ylabel('mIoU (%)'); ax.set_title(arm + ' · frozen best · no TTA')
        fig.tight_layout(); fig.savefig(root / 'evaluation_scores.png', dpi=150); plt.close(fig)
    return rows


def run(root, arm, city, acdc=None, device='cuda', input_root='/kaggle/input'):
    from src.experiments.packaging import export_workspace
    from src.evaluation.runner import evaluate
    if arm == 'baseline':
        from scripts.run_dg_v2_suite import report as training_report
    else:
        from scripts.run_b2_style_suite import report as training_report
    root = Path(root).resolve()
    frozen = freeze_best(root, arm)  # MUST precede even metadata preparation for target evaluation.
    out = root / 'evaluation'; inputs = check_inputs(city, acdc, input_root)
    val = manifests(out, inputs)
    plan = dict(frozen=frozen, manifest_sha256={s: sha256_file(p) for s, p in val.items()},
                scopes=list(COUNTS), counts=COUNTS, target_usage='final evaluation only')
    marker = out / 'evaluation_plan.json'
    if marker.exists() and json.loads(marker.read_text()) != plan: raise ValueError('Evaluation plan changed')
    write_json(marker, plan)
    archive = root.parent / (root.name + '_evaluation.zip')
    status_path = out / 'evaluation_status.json'
    write_json(status_path, dict(status='evaluating', arm=arm, best_epoch=frozen['best_epoch']))
    try:
        for scope in COUNTS:
            destination = out / scope
            if not completed(destination, frozen, val[scope], COUNTS[scope]):
                if destination.exists():
                    destination.rename(out / (scope + '.incomplete-' + str(time.time_ns())))
                print(f'FINAL_EVALUATION arm={arm} scope={scope}', flush=True)
                evaluate(root / 'jobs' / arm / 'run/best', 'segformer', val[scope], destination,
                         canvas=tuple(frozen['image_size']), device=device,
                         expected_counts=COUNTS[scope], expected_split='val')
            if not completed(destination, frozen, val[scope], COUNTS[scope]): raise ValueError('Evaluation did not complete')
            report(out, arm); export_workspace(out, archive)
        write_json(status_path, dict(status='evaluation_complete', arm=arm,
                   best_epoch=frozen['best_epoch'], scopes=list(COUNTS), counts=COUNTS,
                   checkpoint_sha256=frozen['weights_sha256']))
    except Exception as error:
        write_json(status_path, dict(status='evaluation_failed', arm=arm, error=str(error),
                                     note='Training checkpoint is preserved; retry final evaluation only'))
        raise
    finally:
        try: report(out, arm)
        finally:
            export_workspace(out, archive)
            training_report(root)  # Refresh the lightweight report ZIP with final metrics/plots.
            print('EVALUATION ZIP:', archive, flush=True)
    return json.loads((out / 'evaluation_status.json').read_text())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True); p.add_argument('--acdc')
    p.add_argument('--root'); p.add_argument('--arm'); p.add_argument('--input-root', default='/kaggle/input')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda'); p.add_argument('--check-inputs', action='store_true')
    a = p.parse_args()
    if a.check_inputs: print(json.dumps(check_inputs(a.city, a.acdc, a.input_root)), flush=True)
    else:
        if not a.root or not a.arm: p.error('--root and --arm are required for final evaluation')
        print(json.dumps(run(a.root, a.arm, a.city, a.acdc, a.device, a.input_root)), flush=True)
