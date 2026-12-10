"""Score a sealed 20-epoch research candidate on official ACDC validation."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import torch

from scripts.evaluate_dg04_acdc import manifest_identity, stage_checkpoint
from scripts.evaluate_dg_v2 import verify_evaluation
from src.data.labels import CLASS_NAMES
from src.data.preparation import create_manifest, write_manifest
from src.data.validation import validate_manifests
from src.evaluation.runner import evaluate
from src.experiments.packaging import export_workspace
from src.experiments.protocol import RESEARCH_DG_PROTOCOL
from src.experiments.dg_research import STRATEGIES, supports_strategy
from src.utils.artifacts import sha256_file, write_json

FAMILIES = {'segformer_b2': 'segformer', 'deeplabv3plus_resnet50': 'deeplabv3plus', 'segnext_b': 'segnext'}
COUNTS = {'fog': 100, 'night': 106, 'rain': 100, 'snow': 100}


@contextmanager
def candidate_reader(source):
    if source.is_dir():
        yield lambda name: (source / name).read_bytes()
    else:
        with ZipFile(source) as archive:
            yield archive.read


def load_candidate(source, model, strategy, seed):
    if not supports_strategy(model, strategy):
        raise ValueError('Choose a model and strategy from the declared research matrix')
    with candidate_reader(source) as read:
        candidate = json.loads(read('frozen_candidate.json'))
        status = json.loads(read('status.json'))
        plan_bytes = read('plan.json')
        plan = json.loads(plan_bytes)
    from hashlib import sha256
    identity = dict(model=model, strategy=strategy, seed=seed)
    if (any(any(record.get(k) != v for k, v in identity.items()) for record in (candidate, status, plan))
            or candidate['protocol'] != RESEARCH_DG_PROTOCOL or plan['protocol'] != RESEARCH_DG_PROTOCOL
            or plan.get('target_data_access') != 'none'
            or candidate['checkpoint'] != 'run/best' or not 1 <= candidate['selected_epoch'] <= 20
            or candidate['completed_epochs'] != 20 or status['completed_epochs'] != 20
            or status['status'] != 'training_complete'
            or candidate['plan_sha256'] != sha256(plan_bytes).hexdigest()):
        raise ValueError('Use the matching completed 20-epoch DG result with its frozen checkpoint.')
    return candidate


def write_class_table(report, path):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['scope', 'class', 'iou_pct'])
        for name, metrics in [('pooled', report), *sorted(report['by_domain'].items())]:
            writer.writerows((name, label, None if value is None else value * 100)
                             for label, value in zip(CLASS_NAMES, metrics['per_class_iou']))


def run(source, acdc_root, out, archive, model, strategy, seed=42):
    if not torch.cuda.is_available():
        raise RuntimeError('Select GPU for ACDC evaluation.')
    source, root, out, archive = (Path(p).resolve() for p in (source, acdc_root, out, archive))
    candidate = load_candidate(source, model, strategy, seed)
    rows = create_manifest(root / 'rgb_anon_trainvaltest', 'acdc', 'val', root / 'gt_trainval')
    if Counter(row['domain'] for row in rows) != COUNTS:
        raise ValueError('Expected the 406 official ACDC val pairs (100/106/100/100).')
    identity = dict(model=model, strategy=strategy, seed=seed, scope='acdc_official_val',
                    selected_epoch=candidate['selected_epoch'], counts=COUNTS, image_size=[512, 1024],
                    pairs_sha256=manifest_identity(rows), checkpoint_sha256=candidate['weights_sha256'],
                    config_sha256=candidate['config_sha256'], dtype='float32', tta=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='acdc-research-', dir=out.parent) as temporary:
        stage = Path(temporary)
        manifest = stage / 'acdc-val.csv'
        write_manifest(rows, manifest)
        validate_manifests([manifest], check_files=True)
        result = stage / 'result'
        if not out.exists():
            stage_checkpoint(source, stage / 'best', dict(best_epoch=candidate['selected_epoch'],
                best_config_sha256=candidate['config_sha256'], best_weights_sha256=candidate['weights_sha256']),
                best_path='run/best')
            report = evaluate(stage / 'best', FAMILIES[model], manifest, result, device='cuda',
                              expected_counts=COUNTS, expected_split='val')
            write_json(result / 'evaluation-input.json', identity)
            write_class_table(report, result / 'per-class-iou.csv')
        else:
            result = out
            if json.loads((out / 'evaluation-input.json').read_text(encoding='utf-8')) != identity:
                raise ValueError('Existing ACDC result belongs to different inputs.')
        metadata = {'checksums': {'model.safetensors': candidate['weights_sha256'],
                                  'config.json': candidate['config_sha256']}}
        report = verify_evaluation(result, metadata, sha256_file(manifest), 'cuda',
                                   expected_counts=COUNTS, family=FAMILIES[model])
        if not out.exists():
            result.rename(out)
    export_workspace(out, archive)
    print(f'ACDC val406 | {model} {strategy} | best epoch {candidate["selected_epoch"]}', flush=True)
    print(f'Macro IoU from pooled pixels: {report["miou"]:.2%}', flush=True)
    for name, metrics in sorted(report['by_domain'].items()):
        print(f'{name}: {metrics["miou"]:.2%} ({metrics["n_images"]} images)', flush=True)
    print(f'Download: {archive}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--acdc-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--model', choices=FAMILIES, required=True)
    parser.add_argument('--strategy', choices=STRATEGIES, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.source, args.acdc_root, args.out, args.archive, args.model, args.strategy, args.seed)
