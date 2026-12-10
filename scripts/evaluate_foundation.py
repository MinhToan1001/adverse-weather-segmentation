"""Evaluate completed Foundation arms with the shared Cityscapes and ACDC scorer."""

import argparse
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from scripts.evaluate_b2_style import COUNTS, check_inputs, manifests
from scripts.evaluate_dg04_acdc import stage_checkpoint
from scripts.evaluate_dg_research import write_class_table
from scripts.evaluate_dg_v2 import verify_evaluation
from src.data.validation import validate_manifests
from src.evaluation.runner import evaluate
from src.experiments.packaging import export_workspace
from src.foundation.experiment import PROTOCOL, policy
from src.foundation.model import MODEL_TYPE
from src.utils.artifacts import sha256_file, write_json


@contextmanager
def result_reader(source):
    if source.is_dir():
        yield lambda name: (source / name).read_bytes()
    else:
        with ZipFile(source) as bundle:
            yield bundle.read


def candidates(source, arm=None):
    rules = policy()
    selected = {}
    with result_reader(source) as read:
        plan = json.loads(read('suite_plan.json'))
        status = json.loads(read('suite_status.json'))
        group = plan['group']
        allowed = rules['groups'].get(group)
        if (not allowed or plan['protocol'] != PROTOCOL or status['protocol'] != PROTOCOL
                or status['group'] != group or plan['target_data_access'] != 'none'
                or status['target_data_access'] != 'none' or plan['arms'] != allowed
                or plan['epochs'] != rules['epochs']):
            raise ValueError('Expected a Foundation source-only training result')
        if arm is not None and arm not in allowed:
            raise ValueError(f'{arm} does not belong to the {group} result')
        jobs = {job['arm']: job for job in status['jobs']}
        for name in ([arm] if arm else allowed):
            if jobs[name]['epochs'] != plan['epochs']:
                if arm:
                    raise ValueError(f'{arm} has not finished {plan["epochs"]} epochs')
                continue
            run = f'jobs/{name}/run'
            history = [json.loads(line) for line in read(f'{run}/history.jsonl').splitlines()]
            epochs = list(range(1, plan['epochs'] + 1))
            if [row['epoch'] for row in history] != epochs:
                raise ValueError(f'{name}: incomplete history')
            scored = [row for row in history if row.get('selection_score') is not None
                      and math.isfinite(row['selection_score'])]
            if not scored:
                raise ValueError(f'{name}: no source validation score')
            best = max(scored, key=lambda row: row['selection_score'])
            last_meta = json.loads(read(f'{run}/last/checkpoint.json'))
            best_meta = json.loads(read(f'{run}/best/checkpoint.json'))
            config = json.loads(read(f'{run}/best/config.json'))
            specification = rules['arms'][name]
            if (last_meta['epoch'] != plan['epochs'] or last_meta['best_epoch'] != best['epoch']
                    or best_meta['epoch'] != best['epoch'] or best_meta['best_epoch'] != best['epoch']
                    or jobs[name]['best_epoch'] != best['epoch'] or config['model_type'] != MODEL_TYPE
                    or config.get('tiny_backbone') or config['backbone'] != specification['backbone']
                    or config['adapter'] != specification['adapter']
                    or config['text_styles']['enabled'] != specification['text_styles']
                    or not config.get('backbone_revision') or not config.get('backbone_sha256')):
                raise ValueError(f'{name}: checkpoint does not match the declared best')
            selected[name] = dict(best_epoch=best['epoch'], selection_score=best['selection_score'],
                                  best_path=f'{run}/best', best_config_sha256=best_meta['files']['config.json'],
                                  best_weights_sha256=best_meta['files']['model.safetensors'],
                                  backbone_revision=config['backbone_revision'])
    if not selected:
        raise ValueError('No completed Foundation arm to evaluate')
    return plan['seed'], selected


def run(source, city, acdc, out, archive, arm=None):
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU for Foundation evaluation')
    source, out, archive = (Path(path).resolve() for path in (source, out, archive))
    if archive.suffix.lower() != '.zip' or archive.is_relative_to(out) or archive == source:
        raise ValueError('Set a distinct evaluation ZIP outside the report directory')
    if source.is_dir() and (out.is_relative_to(source) or source.is_relative_to(out) or archive.is_relative_to(source)):
        raise ValueError('Keep the evaluation report separate from the training result')
    seed, selected = candidates(source, arm)
    inputs = check_inputs(city, acdc)
    plan = dict(protocol=PROTOCOL, seed=seed, inputs=inputs, candidates=selected)
    plan_path = out / 'evaluation-plan.json'
    if out.exists() and (not plan_path.is_file() or json.loads(plan_path.read_text(encoding='utf-8')) != plan):
        raise ValueError('Existing output belongs to another evaluation; choose a fresh directory')
    out.mkdir(parents=True, exist_ok=True)
    write_json(plan_path, plan)
    split_paths = manifests(out, inputs)
    validate_manifests(list(split_paths.values()), check_files=True)
    rows = []
    with TemporaryDirectory(prefix='foundation-evaluation-', dir=out.parent) as temporary:
        work = Path(temporary)
        for name, candidate in selected.items():
            checkpoint = work / name / 'best'
            frozen = stage_checkpoint(source, checkpoint, candidate, best_path=candidate['best_path'])
            write_json(out / name / 'candidate.json', dict(candidate, seed=seed, protocol=PROTOCOL))
            for scope, manifest in split_paths.items():
                result = out / name / scope
                if not result.exists():
                    attempt = work / name / scope
                    evaluate(checkpoint, 'foundation', manifest, attempt, device='cuda',
                             expected_counts=COUNTS[scope], expected_split='val')
                else:
                    attempt = result
                report = verify_evaluation(attempt, frozen, sha256_file(manifest), 'cuda',
                                           expected_counts=COUNTS[scope], family='foundation')
                if attempt != result:
                    result.parent.mkdir(parents=True, exist_ok=True)
                    attempt.rename(result)
                write_class_table(report, result / 'per-class-iou.csv')
                for domain, metrics in [('all', report), *sorted(report['by_domain'].items())]:
                    rows.append(dict(arm=name, best_epoch=candidate['best_epoch'], scope=scope,
                                     domain=domain, images=metrics['n_images'], miou=metrics['miou']))
            with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            export_workspace(out, archive)
    print('Foundation evaluation:', archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'city', 'out', 'archive'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--acdc', type=Path)
    parser.add_argument('--arm', choices=policy()['arms'])
    args = parser.parse_args()
    run(args.source, args.city, args.acdc, args.out, args.archive, args.arm)


if __name__ == '__main__':
    main()
