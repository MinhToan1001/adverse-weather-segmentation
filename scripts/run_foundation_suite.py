"""Run one foundation group (two arms) on the DG-v2 source split; resumable across Kaggle sessions.

Order per group: prepare Cityscapes fit/dev once → (clip group) build the text-style
bank from fit images + prompts → train each arm 20 epochs → summary + ZIP after
every committed epoch. No ACDC or official-val input exists in this script.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

from src.data.preparation import convert_label_ids, create_manifest, write_manifest
from src.data.validation import validate_manifests
from src.experiments.dg_v2 import split_cities, verify_reference_split, validate_source_pairs
from src.experiments.packaging import export_workspace
from src.experiments.run_support import committed_state, fits_session, fingerprints, snapshot_source
from src.foundation.experiment import PROTOCOL, compose, policy, validate
from src.utils.artifacts import records, sha256_file, write_json

SCHEMA = 'automatic_foundation_group_suite_v1'


def prepare(city, root, group, seed=42):
    city, root = Path(city).resolve(), Path(root).resolve()
    rules = policy()
    if group not in rules['groups']:
        raise ValueError('Unknown foundation group: ' + str(group))
    identity = dict(schema=SCHEMA, protocol=PROTOCOL, group=group, arms=list(rules['groups'][group]), seed=seed,
        city_root=str(city), source_hashes=fingerprints(), target_data_access='none')
    plan_path = root/'suite_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if any(plan[k] != v for k, v in identity.items()):
            raise ValueError('Resume requires the original code, group, seed and Cityscapes mount')
        for name, digest in plan['frozen_files'].items():
            if sha256_file(root/name) != digest:
                raise ValueError('Frozen input changed: ' + name)
        return plan
    if root.exists() and any(root.iterdir()):
        raise ValueError('Preserve the existing workspace; prepare a fresh root')
    data = root/'data'; data.mkdir(parents=True)
    images = sorted((city/'leftImg8bit/train').rglob('*_leftImg8bit.png'))
    if len(images) != 2975:
        raise ValueError('Need full Cityscapes train2975')
    masks = data/'converted'

    def convert(image):
        name = image.name.replace('_leftImg8bit.png', '_gtFine_labelTrainIds.png')
        native = city/'gtFine/train'/image.parent.name/name
        target = masks/'gtFine/train'/image.parent.name/name
        if native.is_file():
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(native, target)
        else:
            convert_label_ids(native.with_name(name.replace('_labelTrainIds.png', '_labelIds.png')), target)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(convert, images))
    fit, dev = split_cities(create_manifest(city, 'cityscapes', 'train', masks), seed=42)
    verify_reference_split(fit, dev)  # Identical fit2380/dev595 to the DG-v2 B2 cohort.
    write_manifest(fit, data/'fit.csv'); write_manifest(dev, data/'dev.csv')
    validate_manifests([data/'fit.csv', data/'dev.csv'], check_files=True)
    validate_source_pairs(fit, dev)
    for arm in identity['arms']:
        if not rules['arms'][arm]['text_styles']:
            write_config(root, arm, seed)
    frozen = {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted((root/'data').glob('*.csv'))}
    frozen.update({p.relative_to(root).as_posix(): sha256_file(p) for p in sorted((root/'jobs').rglob('train.yaml'))})
    plan = dict(identity, epochs=rules['epochs'], frozen_files=frozen,
        selection='0.5 clean-dev + 0.5 mean fixed corruption-dev, on dev_eval_every epochs + final',
        historical_feedback_limit='ACDC v1 feedback motivated this direction; ACDC is not a pristine test')
    snapshot_source(root/'source.zip', identity['source_hashes']); write_json(plan_path, plan)
    return plan


def write_config(root, arm, seed, style_bank=None, qa_backbones=None):
    job = root/'jobs'/arm; job.mkdir(parents=True, exist_ok=True)
    path = job/'train.yaml'
    cfg = compose(arm, root/'data/fit.csv', root/'data/dev.csv', job/'run', seed, style_bank, qa_backbones)
    if qa_backbones:
        cfg['_qa'] = True
    validate(cfg, qa=bool(qa_backbones))
    text = yaml.safe_dump(cfg, sort_keys=False)
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise ValueError(f'{arm}: config differs from the frozen train.yaml')
    path.write_text(text, encoding='utf-8')
    return path


def ensure_style_bank(root, arm, seed, device):
    """Build once from fit images + prompts; a resumed session verifies and reuses it."""
    from src.foundation.model import FoundationSegmenter, default_config
    from src.foundation.text_styles import build_style_bank, load_style_bank, prompt_embeddings
    rules = policy(); styles = rules['text_styles']; spec = rules['arms'][arm]
    folder = root/'jobs'/arm/'text_styles'
    if not (folder/'styles.json').is_file():
        if folder.exists():
            shutil.move(str(folder), str(folder.with_name(f'text_styles.incomplete_{time.time_ns()}')))
        config = default_config(spec['backbone'], spec['adapter'],
            text_styles=dict(enabled=False, count=0, layer=styles['layer'], probability=styles['probability']))
        model = FoundationSegmenter(config)
        text = prompt_embeddings(model.config_dict, styles['prompts'])
        processing = yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/preprocessing/shared_512.yaml').read_text())
        build_style_bank(model, styles['prompts'], text, root/'data/fit.csv', processing['preprocessing'], folder,
            images_per_prompt=styles['images_per_prompt'], batch_size=styles['batch_size'], steps=styles['steps'],
            lr=styles['lr'], image_size=tuple(styles['image_size']), seed=seed, device=device)
        del model
    load_style_bank(folder)
    return write_config(root, arm, seed, style_bank=folder)


def report(root):
    root = Path(root); plan = json.loads((root/'suite_plan.json').read_text()); rows = []
    for arm in plan['arms']:
        run = root/'jobs'/arm/'run'
        history = records(run/'history.jsonl') if (run/'history.jsonl').exists() else []
        committed = 0
        if (run/'last/checkpoint.json').is_file():
            committed = json.loads((run/'last/checkpoint.json').read_text())['epoch']
        history = history[:committed]
        scored = [r for r in history if r['selection_score'] is not None]
        best = max(scored, key=lambda r: r['selection_score']) if scored else None
        rows.append(dict(arm=arm, epochs=len(history), best_epoch=best['epoch'] if best else None,
            selection_score=best['selection_score'] if best else None,
            clean_dev_miou=best['dev']['clean']['miou'] if best else None,
            corruption_dev_miou=json.dumps({k: v['miou'] for k, v in best['dev'].items() if k != 'clean'}) if best else None))
    done = all(r['epochs'] == plan['epochs'] for r in rows)
    status = dict(protocol=PROTOCOL, group=plan['group'], status='suite_complete' if done else 'session_checkpoint_ready',
        jobs=rows, target_data_access='none')
    write_json(root/'suite_status.json', status)
    with (root/'suite_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return status


def run(city, root, archive, group, seed=42, session_hours=10, prepare_only=False):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    if archive.is_relative_to(root) or not 0 < session_hours <= 10:
        raise ValueError('Invalid ZIP location or session window')
    started = time.monotonic(); plan = prepare(city, root, group, seed)
    try:
        if prepare_only:
            return report(root)
        import torch
        if not torch.cuda.is_available():
            raise ValueError('Enable GPU; --prepare-only supports CPU')
        from src.training.checkpoints import recover_run
        for arm in plan['arms']:
            print('EXPERIMENT:', arm, flush=True)
            job = root/'jobs'/arm; run_root = job/'run'
            if policy()['arms'][arm]['text_styles']:
                ensure_style_bank(root, arm, seed, 'cuda'); export_workspace(root, archive)
            saved = recover_run(run_root)
            if saved:
                committed_state(run_root, saved)
            for epoch in range(saved + 1, plan['epochs'] + 1):
                usage = records(run_root/'resources.jsonl') if (run_root/'resources.jsonl').exists() else []
                if not fits_session(time.monotonic(), started + session_hours*3600, [r['epoch_seconds'] for r in usage]):
                    print('Session window: preserve ZIP and resume in a new session', flush=True)
                    return report(root)
                subprocess.run([sys.executable, '-u', '-m', 'src.foundation.train', '--config', str(job/'train.yaml'),
                    '--stop-after-epoch', str(epoch)], check=True)
                committed_state(run_root, epoch); report(root); export_workspace(root, archive)
        return report(root)
    finally:
        if (root/'suite_plan.json').exists():
            report(root); export_workspace(root, archive)
        print('Download:', archive, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['city', 'root', 'archive']:
        p.add_argument('--' + name, required=True)
    p.add_argument('--group', choices=sorted(policy()['groups']), required=True)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--session-hours', type=float, default=10.)
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    run(a.city, a.root, a.archive, a.group, a.seed, a.session_hours, a.prepare_only)
