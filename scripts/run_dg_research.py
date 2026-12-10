"""Launch or resume one immutable Cityscapes-only GPU study run."""
import argparse
import json
from pathlib import Path
import tempfile
import time

import yaml

from scripts.run_dg import prepare_cityscapes
from src.data.preparation import path_string, resolve_data_path, write_manifest
from src.data.validation import read_manifest, validate_manifests
from src.experiments.dg_research import RESEARCH_EPOCHS, STRATEGIES, compose_research, supports_strategy
from src.experiments.packaging import export_workspace
from src.experiments.protocol import RESEARCH_DG_PROTOCOL, require_training_permission
from src.experiments.run_support import committed_state, fingerprints, fits_session, snapshot_source
from src.models.registry import RESEARCH_MODEL_NAMES
from src.utils.artifacts import records, sha256_file, write_json


def prepare(city, workspace, model, strategy, seed):
    if not supports_strategy(model, strategy):
        raise ValueError('Choose a model and strategy from the declared research matrix')
    city, workspace = Path(city).resolve(), Path(workspace).resolve()
    identity = dict(schema=1, protocol=RESEARCH_DG_PROTOCOL, model=model, strategy=strategy,
                    seed=seed, epochs=RESEARCH_EPOCHS, cityscapes_root=str(city),
                    target_data_access='none', source_hashes=fingerprints())
    workspace.mkdir(parents=True, exist_ok=True)
    prepared = workspace / 'prepared'
    plan_path = workspace / 'plan.json'
    config_path = prepared / 'train.yaml'

    if not prepared.exists():
        if any(workspace.iterdir()):
            raise ValueError('Workspace has other files. Choose a new workspace or restore a valid research ZIP.')
        with tempfile.TemporaryDirectory(prefix='.dg-prepare-', dir=workspace.parent) as temporary:
            stage = Path(temporary) / 'prepared'
            manifests = prepare_cityscapes(city, stage / 'data')
            paths = {}
            for key, name in manifests.items():
                rows = read_manifest(name)
                for row in rows:
                    mask = resolve_data_path(row['mask'])
                    if mask.is_relative_to(stage):
                        row['mask'] = path_string(prepared / mask.relative_to(stage))
                manifest = Path(name)
                write_manifest(rows, manifest)
                paths[key] = str(prepared / manifest.relative_to(stage))
            cfg = compose_research(model, strategy, paths, workspace / 'run', seed)
            (stage / 'train.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
            snapshot_source(stage / 'source.zip', identity['source_hashes'])
            names = ['train.yaml', 'data/cityscapes_train.csv', 'data/cityscapes_val.csv']
            write_json(stage / 'preparation.json', dict(identity, files={
                name: sha256_file(stage / name) for name in names},
                train_images=2975, val_images=500, selection='Cityscapes val mIoU only'))
            stage.rename(prepared)

    plan = json.loads((prepared / 'preparation.json').read_text(encoding='utf-8'))
    if any(plan.get(key) != value for key, value in identity.items()):
        raise ValueError('Resume requires the same model, strategy, seed, Cityscapes mount and code bundle.')
    if plan_path.is_file() and json.loads(plan_path.read_text(encoding='utf-8')) != plan:
        raise ValueError('Workspace plan differs from its prepared experiment.')
    for name in ('train.yaml', 'data/cityscapes_train.csv', 'data/cityscapes_val.csv'):
        if sha256_file(prepared / name) != plan['files'][name]:
            raise ValueError(f'Frozen preparation file changed: {name}')
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if Path(cfg['output_dir']) != workspace / 'run':
        raise ValueError('Restore the result into the original workspace path.')
    require_training_permission(cfg)
    validate_manifests([cfg['data']['train_manifest'], cfg['data']['val_manifest']], check_files=True)
    if not (prepared / 'source.zip').is_file():
        # Kaggle can expand nested archives. The current code was verified above.
        snapshot_source(prepared / 'source.zip', identity['source_hashes'])
    write_json(plan_path, plan)
    return config_path


def run(city, workspace, archive, model, strategy, seed=42, session_hours=9.5,
        prepare_only=False, stop_after=None):
    if not 0 < session_hours <= 10:
        raise ValueError('Session window must be in (0, 10] hours.')
    if stop_after is not None and not 1 <= stop_after <= RESEARCH_EPOCHS:
        raise ValueError('The optional pause epoch must be within the 20-epoch schedule.')
    workspace, archive = Path(workspace).resolve(), Path(archive).resolve()
    if archive.is_relative_to(workspace) or archive.suffix.lower() != '.zip':
        raise ValueError('Choose a result .zip outside the workspace.')
    if not prepare_only:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('GPU is required. Select a Kaggle GPU accelerator before training.')

    started = time.monotonic()
    deadline = started + session_hours * 3600
    config = prepare(city, workspace, model, strategy, seed)
    run_dir = workspace / 'run'
    from src.training.checkpoints import recover_run, verified_state
    completed = recover_run(run_dir)

    def publish(status):
        write_json(workspace / 'status.json', dict(status=status, model=model, strategy=strategy,
            seed=seed, completed_epochs=completed, planned_epochs=RESEARCH_EPOCHS,
            target_data_access='none', elapsed_seconds=time.monotonic() - started))
        export_workspace(workspace, archive, committed_only=True)
        print(f'{status} | {completed}/{RESEARCH_EPOCHS} | Download: {archive}', flush=True)

    if prepare_only:
        publish('prepared' if completed == 0 else 'checkpoint_ready')
        return

    target = stop_after or RESEARCH_EPOCHS
    status = 'checkpoint_ready'

    def on_epoch(epoch, _run_dir):
        nonlocal completed, status
        completed = epoch
        durations = [row['epoch_seconds'] for row in records(run_dir / 'resources.jsonl')]
        if epoch >= target:
            return True
        if not fits_session(time.monotonic(), deadline, durations):
            status = 'session_checkpoint_ready'
            return True
        publish('checkpoint_ready')
        return False

    try:
        durations = [row['epoch_seconds'] for row in records(run_dir / 'resources.jsonl')]
        if completed < target:
            if fits_session(time.monotonic(), deadline, durations):
                from src.training.train import main as train
                args = ['--config', str(config)]
                if completed:
                    args += ['--resume', str(run_dir / 'last')]
                train(args, on_epoch_committed=on_epoch)
            else:
                status = 'session_checkpoint_ready'
        if completed == RESEARCH_EPOCHS:
            committed_state(run_dir, RESEARCH_EPOCHS)
            best = run_dir / 'best'
            selected = verified_state(best)
            candidate = dict(
                protocol=RESEARCH_DG_PROTOCOL, model=model, strategy=strategy, seed=seed,
                completed_epochs=completed, selected_epoch=selected['epoch'],
                cityscapes_val_miou=selected['best_miou'], checkpoint='run/best',
                weights_sha256=sha256_file(best / 'model.safetensors'),
                config_sha256=sha256_file(best / 'config.json'),
                plan_sha256=sha256_file(workspace / 'plan.json'),
                initialization=json.loads((run_dir / 'initialization.json').read_text(encoding='utf-8')))
            if strategy in {'s4', 's5'}:
                candidate['followup'] = yaml.safe_load(config.read_text(encoding='utf-8'))['research_dg'][strategy]
            write_json(workspace / 'frozen_candidate.json', candidate)
            status = 'training_complete'
        if completed:
            from scripts.plot_research_run import plot
            plot(run_dir)
    except BaseException:
        try:
            completed = recover_run(run_dir)
            publish('interrupted_checkpoint_ready')
        except Exception as recovery_error:
            print(f'Could not export this attempt: {recovery_error}. Keep the previous result ZIP.', flush=True)
        raise
    publish(status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=RESEARCH_MODEL_NAMES, required=True)
    parser.add_argument('--strategy', choices=STRATEGIES, required=True)
    parser.add_argument('--cityscapes-root', required=True)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--session-hours', type=float, default=9.5)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    options = parser.parse_args()
    run(options.cityscapes_root, options.workspace, options.archive, options.model, options.strategy,
        options.seed, options.session_hours, options.prepare_only, options.stop_after_epoch)
