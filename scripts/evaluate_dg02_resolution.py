"""DG-02 GPU-only comparison of two canvases with the audited B2 baseline."""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.evaluate_dg_v2 import AUDIT, ROOT, WEATHER_COUNTS, attempt_dir, read_json, verify_evaluation
from scripts.summarize_dg_v2_acdc import write_csv
from src.data.labels import CLASS_NAMES
from src.data.preparation import convert_label_ids, create_manifest, path_string, write_manifest
from src.data.validation import validate_manifests
from src.utils.artifacts import sha256_file, write_json


CANVASES = ((512, 1024), (768, 1536))
SPLITS = {'cityscapes_dev': ('train', {'cityscapes': 595}), 'acdc_val': ('val', WEATHER_COUNTS)}
TARGET_CLASSES = ('rider', 'bicycle', 'motorcycle', 'truck', 'person')
CASE_IDS = tuple(f'{split}_{h}x{w}' for split in SPLITS for h, w in CANVASES)
BEST_PATH = 'jobs/baseline/run/best'
WEIGHTS = 'model.safetensors'


def stage_checkpoint(source, destination):
    audit = read_json(AUDIT)
    original = audit['runs']['baseline']
    candidate = {'epoch': original['best_epoch'], 'checksums': {
        'config.json': audit['best_config_sha256'], WEIGHTS: original['best_weights_sha256'],
    }}
    destination.mkdir(parents=True, exist_ok=True)

    def copy_files(open_member):
        for name, checksum in candidate['checksums'].items():
            target = destination / name
            temporary = target.with_suffix(target.suffix + '.tmp')
            with open_member(name) as handle, temporary.open('wb') as output:
                shutil.copyfileobj(handle, output)
            if sha256_file(temporary) != checksum:
                raise ValueError(f'Checkpoint baseline hash mismatch: {name}. Use notebook 05, best epoch 18.')
            temporary.replace(target)

    if source.is_file():
        with ZipFile(source) as bundle:
            copy_files(lambda name: bundle.open(f'{BEST_PATH}/{name}'))
    else:
        folder = source if (source / WEIGHTS).is_file() else source / BEST_PATH
        copy_files(lambda name: (folder / name).open('rb'))
    return candidate


def cityscapes_dev(root, out):
    with (ROOT / 'configs/dg_v2/splits/dev.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 595 or {r['split'] for r in rows} != {'train'} or {r['domain'] for r in rows} != {'cityscapes'}:
        raise ValueError('Expected the frozen 595-image Cityscapes DG v2 development split')
    for row in rows:
        image = root / row['image']
        mask = root / row['mask']
        if not image.is_file():
            raise FileNotFoundError(image)
        if not mask.is_file():
            original = mask.with_name(mask.name.replace('_labelTrainIds.png', '_labelIds.png'))
            converted = out / 'converted' / row['mask']
            if not converted.is_file():
                convert_label_ids(original, converted)
            mask = converted
        row.update(image=path_string(image), mask=path_string(mask))
    return rows


def prepare(checkpoint_input, city_root, acdc_root, out):
    plan_path = out / 'evaluation-plan.json'
    roots = {'cityscapes_dev': str(city_root.resolve()), 'acdc_val': str(acdc_root.resolve())}
    previous = read_json(plan_path) if plan_path.exists() else None
    if previous is not None and roots != previous['dataset_roots']:
        raise ValueError('Dataset mounts changed. Use a new work directory.')
    candidate = stage_checkpoint(checkpoint_input, out / 'checkpoint')
    city = cityscapes_dev(city_root, out)
    acdc = create_manifest(acdc_root / 'rgb_anon_trainvaltest', 'acdc', 'val', acdc_root / 'gt_trainval')
    manifests = {}
    for split, rows in (('cityscapes_dev', city), ('acdc_val', acdc)):
        path = out / f'{split}.csv'
        write_manifest(rows, path)
        validate_manifests([path], check_files=True)
        manifests[split] = sha256_file(path)
    plan = {'ticket': 'DG-02', 'seed': 42, 'candidate': candidate, 'dataset_roots': roots,
            'manifests': manifests, 'cases': list(CASE_IDS), 'device': 'cuda', 'dtype': 'float32',
            'ignore_index': 255, 'tta': False, 'scope': 'native-resolution labels'}
    if previous is not None and previous != plan:
        raise ValueError('Prepared evaluation plan changed. Use a new work directory.')
    write_json(plan_path, plan)
    print(f'INPUT CHECK PASS: B2 epoch {candidate["epoch"]}, SHA-256 {candidate["checksums"][WEIGHTS][:12]}, '
          f'{len(city)} Cityscapes dev + {len(acdc)} ACDC val', flush=True)


def check_case(out, plan, case):
    split, canvas_id = case.rsplit('_', 1)
    canvas = tuple(map(int, canvas_id.split('x')))
    path = out / 'evaluations' / case
    report = verify_evaluation(path, plan['candidate'], plan['manifests'][split], 'cuda',
                               canvas=canvas, expected_counts=SPLITS[split][1])
    state = read_json(path / 'run-state.json')
    if sha256_file(path / 'manifest.csv') != plan['manifests'][split]:
        raise ValueError(f'Archived manifest differs for {case}')
    return split, canvas_id, report, state


def export(out, destination, complete, report=False):
    temporary = destination.with_suffix('.partial.zip')
    files = [out / name for name in ('evaluation-plan.json', 'cityscapes_dev.csv', 'acdc_val.csv')]
    for case in complete:
        files.extend(path for path in sorted((out / 'evaluations' / case).rglob('*')) if path.is_file())
    if report:
        files.extend(path for path in sorted((out / 'report').iterdir()) if path.is_file())
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(out).as_posix())
    temporary.replace(destination)


def check_gpu(out):
    import torch
    from src.evaluation.runner import evaluate

    if not torch.cuda.is_available():
        raise RuntimeError('DG-02 requires CUDA. Enable a GPU in Kaggle Settings.')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    plan = read_json(out / 'evaluation-plan.json')
    checkpoint = out / 'checkpoint'
    if any(sha256_file(checkpoint / name) != checksum for name, checksum in plan['candidate']['checksums'].items()):
        raise ValueError('Prepared baseline changed')
    if any(sha256_file(out / f'{split}.csv') != checksum for split, checksum in plan['manifests'].items()):
        raise ValueError('Prepared manifest changed')
    print(f'GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}', flush=True)
    return torch, evaluate, plan


def smoke(out):
    torch, evaluate, _ = check_gpu(out)
    with (out / 'acdc_val.csv').open(encoding='utf-8', newline='') as handle:
        sample = next(row for row in csv.DictReader(handle) if row['domain'] == 'night')
    manifest = out / 'smoke-acdc-night.csv'
    write_manifest([sample], manifest)
    for canvas in CANVASES:
        size = 'x'.join(map(str, canvas))
        try:
            test = evaluate(out / 'checkpoint', 'segformer', manifest, attempt_dir(out, 'smoke'),
                            canvas=canvas, device='cuda', expected_counts={'night': 1}, expected_split='val')
        except torch.OutOfMemoryError as error:
            raise RuntimeError(f'DG-02 GPU smoke ran out of VRAM at {size}') from error
        print(f'GPU SMOKE PASS: {size} | {test["peak_allocated_bytes"] / 2**20:.0f} MiB | output at original label size', flush=True)


def restore(out, archive_path, plan, gpu):
    with ZipFile(archive_path) as archive:
        if json.loads(archive.read('evaluation-plan.json')) != plan:
            raise ValueError('The progress ZIP belongs to a different checkpoint, plan, or dataset mount')
        names = set(archive.namelist())
        for case in CASE_IDS:
            prefix = f'evaluations/{case}/'
            destination = out / 'evaluations' / case
            if destination.exists() or prefix + 'run-state.json' not in names:
                continue
            split, canvas_id = case.rsplit('_', 1)
            canvas = tuple(map(int, canvas_id.split('x')))
            counts = SPLITS[split][1]
            files = ['run-state.json', 'metrics.json', 'manifest.csv']
            files += [f'confusions/{i:04d}.npy' for i in range(sum(counts.values()))]
            files += [f'panels/{domain}.png' for domain in counts]
            work = attempt_dir(out, case)
            for name in files:
                path = work / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(prefix + name) as source, path.open('wb') as target:
                    shutil.copyfileobj(source, target)
            verify_evaluation(work, plan['candidate'], plan['manifests'][split], 'cuda',
                              canvas=canvas, expected_counts=counts)
            if read_json(work / 'run-state.json')['gpu_name'] != gpu:
                raise ValueError('Select the same GPU model as the saved timing run')
            work.rename(destination)


def run(out, output, resume_input=None):
    torch, evaluate, plan = check_gpu(out)
    evaluations = out / 'evaluations'
    evaluations.mkdir(exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    if resume_input is not None:
        restore(out, resume_input, plan, gpu)
    completed = [case for case in CASE_IDS if (evaluations / case).is_dir()]
    for case in completed:
        _, _, _, state = check_case(out, plan, case)
        if state.get('gpu_name') != gpu:
            raise ValueError('The current GPU model differs from the saved timing run')
    for index, case in enumerate(CASE_IDS, start=1):
        if case in completed:
            print(f'[{index}/4] {case}: verified existing result', flush=True)
            continue
        split, size = case.rsplit('_', 1)
        canvas = tuple(map(int, size.split('x')))
        expected_split, counts = SPLITS[split]
        work = attempt_dir(out, case)
        print(f'[{index}/4] {case}', flush=True)
        try:
            evaluate(out / 'checkpoint', 'segformer', out / f'{split}.csv', work, canvas=canvas,
                     device='cuda', expected_counts=counts, expected_split=expected_split, warmup_samples=2)
        except torch.OutOfMemoryError as error:
            raise RuntimeError(f'DG-02 ran out of VRAM on {case}. Completed cases are saved in the progress ZIP.') from error
        result = verify_evaluation(work, plan['candidate'], plan['manifests'][split], 'cuda',
                                   canvas=canvas, expected_counts=counts)
        work.rename(evaluations / case)
        completed.append(case)
        export(out, output / 'dg02_resolution_progress_seed42.zip', completed)
        print(f'{case}: {result["miou"]:.2%} mIoU', flush=True)


def summarize(out, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from src.evaluation.metrics import scores

    plan = read_json(out / 'evaluation-plan.json')
    scopes = {}
    timing, per_class, reference_support = [], [], {}
    for case in CASE_IDS:
        split, canvas, report, state = check_case(out, plan, case)
        elapsed = report['evaluation_seconds']
        timing.append({'dataset': split, 'canvas': canvas, 'gpu': state['gpu_name'], 'torch': state['torch'],
                       'images': report['n_images'], 'warmup_seconds': state['warmup_seconds'],
                       'evaluation_seconds': elapsed, 'evaluation_ms_per_image': 1000 * elapsed / report['n_images'],
                       'peak_vram_mib': report['peak_allocated_bytes'] / 2**20})
        by_domain = {name: np.zeros((19, 19), dtype=np.int64) for name in SPLITS[split][1]}
        with (out / f'{split}.csv').open(encoding='utf-8', newline='') as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                item = out / 'evaluations' / case / 'confusions' / f'{index:04d}.npy'
                conf = np.load(item, allow_pickle=False)
                if conf.shape != (19, 19) or not np.issubdtype(conf.dtype, np.integer) or (conf < 0).any():
                    raise ValueError(f'Invalid confusion matrix: {item}')
                support = conf.sum(1)
                if not np.array_equal(reference_support.setdefault((split, index), support), support):
                    raise ValueError(f'Label support changed between canvases: {split} image {index}')
                by_domain[row['domain']] += conf
        comparisons = {'all': (sum(by_domain.values()), report)}
        if split == 'acdc_val':
            comparisons.update({domain: (conf, report['by_domain'][domain]) for domain, conf in by_domain.items()})
        for domain, (conf, recorded) in comparisons.items():
            scores_again = scores(torch.from_numpy(conf))
            if (not math.isclose(scores_again['miou'], recorded['miou'], rel_tol=0, abs_tol=1e-12)
                    or scores_again['per_class_iou'] != recorded['per_class_iou']):
                raise ValueError(f'Metric mismatch for {case}/{domain}')
            scopes.setdefault((split, domain), {})[canvas] = scores_again['miou']
            for class_id, label in enumerate(CLASS_NAMES):
                gt, predicted = int(conf[class_id].sum()), int(conf[:, class_id].sum())
                tp = int(conf[class_id, class_id])
                per_class.append({'dataset': split, 'domain': domain, 'canvas': canvas, 'class': label,
                                  'iou': scores_again['per_class_iou'][class_id], 'recall': tp / gt if gt else None,
                                  'precision': tp / predicted if predicted else None, 'gt_pixels': gt})

    miou = [{'dataset': split, 'domain': domain, 'miou_512x1024': pair['512x1024'],
             'miou_768x1536': pair['768x1536'], 'delta_pp': 100 * (pair['768x1536'] - pair['512x1024'])}
            for (split, domain), pair in scopes.items()]
    report_dir = out / 'report'
    report_dir.mkdir(exist_ok=True)
    write_csv(report_dir / 'miou.csv', miou)
    write_csv(report_dir / 'per_class.csv', per_class)
    write_csv(report_dir / 'timing.csv', timing)
    class_index = {(row['dataset'], row['domain'], row['class'], row['canvas']): row for row in per_class}
    target_deltas = []
    for dataset, domain in scopes:
        for label in TARGET_CLASSES:
            low = class_index[dataset, domain, label, '512x1024']
            high = class_index[dataset, domain, label, '768x1536']
            row = {'dataset': dataset, 'domain': domain, 'class': label, 'gt_pixels': low['gt_pixels']}
            for metric in ('iou', 'recall', 'precision'):
                a, b = low[metric], high[metric]
                row.update({f'{metric}_512x1024': a, f'{metric}_768x1536': b,
                            f'{metric}_delta_pp': 100 * (b - a) if a is not None and b is not None else None})
            target_deltas.append(row)
    write_csv(report_dir / 'target_class_deltas.csv', target_deltas)

    ticks = ['Cityscapes\nval nội bộ', 'ACDC\ntoàn tập', 'Sương mù', 'Đêm', 'Mưa', 'Tuyết']
    positions = np.arange(len(miou))
    fig, ax = plt.subplots(figsize=(9, 4.8), layout='constrained')
    for index, (size, color) in enumerate((('512x1024', '#385d86'), ('768x1536', '#c66935'))):
        ax.bar(positions + (index - .5) * .34, [100 * row[f'miou_{size}'] for row in miou],
               width=.32, label=size.replace('x', ' × '), color=color)
    ax.set_xticks(positions, ticks)
    ax.set_ylabel('mIoU (%)')
    ax.set_title('DG-02 · Cùng checkpoint, hai độ phân giải')
    ax.grid(axis='y', alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(report_dir / 'comparison.png', dpi=155)
    plt.close(fig)
    write_json(report_dir / 'verification.json', {**plan, 'status': 'complete', 'evaluations': len(CASE_IDS),
               'confusions_verified': sum(row['images'] for row in timing), 'matched_label_support_per_image': True,
               'timing_scope': 'End-to-end evaluation after warmup. Includes file I/O and metrics.'})
    final = output / 'dg02_resolution_comparison_seed42.zip'
    export(out, final, CASE_IDS, report=True)
    print(f'COMPLETE: 4 evaluations | {final}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'smoke', 'run', 'summarize'))
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume-input', type=Path)
    for name in ('baseline-input', 'cityscapes-root', 'acdc-root'):
        parser.add_argument(f'--{name}', type=Path)
    args = parser.parse_args()
    if args.phase == 'prepare':
        if any(path is None for path in (args.baseline_input, args.cityscapes_root, args.acdc_root)):
            parser.error('prepare requires the three inputs')
        prepare(args.baseline_input, args.cityscapes_root, args.acdc_root, args.work)
    elif args.phase == 'smoke':
        smoke(args.work)
    else:
        if args.output is None:
            parser.error('run and summarize require --output')
        args.output.mkdir(parents=True, exist_ok=True)
        if args.phase == 'run':
            run(args.work, args.output, args.resume_input)
        else:
            summarize(args.work, args.output)


if __name__ == '__main__':
    main()
