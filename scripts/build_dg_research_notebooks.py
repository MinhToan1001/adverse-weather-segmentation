"""Generate one GPU Kaggle notebook per model and research strategy."""

import argparse
import ast
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'segformer_b2': 'SegFormer-B2',
    'deeplabv3plus_resnet50': 'DeepLabV3+–ResNet50',
    'segnext_b': 'SegNeXt-B',
}
PRIMARY_MODELS = ('segformer_b2', 'segnext_b')
STRATEGIES = {
    's0': ('Baseline', 'Cross-entropy + Dice trên ảnh Cityscapes và các phiên bản tăng cường.'),
    's1': ('Căn chỉnh đặc trưng encoder', 'Thêm loss căn chỉnh hiệp phương sai giữa hai phiên bản của cùng cảnh.'),
    's2': ('Học tương phản theo lớp', 'Thêm loss tương phản có nhãn trên đặc trưng decoder, với số mẫu được giới hạn theo lớp.'),
    's3': ('Kết hợp encoder và decoder', 'Bật đồng thời căn chỉnh hiệp phương sai và học tương phản theo lớp.'),
    's4': ('Trộn phổ Fourier', 'Thay một phần view tăng cường bằng phép trộn biên độ tần số thấp của hai ảnh Cityscapes cùng batch.'),
    's5': ('Chưng cất đặc trưng từ DINOv2', 'DINOv2-B đóng băng hướng dẫn đặc trưng decoder trong lúc train. Model đánh giá chạy độc lập.'),
}
FOLLOW_UPS = ('s4', 's5')


INPUTS = '''from pathlib import Path

# Giữ None để tự tìm một input hợp lệ. Nếu có nhiều bản, điền đường dẫn từ Copy path.
CODE_INPUT = None       # project-code.zip hoặc thư mục có src/, scripts/, configs/
CITYSCAPES_ROOT = None  # Thư mục chứa leftImg8bit/ và gtFine/ với đủ train/val
ACDC_ROOT = None        # Thư mục chứa rgb_anon_trainvaltest/ và gt_trainval/
RESUME_INPUT = None     # ZIP hoặc thư mục output của đúng notebook này

# Thời gian tối đa cho phiên GPU này, tổng số epoch của thí nghiệm vẫn là 20.
SESSION_HOURS = 9.5
'''


BOOTSTRAP = '''
import json
import os
import subprocess
import sys
import tempfile

MARKERS = (
    'scripts/evaluate_dg_research.py',
    'training_code/pyproject.toml',
    'scripts/run_dg_research.py',
    'src/training/research_dg_losses.py',
    'src/models/segnext_b.py',
)
SEED = 42
INPUT = Path('/kaggle/input')
WORKING = Path('/kaggle/working')
RUN_ID = f'dg_research_{MODEL}_{STRATEGY}_seed{SEED}'
WORK = WORKING / RUN_ID
ARCHIVE = WORKING / f'{RUN_ID}.zip'
CITYSCAPES_MARKERS = ('leftImg8bit/train', 'leftImg8bit/val', 'gtFine/train', 'gtFine/val')
ACDC_MARKERS = ('rgb_anon_trainvaltest/rgb_anon', 'gt_trainval/gt')


def acdc_root(hint):
    candidates = [Path(hint)] if hint is not None else sorted({
        p.parent for p in INPUT.rglob('rgb_anon_trainvaltest') if p.is_dir()})
    matches = [p for p in candidates if all((p / name).is_dir() for name in ACDC_MARKERS)]
    if len(matches) != 1:
        raise ValueError(f'Set ACDC_ROOT to one directory containing rgb_anon_trainvaltest/ and gt_trainval/. Found {matches}.')
    return matches[0].absolute()


def cityscapes_root(hint):
    if hint is not None:
        candidates = [Path(hint)]
    else:
        candidates = sorted({folder.parent for folder in INPUT.rglob('leftImg8bit') if folder.is_dir()})
    matches = [path for path in candidates if all((path / name).is_dir() for name in CITYSCAPES_MARKERS)]
    if len(matches) != 1:
        raise ValueError(f'Set CITYSCAPES_ROOT to one Cityscapes directory with train/val image and label pairs. Found {matches}.')
    return matches[0].absolute()


def read_plan(path):
    if path.is_dir():
        plan = path / 'plan.json'
        return json.loads(plan.read_text(encoding='utf-8')) if plan.is_file() else None
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            if 'plan.json' in archive.namelist():
                return json.loads(archive.read('plan.json'))
    return None


def validate_resume_plan(plan):
    expected = dict(model=MODEL, strategy=STRATEGY, seed=SEED)
    if not isinstance(plan, dict) or any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Attach a result from the same model, strategy and seed. Expected {expected}.')


def resume_source(hint):
    path = Path(hint)
    plan = read_plan(path)
    if plan is not None:
        validate_resume_plan(plan)
        return path
    if not path.is_dir():
        raise ValueError(f'Could not read plan.json from RESUME_INPUT {path}.')
    candidates = sorted({p.parent for p in path.rglob('plan.json')} | set(path.rglob('dg_research_*.zip')))
    matches = []
    for candidate in candidates:
        plan = read_plan(candidate)
        if isinstance(plan, dict) and all(plan.get(key) == value for key, value in
                dict(model=MODEL, strategy=STRATEGY, seed=SEED).items()):
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError(f'Set RESUME_INPUT to one matching result ZIP or folder. Found {matches}.')
    return matches[0]


ACDC = acdc_root(ACDC_ROOT)
CITY = None if EVAL_ONLY else cityscapes_root(CITYSCAPES_ROOT)
source_hint = INPUT if CODE_INPUT is None else Path(CODE_INPUT)
if not source_hint.exists():
    raise ValueError(f'Code input does not exist at {source_hint}.')
SOURCE = resolve_source(source_hint, source_hint)

if EVAL_ONLY:
    if RESULT_INPUT is None:
        RESULT_INPUT = INPUT
    RESULT = resume_source(RESULT_INPUT)
elif RESUME_INPUT is not None:
    if WORK.exists():
        raise ValueError(f'{WORK} already exists. Set RESUME_INPUT=None to use that live workspace, or open a fresh session to restore an archive.')
    previous = resume_source(RESUME_INPUT)
    with tempfile.TemporaryDirectory(prefix='.dg-research-restore-', dir=WORKING) as staging:
        restored = Path(staging) / 'workspace'
        if previous.is_file():
            extract_safe(previous, restored)
        else:
            shutil.copytree(previous, restored)
        validate_resume_plan(read_plan(restored))
        restored.rename(WORK)
    print('Restored workspace from', previous)
elif WORK.exists() and (WORK / 'plan.json').is_file():
    validate_resume_plan(read_plan(WORK))
    print('Continuing live workspace', WORK)

# Keep the imported source outside Kaggle Output. The runner verifies source hashes on resume.
SOURCE_TEMP = tempfile.TemporaryDirectory(prefix=RUN_ID + '-')
REPO = Path(SOURCE_TEMP.name) / 'project'
copy_source(SOURCE, REPO)
if SOURCE.is_dir():
    shutil.copytree(SOURCE / 'training_code', REPO / 'training_code')
ENV = os.environ.copy()
ENV.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')


def run(*args, training=False):
    directory = REPO / 'training_code' if training else REPO
    subprocess.run([sys.executable, '-u', *map(str, args)], cwd=directory, env=ENV, check=True)


print('Source', SOURCE)
print('ACDC validation', ACDC)
if EVAL_ONLY:
    print('Frozen result', RESULT)
else:
    print('Cityscapes', CITY)
    print('Run', RUN_ID, '| 20 epochs | Cityscapes training')
'''


INSTALL = '''run('-c', 'import torch; assert torch.cuda.is_available(), "Enable a GPU accelerator in Kaggle"; '
    'assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 6), "PyTorch >= 2.6 required"; '
    'print(torch.__version__, torch.cuda.get_device_name(0))')
run('-m', 'pip', 'install', '--disable-pip-version-check', 'transformers==4.57.6',
    'numpy>=1.26,<3', 'Pillow>=10,<12', 'PyYAML>=6,<7', 'tqdm>=4.66,<5', 'safetensors>=0.4',
    'matplotlib>=3.8,<4')
run('-c', 'import torch, torchvision; print("torchvision", torchvision.__version__)')
'''


TRAIN = '''from IPython.display import FileLink, display

try:
    run('-m', 'scripts.run_dg_research', '--model', MODEL, '--strategy', STRATEGY,
        '--cityscapes-root', CITY, '--workspace', WORK, '--archive', ARCHIVE,
        '--session-hours', SESSION_HOURS, training=True)
finally:
    status_path = WORK / 'status.json'
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding='utf-8'))
        print('Status', status.get('status'), '| completed epochs', status.get('completed_epochs'), '/20')
    if ARCHIVE.is_file():
        print('Download or preserve', ARCHIVE)
        display(FileLink(str(ARCHIVE)))
'''

EVALUATE = '''from IPython.display import FileLink, display

def evaluate_acdc(source):
    report = WORKING / f'{RUN_ID}_acdc_val'
    archive = report.with_suffix('.zip')
    run('-m', 'scripts.evaluate_dg_research', '--model', MODEL, '--strategy', STRATEGY,
        '--source', source, '--acdc-root', ACDC, '--out', report, '--archive', archive)
    display(FileLink(str(archive)))

if EVAL_ONLY:
    evaluate_acdc(RESULT)
else:
    status = json.loads((WORK / 'status.json').read_text(encoding='utf-8'))
    if status.get('status') == 'training_complete' and status.get('completed_epochs') == 20:
        evaluate_acdc(WORK)
    else:
        print('Đã lưu tiến độ train. ACDC sẽ được chấm sau khi đủ 20 epoch.')
'''


def make_cell(kind, source, index):
    cell = dict(id=f'research-dg-{index}', cell_type=kind, metadata={}, source=source.splitlines(True))
    if kind == 'code':
        ast.parse(source)
        cell.update(outputs=[], execution_count=None)
    return cell


def build(model, strategy, *, eval_only=False, configurable=False):
    model_label = MODELS[model]
    strategy_label, description = STRATEGIES[strategy]
    source_bootstrap = (ROOT / 'scripts/kaggle_bootstrap.py').read_text(encoding='utf-8')
    intro = f'''# {model_label} · {strategy.upper()} {strategy_label}

{description}

Notebook này chạy **một thí nghiệm độc lập, 20 epoch, seed 42**. Cityscapes train 2.975 ảnh dùng để học. Cityscapes val 500 ảnh dùng chọn checkpoint tốt nhất. Khi hoàn tất, notebook tự chấm checkpoint đã khóa trên **406 ảnh ACDC validation**.

## Input và GPU

1. Tạo notebook Kaggle riêng và import file này. Chọn GPU và bật Internet để cài thư viện, tải encoder ImageNet. Mỗi thí nghiệm chạy trên một GPU.
2. Gắn **Cityscapes**, **ACDC** và **project-code-dg-research-acdc.zip**. Dataset đã tự giải nén từ ZIP cũng dùng được. Nếu có nhiều bản input, tra Copy path và sửa biến tương ứng ở cell dưới.
3. Chọn **Save Version → Save & Run All** để chạy nền. Lượt đầu giữ `RESUME_INPUT = None`.
'''
    recover = '''## Giữ output và tiếp tục

Thư mục `run` chứa `last/` để train tiếp và `best/` để chấm điểm. Khi đủ 20 epoch, runner ghi `frozen_candidate.json` để khóa checkpoint đánh giá.

Tải ZIP có tên đúng model và chiến thuật từ phần **Output**. Runner ghi ZIP sau epoch đầu, định kỳ và khi dừng có kiểm soát. Sau khi mất phiên giữa một epoch, chỉ dùng được ZIP đã được Kaggle lưu hoặc bạn đã tải. Phần sau checkpoint trong ZIP cần chạy lại.

Để tiếp tục ở phiên mới, dùng **đúng notebook**, gắn cùng phiên bản code và Cityscapes, thêm kết quả trước làm input riêng tư, rồi điền `RESUME_INPUT` bằng đường dẫn tới ZIP hoặc thư mục kết quả đã giải nén. Giữ mount Cityscapes và định danh thí nghiệm như lượt trước. ZIP có checkpoint và dữ liệu nguồn đã chuẩn bị, nên giữ riêng tư.
'''
    mode = f'\n\nMODEL = {model!r}\nSTRATEGY = {strategy!r}\nEVAL_ONLY = {eval_only!r}\n'
    if eval_only:
        intro = f"""# {model_label} · {strategy.upper()} · Đánh giá ACDC

Chấm checkpoint tốt nhất đã khóa từ lượt train đủ 20 epoch. Gắn **ZIP kết quả của đúng lượt**, **ACDC** và **project-code-dg-research-acdc.zip**. Bật GPU và Internet rồi chạy toàn bộ. Điền `RESULT_INPUT` nếu có nhiều bản kết quả. Notebook xuất ZIP chỉ số riêng.
"""
        inputs = 'from pathlib import Path\n\nCODE_INPUT = None\nACDC_ROOT = None\nRESULT_INPUT = None\n'
        if configurable:
            intro = """# Chấm ACDC của một lượt S0–S5 đã hoàn tất

Gắn ZIP code, ACDC và kết quả huấn luyện của đúng model và chiến thuật. Điền MODEL và STRATEGY, chọn GPU rồi Run All. Notebook dùng checkpoint đã khóa và chỉ xuất điểm ACDC. Điểm Cityscapes val500 đã có trong output train.
"""
            inputs += f'MODEL = {model!r}  # segformer_b2 | segnext_b | deeplabv3plus_resnet50\n'
            inputs += f'STRATEGY = {strategy!r}  # s0 | s1 | s2 | s3 | s4 | s5\n'
            mode = '\n\nEVAL_ONLY = True\n'
        cells = [
            ('markdown', intro),
            ('code', inputs),
            ('code', source_bootstrap + mode + BOOTSTRAP),
            ('code', INSTALL),
            ('code', EVALUATE),
        ]
    else:
        cells = [
        ('markdown', intro),
        ('code', INPUTS),
        ('code', source_bootstrap + mode + BOOTSTRAP),
        ('code', INSTALL),
        ('markdown', '## Train hoặc tiếp tục từ checkpoint\n'),
        ('code', TRAIN),
        ('markdown', '## Đánh giá ACDC validation\n'),
        ('code', EVALUATE),
        ('markdown', recover),
        ]
    notebook = dict(
        cells=[make_cell(kind, source, index) for index, (kind, source) in enumerate(cells)],
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                      language_info=dict(name='python'), accelerator='GPU'),
    )
    name = f'eval_{model}_{strategy}_acdc.ipynb' if eval_only else f'{model}/{strategy}.ipynb'
    if configurable:
        name = 'eval_research_acdc.ipynb'
    target = ROOT / 'notebooks' / 'dg_research' / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return target


def build_all(models=PRIMARY_MODELS):
    return [build(model, strategy) for model in models for strategy in STRATEGIES
            if strategy not in FOLLOW_UPS or model in PRIMARY_MODELS] + [
        build('segnext_b', 's0', eval_only=True),
        build('segnext_b', 's0', eval_only=True, configurable=True),
    ]


def build_acdc_bundle(original, destination):
    from tempfile import TemporaryDirectory
    from scripts.build_kaggle_notebooks import build_code_bundle

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        evaluation = build_code_bundle(Path(temporary) / 'evaluation.zip')
        with ZipFile(evaluation) as current, ZipFile(original) as training, ZipFile(
                destination, 'w', ZIP_DEFLATED) as bundle:
            for archive, prefix in ((current, ''), (training, 'training_code/')):
                for name in archive.namelist():
                    bundle.writestr(prefix + name, archive.read(name))
    return destination


def build_gpu(models=PRIMARY_MODELS, training_code=None):
    from tempfile import TemporaryDirectory
    from scripts.build_kaggle_notebooks import build_code_bundle

    destination = ROOT / 'outputs/kaggle/dg_research/project-code-dg-research-acdc.zip'
    paths = build_all(models)
    for notebook_path in paths:
        print(notebook_path.relative_to(ROOT).as_posix())
    with TemporaryDirectory() as directory:
        original = training_code or build_code_bundle(Path(directory) / 'training.zip')
        if original.resolve() == destination.resolve():
            raise ValueError('--training-code must be the original code-only ZIP, separate from the output')
        print('Kaggle code bundle:', build_acdc_bundle(original, destination))
    return paths, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-code', type=Path,
                        help='Use the original code-only ZIP when resuming a historical run')
    parser.add_argument('--include-deeplab', action='store_true', help='Also generate the optional DeepLab controls')
    args = parser.parse_args()
    build_gpu(tuple(MODELS) if args.include_deeplab else PRIMARY_MODELS, args.training_code)


if __name__ == '__main__':
    main()
