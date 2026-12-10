"""Build the two foundation-model Kaggle launchers (two arms each) and their shared code ZIP.

Run: python -m scripts.build_foundation_notebooks
"""
import ast
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    'dinov2': ('08_foundation_dinov2.ipynb', 'DINOv2-B/14: đóng băng → + Rein', 'dinov2_frozen → dinov2_rein'),
    'clip': ('09_foundation_clip_text.ipynb', 'CLIP-B/16 + Rein → + style từ văn bản', 'clip_rein → clip_rein_text'),
}
BUNDLE = ROOT/'outputs/kaggle/project-code-foundation.zip'
EVAL_NOTEBOOK = 'eval_foundation_val.ipynb'

SETTINGS = """from pathlib import Path
# Chỉ sửa khi auto-find không rõ. Hai tài khoản dùng CÙNG code ZIP.
CODE_INPUT = Path('/kaggle/input')  # project-code-foundation.zip hoặc thư mục code đã giải nén
CITYSCAPES_ROOT = None              # Thư mục chứa leftImg8bit/train và gtFine/train; None = tự tìm
RESUME_INPUT = None                 # Lượt đầu: None. Chạy tiếp: Path('...') tới ZIP kết quả CÙNG NHÓM
"""

RESTORE = '''
import hashlib, zipfile
CODE_MARKERS = ('scripts/run_foundation_suite.py', 'src/foundation/model.py', 'configs/foundation/foundation.yaml')
SPLIT_FILES = ('configs/dg_v2/splits/fit.csv', 'configs/dg_v2/splits/dev.csv')
MARKERS = CODE_MARKERS + SPLIT_FILES

def restore_resume_source(snapshot, code, repo):
    """Resume: code from the result's frozen source.zip; the two reference split CSVs (not in that
    snapshot, which keeps only .py/.yaml/.json) from the attached code input, checked by SHA-256."""
    global MARKERS
    saved, MARKERS = MARKERS, CODE_MARKERS
    try:
        copy_source(snapshot, repo)
    finally:
        MARKERS = saved
    code = Path(code)
    for name in SPLIT_FILES:
        if (Path(repo)/name).is_file():
            data = (Path(repo)/name).read_bytes()
        elif code.is_dir():
            data = (code/name).read_bytes()
        else:
            with zipfile.ZipFile(code) as z: data = z.read(name)
        if hashlib.sha256(data).hexdigest() != SPLIT_SHA256[name]:
            raise ValueError('Reference split differs from the frozen DG-v2 split: ' + name)
        (Path(repo)/name).parent.mkdir(parents=True, exist_ok=True)
        (Path(repo)/name).write_bytes(data)
'''

SETUP = '''
import os, sys, time, json, shutil, subprocess
if not globals().get('_FOUNDATION_BOOTSTRAP_DONE'): STARTED = time.monotonic()
BASE = Path('/kaggle/working')
WORK = BASE/f'foundation_{GROUP}_seed42'
REPO = BASE/f'project_foundation_{GROUP}'
ARCHIVE = BASE/f'foundation_{GROUP}_seed42.zip'
os.environ['HF_HOME'] = str(BASE/'hf_cache')  # Backbone download stays inside this session
if globals().get('_FOUNDATION_BOOTSTRAP_DONE'):
    assert (str(CODE_INPUT), str(RESUME_INPUT)) == _FOUNDATION_SETTINGS, 'Đã đổi input giữa phiên; dùng phiên mới'
    CITYSCAPES_ROOT = _FOUNDATION_CITY
    print('Dùng lại code và checkpoint trong phiên hiện tại.')
else:
    assert not WORK.exists() and not REPO.exists(), f'Thư mục đã có: {WORK}. Giữ kết quả trước; dùng phiên mới.'
    if RESUME_INPUT is None:
        copy_source(resolve_source(CODE_INPUT, Path('/kaggle/input')), REPO)
    else:
        previous = Path(RESUME_INPUT)
        if previous.is_file(): extract_safe(previous, WORK)
        else:
            found = [previous] if (previous/'suite_plan.json').is_file() else [p.parent for p in previous.rglob('suite_plan.json')]
            assert len(found) == 1, 'Đặt RESUME_INPUT vào đúng một kết quả foundation'
            shutil.copytree(found[0], WORK)
        plan = json.loads((WORK/'suite_plan.json').read_text())
        assert plan['protocol'] == 'cityscapes_groupdev_foundation_v1' and plan['group'] == GROUP, 'Sai nhóm kết quả'
        restore_resume_source(WORK/'source.zip' if (WORK/'source.zip').exists() else WORK/'source',
            resolve_source(CODE_INPUT, Path('/kaggle/input')), REPO)
        import hashlib
        assert all(hashlib.sha256((REPO/n).read_bytes()).hexdigest() == h for n, h in plan['source_hashes'].items()), 'Source changed'
        if CITYSCAPES_ROOT is not None:
            assert Path(CITYSCAPES_ROOT) == Path(plan['city_root']), 'Resume cần đúng Cityscapes mount cũ'
        CITYSCAPES_ROOT = Path(plan['city_root'])
    if CITYSCAPES_ROOT is None:
        found = sorted({p.parent for p in Path('/kaggle/input').rglob('leftImg8bit')
            if (p/'train').is_dir() and (p.parent/'gtFine/train').is_dir()})
        assert len(found) == 1, f'Đặt CITYSCAPES_ROOT: {found}'
        CITYSCAPES_ROOT = found[0]
    assert all((Path(CITYSCAPES_ROOT)/n).is_dir() for n in ['leftImg8bit/train', 'gtFine/train']), 'Thiếu Cityscapes train'
    _FOUNDATION_SETTINGS = (str(CODE_INPUT), str(RESUME_INPUT)); _FOUNDATION_CITY = Path(CITYSCAPES_ROOT)
    _FOUNDATION_BOOTSTRAP_DONE = True
os.chdir(REPO); sys.path.insert(0, str(REPO))
os.environ.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
def run(*args): subprocess.run([sys.executable, '-u', *map(str, args)], check=True, cwd=REPO)
print('Cityscapes:', CITYSCAPES_ROOT, '| Group:', GROUP)
'''

INSTALL = """run('-m', 'pip', 'install', 'transformers==4.57.6', 'numpy>=1.26,<3', 'Pillow==11.3.0',
    'PyYAML>=6,<7', 'matplotlib>=3.8,<4', 'safetensors>=0.4', 'huggingface_hub>=0.34')
import torch
assert torch.cuda.is_available(), 'Bật GPU'
assert tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) >= (2, 6), 'Cần PyTorch>=2.6'
print('GPU:', torch.cuda.get_device_name(0), 'Torch:', torch.__version__)
"""

EVAL_SETTINGS = """from pathlib import Path
CODE_INPUT = Path('/kaggle/input')  # project-code-foundation.zip hoặc thư mục đã giải nén
RESULT_INPUT = None                # ZIP hoặc thư mục kết quả Foundation, dùng Copy path khi có nhiều bản
CITYSCAPES_ROOT = None              # thư mục chứa leftImg8bit/val và gtFine/val
ACDC_ROOT = None                    # thư mục chứa ảnh và nhãn ACDC val
ARM = None                          # None chấm mọi arm đã đủ 20 epoch trong input
"""

EVAL_SETUP = '''
import json, os, subprocess, sys, tempfile

MARKERS = ('scripts/evaluate_foundation.py', 'src/foundation/model.py', 'configs/dg_v2/splits/fit.csv')
BASE = Path('/kaggle/working')
INPUT = Path('/kaggle/input')


def result_plan(path):
    if path.is_dir() and (path / 'suite_plan.json').is_file():
        plan = json.loads((path / 'suite_plan.json').read_text())
    elif path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            plan = json.loads(archive.read('suite_plan.json')) if 'suite_plan.json' in archive.namelist() else {}
    else:
        plan = {}
    return plan if plan.get('protocol') == 'cityscapes_groupdev_foundation_v1' else None


hint = INPUT if RESULT_INPUT is None else Path(RESULT_INPUT)
result = hint
plan = result_plan(result)
if plan is None:
    possible = {p.parent for p in hint.rglob('suite_plan.json')} | set(hint.rglob('foundation_*.zip'))
    matches = [path for path in sorted(possible) if result_plan(path)]
    if len(matches) != 1:
        raise ValueError(f'Điền RESULT_INPUT đến đúng một ZIP hoặc thư mục kết quả Foundation. Tìm thấy: {matches}')
    result = matches[0]
    plan = result_plan(result)
if plan['group'] not in ('dinov2', 'clip') or type(plan['seed']) is not int:
    raise ValueError('Kết quả Foundation thiếu nhóm hoặc seed hợp lệ')

city = Path(CITYSCAPES_ROOT) if CITYSCAPES_ROOT is not None else None
if city is None:
    matches = sorted({p.parent for p in INPUT.rglob('leftImg8bit') if (p / 'val').is_dir()
                      and (p.parent / 'gtFine' / 'val').is_dir()})
    if len(matches) != 1:
        raise ValueError(f'Điền CITYSCAPES_ROOT đến thư mục có leftImg8bit/val và gtFine/val. Tìm thấy: {matches}')
    city = matches[0]

TEMP = tempfile.TemporaryDirectory(prefix='foundation-eval-')
REPO = Path(TEMP.name) / 'code'
copy_source(resolve_source(CODE_INPUT, INPUT), REPO)
os.environ.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')


def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], check=True, cwd=REPO)


print('Checkpoint input:', result, '| Cityscapes:', city)
'''

EVAL_RUN = '''
from IPython.display import FileLink, display
suffix = ARM or 'complete'
if suffix not in ('complete', 'dinov2_frozen', 'dinov2_rein', 'clip_rein', 'clip_rein_text'):
    raise ValueError('ARM phải là tên lượt Foundation hợp lệ')
out = BASE / f"foundation_{plan['group']}_seed{plan['seed']}_{suffix}_val"
archive = out.with_suffix('.zip')
args = ['-m', 'scripts.evaluate_foundation', '--source', result, '--city', city,
        '--out', out, '--archive', archive]
if ACDC_ROOT is not None:
    args.extend(['--acdc', ACDC_ROOT])
if ARM is not None:
    args.extend(['--arm', ARM])
run(*args)
display(FileLink(str(archive)))
'''

PREPARE = """run('-m', 'scripts.run_foundation_suite', '--city', CITYSCAPES_ROOT, '--root', WORK,
    '--archive', ARCHIVE, '--group', GROUP, '--prepare-only')
plan = json.loads((WORK/'suite_plan.json').read_text())
print('INPUT CHECK PASS. Hai thí nghiệm trong nhóm:', plan['arms'])
"""

SMOKE = """# Tải backbone đã chốt, chạy 1 batch thật để đo bộ nhớ/tốc độ trước khi train dài.
import yaml, torch
from src.foundation.model import FoundationSegmenter, default_config, parameter_report
rules = yaml.safe_load(open('configs/foundation/foundation.yaml'))
spec = rules['arms'][plan['arms'][-1]]
model = FoundationSegmenter(default_config(spec['backbone'], spec['adapter'])).cuda().train()
print(spec['backbone'], 'revision', model.config_dict['backbone_revision'], parameter_report(model))
x = torch.randn(2, 3, 512, 1024, device='cuda'); y = torch.randint(0, 19, (2, 512, 1024), device='cuda')
torch.cuda.reset_peak_memory_stats(); t = time.time()
with torch.autocast('cuda', dtype=torch.float16):
    loss = model(pixel_values=x, labels=y).loss
loss.backward(); torch.cuda.synchronize()
print(f'1 train step batch2: {time.time()-t:.2f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB')
del model, x, y, loss; torch.cuda.empty_cache()
"""

EXECUTE = """remaining = 10 - (time.monotonic() - STARTED)/3600
if remaining > 0:
    run('-m', 'scripts.run_foundation_suite', '--city', CITYSCAPES_ROOT, '--root', WORK,
        '--archive', ARCHIVE, '--group', GROUP, '--session-hours', remaining)
else: print('Setup đã dùng hết cửa sổ phiên. Giữ ZIP và chạy tiếp ở phiên mới.')
"""

SUMMARY = """from IPython.display import FileLink, display
status = json.loads((WORK/'suite_status.json').read_text())
print('Group:', status['group'], 'Status:', status['status'])
for job in status['jobs']: print(job)
print('Download:', ARCHIVE); display(FileLink(str(ARCHIVE)))
if status['status'] != 'suite_complete': print('Giữ ZIP; mở phiên mới cùng notebook, đặt RESUME_INPUT để chạy tiếp.')
"""


def intro(group, title, sequence):
    extra = ('\\n\\n**Arm thứ hai trước khi train sẽ tạo style bank** từ 256 ảnh fit + 4 câu mô tả '
             '(đêm, sương, mưa, tuyết), khoảng 10–20 phút; không đọc ảnh ACDC.') if group == 'clip' else ''
    return (f'# Foundation DG · {title}\n\n'
        f'**Nhóm `{group}`: {sequence}. Mỗi thí nghiệm 20 epoch, backbone đóng băng, chỉ train Rein + head.** '
        'Cùng split fit2380/dev595, augmentation baseline và cách chọn checkpoint như DG v2 B2, '
        'để so trực tiếp với bốn lượt B2.\\n\\n'
        '**Hai input: code ZIP `project-code-foundation.zip` + Cityscapes train2975.** Bật GPU và Internet '
        '(tải backbone từ Hugging Face), giữ Private. Chạy tới bước đo 1 batch để xem bộ nhớ/tốc độ, '
        'rồi Save Version → Save & Run All.\\n\\n'
        'Sau mỗi epoch đã commit: lưu best/last, optimizer/scheduler/scaler/RNG và ZIP. Chỉ lưu Rein + head; '
        'backbone được tải lại và kiểm SHA-256. Dev chạy mỗi 2 epoch và epoch cuối. '
        'Gần cửa sổ 10 giờ tự dừng; tải ZIP rồi chạy tiếp với RESUME_INPUT.' + extra).replace('\\n', '\n')


def restore_code():
    import hashlib
    hashes = {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
              for n in ('configs/dg_v2/splits/fit.csv', 'configs/dg_v2/splits/dev.csv')}
    return f'\nSPLIT_SHA256 = {hashes!r}' + RESTORE


def build():
    bootstrap = (ROOT/'scripts/kaggle_bootstrap.py').read_text(encoding='utf-8')
    notebook_dir = ROOT / 'notebooks' / 'foundation'
    notebook_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for group, (name, title, sequence) in NOTEBOOKS.items():
        parts = [('markdown', intro(group, title, sequence)), ('code', SETTINGS),
            ('code', f'GROUP = {group!r}\n' + bootstrap + restore_code() + SETUP), ('code', INSTALL),
            ('markdown', '## 1. Kiểm input và chuẩn bị split\nChỉ đọc Cityscapes train; không đọc official val/test hay ACDC.'),
            ('code', PREPARE),
            ('markdown', '## 2. Đo nhanh 1 batch trên GPU\nNếu báo hết bộ nhớ, dừng lại và gửi log; không tự giảm cấu hình.'),
            ('code', SMOKE),
            ('markdown', f'## 3. Tự chạy hai thí nghiệm: {sequence}'), ('code', EXECUTE),
            ('markdown', '## 4. Tải ZIP của nhóm này\nDùng notebook eval_foundation_val.ipynb để chấm best đã khóa của các lượt đủ 20 epoch.'),
            ('code', SUMMARY)]
        paths.append(write_notebook(notebook_dir / name, f'foundation-{group}', parts))
    parts = [('markdown', '''# Foundation · Chấm Cityscapes val500 và ACDC val406

Gắn ZIP code Foundation, ZIP kết quả train của nhóm DINOv2 hoặc CLIP, Cityscapes và ACDC. Bật GPU và Internet để tải đúng revision backbone của checkpoint. Notebook chấm best đã chọn từ validation nội bộ của mỗi arm đủ 20 epoch. ZIP kết quả có summary.csv và IoU từng lớp. Giữ output riêng tư vì có ảnh minh họa.
'''), ('code', EVAL_SETTINGS), ('code', bootstrap + EVAL_SETUP),
             ('code', INSTALL), ('code', EVAL_RUN)]
    paths.append(write_notebook(notebook_dir / EVAL_NOTEBOOK, 'foundation-eval', parts))
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE, 'w', zipfile.ZIP_DEFLATED) as z:
        for directory in ('src', 'scripts', 'configs', 'tests'):
            for p in sorted((ROOT/directory).rglob('*')):
                if p.is_file() and p.suffix in {'.py', '.yaml', '.yml', '.json', '.csv'}:
                    z.write(p, p.relative_to(ROOT).as_posix())
        for name in ('requirements.txt', 'pyproject.toml', 'THIRD_PARTY_NOTICES.md', 'third_party/transformers/LICENSE'):
            z.write(ROOT/name, name)
    for path in [*paths, BUNDLE]:
        print(path)
    return paths


def write_notebook(path, prefix, parts):
    cells = []
    for i, (kind, text) in enumerate(parts):
        if kind == 'code':
            ast.parse(text)
        cell = dict(cell_type=kind, id=f'{prefix}-{i:02d}', metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    return path


if __name__ == '__main__':
    build()
