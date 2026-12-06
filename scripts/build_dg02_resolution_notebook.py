"""Build the standalone Kaggle notebook for DG-02."""

import base64
from io import BytesIO
import json
from pathlib import Path
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/dg_followups/08_dg02_resolution_comparison.ipynb'

INPUTS = '''from pathlib import Path

# Giữ None để tự tìm. Nếu có nhiều bản, dán Copy path ở Kaggle bằng Path('...').
BASELINE_INPUT = None   # Output notebook 05: baseline_weights, best epoch 18
CITYSCAPES_ROOT = None  # Dataset chứa leftImg8bit/train và gtFine/train
ACDC_ROOT = None        # Dataset chứa rgb_anon_trainvaltest và gt_trainval
RESUME_INPUT = None     # Tuỳ chọn: ZIP tiến độ từ notebook DG-02
'''

INPUT_HELPERS = '''import hashlib
import json
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

import pandas as pd
from IPython.display import Image, Markdown, display

INPUT = Path('/kaggle/input')
WORK = Path('/tmp/dg02_resolution_seed42')
OUTPUT = Path('/kaggle/working')
AUDIT = json.loads((CODE / 'results/dg_v2_seed42/verification.json').read_text())
relative_best = Path('jobs/baseline/run/best')
expected_checkpoint = {'config.json': AUDIT['best_config_sha256'],
                       'model.safetensors': AUDIT['runs']['baseline']['best_weights_sha256']}

def unique(paths, setting):
    paths = sorted(set(paths))
    if len(paths) != 1:
        found = ', '.join(map(str, paths)) or '(chưa thấy)'
        raise ValueError(f'Kiểm tra Add Input hoặc chỉnh {setting} ở mục 1. Tìm được: {found}')
    return paths[0]

def find_root(explicit, marker, matches, setting):
    root = INPUT if explicit is None else Path(explicit)
    if matches(root):
        return root
    return unique((p.parent for p in root.rglob(marker) if matches(p.parent)), setting)

def verified_baseline(path):
    def verify(open_member):
        for name, expected in expected_checkpoint.items():
            with open_member(name) as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != expected:
                    return False
        return True

    try:
        if path.is_dir():
            return verify(lambda name: (path / name).open('rb'))
        with ZipFile(path) as archive:
            return verify(lambda name: archive.open((relative_best / name).as_posix()))
    except (BadZipFile, KeyError, OSError):
        return False

def select_baseline(paths):
    paths = sorted(set(paths), key=lambda path: (path.is_file(), str(path)))
    if len(paths) < 2:
        return unique(paths, 'BASELINE_INPUT')
    matches = [path for path in paths if verified_baseline(path)]
    if not matches:
        raise ValueError('Các bản tìm được đều sai SHA-256. Gắn output notebook 05 và chọn best epoch 18.')
    print(f'Tìm thấy {len(matches)}/{len(paths)} bản khớp SHA-256. Đã chọn: {matches[0]}')
    return matches[0]

def baseline_source(explicit):
    root = INPUT if explicit is None else Path(explicit)
    if root.is_file():
        return root
    if (root / relative_best / 'model.safetensors').is_file() or (root / 'model.safetensors').is_file():
        return root
    candidates = []
    expected_size = AUDIT['archives']['baseline_weights']['bytes']
    for path in root.rglob('*.zip'):
        if explicit is None and path.stat().st_size != expected_size and 'baseline_weights' not in path.name:
            continue
        try:
            with ZipFile(path) as archive:
                if (relative_best / 'model.safetensors').as_posix() in archive.namelist():
                    candidates.append(path)
        except (BadZipFile, OSError):
            continue
    folders = [p.parent for p in root.rglob('model.safetensors')
               if p.parent.parts[-4:] == relative_best.parts and (p.parent / 'config.json').is_file()]
    return select_baseline([*folders, *candidates])
'''

FIND = INPUT_HELPERS + '''
baseline = baseline_source(BASELINE_INPUT)
city = find_root(CITYSCAPES_ROOT, 'leftImg8bit',
                 lambda p: (p / 'leftImg8bit/train').is_dir() and (p / 'gtFine/train').is_dir(), 'CITYSCAPES_ROOT')
acdc = find_root(ACDC_ROOT, 'rgb_anon_trainvaltest',
                 lambda p: (p / 'rgb_anon_trainvaltest').is_dir() and (p / 'gt_trainval').is_dir(), 'ACDC_ROOT')
resume = None
if RESUME_INPUT is not None:
    location = Path(RESUME_INPUT)
    resume = location if location.is_file() else unique(location.rglob('dg02_resolution_progress_seed42.zip'), 'RESUME_INPUT')

with pd.option_context('display.max_colwidth', None):
    display(pd.DataFrame({'Input': ['Baseline epoch 18', 'Cityscapes', 'ACDC'],
                          'Đường dẫn tìm được': [str(baseline), str(city), str(acdc)]}))

def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], cwd=CODE, check=True)

def dg02(phase, *args):
    run('-m', 'scripts.evaluate_dg02_resolution', phase, '--work', WORK, '--output', OUTPUT, *args)
'''

PREPARE = '''# Kiểm tra GPU trước khi cài thư viện và đọc ảnh.
run('-c', 'import torch; assert torch.cuda.is_available(), "Chọn Accelerator → GPU"; print("GPU:", torch.cuda.get_device_name(0))')
run('-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'Pillow>=10,<12', 'matplotlib>=3.8,<4', 'safetensors>=0.4')
dg02('prepare', '--baseline-input', baseline, '--cityscapes-root', city, '--acdc-root', acdc)
dg02('smoke')
'''

RUN = '''resume_args = ['--resume-input', resume] if resume is not None else []
dg02('run', *resume_args)
dg02('summarize')
'''

RESULTS = '''REPORT = WORK / 'report'
miou = pd.read_csv(REPORT / 'miou.csv')
display(Markdown('### mIoU và chênh lệch giữa hai độ phân giải'))
names = ['Cityscapes val nội bộ', 'ACDC toàn tập', 'ACDC sương mù', 'ACDC đêm', 'ACDC mưa', 'ACDC tuyết']
miou['Tập đánh giá'] = names
table = miou.set_index('Tập đánh giá')[['miou_512x1024', 'miou_768x1536', 'delta_pp']]
table.columns = ['512 × 1024', '768 × 1536', 'Δ điểm phần trăm']
display(table.style.format({'512 × 1024': '{:.2%}', '768 × 1536': '{:.2%}', 'Δ điểm phần trăm': '{:+.2f}'}))
display(Image(filename=str(REPORT / 'comparison.png'), width=900))

display(Markdown('### Các lớp mục tiêu trên ảnh đêm ACDC'))
classes = pd.read_csv(REPORT / 'target_class_deltas.csv').query('dataset == "acdc_val" and domain == "night"')
columns = ['iou_512x1024', 'iou_768x1536', 'iou_delta_pp', 'recall_512x1024', 'recall_768x1536', 'recall_delta_pp']
night = classes.set_index('class')[columns]
night.columns = ['IoU 512', 'IoU 768', 'Δ IoU (điểm)', 'Recall 512', 'Recall 768', 'Δ recall (điểm)']
display(night.style.format({k: '{:+.2f}' if k.startswith('Δ') else '{:.2%}' for k in night.columns}, na_rep='—'))

display(Markdown('### Thời gian và VRAM'))
display(pd.read_csv(REPORT / 'timing.csv').round(2))
'''

PANELS = '''for size in ('512x1024', '768x1536'):
    panel = WORK / 'evaluations' / f'acdc_val_{size}' / 'panels' / 'night.png'
    display(Markdown(f'**{size.replace("x", " × ")}**'))
    display(Image(filename=str(panel), width=1050))
print('Tải ở tab Output:', OUTPUT / 'dg02_resolution_comparison_seed42.zip')
'''


def build():
    source = BytesIO()
    files = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / name for name in (
        'scripts/evaluate_dg02_resolution.py', 'scripts/evaluate_dg_v2.py', 'scripts/summarize_dg_v2_acdc.py',
        'results/dg_v2_seed42/verification.json', 'configs/dg_v2/splits/dev.csv',
    )]
    with ZipFile(source, 'w', ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    payload = '\n'.join(f'    {line!r}' for line in wrap(base64.b64encode(source.getvalue()).decode(), 96))
    unpack = ('# Nạp mã đánh giá đã nhúng trong notebook. Chạy nguyên cell này.\n'
              'import base64, io\nfrom zipfile import ZipFile\n'
              "CODE = Path('/tmp/project_dg02_resolution')\n"
              f'SOURCE = (\n{payload}\n)\n'
              "with ZipFile(io.BytesIO(base64.b64decode(SOURCE))) as archive:\n    archive.extractall(CODE)\n")
    intro = '''# DG-02 · So sánh độ phân giải của SegFormer-B2

Cùng checkpoint baseline **epoch 18, seed 42**. Notebook chấm **512 × 1024** và **768 × 1536** trên cùng 595 ảnh Cityscapes validation nội bộ và 406 ảnh ACDC validation. Hai cấu hình giữ tỷ lệ ảnh và dự đoán ở kích thước nhãn gốc.

| Thêm 3 Input | Chọn bản nào |
| --- | --- |
| Baseline B2 | Output notebook **05** `baseline_weights (1)` hoặc thư mục `jobs/baseline/run/best` |
| Cityscapes | Dataset đã dùng lúc train, có `leftImg8bit/train` và `gtFine/train` |
| ACDC | Dataset đã dùng trong notebook 07, có `rgb_anon_trainvaltest` và `gt_trainval` |

Chọn **GPU** và bật **Internet** để cài thư viện. Notebook đã nhúng sẵn mã đánh giá và danh sách 595 ảnh. Giữ notebook và output ở chế độ riêng tư vì tệp kết quả có ảnh minh họa từ dataset.
'''
    sections = [
        ('markdown', intro),
        ('markdown', '## 1. Cấu hình Input\n\nGiữ `None` để tự tìm. Chỉ sửa đường dẫn khi mục 2 báo thiếu hoặc có nhiều bản.'),
        ('code', INPUTS), ('code', unpack),
        ('markdown', '## 2. Xem đường dẫn tìm được'), ('code', FIND),
        ('markdown', '## 3. Kiểm tra checkpoint, dữ liệu và GPU\n\nNotebook kiểm SHA-256, chuẩn bị nhãn của 595 ảnh Cityscapes, rồi chạy thử cùng một ảnh đêm ở hai kích thước. Sau `INPUT CHECK PASS` và hai dòng `GPU SMOKE PASS`, có thể chọn **Save Version → Save & Run All**.'),
        ('code', PREPARE),
        ('markdown', '## 4. Chạy bốn lượt đánh giá\n\nCityscapes ở hai kích thước, sau đó ACDC ở hai kích thước. Lượt đã hoàn tất được xác minh và tái sử dụng nếu chạy lại trong cùng phiên. Muốn mở phiên mới, gắn ZIP tiến độ và điền `RESUME_INPUT`, dùng cùng mount dữ liệu và loại GPU.'),
        ('code', RUN),
        ('markdown', '## 5. Đọc bảng điểm\n\nΔ là 768 × 1536 trừ 512 × 1024. Thời gian tính cả đọc dữ liệu và chấm điểm sau hai mẫu warmup. VRAM là bộ nhớ đỉnh do PyTorch cấp phát trong lượt đo.'),
        ('code', RESULTS),
        ('markdown', '## 6. Đối chiếu cùng một cảnh đêm\n\nTừ trái sang phải gồm ảnh gốc, nhãn chuẩn, dự đoán, độ tự tin và vùng dự đoán sai.'),
        ('code', PANELS),
    ]
    cells = []
    for index, (kind, contents) in enumerate(sections):
        cell = dict(cell_type=kind, source=contents.splitlines(keepends=True), metadata={}, id=f'dg02-{index}')
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        if contents == unpack:
            cell['metadata'] = {'jupyter': {'source_hidden': True}, 'tags': ['hide-input']}
        cells.append(cell)
    notebook = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                    nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()
