"""Build the DG-04 Kaggle notebook and share setup for matched B2 runs."""

import base64
from io import BytesIO
import json
from pathlib import Path
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile

from src.experiments.dg_v2 import ROOT, source_fingerprints


NOTEBOOK = ROOT / 'notebooks/dg_followups/10_dg04_style_bank.ipynb'

SETTINGS = '''from pathlib import Path

CITYSCAPES_ROOT = None  # Tự tìm. Có thể điền Path('...') của thư mục chứa leftImg8bit và gtFine.
RESUME_INPUT = None     # Tuỳ chọn: ZIP tiến độ của chính notebook 10.

GROUP = 'dg04_style_bank'
ARM = 'style_bank'
TICKET = 'DG-04'
PREVIEW = 'dg04_style_preview.png'
'''

BOOTSTRAP = '''import json
import os
import shutil
import subprocess
import sys
import time

from IPython.display import Image, display

INPUT = Path('/kaggle/input')
WORK = Path('/tmp') / f'{GROUP}_work'
ARCHIVE = Path('/kaggle/working') / f'{GROUP}_seed42.zip'
STARTED = globals().get('STARTED', time.monotonic())
sys.path.insert(0, str(CODE))
from scripts.kaggle_bootstrap import extract_safe

if RESUME_INPUT is not None and not (WORK / 'suite_plan.json').is_file():
    previous = Path(RESUME_INPUT)
    if previous.is_dir():
        zips = list(previous.rglob(ARCHIVE.name))
        if len(zips) == 1:
            previous = zips[0]
    if previous.is_file():
        from zipfile import ZipFile
        with ZipFile(previous) as saved:
            plan = json.loads(saved.read('suite_plan.json'))
        assert plan['group'] == GROUP, f'Chọn đúng ZIP từ notebook {TICKET}'
        extract_safe(previous, WORK)
    else:
        plans = list(previous.rglob('suite_plan.json'))
        assert len(plans) == 1, f'RESUME_INPUT cần trỏ đến một ZIP hoặc thư mục {TICKET}'
        plan = json.loads(plans[0].read_text())
        assert plan['group'] == GROUP, f'Chọn đúng thư mục từ notebook {TICKET}'
        shutil.copytree(plans[0].parent, WORK)

if (WORK / 'suite_plan.json').is_file():
    plan = json.loads((WORK / 'suite_plan.json').read_text())
    previous_city = Path(plan['city_root'])
    if CITYSCAPES_ROOT is not None and Path(CITYSCAPES_ROOT) != previous_city:
        raise ValueError(f'Dùng lại cùng Cityscapes mount khi resume: {previous_city}')
    CITYSCAPES_ROOT = previous_city

if CITYSCAPES_ROOT is None:
    matches = sorted({path.parent for path in INPUT.rglob('leftImg8bit')
                      if (path / 'train').is_dir() and (path.parent / 'gtFine/train').is_dir()})
    if len(matches) != 1:
        raise ValueError(f'Chọn đúng CITYSCAPES_ROOT ở mục 1. Các đường dẫn tìm được: {matches}')
    CITYSCAPES_ROOT = matches[0]
if not all((CITYSCAPES_ROOT / name).is_dir() for name in ('leftImg8bit/train','gtFine/train')):
    raise FileNotFoundError(f'Cityscapes mount cần có leftImg8bit/train và gtFine/train: {CITYSCAPES_ROOT}')
print('Cityscapes train:', CITYSCAPES_ROOT)

os.environ.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')

def run(*args):
    subprocess.run([sys.executable, '-u', *map(str,args)], cwd=CODE, check=True)

def suite(*args):
    run('-m', 'scripts.run_dg_v2_suite', '--city', CITYSCAPES_ROOT, '--root', WORK,
        '--archive', ARCHIVE, '--group', GROUP, *args)
'''

PREPARE = '''run('-c', 'import torch; assert torch.cuda.is_available(), "Chọn accelerator GPU"; print(torch.cuda.get_device_name(0), torch.__version__)')
run('-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'Pillow==11.3.0',
    'numpy>=1.26,<3', 'PyYAML>=6,<7', 'matplotlib>=3.8,<4', 'safetensors>=0.4')
suite('--prepare-only')
print((WORK / 'data/split.json').read_text())
preview = WORK / 'data' / PREVIEW
if preview.is_file():
    display(Image(filename=str(preview), width=1000))
print(f'INPUT CHECK PASS: {TICKET}, Cityscapes 2380 train / 595 validation')
'''

SMOKE = '''import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import torch, yaml
from src.training.dg_v2 import V2Dataset
from src.experiments.dg_v2 import matched_initial_sha256
from src.models.registry import build_model
from src.utils.artifacts import sha256_file

cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
seed = cfg['seed']
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
fit = V2Dataset(cfg, training=True)
model = build_model(cfg).to('cuda').eval()
with TemporaryDirectory() as folder:
    model.save_pretrained(folder)
    if sha256_file(Path(folder) / 'model.safetensors') != matched_initial_sha256(cfg['arm']):
        raise ValueError('Initialization does not match the verified DG-v2 seed 42 baseline')
sample = fit[0]
assert sample['pixel_values'].shape == sample['styled_pixel_values'].shape == (3,512,1024)
assert sample['labels'].shape == (512,1024)
with torch.inference_mode():
    result = model(pixel_values=torch.stack([sample['pixel_values'],sample['styled_pixel_values']]).to('cuda'))
    assert result.logits.shape[:2] == (2,19) and torch.isfinite(result.logits).all()
print('GPU SMOKE PASS: paired clean/styled inputs, 19 classes, audited baseline initialization')
'''

TRAIN = '''remaining = 10 - (time.monotonic() - STARTED) / 3600
if remaining > 0:
    suite('--session-hours', remaining)
else:
    print('Đã hết cửa sổ phiên. Giữ ZIP và tiếp tục ở phiên mới.')

status = json.loads((WORK / 'suite_status.json').read_text())
job = status['jobs'][0]
print(TICKET, status['status'], f'{job["epochs"]}/20 epoch', 'Best epoch:', job['best_epoch'])
if (WORK / 'learning_curves.png').is_file():
    display(Image(filename=str(WORK / 'learning_curves.png'), width=660))
print('Tải tại tab Output:', ARCHIVE)
'''


def write_training_notebook(notebook, cell_id, settings, intro, *, smoke_cell=None):
    data = BytesIO()
    files = (*source_fingerprints(), 'requirements.txt', 'THIRD_PARTY_NOTICES.md', 'third_party/transformers/LICENSE')
    with ZipFile(data, 'w', ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
    payload = '\n'.join(f'    {line!r}' for line in wrap(base64.b64encode(data.getvalue()).decode(), 96))
    unpack = ('import base64, io\nfrom zipfile import ZipFile\n'
              "CODE = Path('/tmp') / f'project_{GROUP}'\n"
              f'SOURCE = (\n{payload}\n)\n'
              'with ZipFile(io.BytesIO(base64.b64decode(SOURCE))) as archive:\n    archive.extractall(CODE)\n')
    sections = [
        ('markdown',intro), ('markdown','## 1. Chọn Cityscapes và kiểm GPU'),
        ('code',settings), ('code',unpack), ('code',BOOTSTRAP),
        ('markdown','## 2. Chuẩn bị và xem ví dụ từ tập train\n\nKiểm `INPUT CHECK PASS`.'),
        ('code',PREPARE),
        ('markdown','## 3. Chạy thử trên GPU\n\nKiểm `GPU SMOKE PASS` rồi chọn **Save Version → Save & Run All**.'),
        ('code',smoke_cell or f"run('-c', {SMOKE!r}, WORK / 'jobs' / ARM / 'train.yaml')\n"),
        ('markdown','## 4. Huấn luyện và lưu tiến độ\n\nZIP cập nhật sau mỗi epoch. Tải ZIP khi `suite_complete` và `20/20 epoch`. Khi phiên dừng sớm, thêm ZIP vào phiên mới, điền `RESUME_INPUT` và giữ cùng Cityscapes mount.'),
        ('code',TRAIN),
    ]
    cells=[]
    for index,(kind,contents) in enumerate(sections):
        cell=dict(cell_type=kind,source=contents.splitlines(keepends=True),metadata={},id=f'{cell_id}-{index}')
        if kind == 'code':
            cell.update(execution_count=None,outputs=[])
        if contents == unpack:
            cell['metadata']={'jupyter': {'source_hidden': True},'tags':['hide-input']}
        cells.append(cell)
    nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},nbformat=4,nbformat_minor=5)
    notebook.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


def build():
    intro = '''# DG-04 · Ngân hàng phong cách từ Cityscapes

Chạy **một biến thể SegFormer-B2, 20 epoch**. Mỗi phiên bản ảnh tăng cường giữ phép RGB của baseline rồi chuyển một phần màu và tương phản từ ảnh train ở thành phố khác. Ảnh gốc, nhãn và tỷ lệ dùng cặp ảnh vẫn theo baseline. Chọn checkpoint trên 595 ảnh Cityscapes validation nội bộ.

**Input duy nhất khi train mới là Cityscapes** đã dùng ở notebook 05. Mã đã nhúng. Chọn GPU, bật Internet và để chế độ riêng tư vì output chứa ảnh minh họa. Đánh giá ACDC thực hiện sau khi chốt checkpoint.
'''
    write_training_notebook(NOTEBOOK, 'dg04', SETTINGS, intro)


if __name__=='__main__':
    build()
