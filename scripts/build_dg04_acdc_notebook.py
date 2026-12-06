"""Bundle the ACDC evaluator and frozen baseline for the DG follow-up notebooks."""

import base64
from io import BytesIO
import json
from pathlib import Path
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.evaluate_dg04_acdc import ARMS, AUDITS, BASELINE_CLASS_CSV, EVIDENCE, WEIGHTED_CE_REFERENCE, WITH_CLASS_RATES


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/dg_followups/11_evaluate_dg04_acdc.ipynb'

SETTINGS = '''from pathlib import Path

ACDC_ROOT = None    # Auto-find hoặc Path của thư mục ACDC có hai gói ảnh và nhãn
CHECKPOINT_INPUT = None   # Auto-find hoặc Path của ZIP/best đã giải nén
'''

DISCOVER = '''import json
import os
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

INPUT = Path('/kaggle/input')
WORK = Path('/tmp') / f'{TICKET}_acdc_seed42'
OUTPUT = Path('/kaggle/working') / f'{TICKET}_acdc_evaluation_seed42.zip'
BEST = f'jobs/{ARM}/run/best'
audit = json.loads((CODE / AUDIT_PATH).read_text())

def one(paths, setting):
    paths = sorted(set(paths))
    if len(paths) != 1:
        raise ValueError(f'Kiểm tra Add Input hoặc đặt {setting}. Tìm thấy: {paths}')
    return paths[0]

def is_acdc(path):
    return (path / 'rgb_anon_trainvaltest/rgb_anon').is_dir() and (path / 'gt_trainval/gt').is_dir()

def expected(meta):
    return meta.get('epoch') == audit['best_epoch'] and meta.get('files', {}).get('model.safetensors') == audit['best_weights_sha256']

def is_candidate_zip(path):
    try:
        with ZipFile(path) as bundle:
            return expected(json.loads(bundle.read(f'{BEST}/checkpoint.json')))
    except (BadZipFile, OSError, KeyError):
        return False

def is_best(path):
    meta = path / 'checkpoint.json'
    return meta.is_file() and (path / 'model.safetensors').is_file() and expected(json.loads(meta.read_text()))

def resolve_checkpoint(root):
    if root.is_file():
        return one([root] if is_candidate_zip(root) else [], 'CHECKPOINT_INPUT')
    if is_best(root):
        return root
    if is_best(root / BEST):
        return root / BEST
    folders = [p.parent for p in root.rglob('checkpoint.json') if p.parent.name == 'best' and is_best(p.parent)]
    archives = [p for p in root.rglob(f'{TICKET}*.zip') if is_candidate_zip(p)]
    return one([*folders, *archives], 'CHECKPOINT_INPUT')

acdc = Path(ACDC_ROOT) if ACDC_ROOT is not None else one(
    (p.parent for p in INPUT.rglob('rgb_anon_trainvaltest') if is_acdc(p.parent)), 'ACDC_ROOT')
if not is_acdc(acdc):
    raise FileNotFoundError(f'Chọn thư mục ACDC chứa rgb_anon_trainvaltest và gt_trainval: {acdc}')
checkpoint = resolve_checkpoint(INPUT if CHECKPOINT_INPUT is None else Path(CHECKPOINT_INPUT))
print('ACDC:', acdc)
print(TICKET.upper(), checkpoint)

os.environ.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')

def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], cwd=CODE, check=True)

def evaluate(*flags):
    run('-m', 'scripts.evaluate_dg04_acdc', '--ticket', TICKET, '--acdc', acdc, '--checkpoint', checkpoint,
        '--work', WORK, '--output', OUTPUT, *flags)
'''

PREPARE = '''run('-c', 'import torch; assert torch.cuda.is_available(), "Chọn GPU"; print(torch.cuda.get_device_name(0))')
run('-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'Pillow>=10,<12', 'matplotlib>=3.8,<4', 'safetensors>=0.4')
evaluate('--prepare-only')
'''

TABLES = '''import pandas as pd
from IPython.display import Image, Markdown, display

names = {'all': 'Toàn tập', 'fog': 'Sương mù', 'night': 'Đêm', 'rain': 'Mưa', 'snow': 'Tuyết'}
methods = ['baseline', 'weighted_ce', TICKET] if TICKET == 'dg09' else ['baseline', TICKET]
delta_columns = ['delta_pp', 'delta_vs_weighted_ce_pp'] if TICKET == 'dg09' else ['delta_pp']
formats = {**{key: '{:.2%}' for key in methods}, **{key: '{:+.2f}' for key in delta_columns}}
table = pd.read_csv(WORK / 'report/summary.csv').set_index('condition').rename(index=names)
display(table[methods + delta_columns].style.format(formats))
classes = pd.read_csv(WORK / 'report/per_class.csv')
night = classes.loc[classes['condition'].eq('night') &
                    classes['class'].isin(['sky', 'rider', 'bicycle', 'motorcycle', 'person', 'truck'])].set_index('class')
display(night[methods + delta_columns].style.format(formats, na_rep='—'))
if TICKET == 'dg09':
    targets = ['rider', 'motorcycle', 'bicycle']
    display(Markdown('### IoU trung bình ba lớp mục tiêu ban đêm'))
    display(night.loc[targets, methods].mean().to_frame('IoU trung bình').style.format('{:.2%}'))
if TICKET in ('dg05', 'dg09'):
    for metric in ('recall', 'precision'):
        display(Markdown('### ' + metric.capitalize() + ' ban đêm'))
        display(night[[f'{method}_{metric}' for method in methods]].style.format('{:.2%}', na_rep='—'))
display(Image(filename=str(WORK / 'evaluations' / ARM / 'panels/night.png'), width=1050))
print('Tải kết quả tại tab Output:', OUTPUT)
'''


def write_evaluation_notebook(path, ticket, intro):
    files = sorted((ROOT / 'src').rglob('*.py'))
    files += [ROOT / name for name in ('scripts/evaluate_dg04_acdc.py', 'scripts/evaluate_dg_v2.py',
                                     'scripts/summarize_dg_v2_acdc.py')]
    audit = AUDITS[ticket]
    files += [audit, EVIDENCE / 'acdc_baseline_reference.json']
    if ticket in WITH_CLASS_RATES:
        files.append(BASELINE_CLASS_CSV)
    if ticket == 'dg09':
        files.append(WEIGHTED_CE_REFERENCE)
    settings = (SETTINGS + f'\nTICKET = {ticket!r}\nARM = {ARMS[ticket]!r}\n'
                f'AUDIT_PATH = {audit.relative_to(ROOT).as_posix()!r}\n')
    source = BytesIO()
    with ZipFile(source, 'w', ZIP_DEFLATED) as bundle:
        for file in files:
            bundle.write(file, file.relative_to(ROOT).as_posix())
    payload = '\n'.join(f'    {line!r}' for line in wrap(base64.b64encode(source.getvalue()).decode(), 96))
    unpack = ('import base64, io\nfrom zipfile import ZipFile\n'
              "CODE = Path('/tmp') / f'project_{TICKET}_acdc'\n"
              f'SOURCE = (\n{payload}\n)\n'
              'with ZipFile(io.BytesIO(base64.b64decode(SOURCE))) as bundle:\n    bundle.extractall(CODE)\n')
    sections = [('markdown', intro), ('markdown', '## 1. Chọn Input'), ('code', settings), ('code', unpack),
                ('code', DISCOVER), ('markdown', '## 2. Kiểm tra checkpoint, dữ liệu và GPU'), ('code', PREPARE),
                ('markdown', '## 3. Chấm và xuất ZIP\n\nSau `INPUT CHECK PASS`, chọn **Save Version → Save & Run All**.'),
                ('code', 'evaluate()\n'), ('markdown', '## 4. Bảng mIoU và IoU lớp trên ảnh đêm'), ('code', TABLES)]
    cells = []
    for index, (kind, source) in enumerate(sections):
        cell = dict(cell_type=kind, id=f'{ticket}-acdc-{index}', source=source.splitlines(keepends=True), metadata={})
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        if source == unpack:
            cell['metadata'] = {'jupyter': {'source_hidden': True}, 'tags': ['hide-input']}
        cells.append(cell)
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={'kernelspec': {'display_name': 'Python 3', 'name': 'python3', 'language': 'python'}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def build():
    intro = '''# DG-04 · Đánh giá SegFormer-B2 trên ACDC

Chấm checkpoint **epoch 18** trên đúng **406 ảnh ACDC validation** đã dùng cho baseline. Cùng kích thước 512 × 1024, giữ tỷ lệ, FP32, nhãn 255 được bỏ qua và tắt tăng cường lúc suy luận. Bảng đối chiếu dùng điểm baseline đã xác minh.

Gắn **hai Input** gồm dataset ACDC và `dg04_best_seed42.zip` (hoặc output notebook 10 đầy đủ). Chọn GPU, bật Internet, giữ notebook Private. Code và điểm baseline đã nhúng.
'''
    write_evaluation_notebook(NOTEBOOK, 'dg04', intro)


if __name__ == '__main__':
    build()
