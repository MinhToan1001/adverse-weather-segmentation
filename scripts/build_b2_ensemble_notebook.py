"""Build the self-contained Kaggle GPU notebook for Paired Delta + CE/Dice inference."""

import base64
from io import BytesIO
import json
from pathlib import Path
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/dg_followups/16_evaluate_b2_ensemble.ipynb'

INTRO = '''# B2 · Gộp dự đoán Paired Delta và CE + Dice

Hai checkpoint B2 đã train, mỗi checkpoint chọn ở epoch 18. Mỗi pixel lấy trung bình 50/50 xác suất 19 lớp sau khi đưa dự đoán của hai checkpoint về hình học gốc. Chấm cùng 406 ảnh ACDC validation ở 512 × 1024, giữ tỷ lệ và dùng FP32.

| Input | Tệp cần thêm |
| --- | --- |
| ACDC | Dataset có ảnh `rgb_anon_trainvaltest` và nhãn `gt_trainval` |
| Paired Delta của Toàn | Output train seed 42 đủ 20 epoch, có `suite_plan.json` và `jobs/paired_delta/run/` |
| CE + Dice | `dg09_best_seed42.zip` hoặc full output train DG-09 |

Nếu cần gói nhẹ từ output của Toàn, giữ nguyên cây thư mục và lấy `suite_plan.json` cùng các tệp sau bên trong `jobs/paired_delta/run/`: `config.json`, `history.jsonl`, `last/checkpoint.json` và ba tệp trong `best/` là `checkpoint.json`, `config.json`, `model.safetensors`.

Mã nguồn đã nhúng. Chọn **GPU T4 x2**, bật Internet và giữ Private. Lượt chạy chấm Paired Delta riêng rồi chấm bản gộp để đo thời gian trên cùng một GPU. CE baseline và CE + Dice dùng kết quả đã xác minh trước đó. Tải `b2_ensemble_acdc_seed42.zip` ở tab Output.

Giữ tỷ lệ 50/50 cố định trong suốt phép thử. Bảng đánh giá dùng một seed trên ACDC validation. Nếu chỉ số nào giảm, bảng sẽ ghi rõ mức giảm theo điểm phần trăm.
'''

SETTINGS = '''from pathlib import Path

ACDC_ROOT = None     # Thư mục chứa hai gói ảnh và nhãn ACDC.
PAIRED_INPUT = None  # ZIP train đầy đủ hoặc thư mục đã giải nén của Toàn.
DICE_INPUT = None    # ZIP checkpoint best hoặc thư mục output DG-09.
'''

BOOTSTRAP = '''import os
import subprocess
import sys

WORK = Path('/tmp/b2_ensemble_acdc_seed42')
OUTPUT = Path('/kaggle/working/b2_ensemble_acdc_seed42.zip')
os.environ.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')

def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], cwd=CODE, check=True)

def evaluate(*flags):
    args = ['--work', WORK, '--output', OUTPUT]
    for name, path in (('acdc', ACDC_ROOT), ('paired', PAIRED_INPUT), ('dice', DICE_INPUT)):
        if path is not None:
            args.extend((f'--{name}', path))
    run('-m', 'scripts.evaluate_b2_ensemble', *args, *flags)

run('-c', 'import torch; assert torch.cuda.is_available(), "Chọn GPU T4 x2 cho lượt Save & Run All"; print(torch.cuda.get_device_name(0))')
run('-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'Pillow>=10,<12', 'matplotlib>=3.8,<4', 'safetensors>=0.4')
evaluate('--prepare-only')
'''

REPORT = '''import json
import pandas as pd
from IPython.display import Markdown, Image, display

folder = WORK / 'report'
summary = pd.read_csv(folder/'summary.csv').set_index('condition')
display(summary.style.format({**{key: '{:.2%}' for key in ['baseline','paired_delta','dice','ensemble']},
                              'delta_pp': '{:+.2f}', 'delta_vs_best_single_pp': '{:+.2f}'}))
night = pd.read_csv(folder/'per_class.csv').query('condition == "night"').set_index('class')
targets = ['rider', 'motorcycle', 'bicycle', 'sky']
for metric in ('iou', 'recall', 'precision'):
    display(Markdown('### ' + metric.upper() + ' ban đêm'))
    display(night.loc[targets, [f'{name}_{metric}' for name in ['baseline','paired_delta','dice','ensemble']]].style.format('{:.2%}', na_rep='—'))
gates = pd.read_csv(folder/'quality_gates.csv')
report = json.loads((folder/'verification.json').read_text())
print('Đạt tất cả tiêu chí so với CE:', report['all_measured_gates_pass'])
display(gates.loc[gates['status'].ne('pass')].style.format({'baseline':'{:.2%}', 'ensemble':'{:.2%}', 'delta_pp':'{:+.2f}'}, na_rep='—'))
display(pd.read_csv(folder/'timing.csv').round(2))
for arm, label in [('paired_delta', 'Paired Delta'), ('ensemble', 'Bản gộp 50/50')]:
    display(Markdown('### Cùng một ảnh đêm · ' + label))
    display(Image(filename=str(WORK/'evaluations'/arm/'panels/night.png'), width=1050))
print('Tải tại tab Output:', OUTPUT)
'''


def build():
    files = sorted((ROOT/'src').rglob('*.py'))
    files += [ROOT/name for name in ('scripts/evaluate_b2_ensemble.py', 'scripts/evaluate_dg04_acdc.py',
        'scripts/evaluate_dg_v2.py', 'scripts/summarize_dg_v2_acdc.py', 'results/dg09_ce_dice_seed42/verification.json',
        'results/dg04_style_bank_seed42/acdc_baseline_reference.json', 'results/dg09_acdc_seed42/summary.csv',
        'results/dg09_acdc_seed42/per_class.csv')]
    source = BytesIO()
    with ZipFile(source, 'w', ZIP_DEFLATED) as bundle:
        for file in files:
            bundle.write(file, file.relative_to(ROOT).as_posix())
    payload = '\n'.join(f'    {line!r}' for line in wrap(base64.b64encode(source.getvalue()).decode(), 96))
    unpack = ('import base64, io\nfrom zipfile import ZipFile\n'
              "CODE = Path('/tmp/project_b2_ensemble_acdc')\n"
              f'SOURCE = (\n{payload}\n)\n'
              'with ZipFile(io.BytesIO(base64.b64decode(SOURCE))) as bundle:\n    bundle.extractall(CODE)\n')
    sections = [('markdown', INTRO), ('markdown', '## 1. Chọn Input'), ('code', SETTINGS), ('code', unpack),
                ('markdown', '## 2. Kiểm tra GPU, checkpoint và dữ liệu'), ('code', BOOTSTRAP),
                ('markdown', '## 3. Chấm trên GPU\n\nSau `INPUT CHECK PASS`, chạy cell dưới hoặc dùng **Save Version → Save & Run All** với GPU được bật.'),
                ('code', 'evaluate()\n'), ('markdown', '## 4. Kết quả và tiêu chí so với baseline'), ('code', REPORT)]
    cells = []
    for index, (kind, content) in enumerate(sections):
        cell = dict(cell_type=kind, id=f'b2-ensemble-{index}', source=content.splitlines(keepends=True), metadata={})
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        if content == unpack:
            cell['metadata'] = {'jupyter': {'source_hidden': True}, 'tags': ['hide-input']}
        cells.append(cell)
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={'kernelspec': {'display_name': 'Python 3', 'name': 'python3', 'language': 'python'}})
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()
