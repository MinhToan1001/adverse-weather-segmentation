"""Build a self-contained Kaggle notebook for the audited DG v2 ACDC evaluation."""

import base64
from io import BytesIO
import json
from pathlib import Path
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile
from scripts.notebook_paths import legacy_notebook


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = legacy_notebook('07_evaluate_dg_v2_acdc.ipynb')

INPUTS = """\
from pathlib import Path

# Giữ None để tự tìm. Khi cần, dán Copy path dưới dạng Path('...').
BASELINE_INPUT = None  # Output hoàn chỉnh của notebook 05 hoặc ZIP baseline_weights (1)
WEATHER_INPUT = None   # Output hoàn chỉnh của notebook 06 hoặc ZIP weather_weights (1)
ACDC_ROOT = None       # Thư mục chứa hai gói rgb_anon_trainvaltest và gt_trainval
RESUME_INPUT = None    # Tuỳ chọn: ZIP tiến độ của notebook 07 từ phiên trước
"""

FIND = """\
import json
from zipfile import BadZipFile, ZipFile
from IPython.display import display
import pandas as pd

INPUT = Path('/kaggle/input')
WORK = Path('/tmp/dg_v2_acdc_val_seed42')
OUTPUT = Path('/kaggle/working')
REPORT = OUTPUT / 'dg_v2_acdc_report'
PROGRESS = OUTPUT / 'dg_v2_acdc_progress_seed42.zip'
audit = json.loads((CODE / 'results/dg_v2_seed42/verification.json').read_text())

def unique(paths, setting):
    paths = sorted(set(paths))
    if len(paths) != 1:
        found = '\\n'.join(map(str, paths)) or '(chưa tìm thấy)'
        raise ValueError(f'Kiểm tra Add Input hoặc đặt {setting} ở mục 1.\\n{found}')
    return paths[0]

def search_root(explicit, setting):
    root = INPUT if explicit is None else Path(explicit)
    if not root.exists():
        raise FileNotFoundError(f'{setting}: {root}')
    return root

def suite(explicit, group, setting):
    root = search_root(explicit, setting)
    members = [f'jobs/{arm}/run/best/checkpoint.json'
               for arm, run in audit['runs'].items() if run['group'] == group]

    def matching_zip(path):
        try:
            if not path.is_file() or path.stat().st_size != audit['archives'][group]['bytes']:
                return False
            with ZipFile(path) as bundle:
                return set(members).issubset(bundle.namelist())
        except (BadZipFile, OSError):
            return False

    def matching_folder(folder):
        return all((folder / name).is_file() for name in members)

    if root.is_file():
        return unique([root] if matching_zip(root) else [], setting)
    if matching_folder(root):
        return root
    originals = [path for path in root.rglob('*.zip') if matching_zip(path)]
    if originals:
        return unique(originals, setting)
    return unique((path.parent for path in root.rglob('suite_plan.json') if matching_folder(path.parent)), setting)

def acdc_folder(explicit):
    root = search_root(explicit, 'ACDC_ROOT')
    return unique((path.parent for path in root.rglob('rgb_anon_trainvaltest')
                   if (path.parent / 'gt_trainval').is_dir()), 'ACDC_ROOT')

baseline = suite(BASELINE_INPUT, 'baseline_weights', 'BASELINE_INPUT')
weather = suite(WEATHER_INPUT, 'weather_weights', 'WEATHER_INPUT')
acdc = acdc_folder(ACDC_ROOT)
resume = None
if RESUME_INPUT is not None:
    root = search_root(RESUME_INPUT, 'RESUME_INPUT')
    resume = root if root.is_file() else unique(root.rglob('dg_v2_acdc_progress_seed42.zip'), 'RESUME_INPUT')

with pd.option_context('display.max_colwidth', None):
    display(pd.DataFrame({'Input': ['Kết quả notebook 05', 'Kết quả notebook 06', 'ACDC'],
                          'Đường dẫn tìm được': [str(baseline), str(weather), str(acdc)]}))
"""

PREPARE = """\
import subprocess
import sys

def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], cwd=CODE, check=True)

run('-c', 'import torch; assert torch.cuda.is_available(), "Chọn Accelerator → GPU trong Settings rồi thử lại"; print("GPU:", torch.cuda.get_device_name(0))')
run('-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'Pillow>=10,<12', 'matplotlib>=3.8,<4', 'safetensors>=0.4')
run('-m', 'scripts.evaluate_dg_v2', '--phase', 'prepare', '--baseline-input', baseline,
    '--weather-input', weather, '--acdc-root', acdc, '--out', WORK, '--device', 'cuda')

sys.path.insert(0, str(CODE))
from scripts.summarize_dg_v2_acdc import LABELS

plan = json.loads((WORK / 'evaluation-plan.json').read_text())
weather_labels = {'all': 'Toàn tập', 'fog': 'Sương mù', 'night': 'Đêm', 'rain': 'Mưa', 'snow': 'Tuyết'}
display(pd.DataFrame([{'Chiến thuật': LABELS[arm], 'Epoch chọn': info['epoch'],
                       'SHA-256 (12 ký tự đầu)': info['checksums']['model.safetensors'][:12]}
                      for arm, info in plan['candidates'].items()]))
display(pd.DataFrame([{'Điều kiện': weather_labels[key], 'Số cặp ảnh–nhãn': n}
                      for key, n in plan['counts'].items()]))
print('INPUT CHECK PASS: 4 checkpoint đã xác minh, 406 cặp ảnh–nhãn ACDC val')
"""

SAMPLES = """\
from io import BytesIO
from IPython.display import Image as DisplayImage
from PIL import Image as PillowImage
import matplotlib.pyplot as plt

manifest_rows = pd.read_csv(WORK / 'acdc-val.csv')
fig, axes = plt.subplots(1, 4, figsize=(12, 2.45), layout='constrained')
for ax, domain in zip(axes, plan['counts']):
    sample = manifest_rows.loc[manifest_rows['domain'] == domain, 'image'].iloc[0]
    with PillowImage.open(CODE / sample) as frame:
        ax.imshow(frame.convert('RGB'))
    ax.set_title(weather_labels[domain])
    ax.axis('off')
preview = BytesIO()
fig.savefig(preview, format='png', dpi=120)
plt.close(fig)
display(DisplayImage(data=preview.getvalue(), width=940))
"""

RUN = """\
args = ['-m', 'scripts.evaluate_dg_v2', '--phase', 'run', '--out', WORK,
        '--device', 'cuda', '--progress-zip', PROGRESS]
if resume is not None:
    args += ['--resume-input', resume]
run(*args)
"""

SUMMARIZE = """\
from scripts.evaluate_dg_v2 import save_progress

run('-m', 'scripts.summarize_dg_v2_acdc', '--root', WORK, '--out', REPORT)
audit_report = json.loads((REPORT / 'verification.json').read_text())
if audit_report['status'] != 'COMPLETE' or audit_report['evaluations'] != len(LABELS):
    raise ValueError('Bảng kết quả chưa đủ bốn lượt đánh giá')
archive = OUTPUT / 'dg_v2_acdc_evaluation_seed42.zip'
save_progress(WORK, archive, LABELS, report_dir=REPORT)
"""

RESULTS = """\
from IPython.display import Image, Markdown

weather_columns = list(weather_labels)
summary = pd.read_csv(REPORT / 'summary.csv').set_index('arm').reindex(LABELS)
scores = summary[['best_epoch', *weather_columns]].rename(index=LABELS, columns={'best_epoch': 'Epoch chọn', **weather_labels})
scores.index.name = 'Chiến thuật'
metric_columns = list(weather_labels.values())
display(scores.style.format('{:.2%}', subset=metric_columns)
        .set_properties(subset=metric_columns, **{'color': '#18263a', 'background-color': '#f3f6fb'})
        .highlight_max(subset=metric_columns, color='#cdeedb'))
display(Image(filename=str(REPORT / 'comparison.png'), width=940))

classes = pd.read_csv(REPORT / 'per_class.csv').query('weather == "all"')
by_class = classes.pivot(index='class', columns='arm', values='iou').reindex(columns=LABELS)
by_class = by_class.sort_values('baseline').rename(columns=LABELS)
by_class.index.name = 'Lớp · xếp từ IoU baseline thấp nhất'
display(Markdown('### IoU từng lớp trên toàn tập ACDC'))
display(by_class.style.format('{:.1%}', na_rep='—').background_gradient(cmap='YlGnBu', vmin=0, vmax=1))

deltas = pd.read_csv(REPORT / 'strategy_deltas.csv')
deltas['So sánh'] = deltas['treatment'].map(LABELS) + ' so với ' + deltas['control'].map(LABELS)
delta_cols = {f'{key}_pp': label for key, label in weather_labels.items()}
display(Markdown('### Chênh lệch theo cặp (điểm phần trăm mIoU)'))
display(deltas.set_index('So sánh')[list(delta_cols)].rename(columns=delta_cols).style.format('{:+.2f}'))
"""

PANELS = """\
for arm, label in LABELS.items():
    panel = WORK / 'evaluations' / arm / 'panels' / 'night.png'
    if panel.is_file():
        display(Markdown(f'**{label}**'))
        display(Image(filename=str(panel), width=1050))
"""

EXPORT = """\
print('COMPLETE: 4 evaluations')
print('File cần tải ở tab Output:', archive)
"""


def build():
    source = BytesIO()
    files = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / name for name in (
        'scripts/evaluate_dg_v2.py', 'scripts/summarize_dg_v2_acdc.py', 'results/dg_v2_seed42/verification.json',
    )]
    with ZipFile(source, 'w', ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(ROOT).as_posix())
    payload = '\n'.join(f'    {line!r}' for line in wrap(base64.b64encode(source.getvalue()).decode(), 96))
    unpack = (
        '# Nạp mã đánh giá đã nhúng trong notebook. Chạy nguyên cell này.\n'
        'import base64, io\nfrom zipfile import ZipFile\n'
        "CODE = Path('/tmp/project_dg_v2_acdc')\n"
        f'SOURCE = (\n{payload}\n)\n'
        "with ZipFile(io.BytesIO(base64.b64decode(SOURCE))) as bundle:\n    bundle.extractall(CODE)\n"
        'print("Đã nạp mã đánh giá")\n'
    )
    intro = '''# SegFormer-B2 DG v2 · Đánh giá trên ACDC

Bốn checkpoint đã chọn trên Cityscapes được chấm trên cùng **406 ảnh ACDC validation**. Kết quả gồm mIoU toàn tập, theo thời tiết và IoU từng lớp. Đây là bước suy luận với trọng số đã chốt.

| Thêm 3 Input trên Kaggle | Chọn bản nào |
| --- | --- |
| Kết quả notebook 05 | `baseline_weights (1)` · Baseline và Trọng số lớp |
| Kết quả notebook 06 | `weather_weights (1)` · Thời tiết và Thời tiết + trọng số lớp |
| Dataset ACDC | Thư mục `ACDC` có hai gói RGB và nhãn |

Mã đánh giá đã tích hợp. Chọn **GPU**, bật **Internet**, giữ Output riêng tư vì có ảnh ACDC. Chạy thử đến dòng `INPUT CHECK PASS`, rồi chọn **Save Version → Save & Run All**.
'''
    sections = [
        ('markdown', intro),
        ('markdown', '## 1. Cấu hình Input\n\nGiữ `None` để tự tìm. Chỉ sửa đường dẫn khi mục 2 báo thiếu hoặc có nhiều bản phù hợp.'),
        ('code', INPUTS), ('code', unpack),
        ('markdown', '## 2. Kiểm tra đường dẫn\n\nChấp nhận ZIP gốc, output notebook huấn luyện hoặc thư mục đã giải nén.'),
        ('code', FIND),
        ('markdown', '## 3. Xác minh GPU, checkpoint và dữ liệu\n\nKiểm tra bốn epoch đã chốt, mã băm trọng số và số cặp ảnh–nhãn theo từng điều kiện.'),
        ('code', PREPARE), ('code', SAMPLES),
        ('markdown', '## 4. Chấm điểm bốn checkpoint\n\nChạy lần lượt trên GPU. Dùng FP32, khung 512 × 1024 giữ tỷ lệ, dự đoán ở kích thước ảnh gốc và bỏ nhãn 255. ZIP tiến độ cập nhật sau mỗi lượt hoàn tất.'),
        ('code', RUN),
        ('markdown', '## 5. Bảng điểm và biểu đồ\n\nĐiểm toàn tập tính từ ma trận nhầm lẫn gộp của 406 ảnh. Ô tô màu đánh dấu mIoU cao nhất trong từng cột thời tiết.'),
        ('code', SUMMARIZE), ('code', RESULTS),
        ('markdown', '## 6. So sánh trên cùng một cảnh đêm\n\nĐọc từ trái sang phải gồm ảnh gốc, nhãn chuẩn, dự đoán, độ tự tin và vùng dự đoán sai. Cả bốn checkpoint dùng cùng một ảnh minh họa. Tệp xuất có thêm các cảnh sương mù, mưa và tuyết.'),
        ('code', PANELS),
        ('markdown', '## 7. Tải kết quả\n\nTải `dg_v2_acdc_evaluation_seed42.zip` sau dòng `COMPLETE: 4 evaluations`. Nếu phiên dừng giữa chừng, gắn `dg_v2_acdc_progress_seed42.zip` vào phiên mới và đặt `RESUME_INPUT`. Dùng cùng Input ACDC để xác thực các lượt đã hoàn tất.'),
        ('code', EXPORT),
    ]
    cells = []
    for index, (kind, code) in enumerate(sections):
        cell = dict(cell_type=kind, source=code.splitlines(keepends=True), metadata={}, id=f'dg-v2-acdc-{index}')
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        if code == unpack:
            cell['metadata'] = {'jupyter': {'source_hidden': True}, 'tags': ['hide-input']}
        cells.append(cell)
    notebook = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                    nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()
