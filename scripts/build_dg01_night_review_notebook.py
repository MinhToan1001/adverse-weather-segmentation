"""Build the GPU notebook for the DG-01 preselected ACDC night error examples."""

import base64
from io import BytesIO
import json
from textwrap import wrap
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.build_dg02_resolution_notebook import INPUT_HELPERS, ROOT


NOTEBOOK = ROOT / 'notebooks/dg_followups/09_dg01_night_error_review.ipynb'

CONFIG = '''from pathlib import Path

BASELINE_INPUT = None  # Output notebook 05, baseline best epoch 18
ACDC_ROOT = None        # Thư mục chứa rgb_anon_trainvaltest và gt_trainval
'''

PREPARE = INPUT_HELPERS + '''
baseline = baseline_source(BASELINE_INPUT)
acdc = find_root(ACDC_ROOT, 'rgb_anon_trainvaltest',
                 lambda p: (p / 'rgb_anon_trainvaltest').is_dir() and (p / 'gt_trainval').is_dir(), 'ACDC_ROOT')
print('Baseline:', baseline)
print('ACDC:', acdc)
subprocess.run([sys.executable, '-c', 'import torch; assert torch.cuda.is_available(), "Chọn GPU"; print(torch.cuda.get_device_name(0))'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'Pillow>=10,<12', 'matplotlib>=3.8,<4', 'safetensors>=0.4'], check=True)
sys.path.insert(0, str(CODE))
'''

RUN = '''import csv
import shutil

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image as PillowImage

from scripts.evaluate_dg02_resolution import stage_checkpoint
from src.data.dataset import ManifestSegmentationDataset, evaluation_collate
from src.data.labels import PALETTE
from src.data.preparation import write_manifest
from src.evaluation.runner import predict_native
from src.models.registry import load_checkpoint
from src.utils.artifacts import write_json

work = Path('/tmp/dg01_night_review')
checkpoint = work / 'checkpoint'
candidate = stage_checkpoint(baseline, checkpoint)
with (CODE / 'results/dg01_dg03_diagnostics_seed42/night_error_samples.csv').open(newline='', encoding='utf-8') as handle:
    samples = list(csv.DictReader(handle))
    rows = [dict(image=str(acdc / 'rgb_anon_trainvaltest/rgb_anon' / row['image']),
                 mask=str(acdc / 'gt_trainval/gt' / row['mask']), domain='night', split='val') for row in samples]
manifest = work / 'night_review.csv'
write_manifest(rows, manifest)
dataset = ManifestSegmentationDataset(manifest, (512, 1024), native_labels=True)
torch.set_num_threads(2)
device = 'cuda'
model = load_checkpoint(checkpoint, 'segformer_b2').to(device).eval()
report = work / 'report'
report.mkdir(exist_ok=True)
write_json(report / 'verification.json', {'ticket': 'DG-01', 'device': device, 'candidate': candidate,
                                          'canvas': [512, 1024], 'n_images': len(samples)})
shutil.copyfile(CODE / 'results/dg01_dg03_diagnostics_seed42/night_error_samples.csv', report / 'night_error_samples.csv')
lut = np.full((256, 3), 40, dtype=np.uint8)
lut[:19] = PALETTE
with torch.inference_mode():
    for index, row in enumerate(rows):
        item = dataset[index]
        _, scores = predict_native(model, evaluation_collate([item]), 'segformer', device)
        pred = scores[0].cpu().numpy()
        gt = item['labels'].numpy()
        error = np.where(gt == 255, .5, pred != gt)
        with PillowImage.open(row['image']) as photo:
            rgb = photo.convert('RGB')
        stem = Path(row['image']).stem
        title = f'{stem} · {samples[index]["class"] or samples[index]["role"]}'
        fig, axes = plt.subplots(1, 4, figsize=(13, 3), layout='constrained')
        for ax, values, label in zip(axes, [rgb, lut[gt], lut[pred], error],
                                      ['Ảnh gốc', 'Nhãn chuẩn', 'Dự đoán', 'Vùng sai']):
            ax.imshow(values, cmap='gray', vmin=0, vmax=1)
            ax.set_title(label)
            ax.axis('off')
        fig.suptitle(title)
        png = report / f'{stem}.png'
        fig.savefig(png, dpi=120)
        plt.close(fig)
        display(Image(filename=str(png), width=1000))

archive = shutil.make_archive('/kaggle/working/dg01_night_review_seed42', 'zip', report)
print(f'COMPLETE: {len(samples)} night panels | {archive}')
'''


def build():
    data = BytesIO()
    files = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / name for name in (
        'scripts/evaluate_dg02_resolution.py', 'scripts/evaluate_dg_v2.py', 'scripts/summarize_dg_v2_acdc.py',
        'results/dg_v2_seed42/verification.json', 'results/dg01_dg03_diagnostics_seed42/night_error_samples.csv',
    )]
    with ZipFile(data, 'w', ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    payload = '\n'.join(f'    {part!r}' for part in wrap(base64.b64encode(data.getvalue()).decode(), 96))
    loader = ('import base64, io\nfrom zipfile import ZipFile\n'
              "CODE = Path('/tmp/project_dg01_night_review')\n"
              f'SOURCE = (\n{payload}\n)\n'
              'with ZipFile(io.BytesIO(base64.b64decode(SOURCE))) as z:\n    z.extractall(CODE)\n')
    sections = [
        ('markdown', '# DG-01 · Soi lỗi ban đêm\n\nThêm **2 Input** gồm output baseline của **notebook 05** và dataset **ACDC**. Chọn GPU, bật Internet và dùng notebook riêng tư. Notebook suy luận trên 9 ảnh đã chọn từ kết quả baseline. Tải `dg01_night_review_seed42.zip` ở tab Output.'),
        ('markdown', '## 1. Input và GPU\n\nGiữ `None` để tự tìm. Có thể điền đường dẫn baseline hoặc ACDC ở cell đầu.'),
        ('code', CONFIG), ('code', loader), ('code', PREPARE),
        ('markdown', '## 2. Xem dự đoán\n\nVùng sai hiển thị màu trắng. Màu xám ở cột cuối là vùng nhãn bỏ qua.'),
        ('code', RUN),
    ]
    cells = []
    for index, (kind, text) in enumerate(sections):
        cell = dict(cell_type=kind, source=text.splitlines(keepends=True), metadata={}, id=f'dg01-{index}')
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        if text == loader:
            cell['metadata'] = {'jupyter': {'source_hidden': True}, 'tags': ['hide-input']}
        cells.append(cell)
    notebook = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                    nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()
