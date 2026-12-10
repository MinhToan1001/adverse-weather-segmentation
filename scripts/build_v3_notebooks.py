"""Build the 9 symmetric 3x3 SemSHADE v3.1 matched-parameter Kaggle notebooks.

Symmetric 3x3 experimental matrix (~26.5M-27.4M params, 0 added params across strategies):
  Row 1 (SegFormer-B2, 27.36M / 27.36M train, Hierarchical ViT, ImageNet-1k):
    01_v3_b2_baseline.ipynb       -> Source-only ERM baseline (~6.1h)
    02_v3_b2_shade_tuned.ipynb    -> + Tuned SHADE v3.1 (~7.8h)
    03_v3_b2_semshade.ipynb       -> + SemSHADE v3.1 (~8.2h)
  Row 2 (DINOv2-S/14 + Freq-Rein, 26.52M / 4.46M train, Frozen VFM + PEFT, LVD-142M):
    04_v3_dinov2s_baseline.ipynb    -> Source-only ERM baseline (~3.6h)
    05_v3_dinov2s_shade_tuned.ipynb -> + Tuned SHADE v3.1 (~5.0h)
    06_v3_dinov2s_semshade.ipynb    -> + SemSHADE v3.1 (~5.4h)
  Row 3 (DeepLabV3+ ResNet-50, 26.70M / 26.70M train, Pure CNN — original SHADE ECCV 2022 backbone):
    07_v3_r50_baseline.ipynb      -> Source-only ERM baseline (~4.0h)
    08_v3_r50_shade_tuned.ipynb   -> + Tuned SHADE v3.1 (~6.5h)
    09_v3_r50_semshade.ipynb      -> + SemSHADE v3.1 (~6.8h)
"""
import argparse
import ast
import base64
import io
import json
from pathlib import Path
import zipfile

import yaml

from scripts.v3_notebook_paths import ROOT, V3_NOTEBOOK_DIR, V3_NOTEBOOKS as ACTIVE_NOTEBOOKS


def _pack_source_payload():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "scripts", "configs"):
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".yaml", ".yml", ".csv", ".json"):
                    z.write(path, path.relative_to(ROOT).as_posix())
        for name in ("requirements.txt", "pyproject.toml", "THIRD_PARTY_NOTICES.md", "third_party/transformers/LICENSE"):
            p = ROOT / name
            if p.is_file():
                z.write(p, name)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_preview_cell(kind):
    if kind == "baseline":
        return (
            "## 1. Kiểm tra mẫu dữ liệu Cityscapes gốc & Xác nhận số tham số mô hình",
            """# Baseline ERM: chi dung anh Cityscapes goc (crop do phan giai goc + flip), KHONG hallucination/SC/RC
if MODE == 'train_eval':
    import numpy as np
    from PIL import Image
    import matplotlib.pyplot as plt
    from src.data.labels import PALETTE
    from src.data.preparation import convert_label_ids
    from src.models.registry import build_model, parameter_report
    import yaml

    spec = yaml.safe_load((REPO / 'configs/v3/semshade.yaml').read_text(encoding='utf-8'))
    arm_cfg = spec['arms'][ARM]
    probe_cfg = {'model': dict(arm_cfg['model'], initialization='random')}
    probe_params = parameter_report(build_model(probe_cfg))
    print(f"XAC NHAN THAM SO ({ARM}): total={probe_params['total']:,} | trainable={probe_params['trainable']:,} | extra_test_params=0")

    sample_img = sorted((Path(CITYSCAPES_ROOT) / 'leftImg8bit/train').rglob('*_leftImg8bit.png'))[0]
    stem = sample_img.name.replace('_leftImg8bit.png', '_gtFine_')
    mask_path = Path(CITYSCAPES_ROOT) / 'gtFine/train' / sample_img.parent.name / (stem + 'labelTrainIds.png')
    if not mask_path.is_file():
        tmp_mask = Path('/tmp/preview_mask.png')
        convert_label_ids(mask_path.with_name(stem + 'labelIds.png'), tmp_mask)
        mask_path = tmp_mask

    img = Image.open(sample_img).convert('RGB').resize((512, 256), Image.Resampling.BILINEAR)
    msk = np.asarray(Image.open(mask_path).convert('L').resize((512, 256), Image.Resampling.NEAREST))
    vis_gt = np.full((*msk.shape, 3), 35, dtype=np.uint8)
    valid = msk != 255
    vis_gt[valid] = PALETTE[msk[valid]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].imshow(img); axes[0].set_title(f'{ARM}: Cityscapes Clean Input'); axes[0].axis('off')
    axes[1].imshow(vis_gt); axes[1].set_title('Ground Truth (19 classes)'); axes[1].axis('off')
    fig.tight_layout()
    plt.show()
""",
        )
    if kind == "shade_tuned":
        return (
            "## 1. Trực quan hóa Tuned SHADE v3.1 (Photometric + Global SHM) & Xác nhận 0 tham số thêm",
            """# Tuned SHADE v3.1: Photometric RGB + Gentle Global SHM (stage 0, blend 0.15-0.40) + JSD SC (0.25) + Frozen-Anchor RC (+0 params!)
if MODE == 'train_eval':
    from PIL import Image
    import matplotlib.pyplot as plt
    import yaml
    from src.data.augmentations.source_style import SourceStyle
    from src.models.registry import build_model, parameter_report

    spec = yaml.safe_load((REPO / 'configs/v3/semshade.yaml').read_text(encoding='utf-8'))
    arm_cfg = spec['arms'][ARM]
    probe_cfg = {'model': dict(arm_cfg['model'], initialization='random')}
    probe_params = parameter_report(build_model(probe_cfg))
    print(f"XAC NHAN THAM SO ({ARM}): total={probe_params['total']:,} | trainable={probe_params['trainable']:,} | extra_test_params=0")

    sample_img = sorted((Path(CITYSCAPES_ROOT) / 'leftImg8bit/train').rglob('*_leftImg8bit.png'))[0]
    img = Image.open(sample_img).convert('RGB').resize((512, 256), Image.Resampling.BILINEAR)
    styler = SourceStyle(spec['source_style_baseline'])
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    axes[0].imshow(img); axes[0].set_title('Cityscapes Clean'); axes[0].axis('off')
    for idx, ax in enumerate(axes[1:], start=1):
        ax.imshow(styler.apply(img, SEED, 0, idx))
        ax.set_title(f'SHADE v3.1 Global Style #{idx}')
        ax.axis('off')
    fig.tight_layout()
    plt.show()
""",
        )
    return (
        "## 1. Trực quan hóa SemSHADE v3.1 (Mask-Free Weather Aug + Smooth CC-SHM) & Xác nhận 0 tham số thêm",
        """# SemSHADE v3.1: Mask-Free Weather Aug + Smooth CC-SHM (stage 0) + Gentle Haar DWT + Conf-Gated EMA-SC (0.20) + Moderate RCS + Self-RC (+0 params!)
if MODE == 'train_eval':
    from PIL import Image
    import matplotlib.pyplot as plt
    import yaml
    from src.data.augmentations.optical_weather import OpticalGroupWeatherAug
    from src.models.registry import build_model, parameter_report

    spec = yaml.safe_load((REPO / 'configs/v3/semshade.yaml').read_text(encoding='utf-8'))
    arm_cfg = spec['arms'][ARM]
    probe_cfg = {'model': dict(arm_cfg['model'], initialization='random')}
    probe_params = parameter_report(build_model(probe_cfg))
    print(f"XAC NHAN THAM SO ({ARM}): total={probe_params['total']:,} | trainable={probe_params['trainable']:,} | extra_test_params=0")

    sample_img = sorted((Path(CITYSCAPES_ROOT) / 'leftImg8bit/train').rglob('*_leftImg8bit.png'))[0]
    img = Image.open(sample_img).convert('RGB').resize((512, 256), Image.Resampling.BILINEAR)
    aug = OpticalGroupWeatherAug()
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.2))
    axes[0].imshow(img); axes[0].set_title('Cityscapes Clean'); axes[0].axis('off')
    for ax, mode_name in zip(axes[1:], ('night', 'snow', 'fog', 'rain')):
        out_img, _ = aug.apply(img, None, seed=SEED, epoch=0, index=0, mode=mode_name)
        ax.imshow(out_img); ax.set_title(f'SemSHADE v3.1: {mode_name}'); ax.axis('off')
    fig.tight_layout()
    plt.show()
""",
    )


def build(arm):
    if arm not in ACTIVE_NOTEBOOKS:
        raise ValueError(f"Unknown v3 arm: {arm}; choose from {list(ACTIVE_NOTEBOOKS)}")
    spec = yaml.safe_load((ROOT / "configs/v3/semshade.yaml").read_text(encoding="utf-8"))
    arm_cfg = spec["arms"][arm]
    role = arm_cfg["role"]
    model_name = arm_cfg["model"]["name"]
    epochs = arm_cfg["train"]["epochs"]
    method_kind = arm_cfg["method"]["kind"]
    payload = _pack_source_payload()

    def mark(name):
        return f"**`{name}` (NOTEBOOK NÀY)**" if name == arm else f"`{name}`"

    settings = f"""from pathlib import Path

ARM = {arm!r}
MODE = 'train_eval'       # 'train_eval' | 'evaluate' | 'report'
SEED = 42
SESSION_HOURS = 9.5       # Gioi han train <=9.5h -> LUON chua >=2.5h trong phien 12h de chay du test/eval!
EVAL_ON_PARTIAL = True    # Luon chay full danh gia Cityscapes + ACDC ngay ca khi train dung som do het gio
RUN_MS_TTA = True         # Tang 3 (0h train): danh gia them Multi-Scale + Flip TTA tren ACDC val406
EXPORT_TEST = True        # Xuat 2000 anh PNG ACDC test2000 de nop server ETH Zurich
CITYSCAPES_ROOT = None    # Giu None de tu dong tim trong /kaggle/input
ACDC_ROOT = None          # Giu None de tu dong tim trong /kaggle/input
BDD_ROOT = None           # Tuy chon: gan dataset BDD100K de danh gia OOD doc lap
RESUME_INPUT = None       # Duong dan ZIP/thu muc checkpoint cua dung ARM nay khi resume/evaluate
REPORT_INPUTS = {{}}      # Che do report: {{'b2_baseline': '...', 'dinov2s_semshade': '...', 'r50_semshade': '...'}}
"""

    setup = (ROOT / "scripts/kaggle_bootstrap.py").read_text(encoding="utf-8") + f"""
import base64, io, json, os, subprocess, sys, time

assert MODE in ('train_eval', 'evaluate', 'report')
PAYLOAD = {payload!r}
REPO = Path('/kaggle/working/semshade_v3_code')
WORK = Path('/kaggle/working') / f'v3_{{ARM}}_seed{{SEED}}'
ARCHIVE = WORK.with_suffix('.zip')
STARTED = time.monotonic()

if not REPO.exists():
    extract_safe(io.BytesIO(base64.b64decode(PAYLOAD)), REPO)

if MODE != 'report' and RESUME_INPUT is not None:
    prior = Path(RESUME_INPUT)
    if not WORK.exists():
        if prior.is_file():
            extract_safe(prior, WORK)
        else:
            shutil.copytree(prior, WORK)

if MODE != 'report' and CITYSCAPES_ROOT is None:
    found = sorted({{
        p.parent for p in Path('/kaggle/input').rglob('leftImg8bit')
        if (p / 'train').is_dir() and (p.parent / 'gtFine/train').is_dir()
    }})
    assert len(found) == 1, f'Set CITYSCAPES_ROOT explicitly; found {{found}}'
    CITYSCAPES_ROOT = found[0]

# Kiem tra som xem dataset ACDC da duoc gan chua (tranh train xong moi phat hien thieu ACDC!)
if MODE != 'report' and ACDC_ROOT is None:
    acdc_rgb_found = sorted({{
        p.parent for p in Path('/kaggle/input').rglob('rgb_anon')
        if (p / 'night/val').is_dir()
    }})
    if len(acdc_rgb_found) == 1:
        print('ACDC auto-detected:', acdc_rgb_found[0])
    else:
        print('CANH BAO: Chua tim thay dataset ACDC trong /kaggle/input! Hay gan dataset ACDC truoc khi chay de co output test ACDC.')

os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')

def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], check=True, cwd=REPO)

print('ARM:', ARM, '| MODE:', MODE, '| Cityscapes:', CITYSCAPES_ROOT, '| Work:', WORK)
"""

    install = """if MODE != 'report':
    run('-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'numpy>=1.26,<3', 'Pillow==11.3.0',
        'PyYAML>=6,<7', 'matplotlib>=3.8,<4', 'safetensors>=0.4')
    import torch
    assert torch.cuda.is_available(), 'Bat Accelerator -> GPU T4 trong Kaggle Settings!'
    print('GPU:', torch.cuda.get_device_name(0), '| Torch:', torch.__version__)
else:
    print('CPU report mode: chi tong hop bang/bieu do, khong train hay inference.')
"""

    preview_heading, preview_code = _build_preview_cell(method_kind)

    train_cell = """if MODE == 'train_eval':
    remaining = max(0.5, SESSION_HOURS - (time.monotonic() - STARTED) / 3600.0)
    run('-m', 'scripts.run_v3_suite',
        '--city', CITYSCAPES_ROOT,
        '--root', WORK,
        '--archive', ARCHIVE,
        '--arm', ARM,
        '--seed', str(SEED),
        '--session-hours', f'{min(SESSION_HOURS, remaining):.2f}')
    print((WORK / 'suite_status.json').read_text(encoding='utf-8'))
"""

    eval_cell = """if MODE != 'report':
    status = json.loads((WORK / 'suite_status.json').read_text(encoding='utf-8'))
    is_complete = (status['status'] == 'suite_complete')
    has_ckpt = (WORK / 'jobs' / ARM / 'run/best/model.safetensors').is_file() or (WORK / 'jobs' / ARM / 'run/last/model.safetensors').is_file()
    if not is_complete:
        print(f"LUU Y: Huan luyen dung o epoch {status['job']['epochs']}/{status['job']['target_epochs']} (checkpoint resume: {ARCHIVE})")
    if has_ckpt and (is_complete or EVAL_ON_PARTIAL):
        args = ['-m', 'scripts.evaluate_v3', '--root', WORK, '--arm', ARM, '--city', CITYSCAPES_ROOT]
        if ACDC_ROOT is not None:
            args += ['--acdc', ACDC_ROOT]
        if BDD_ROOT is not None:
            args += ['--bdd', BDD_ROOT]
        if RUN_MS_TTA:
            args += ['--ms-tta']
        if EXPORT_TEST:
            args += ['--export-test']
        run(*args)
    else:
        print('Khong tim thay checkpoint hop le de danh gia.')
"""

    report_cell = """from IPython.display import display, Image as IPyImage, FileLink
import pandas as pd

print('=' * 86)
print(f'TONG KET DAY DU OUTPUT | ARM={ARM} | SEED={SEED}')
print('=' * 86)
if (WORK / 'suite_status.json').is_file():
    st = json.loads((WORK / 'suite_status.json').read_text(encoding='utf-8'))
    print('TRANG THAI HUAN LUYEN:', json.dumps(st['job'], indent=2))
mrep_path = WORK / 'jobs' / ARM / 'run/model_report.json'
if mrep_path.is_file():
    print('THAM SO MO HINH:', mrep_path.read_text(encoding='utf-8'))

sum_csv = WORK / 'evaluation/summary.csv'
if sum_csv.is_file():
    print('\\n--- BANG KET QUA TEST / VAL (Cityscapes + ACDC + MS-TTA) ---')
    df_sum = pd.read_csv(sum_csv)
    print(df_sum.to_string(index=False))
    display(df_sum)

pc_csv = WORK / 'evaluation/per_class.csv'
if pc_csv.is_file():
    df_pc = pd.read_csv(pc_csv)
    acdc_pc = df_pc[(df_pc['scope'] == 'official-acdc') & (df_pc['domain'].isin(['all', 'night', 'snow']))]
    if len(acdc_pc):
        piv = acdc_pc.pivot(index=['class_id', 'class_name'], columns='domain', values='iou_pct').reset_index()
        print('\\n--- CHI TIET IoU 19 LOP TREN ACDC (All / Night / Snow) ---')
        print(piv.to_string(index=False))
        display(piv)

REPORT_OUT = Path('/kaggle/working/v3_comparison_report')
inputs = dict(REPORT_INPUTS)
if (WORK / 'evaluation/official-acdc/metrics.json').is_file():
    inputs[ARM] = WORK

if inputs:
    args = ['-m', 'scripts.report_v3', '--out', REPORT_OUT]
    for name, path in inputs.items():
        args += ['--run', f'{name}={path}']
    run(*args)
    df = pd.read_csv(REPORT_OUT / 'comparison_table.csv')
    print('\\n--- BANG SO SANH TONG HOP 3x3 ---')
    print(df.to_string(index=False))
    display(df)
    if (REPORT_OUT / 'paired_bootstrap_ci.csv').is_file():
        df_ci = pd.read_csv(REPORT_OUT / 'paired_bootstrap_ci.csv')
        print('\\n--- PAIRED BOOTSTRAP 95% CI ---')
        print(df_ci.to_string(index=False))
        display(df_ci)
    if (REPORT_OUT / 'matched_param_comparison.png').is_file():
        display(IPyImage(filename=str(REPORT_OUT / 'matched_param_comparison.png')))
    print('\\n--- LATEX TABLE (COPY THANG VAO BAI BAO) ---\\n')
    print((REPORT_OUT / 'comparison_table.tex').read_text(encoding='utf-8'))

for img_path, title in (
    (WORK / 'learning_curves.png', 'Training Curves'),
    (WORK / 'evaluation/evaluation_scores.png', 'Evaluation Overview'),
):
    if img_path.is_file():
        print(title + ':', img_path.name)
        display(IPyImage(filename=str(img_path)))

for domain in ('fog', 'night', 'rain', 'snow'):
    panel = WORK / 'evaluation/official-acdc/panels' / f'{domain}.png'
    if panel.is_file():
        print('ACDC panel:', domain)
        display(IPyImage(filename=str(panel)))

print('\\n--- DANH SACH FILE OUTPUT ZIP DE TAI VE ---')
for link_path in (
    ARCHIVE,
    WORK.parent / f'{WORK.name}_report.zip',
    WORK.parent / f'{WORK.name}_evaluation.zip',
    WORK.parent / f'{WORK.name}_acdc_test2000_submission.zip',
):
    if link_path.is_file():
        mb = link_path.stat().st_size / (1024 * 1024)
        print(f'  [OK] {link_path.name} ({mb:.1f} MB)')
        display(FileLink(str(link_path)))
    else:
        print(f'  [--] {link_path.name} (khong tao)')
"""

    parts = [
        ("markdown", f"""# SemSHADE v3.1 · Ma trận đối xứng 3×3 · `{arm}` (`{model_name}`) · seed 42

**Vai trò khoa học:** {role}

| Kiến trúc (Tổng / Trainable Params) | Cột 1: Baseline ERM | Cột 2: + Tuned SHADE v3.1 *(+0 params)* | Cột 3: + SemSHADE v3.1 *(+0 params)* |
| :--- | :---: | :---: | :---: |
| **1. SegFormer-B2** (`27.36M / 27.36M`, Hierarchical ViT) | {mark("b2_baseline")} | {mark("b2_shade_tuned")} | {mark("b2_semshade")} |
| **2. DINOv2-S/14 + Freq-Rein** (`26.52M / 4.46M`, VFM + PEFT) | {mark("dinov2s_baseline")} | {mark("dinov2s_shade_tuned")} | {mark("dinov2s_semshade")} |
| **3. DeepLabV3+ ResNet-50** (`26.70M / 26.70M`, Pure CNN · SHADE gốc) | {mark("r50_baseline")} | {mark("r50_shade_tuned")} | {mark("r50_semshade")} |

- **Chứng minh nguồn gốc độ tăng (học tốt hơn vs thêm tham số):** 3 thế hệ kiến trúc có số tham số gần như tương đương (**26.52M – 27.36M**, chênh `< 3%`); trong cùng một hàng, 3 chiến lược có **số tham số giống hệt nhau (`+0` tham số, `0` giáo viên ngoài)**.
- **Nâng cấp SemSHADE v3.1 (chống quá chuẩn hóa & chống thiếu output test):**
  1. Tăng cường thời tiết quang học **không rò rỉ biên nhãn GT (mask-free)** + làm mịn biên đặc trưng `CC-SHM`.
  2. Đặt `SHM` trên DINOv2 ở **sau LayerNorm trước adapter/decoder** (bảo toàn 100% backbone đóng băng `LVD-142M`).
  3. Cân bằng loss (`clean_loss_weight=0.65`, `sc_weight=0.20–0.25`, `T=1.0`, lọc độ tin cậy EMA `conf>=0.5`, `RCS T=0.25 / prob=0.35`).
  4. **Đảm bảo 100% có đủ output test**: giới hạn train `SESSION_HOURS=9.5` (luôn chừa `>=2.5h` đánh giá), bật `EVAL_ON_PARTIAL=True` + tự động chạy thêm **Multi-Scale + Flip TTA (`0h train`)** và in đủ bảng kết quả 19 lớp + xuất đầy đủ `*_report.zip`, `*_evaluation.zip`, `*_acdc_test2000_submission.zip`.
- **Cách chạy trên Kaggle:** gắn **Cityscapes** + **ACDC** *(tùy chọn **BDD100K**)*, bật **GPU T4** + **Internet**, nhấn **Save Version → Save & Run All**.
"""),
        ("code", settings),
        ("code", setup),
        ("code", install),
        ("markdown", preview_heading),
        ("code", preview_code),
        ("markdown", "## 2. Huấn luyện SemSHADE v3.1 (Fast AMP + Scheduled Val + Transactional Resume)"),
        ("code", train_cell),
        ("markdown", "## 3. Đánh giá độc lập đầy đủ (Cityscapes val500 + ACDC val406 + MS-Flip TTA + ACDC test2000)"),
        ("code", eval_cell),
        ("markdown", "## 4. In toàn bộ bảng kết quả, IoU 19 lớp, biểu đồ huấn luyện, panel ACDC & link tải ZIP"),
        ("code", report_cell),
    ]

    cells = []
    for idx, (kind, text) in enumerate(parts):
        if kind == "code":
            ast.parse(text)
        cell = dict(cell_type=kind, id=f"v3-{arm}-{idx}", metadata={}, source=text.splitlines(keepends=True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    out_path = V3_NOTEBOOK_DIR / ACTIVE_NOTEBOOKS[arm]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            dict(
                cells=cells,
                metadata=dict(
                    kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                    language_info=dict(name="python"),
                ),
                nbformat=4,
                nbformat_minor=5,
            ),
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("Built notebook:", out_path)
    return out_path


def clean_stale_notebooks():
    nb_dir = V3_NOTEBOOK_DIR
    expected = set(ACTIVE_NOTEBOOKS.values())
    if nb_dir.is_dir():
        for path in nb_dir.glob("*.ipynb"):
            if path.name not in expected:
                path.unlink()
                print("Removed stale notebook:", path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=list(ACTIVE_NOTEBOOKS))
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.all or not args.arm:
        clean_stale_notebooks()
    targets = [args.arm] if args.arm else list(ACTIVE_NOTEBOOKS)
    for arm_name in targets:
        build(arm_name)
