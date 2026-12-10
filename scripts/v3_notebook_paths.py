"""Active SemSHADE v3.1 symmetric 3x3 matched-parameter (~26.5M-27.4M) Kaggle notebooks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3_NOTEBOOK_DIR = ROOT / "notebooks" / "semshade_v3"
V3_NOTEBOOKS = {
    # Row 1: SegFormer-B2 (27.36M / 27.36M train, Hierarchical ViT, ImageNet-1k)
    "b2_baseline": "01_v3_b2_baseline.ipynb",
    "b2_shade_tuned": "02_v3_b2_shade_tuned.ipynb",
    "b2_semshade": "03_v3_b2_semshade.ipynb",
    # Row 2: DINOv2-S/14 + Freq-Rein (26.52M / 4.46M train, Frozen VFM + PEFT, LVD-142M)
    "dinov2s_baseline": "04_v3_dinov2s_baseline.ipynb",
    "dinov2s_shade_tuned": "05_v3_dinov2s_shade_tuned.ipynb",
    "dinov2s_semshade": "06_v3_dinov2s_semshade.ipynb",
    # Row 3: DeepLabV3+ ResNet-50 (26.70M / 26.70M train, Pure CNN — original SHADE ECCV 2022 backbone)
    "r50_baseline": "07_v3_r50_baseline.ipynb",
    "r50_shade_tuned": "08_v3_r50_shade_tuned.ipynb",
    "r50_semshade": "09_v3_r50_semshade.ipynb",
}
