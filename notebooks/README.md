# Notebook GPU · Chọn đúng đợt chạy

## Sinh notebook sau khi pull main

```powershell
git switch main
git pull --ff-only origin main
python -m scripts.build_gpu_notebooks
```

Chạy tại gốc repo. ZIP code được ghi vào `outputs/kaggle/`. Dùng `--track research`, `--track b2-style`, `--track foundation` hoặc `--track semshade` để tạo riêng một hướng.

| Hướng | Train GPU | Chấm số còn thiếu |
| --- | --- | --- |
| **SemSHADE v3.1 (Khung chính ~27M)** | [Ma trận 3×3 tự chứa code](semshade_v3/README.md) (`R50`, `B2`, `DINOv2-S`, 40e, 2.975 ảnh). Sinh lại bằng `python -m scripts.build_v3_notebooks --all`. Ưu tiên chạy `05`, `09`, `03`. | Mỗi notebook tự động chấm `Cityscapes val500` + `ACDC val406` + `MS-Flip TTA` (`EVAL_ON_PARTIAL=True`, khóa `SESSION_HOURS=9.5`). |
| **DG dựa trên đặc trưng** | [Ma trận S0–S5 cho SegNeXt-B và SegFormer-B2](dg_research/README.md). Có thể chạy S4 và S5 song song với các lượt S0–S3 còn thiếu. | Notebook tự chấm ACDC sau epoch 20. Với kết quả train đã đủ, dùng [notebook chấm chung](dg_research/eval_research_acdc.ipynb). |
| **B2 Style** | Bốn notebook tự nhúng code. Để sinh cả bốn với chế độ train sẵn, chạy `python -m scripts.build_gpu_notebooks --track b2-style --style-mode train_eval`. Gắn Cityscapes và ACDC. | Chọn `MODE='evaluate'` và gắn đúng kết quả train. SHADE cần checkpoint đã hoàn tất trước khi có điểm. [Hướng dẫn](../docs/B2_STYLE_TRAINING.md) |
| **Foundation** | [DINOv2](foundation/08_foundation_dinov2.ipynb) và [CLIP](foundation/09_foundation_clip_text.ipynb) dùng `project-code-foundation.zip` và Cityscapes. DINOv2 đã có kết quả nội bộ. | [Chấm Foundation](foundation/eval_foundation_val.ipynb) dùng ZIP code, kết quả train, Cityscapes và ACDC. Áp dụng cho từng lượt đã đủ 20 epoch. |

DeepLab dự phòng có thể tạo lại bằng `python -m scripts.build_gpu_notebooks --track research --include-deeplab`. Kết quả của các hướng dùng trainer/split khác nhau được ghi ở [bảng chung](../results/COMPARISON.md).

## Đọc lại hoặc tái chạy các lượt cũ

| Đợt | Huấn luyện | Đánh giá và chẩn đoán |
| --- | --- | --- |
| DG v2 | [Tạo lại notebook baseline, weights và weather](../docs/LEGACY_NOTEBOOKS.md) | [Chấm bốn checkpoint](dg_followups/07_evaluate_dg_v2_acdc.ipynb), [độ phân giải](dg_followups/08_dg02_resolution_comparison.ipynb), [ảnh lỗi ban đêm](dg_followups/09_dg01_night_error_review.ipynb) |
| DG-04 | [Ngân hàng phong cách](dg_followups/10_dg04_style_bank.ipynb) | [Chấm ACDC](dg_followups/11_evaluate_dg04_acdc.ipynb) |
| DG-05 | [Crop theo lớp](dg_followups/12_dg05_targeted_crop.ipynb) | [Chấm ACDC](dg_followups/13_evaluate_dg05_acdc.ipynb) |
| DG-09 | [CE + Dice](dg_followups/14_dg09_ce_dice.ipynb) | [Chấm ACDC](dg_followups/15_evaluate_dg09_acdc.ipynb) |
| Gộp B2 |  | [Paired Delta + DG-09](dg_followups/16_evaluate_b2_ensemble.ipynb) |
| B2 Style | [SHADE](01_shade_b2.ipynb), [Paired](02_paired_delta_b2.ipynb), [Shuffled](03_shuffled_delta_b2.ipynb), [Absolute](04_absolute_weather_b2.ipynb) | [Bằng chứng](../results/b2_style_seed42/README.md) |

DG v2 và Foundation dùng Cityscapes 2.380/595. Để resume, dùng ZIP đúng đợt, đúng model và đúng chiến thuật. [Hướng dẫn DG v2](../docs/DG_V2_GUIDE.md) · [Tái lập notebook lịch sử](../docs/LEGACY_NOTEBOOKS.md)
