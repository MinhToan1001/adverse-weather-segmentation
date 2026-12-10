# Notebook GPU · Chọn đúng đợt chạy

## Nghiên cứu DG · 3 mô hình × 4 chiến thuật

Mỗi notebook chạy một lượt 20 epoch trên Cityscapes train2.975, chọn best bằng Cityscapes val500 rồi chấm ACDC val406. [Ma trận notebook, code ZIP, input và resume](dg_research/README.md) · [Bảng kết quả](../results/COMPARISON.md)

## Đọc lại hoặc tái chạy các lượt cũ

| Đợt | Huấn luyện | Đánh giá và chẩn đoán |
| --- | --- | --- |
| DG v1 | [Tạo lại notebook lưu trữ](../docs/LEGACY_NOTEBOOKS.md) | [Bằng chứng](../results/dg_evaluation_seed42/README.md) |
| DG v2 | [Tạo lại notebook baseline, weights và weather](../docs/LEGACY_NOTEBOOKS.md) | [Chấm bốn checkpoint](dg_followups/07_evaluate_dg_v2_acdc.ipynb), [độ phân giải](dg_followups/08_dg02_resolution_comparison.ipynb), [ảnh lỗi ban đêm](dg_followups/09_dg01_night_error_review.ipynb) |
| DG-04 | [Ngân hàng phong cách](dg_followups/10_dg04_style_bank.ipynb) | [Chấm ACDC](dg_followups/11_evaluate_dg04_acdc.ipynb) |
| DG-05 | [Crop theo lớp](dg_followups/12_dg05_targeted_crop.ipynb) | [Chấm ACDC](dg_followups/13_evaluate_dg05_acdc.ipynb) |
| DG-09 | [CE + Dice](dg_followups/14_dg09_ce_dice.ipynb) | [Chấm ACDC](dg_followups/15_evaluate_dg09_acdc.ipynb) |
| Gộp B2 |  | [Paired Delta + DG-09](dg_followups/16_evaluate_b2_ensemble.ipynb) |
| B2 Style | [SHADE](01_shade_b2.ipynb), [Paired](02_paired_delta_b2.ipynb), [Shuffled](03_shuffled_delta_b2.ipynb), [Absolute](04_absolute_weather_b2.ipynb) | [Bằng chứng](../results/b2_style_seed42/README.md) |
| Foundation | [DINOv2](foundation/08_foundation_dinov2.ipynb), [CLIP](foundation/09_foundation_clip_text.ipynb) | [Kết quả đã xác minh](../results/foundation_dinov2_seed42/README.md) |

DG v1 dùng Cityscapes 2.975/500. DG v2 và Foundation dùng Cityscapes 2.380/595. Để resume, dùng ZIP đúng đợt, đúng model và đúng chiến thuật. [Hướng dẫn DG v1](../docs/TRAINING_GUIDE.md) · [Hướng dẫn DG v2](../docs/DG_V2_GUIDE.md)
