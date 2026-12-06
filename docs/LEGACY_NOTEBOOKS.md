# Notebook lịch sử

Các notebook style nằm ở thư mục [notebooks](../notebooks/README.md). Các phép thử DG v2 có notebook đã chạy trong [dg_followups](../notebooks/README.md#notebook-kiểm-thử-dg-v2).
Code và kết quả K1/K2, DG-v1, DG-v2 weighting và pilot cũ vẫn nằm trong scripts/,
src/, results/ và lịch sử Git. Không xóa checkpoint hoặc output trên Kaggle.

Trước khi dọn, toàn bộ 19 notebook làm việc đã được chuyển nguyên byte vào
outputs/notebook_archive/cleanup_2b73597937174d9c92157394aad1e984/.
archive_manifest.json ghi SHA-256, bao gồm năm notebook có sửa đổi chưa commit.
Bản sao này chỉ có trên máy hiện tại, không đưa lên Git.

| Luồng lịch sử | Lệnh tạo lại |
| --- | --- |
| DG-v1 B2 / DeepLab | python -m scripts.build_dg_notebook |
| Đánh giá cohort DG-v1 | python -m scripts.build_legacy_dg_evaluation_notebook |
| DG-v2 baseline / weighting / weather | python -m scripts.build_dg_v2_notebook |
| Đánh giá bốn checkpoint DG-v2 trên ACDC | python -m scripts.build_dg_v2_acdc_notebook |
| K1 preview | python -m scripts.build_k1_notebook |
| K2 legacy | python -m scripts.build_k2_notebook |
| K2 train/eval workflow | python -m scripts.build_k2_workflow |
| K2 ablation | python -m scripts.build_k2_ablation_notebooks |
| Weather drift pilot | python -m scripts.build_weather_drift_notebook |
| Paired-style pilot | python -m scripts.build_paired_style_notebook |
| Bảng kết quả B0 cũ | python -m scripts.build_cv_results_notebook |

Generator lịch sử ghi vào **outputs/legacy_notebooks/** (Git bỏ qua), không
thêm notebook vào danh sách bốn thí nghiệm hiện hành. Notebook resume DeepLab
thủ công và bản gốc của mọi notebook cũ có thể khôi phục từ commit **2cd846d**.
Xem [hướng dẫn hiện hành](B2_STYLE_TRAINING.md).
