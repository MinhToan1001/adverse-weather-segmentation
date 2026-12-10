# Số liệu lưu trữ · các lượt trước DG

Các tệp này được trích từ bản lưu local `outputs/local-archive-2026-11-16-research/results`. Các phép đo có quyền truy cập dữ liệu và điều kiện kiểm thử riêng, đã ghi cạnh từng lượt ở [bảng chung](../COMPARISON.md).

- [So sánh B0 baseline, ACDC-only và replay](b0_acdc_replay_comparison.csv) dùng kết quả trên Cityscapes val500 và ACDC val406. Hai biến thể sau có học nhãn ACDC.
- [So sánh Head LR ×10 với Gamma và B0](b0_head_lr10_comparison.csv) và [Master Suite B0](b0_master_suite_official.csv) giữ các lượt thăm dò đã chấm. [Kiểm chứng Master Suite](b0_master_suite_verification.json)
- [Kiểm thử checkpoint công bố B0, B2 và Mask2Former](public_checkpoint_internal.csv) chỉ gồm Cityscapes monitor188 và ACDC dev402. [Kiểm chứng](public_checkpoint_verification.json)
- [Các lượt B0 K1/K2](../cv_comparison_seed42/README.md), [B0 replay nội bộ](../segformer_b0_seed42/README.md) và [B2 replay nội bộ](../segformer_b2_seed42/README.md) có biên bản riêng.
