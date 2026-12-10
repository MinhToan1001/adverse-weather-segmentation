# Số liệu lưu trữ · các lượt trước DG

Các phép đo lịch sử có quyền truy cập dữ liệu và điều kiện kiểm thử riêng. Một số tệp được trích từ bản lưu local `outputs/local-archive-2026-11-16-research/results`. Xem hệ quy chiếu hiện hành ở [bảng chung](../COMPARISON.md).

- [DG v1 · Sáu lượt B2 và DeepLab](../dg_evaluation_seed42/README.md) dùng baseline CE và các nhánh augmentation/consistency riêng. Ma trận hiện hành dùng CE + Dice và cùng augmentation từ S0, nên số liệu DG v1 được giữ tại đây. [Điểm gốc](../dg_evaluation_seed42/summary.csv) · [Đường học B2](../dg_segformer_b2_seed42/README.md) · [Đường học DeepLab](../dg_deeplabv3plus_resnet50_seed42/README.md) · [Cách tái lập notebook](../../docs/LEGACY_NOTEBOOKS.md)

- [So sánh B0 baseline, ACDC-only và replay](b0_acdc_replay_comparison.csv) dùng kết quả trên Cityscapes val500 và ACDC val406. Hai biến thể sau có học nhãn ACDC.
- [So sánh Head LR ×10 với Gamma và B0](b0_head_lr10_comparison.csv) và [Master Suite B0](b0_master_suite_official.csv) giữ các lượt thăm dò đã chấm. [Kiểm chứng Master Suite](b0_master_suite_verification.json)
- [Kiểm thử checkpoint công bố B0, B2 và Mask2Former](public_checkpoint_internal.csv) chỉ gồm Cityscapes monitor188 và ACDC dev402. [Kiểm chứng](public_checkpoint_verification.json)
- [Các lượt B0 K1/K2](../cv_comparison_seed42/README.md), [B0 replay nội bộ](../segformer_b0_seed42/README.md) và [B2 replay nội bộ](../segformer_b2_seed42/README.md) có biên bản riêng.
