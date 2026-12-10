# Bảng kết quả thực nghiệm Project-CV

[Trang dự án](../README.md) · [Bằng chứng theo đợt](README.md) · [Notebook](../notebooks/README.md)

Các cột mIoU và điểm chọn dùng đơn vị **%**. Ô trống là chưa có số đo xác minh, hoặc chỉ số không áp dụng cho lượt đó. Các số được làm tròn đến hai chữ số, còn độ chính xác gốc nằm trong bằng chứng liên kết. Seed 42 cho các lượt DG trong bảng. Chưa có mIoU từ máy chủ **ACDC test**.

**Hệ quy chiếu cho kết luận chính là nhóm DG nghiên cứu (S0–S3).** Giữ chung trainer, cấu hình nền, số epoch, split, cách chọn checkpoint và cách chấm. So sánh các backbone ở cùng một chiến thuật. Đo đóng góp của chiến thuật bằng cách so với S0 trên chính backbone đó. Hiện có SegNeXt-B S0–S2, các ô còn lại trong ma trận chờ số đo cùng quy trình.

Các dòng DG v1, DG v2, B2 Style, Foundation và lịch sử ghi lại bằng chứng của các phép thử trước. Nếu đưa một backbone hoặc chiến thuật từ những nhóm này vào kết luận chính, cần có lượt đối chứng tương ứng trong hệ quy chiếu S0–S3. ACDC val406 gồm 100 ảnh sương mù, 106 ảnh ban đêm, 100 ảnh mưa và 100 ảnh tuyết. Điểm toàn tập tính từ pixel gộp theo lớp. Nhóm đã xem ACDC validation trong quá trình phát triển. Các mức chênh nhỏ của một seed cần thêm kiểm chứng trước khi kết luận.

- **DG nghiên cứu (S0–S3)** dùng chung [vòng train](../src/training/train.py) và [cấu hình chiến thuật](../configs/dg/research.yaml) cho SegNeXt-B, B2 và DeepLab. Train Cityscapes 2.975, chọn best theo mIoU Cityscapes val500 và chấm ACDC sau khi khóa best. S0 đã có augmentation và CE + Dice. **DG v1** và **B0 K1/K2** cũng gọi `train.py` với phiên bản và recipe riêng, nên cùng số ảnh chưa đủ để ghép thành một bộ đối chứng.
- **DG v2 và B2 Style** dùng vòng [train DG v2](../src/training/dg_v2.py). B2 Style thêm nhánh xử lý phong cách vào trainer này trên `main`. Cả hai học 2.380 ảnh, chọn best trên 595 ảnh nội bộ theo 50% mIoU ảnh sạch và 50% trung bình ba biến thể tổng hợp. City val500 ở B2 Style là phép chấm bổ sung. DG-02 dùng lại checkpoint baseline và đổi kích thước suy luận. Gộp dự đoán dùng hai checkpoint đã khóa.
- **Foundation** dùng [vòng train riêng trên nhánh Quỳnh](https://github.com/MinhToan1001/adverse-weather-segmentation/blob/deeed5167b9a878fa9e4aa839d9a5d0e5480d9d1/src/foundation/train.py) dành cho backbone đóng băng và adapter Rein. Workflow chia cùng 2.380/595 ảnh và dùng cùng công thức điểm best với DG v2. Optimizer có cấu hình riêng và validation chạy mỗi hai epoch. Điểm Foundation hiện là kết quả nội bộ.
- **Lịch sử nội bộ / Checkpoint công bố** dùng Cityscapes monitor188 và ACDC dev402. Các nhánh replay có học ảnh và nhãn ACDC. **B0 thăm dò / B0 có học ACDC** giữ điểm val chính thức của các phép thử cũ, với quyền dùng nhãn ghi ngay trên từng dòng.

| Nhóm thí nghiệm | Mô hình | Chiến thuật | Epoch best | City val500 | City nội bộ | Điểm chọn tổng hợp | ACDC val406 | Sương | Đêm | Mưa | Tuyết | ACDC nội bộ 402 | Nguồn |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DG nghiên cứu | SegNeXt-B | S0 · Augmentation + CE–Dice | 18 | 75,98 |  |  | 56,85 | 72,43 | 35,17 | 59,69 | 58,17 |  | [Bằng chứng](dg_research_segnext_b_seed42/s0/verification.json) |
| DG nghiên cứu | SegNeXt-B | S1 · Căn chỉnh hiệp phương sai | 18 | 75,99 |  |  | 55,61 | 72,29 | 34,51 | 56,26 | 58,09 |  | [Bằng chứng](dg_research_segnext_b_seed42/s1/verification.json) |
| DG nghiên cứu | SegNeXt-B | S2 · Tương phản theo lớp | 18 | 76,11 |  |  | 57,09 | 71,97 | 35,73 | 59,65 | 58,43 |  | [Bằng chứng](dg_research_segnext_b_seed42/s2/verification.json) |
| DG nghiên cứu | SegNeXt-B | S3 · Kết hợp S1 + S2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segnext_b/s3.ipynb) |
| DG nghiên cứu | SegFormer-B2 | S0 · Augmentation + CE–Dice |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s0.ipynb) |
| DG nghiên cứu | SegFormer-B2 | S1 · Căn chỉnh hiệp phương sai |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s1.ipynb) |
| DG nghiên cứu | SegFormer-B2 | S2 · Tương phản theo lớp |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s2.ipynb) |
| DG nghiên cứu | SegFormer-B2 | S3 · Kết hợp S1 + S2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s3.ipynb) |
| DG nghiên cứu | DeepLabV3+ (R50) | S0 · Augmentation + CE–Dice |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s0.ipynb) |
| DG nghiên cứu | DeepLabV3+ (R50) | S1 · Căn chỉnh hiệp phương sai |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s1.ipynb) |
| DG nghiên cứu | DeepLabV3+ (R50) | S2 · Tương phản theo lớp |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s2.ipynb) |
| DG nghiên cứu | DeepLabV3+ (R50) | S3 · Kết hợp S1 + S2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s3.ipynb) |
| DG v2 | SegFormer-B2 | baseline | 18 |  | 74,05 | 70,57 | 50,86 | 67,18 | 27,10 | 55,62 | 51,64 |  | [Train](dg_v2_seed42/summary.csv) · [ACDC](dg_v2_acdc_seed42/summary.csv) |
| DG v2 | SegFormer-B2 | class_weights | 20 |  | 73,71 | 70,23 | 50,42 | 67,43 | 27,08 | 52,99 | 51,34 |  | [Train](dg_v2_seed42/summary.csv) · [ACDC](dg_v2_acdc_seed42/summary.csv) |
| DG v2 | SegFormer-B2 | weather_aug | 18 |  | 73,99 | 70,93 | 49,51 | 66,47 | 26,57 | 54,56 | 49,71 |  | [Train](dg_v2_seed42/summary.csv) · [ACDC](dg_v2_acdc_seed42/summary.csv) |
| DG v2 | SegFormer-B2 | weather_aug_class_weights | 20 |  | 73,68 | 70,58 | 49,68 | 66,12 | 27,35 | 53,06 | 50,32 |  | [Train](dg_v2_seed42/summary.csv) · [ACDC](dg_v2_acdc_seed42/summary.csv) |
| B2 Style | SegFormer-B2 | paired_delta | 18 | 72,86 | 73,95 | 70,18 | 51,13 | 66,16 | 27,33 | 56,65 | 51,76 |  | [Bằng chứng](b2_style_seed42/README.md) |
| B2 Style | SegFormer-B2 | shuffled_delta | 18 | 72,89 | 73,84 | 70,27 | 50,96 | 66,41 | 27,27 | 56,47 | 51,48 |  | [Bằng chứng](b2_style_seed42/README.md) |
| B2 Style | SegFormer-B2 | absolute_weather | 18 | 72,91 | 73,90 | 70,12 | 50,87 | 66,07 | 26,83 | 56,52 | 51,78 |  | [Bằng chứng](b2_style_seed42/README.md) |
| B2 Style | SegFormer-B2 | SHADE |  |  |  |  |  |  |  |  |  |  | [Thiết kế](b2_style_seed42/strategy_design.csv) |
| DG v2 | SegFormer-B2 | DG-02 · Baseline chấm ở 768×1536 | 18 |  | 74,92 |  | 48,46 | 63,83 | 23,61 | 54,29 | 50,25 |  | [Độ phân giải](dg02_resolution_seed42/miou.csv) |
| DG v2 | SegFormer-B2 | DG-04 · Ngân hàng phong cách | 18 |  | 74,16 | 70,32 | 51,10 | 66,97 | 27,57 | 55,99 | 51,86 |  | [Train](dg04_style_bank_seed42/verification.json) · [ACDC](dg04_acdc_seed42/summary.csv) |
| DG v2 | SegFormer-B2 | DG-05 · Crop theo lớp | 18 |  | 73,95 | 70,29 | 50,55 | 66,91 | 26,51 | 54,39 | 51,51 |  | [Train](dg05_targeted_crop_seed42/verification.json) · [ACDC](dg05_acdc_seed42/summary.csv) |
| DG v2 | SegFormer-B2 | DG-09 · CE + Dice | 18 |  | 74,57 | 70,95 | 50,69 | 67,31 | 27,33 | 55,80 | 52,22 |  | [Train](dg09_ce_dice_seed42/verification.json) · [ACDC](dg09_acdc_seed42/summary.csv) |
| Gộp dự đoán | SegFormer-B2 | Paired Delta + DG-09 (50/50) |  |  |  |  | 51,31 | 67,40 | 27,74 | 56,76 | 52,37 |  | [ACDC](b2_ensemble_acdc_seed42/README.md) |
| Foundation | DINOv2 ViT-B/14 | Head, đóng băng backbone | 20 |  | 76,94 | 74,57 |  |  |  |  |  |  | [Bằng chứng](foundation_dinov2_seed42/README.md) |
| Foundation | DINOv2 ViT-B/14 | Rein + head | 20 |  | 78,00 | 75,81 |  |  |  |  |  |  | [Bằng chứng](foundation_dinov2_seed42/README.md) |
| Foundation | CLIP ViT-B/16 | Rein + head |  |  |  |  |  |  |  |  |  |  | [Thiết kế](foundation_dinov2_seed42/README.md) |
| Foundation | CLIP ViT-B/16 | Rein + style từ văn bản |  |  |  |  |  |  |  |  |  |  | [Thiết kế](foundation_dinov2_seed42/README.md) |
| DG v1 | SegFormer-B2 | baseline | 18 | 73,98 |  |  | 49,02 | 66,23 | 26,45 | 53,16 | 49,41 |  | [Bằng chứng](dg_evaluation_seed42/README.md) |
| DG v1 | SegFormer-B2 | aug | 18 | 74,37 |  |  | 52,47 | 68,06 | 28,75 | 54,60 | 54,85 |  | [Bằng chứng](dg_evaluation_seed42/README.md) |
| DG v1 | SegFormer-B2 | consistency | 18 | 74,44 |  |  | 52,46 | 68,29 | 28,74 | 54,39 | 54,71 |  | [Bằng chứng](dg_evaluation_seed42/README.md) |
| DG v1 | DeepLabV3+ (R50) | baseline | 20 | 71,82 |  |  | 34,26 | 54,95 | 15,80 | 40,50 | 40,13 |  | [Bằng chứng](dg_evaluation_seed42/README.md) |
| DG v1 | DeepLabV3+ (R50) | aug | 20 | 72,08 |  |  | 40,35 | 57,28 | 22,33 | 43,76 | 44,57 |  | [Bằng chứng](dg_evaluation_seed42/README.md) |
| DG v1 | DeepLabV3+ (R50) | consistency | 20 | 71,58 |  |  | 42,20 | 57,01 | 23,47 | 43,08 | 45,61 |  | [Bằng chứng](dg_evaluation_seed42/README.md) |
| B0 K1/K2 | SegFormer-B0 | Baseline |  | 64,73 |  |  | 38,25 | 54,31 | 16,33 | 41,33 | 41,20 |  | [Bằng chứng](cv_comparison_seed42/README.md) |
| B0 K1/K2 | SegFormer-B0 | K1 |  | 61,18 |  |  | 37,92 | 53,53 | 16,01 | 41,44 | 39,25 |  | [Bằng chứng](cv_comparison_seed42/README.md) |
| B0 K1/K2 | SegFormer-B0 | K1 + FiLM |  | 61,27 |  |  | 37,82 | 53,58 | 15,64 | 41,56 | 39,24 |  | [Bằng chứng](cv_comparison_seed42/README.md) |
| B0 K1/K2 | SegFormer-B0 | K1 + FiLM + loss điều kiện |  | 60,68 |  |  | 37,13 | 52,69 | 14,65 | 40,94 | 39,26 |  | [Bằng chứng](cv_comparison_seed42/README.md) |
| Lịch sử nội bộ | SegFormer-B0 | Checkpoint nguồn · trước replay | 19 |  | 65,13 |  |  |  |  |  |  | 37,84 | [Bằng chứng](segformer_b0_seed42/verification.json) |
| Lịch sử nội bộ | SegFormer-B0 | Replay với nhãn ACDC | 20 |  | 65,16 |  |  |  |  |  |  | 51,65 | [Bằng chứng](segformer_b0_seed42/verification.json) |
| Lịch sử nội bộ | SegFormer-B2 | Checkpoint nguồn · trước replay | 18 |  | 74,74 |  |  |  |  |  |  | 48,44 | [Bằng chứng](segformer_b2_seed42/verification.json) |
| Lịch sử nội bộ | SegFormer-B2 | Replay với nhãn ACDC | 20 |  | 74,53 |  |  |  |  |  |  | 63,02 | [Bằng chứng](segformer_b2_seed42/verification.json) |
| B0 thăm dò | SegFormer-B0 | Baseline nguồn |  | 65,09 |  |  | 37,24 | 55,40 | 15,27 | 40,59 | 36,67 |  | [Bằng chứng](legacy/b0_acdc_replay_comparison.csv) |
| B0 có học ACDC | SegFormer-B0 | Fine-tune với nhãn ACDC |  | 61,84 |  |  | 46,11 | 59,58 | 27,12 | 46,58 | 46,75 |  | [Bằng chứng](legacy/b0_acdc_replay_comparison.csv) |
| B0 có học ACDC | SegFormer-B0 | Replay với nhãn ACDC |  | 64,18 |  |  | 46,03 | 59,81 | 28,50 | 45,55 | 46,72 |  | [Bằng chứng](legacy/b0_acdc_replay_comparison.csv) |
| B0 thăm dò | SegFormer-B0 | Gamma darkening |  |  |  |  | 38,25 | 57,68 | 16,28 | 40,46 | 37,50 |  | [Bằng chứng](legacy/b0_head_lr10_comparison.csv) |
| B0 thăm dò | SegFormer-B0 | Head LR ×10 · nguồn |  | 67,02 |  |  | 38,46 | 56,34 | 16,03 | 43,24 | 40,20 |  | [Bằng chứng](legacy/b0_master_suite_official.csv) |
| B0 có học ACDC | SegFormer-B0 | Replay A có nhãn ACDC |  | 65,38 |  |  | 44,60 | 60,71 | 26,36 | 47,46 | 44,77 |  | [Bằng chứng](legacy/b0_master_suite_official.csv) |
| B0 có học ACDC | SegFormer-B0 | Replay B + BN eval, có nhãn ACDC |  | 66,25 |  |  | 49,40 | 63,51 | 30,99 | 51,97 | 50,01 |  | [Bằng chứng](legacy/b0_master_suite_official.csv) |
| Checkpoint công bố | SegFormer-B0 | Suy luận với weights có sẵn |  |  | 77,57 |  |  |  |  |  |  | 43,48 | [Bằng chứng](legacy/public_checkpoint_verification.json) |
| Checkpoint công bố | SegFormer-B2 | Suy luận với weights có sẵn |  |  | 84,49 |  |  |  |  |  |  | 51,82 | [Bằng chứng](legacy/public_checkpoint_verification.json) |
| Checkpoint công bố | Mask2Former (Swin-Tiny) | Suy luận với weights có sẵn |  |  | 87,26 |  |  |  |  |  |  | 49,55 | [Bằng chứng](legacy/public_checkpoint_verification.json) |
