# Bảng kết quả thực nghiệm Project-CV

[Trang dự án](../README.md) · [Bằng chứng theo đợt](README.md) · [Notebook](../notebooks/README.md)

Các cột mIoU và điểm chọn dùng đơn vị **%**. Ô trống là chưa có số đo xác minh, hoặc chỉ số không áp dụng cho lượt đó. Các số được làm tròn đến hai chữ số, còn độ chính xác gốc nằm trong bằng chứng liên kết. Seed 42 cho các lượt DG trong bảng. Chưa có mIoU từ máy chủ **ACDC test**.

**Hệ quy chiếu cho kết luận chính là SegNeXt-B và SegFormer-B2 trong nhóm DG dựa trên đặc trưng (S0–S5).** Giữ chung trainer, cấu hình nền, số epoch, split, cách chọn checkpoint và cách chấm. Hiện có SegNeXt-B S0–S2. S0 là mốc để đo đóng góp của chiến thuật trên từng backbone. DeepLab là đối chứng tùy chọn cho S0–S3.

Các dòng DG v2, B2 Style, Foundation và lịch sử ghi lại bằng chứng của các phép thử trước. Nếu đưa một backbone hoặc chiến thuật từ những nhóm này vào kết luận chính, cần có lượt đối chứng tương ứng trong hệ quy chiếu chung. ACDC val406 gồm 100 ảnh sương mù, 106 ảnh ban đêm, 100 ảnh mưa và 100 ảnh tuyết. Điểm toàn tập tính từ pixel gộp theo lớp. Nhóm đã xem ACDC validation trong quá trình phát triển. Các mức chênh nhỏ của một seed cần thêm kiểm chứng trước khi kết luận.

- **SemSHADE v3.1 (Ma trận 3×3 khớp tham số `~26.5M–27.4M`, Toàn)** dùng [semshade_trainer.py](../src/training/semshade_trainer.py) và [configs/v3/semshade.yaml](../configs/v3/semshade.yaml). Train đủ **2.975 ảnh Cityscapes**, `40 epoch`, `CE + 0.35 Dice`, `EMA 0.995`, chọn best theo `Cityscapes val500` và đánh giá độc lập `ACDC val406` bằng **Sliding-Window FP32** (`short_edge=768`, không letterbox) + tùy chọn **Multi-Scale Flip TTA (`0h train`)**. Trong từng mô hình, `Baseline`, `SHADE Tuned` và `SemSHADE v3.1` có **chính xác cùng số tham số (`+0` tham số thêm, `0` giáo viên ngoài)**. [Bằng chứng & SHA-256](semshade_v3_seed42/README.md)
- **DG dựa trên đặc trưng (S0–S5)** dùng chung [vòng train](../src/training/train.py). Train Cityscapes 2.975, chọn best theo mIoU Cityscapes val500 và chấm ACDC sau khi khóa best. S0 đã có augmentation và CE + Dice. S4 đổi cách tạo một phần view tăng cường. S5 thêm tín hiệu từ DINOv2 đóng băng trong lúc train. [Kế hoạch S4–S5](../research/SEGNEXT_B2_FOLLOWUPS.md)
- **DG v2 và B2 Style** dùng vòng [train DG v2](../src/training/dg_v2.py). B2 Style thêm nhánh xử lý phong cách vào trainer này trên `main`. Cả hai học 2.380 ảnh, chọn best trên 595 ảnh nội bộ theo 50% mIoU ảnh sạch và 50% trung bình ba biến thể tổng hợp. City val500 ở B2 Style là phép chấm bổ sung. DG-02 dùng lại checkpoint baseline và đổi kích thước suy luận. Gộp dự đoán dùng hai checkpoint đã khóa.
- **Foundation** dùng [vòng train riêng](../src/foundation/train.py) dành cho backbone đóng băng và adapter Rein. Workflow chia cùng 2.380/595 ảnh và dùng cùng công thức điểm best với DG v2. Optimizer có cấu hình riêng và validation chạy mỗi hai epoch. Điểm xác minh hiện là kết quả nội bộ. [Notebook bổ sung Cityscapes val500 và ACDC val406](../notebooks/foundation/eval_foundation_val.ipynb)
- **Lịch sử nội bộ / Checkpoint công bố** dùng Cityscapes monitor188 và ACDC dev402. Các nhánh replay có học ảnh và nhãn ACDC. **B0 thăm dò / B0 có học ACDC** giữ điểm val chính thức của các phép thử cũ, với quyền dùng nhãn ghi ngay trên từng dòng.

| Nhóm thí nghiệm | Mô hình | Chiến thuật | Epoch best | City val500 | City nội bộ | Điểm chọn tổng hợp | ACDC val406 | Sương | Đêm | Mưa | Tuyết | ACDC nội bộ 402 | Nguồn |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SemSHADE v3.1 (SW) | DeepLabV3+ (R50, 26.70M) | Baseline ERM (40e) | 40 | 76,48 |  |  | 33,14 | 54,45 | 13,50 | 39,28 | 36,68 |  | [Bằng chứng](semshade_v3_seed42/README.md) |
| SemSHADE v3.1 (SW) | SegFormer-B2 (27.36M) | Baseline ERM (40e) | 35 | 78,64 |  |  | 48,43 | 65,38 | 24,68 | 54,31 | 50,07 |  | [Bằng chứng](semshade_v3_seed42/README.md) |
| SemSHADE v3.1 (SW) | DINOv2-S + Freq-Rein (26.52M) | Baseline ERM (40e) | 30 | 79,54 |  |  | 62,31 | 74,07 | 41,79 | 64,64 | 67,33 |  | [Bằng chứng](semshade_v3_seed42/README.md) |
| SemSHADE v3.0 (SW) | DINOv2-S + Freq-Rein (26.52M) | SemSHADE v3.0 (quá chuẩn hóa, +0) | 30 | 69,21 |  |  | 53,72 | 67,78 | 34,35 | 53,66 | 58,85 |  | [Bằng chứng](semshade_v3_seed42/README.md) |
| **SemSHADE v3.1 (SW)** | **DINOv2-S + Freq-Rein (26.52M)** | **SemSHADE v3.1 (+0 params)** | **38** | **79,96** |  |  | **64,67** | **76,40** | **43,41** | **66,50** | **68,14** |  | [Bằng chứng](semshade_v3_seed42/README.md) |
| **SemSHADE v3.1 (MS-TTA)** | **DINOv2-S + Freq-Rein (26.52M)** | **SemSHADE v3.1 + MS-Flip TTA (0h train)** | **38** |  |  |  | **66,36** | **78,85** | **44,62** | **68,10** | **69,54** |  | [Bằng chứng](semshade_v3_seed42/README.md) |
| DG dựa trên đặc trưng | SegNeXt-B | S0 · Augmentation + CE–Dice | 18 | 75,98 |  |  | 56,85 | 72,43 | 35,17 | 59,69 | 58,17 |  | [Bằng chứng](dg_research_segnext_b_seed42/s0/verification.json) |
| DG dựa trên đặc trưng | SegNeXt-B | S1 · Căn chỉnh hiệp phương sai | 18 | 75,99 |  |  | 55,61 | 72,29 | 34,51 | 56,26 | 58,09 |  | [Bằng chứng](dg_research_segnext_b_seed42/s1/verification.json) |
| DG dựa trên đặc trưng | SegNeXt-B | S2 · Tương phản theo lớp | 18 | 76,11 |  |  | 57,09 | 71,97 | 35,73 | 59,65 | 58,43 |  | [Bằng chứng](dg_research_segnext_b_seed42/s2/verification.json) |
| DG dựa trên đặc trưng | SegNeXt-B | S3 · Kết hợp S1 + S2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segnext_b/s3.ipynb) |
| DG dựa trên đặc trưng | SegNeXt-B | S4 · Trộn phổ Fourier |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segnext_b/s4.ipynb) |
| DG dựa trên đặc trưng | SegNeXt-B | S5 · Chưng cất DINOv2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segnext_b/s5.ipynb) |
| DG dựa trên đặc trưng | SegFormer-B2 | S0 · Augmentation + CE–Dice |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s0.ipynb) |
| DG dựa trên đặc trưng | SegFormer-B2 | S1 · Căn chỉnh hiệp phương sai |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s1.ipynb) |
| DG dựa trên đặc trưng | SegFormer-B2 | S2 · Tương phản theo lớp |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s2.ipynb) |
| DG dựa trên đặc trưng | SegFormer-B2 | S3 · Kết hợp S1 + S2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s3.ipynb) |
| DG dựa trên đặc trưng | SegFormer-B2 | S4 · Trộn phổ Fourier |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s4.ipynb) |
| DG dựa trên đặc trưng | SegFormer-B2 | S5 · Chưng cất DINOv2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/segformer_b2/s5.ipynb) |
| DG tùy chọn | DeepLabV3+ (R50) | S0 · Augmentation + CE–Dice |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s0.ipynb) |
| DG tùy chọn | DeepLabV3+ (R50) | S1 · Căn chỉnh hiệp phương sai |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s1.ipynb) |
| DG tùy chọn | DeepLabV3+ (R50) | S2 · Tương phản theo lớp |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s2.ipynb) |
| DG tùy chọn | DeepLabV3+ (R50) | S3 · Kết hợp S1 + S2 |  |  |  |  |  |  |  |  |  |  | [Notebook](../notebooks/dg_research/deeplabv3plus_resnet50/s3.ipynb) |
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
