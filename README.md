# Project-CV · Phân đoạn cảnh giao thông trong thời tiết xấu

![Project-CV](docs/assets/project_banner.svg)

Project nhận một ảnh đường phố và dự đoán một trong 19 lớp cho từng pixel, ví dụ mặt đường, người đi bộ và xe. Trong hướng **Domain Generalization (DG)**, mô hình học từ Cityscapes, còn ACDC là nơi đo khả năng xử lý đêm, sương mù, mưa và tuyết sau khi đã chốt checkpoint.

**[Mở bảng kết quả chung](results/COMPARISON.md)** · [Bằng chứng theo đợt](results/README.md) · [Chọn notebook Kaggle](notebooks/README.md)

**Hai hướng nghiên cứu chính của nhóm (cùng `Cityscapes train 2.975 ảnh` → `Cityscapes val500` → `ACDC val406`, 0 rò rỉ nhãn đích):**
1. **[SemSHADE v3.1 — Ma trận 3×3 khớp tham số (~26.5M–27.4M)](notebooks/semshade_v3/README.md)** *(Toàn, 40 epoch, Sliding-Window FP32)*: so sánh công bằng 3 thế hệ kiến trúc cùng cỡ (`DeepLabV3+ R50 26.70M`, `SegFormer-B2 27.36M`, `DINOv2-S/14 + Freq-Rein 26.52M`) với chiến lược đề xuất **SemSHADE v3.1** (`+0` tham số thêm lúc test). Hiện đạt kết quả cao nhất toàn dự án: **`64.67%` ACDC val406** (`+2.37 pp`, 95% CI `[+1.24, +3.26]` so với baseline cùng tham số) và **`66.36%`** với Multi-Scale Flip TTA (`0h train`). [Xem bằng chứng chi tiết](results/semshade_v3_seed42/README.md) · [Bản Word tóm tắt cho nhóm](docs/Huong_dan_SemSHADE_v31_Gui_Nhom.docx)
2. **[DG dựa trên đặc trưng (S0–S5)](notebooks/dg_research/README.md)** *(Khang, 20 epoch, whole-image `512×1024`)*: khảo sát căn chỉnh hiệp phương sai (S1), tương phản theo lớp (S2), trộn phổ Fourier (S4) và chưng cất DINOv2 (S5) trên `SegNeXt-B` (`~27.6M`) và `SegFormer-B2`. [Kết quả SegNeXt-B](results/dg_research_segnext_b_seed42/README.md)

## Thành viên mới bắt đầu từ đâu?

1. **Xem chất lượng thực tế.** Mở [Bảng kết quả chung](results/COMPARISON.md) để xem toàn bộ chỉ số Cityscapes val500 và ACDC val406 của cả nhóm kèm đường dẫn xác minh SHA-256.
2. **Tìm đúng kiến trúc.** Mở [danh mục model](src/models/README.md) để tìm `DINOv2-S/14 + Freq-Rein` (`src/models/dinov2_peft.py`), `SegFormer-B2`, `SegNeXt-B`, `DeepLabV3+–ResNet50`.
3. **Đọc luồng dùng chung.** Xem [hướng dẫn SemSHADE v3.1](docs/SEMSHADE_V3_GUIDE.md), [đường đi của ảnh và mask](docs/READING_GUIDE.md) và [quy ước dữ liệu](docs/DATA_CONTRACT.md).
4. **Tiếp tục chạy GPU.** Dùng [ma trận SemSHADE v3.1](notebooks/semshade_v3/README.md) (ưu tiên `05`, `09`, `03`) hoặc [ma trận DG dựa trên đặc trưng](notebooks/dg_research/README.md).

## Những lượt đã có kết quả

| Nhóm | Bằng chứng |
| --- | --- |
| **SemSHADE v3.1 (26.5M–27.4M)** | Đã xác minh `r50_baseline` (`33.14%`), `b2_baseline` (`48.43%`), `dinov2s_baseline` (`62.31%`), ablation `v3.0` (`53.72%`), và **`dinov2s_semshade v3.1` (`64.67%` / MS-TTA `66.36%`)** kèm 95% Bootstrap CI. [Bằng chứng & SHA-256](results/semshade_v3_seed42/README.md) · [9 Notebook tự chứa](notebooks/semshade_v3/README.md) |
| SegNeXt-B (S0–S2) | Đủ S0 (`56.85%`), S1 (`55.61%`) và S2 (`57.09%`) trên Cityscapes val500 và ACDC val406. [Kết quả và đường học](results/dg_research_segnext_b_seed42/README.md) |
| SegFormer-B2 (v2 / Style) | Có số liệu từ DG v2, các phép thử DG-02/04/05/09, đối chứng phong cách (`51.13%`) và gộp dự đoán (`51.31%`). [Danh mục kết quả](results/README.md) |
| Foundation (nhánh thử nghiệm 2.380 ảnh) | DINOv2-B/14 đã có hai lượt trên Cityscapes validation nội bộ (`2.380 ảnh / 20e`); các ô ACDC và CLIP đang trống. [Notebook Foundation](notebooks/foundation/) · [Bằng chứng](results/foundation_dinov2_seed42/README.md) |
| Kết quả lưu trữ | Số liệu theo các cấu hình cũ, checkpoint công bố và các lượt từng dùng nhãn ACDC. [Bản ghi lịch sử](results/legacy/README.md) |

## Cấu trúc repo

| Thư mục | Nội dung |
| --- | --- |
| [configs/](configs/README.md) | Recipe, tiền xử lý, loss và tham số chiến thuật |
| [src/models/](src/models/README.md) | Mỗi kiến trúc một file và registry chung |
| [src/data/](src/data/README.md) | Dataset, chuẩn hóa nhãn, ghép ảnh–mask và augmentation |
| [src/training/](src/training/README.md) | Trainer, loss, optimizer, checkpoint và resume |
| [src/experiments/](src/experiments/) | Ghép cấu hình và kiểm điều kiện dữ liệu theo từng đợt |
| [src/evaluation/](src/evaluation/README.md) | Đo mIoU, chỉ số từng lớp và xuất báo cáo |
| [scripts/](scripts/README.md) · [notebooks/](notebooks/README.md) | Lệnh chạy, tạo notebook và giao diện Kaggle |
| [results/](results/README.md) · [research/](research/README.md) | Biên bản, số liệu, kế hoạch và tài liệu tham khảo |
| [web/](web/README.md) · [tests/](tests/) | Demo Node.js + Python inference và kiểm thử |

Dữ liệu gốc, weights, optimizer và ZIP huấn luyện nằm ngoài phần Git theo dõi. Khi chia sẻ kết quả, xem [quy ước lưu bằng chứng](results/README.md) và [hướng dẫn đóng góp](docs/CONTRIBUTING.md).

## Chạy lại

**Kaggle.** Sau khi pull `main`, chạy `python -m scripts.build_gpu_notebooks` từ gốc repo để sinh các notebook và code ZIP. Chọn hướng, input và lượt còn thiếu tại [mục lục GPU](notebooks/README.md).

**Demo local.** Chạy `npm start` sau khi chuẩn bị Python và weights theo [hướng dẫn demo](web/README.md). Demo dùng checkpoint B2 lịch sử trên CPU.

**Kiểm thử.** Dùng Python 3.11+ với bản PyTorch phù hợp môi trường, cài [requirements.txt](requirements.txt) rồi chạy `python -m pytest -q`. Kiểm thử giao diện dùng `npm test`.
