# Project-CV · Phân đoạn cảnh giao thông trong thời tiết xấu

![Project-CV](docs/assets/project_banner.svg)

Project nhận một ảnh đường phố và dự đoán một trong 19 lớp cho từng pixel, ví dụ mặt đường, người đi bộ và xe. Trong hướng **Domain Generalization (DG)**, mô hình học từ Cityscapes, còn ACDC là nơi đo khả năng xử lý đêm, sương mù, mưa và tuyết sau khi đã chốt checkpoint.

**[Mở bảng kết quả chung](results/COMPARISON.md)** · [Bằng chứng theo đợt](results/README.md) · [Chọn notebook Kaggle](notebooks/README.md)

**So sánh chính của báo cáo** thuộc hướng [DG dựa trên đặc trưng](notebooks/dg_research/README.md). Hai backbone kiểm chứng là SegNeXt-B và SegFormer-B2. Các lượt S0–S3 dùng chung trainer, Cityscapes train 2.975 ảnh, Cityscapes val500 để chọn best và ACDC val406 để chấm. S0 là đối chứng để đo đóng góp của S1, S2 và S3. DeepLab là đối chứng tùy chọn. DG v1 giữ dưới dạng kết quả và công cụ tái lập lịch sử.

## Thành viên mới bắt đầu từ đâu?

1. **Xem chất lượng thực tế.** Bảng kết quả ghi riêng Cityscapes val500, validation nội bộ và ACDC val406. Mỗi dòng có nguồn để truy về log, cấu hình hoặc biên bản kiểm chứng.
2. **Tìm đúng kiến trúc.** Mở [danh mục model](src/models/README.md) để tìm file SegFormer-B2, SegNeXt-B, DeepLabV3+–ResNet50 và các backbone trên nhánh thành viên.
3. **Đọc luồng dùng chung.** Xem [đường đi của ảnh và mask](docs/READING_GUIDE.md) rồi đọc [quy ước dữ liệu](docs/DATA_CONTRACT.md). Tiền xử lý, loss, tối ưu, checkpoint và chỉ số nằm ngoài file kiến trúc.
4. **Tiếp tục chạy GPU.** Dùng [ma trận notebook](notebooks/dg_research/README.md) để chọn đúng model và chiến thuật. Mỗi notebook chạy một lượt, lưu checkpoint và chấm ACDC bằng checkpoint đã chọn.

## Những lượt đã có kết quả

| Nhóm | Bằng chứng |
| --- | --- |
| SegNeXt-B | Đủ S0, S1 và S2 trên Cityscapes val500 và ACDC val406. [Kết quả và đường học](results/dg_research_segnext_b_seed42/README.md) |
| SegFormer-B2 | DG v1, DG v2, các phép thử DG-02/04/05/09, đối chứng phong cách và gộp dự đoán. [Danh mục kết quả](results/README.md) |
| DeepLabV3+–ResNet50 | Đủ baseline, augmentation và consistency trên cả hai tập validation của DG v1. [Kết quả DG v1](results/dg_evaluation_seed42/README.md) |
| DINOv2 và CLIP | DINOv2 đã có hai lượt trên Cityscapes validation nội bộ. Các ô ACDC và hai lượt CLIP đang trống. [Notebook Foundation](notebooks/foundation/) · [Bằng chứng](results/foundation_dinov2_seed42/README.md) |
| Kết quả lưu trữ | SegFormer-B0, checkpoint Mask2Former đã công bố và các lượt từng dùng nhãn ACDC. [Bản ghi lịch sử](results/legacy/README.md) |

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
