# Nghiên cứu DG trên GPU · 3 mô hình × 4 chiến thuật

Mỗi ô là một notebook độc lập với **20 epoch và seed 42**. Tổng cộng có 12 lượt và 240 epoch. Bạn có thể chạy từng ô vào những phiên GPU khác nhau.

[Bảng kết quả thực nghiệm](../../results/COMPARISON.md) · [Bằng chứng SegNeXt-B S0–S2](../../results/dg_research_segnext_b_seed42/README.md)

| Mô hình | S0 · Đối chứng | S1 · Căn chỉnh hiệp phương sai | S2 · Tương phản theo lớp | S3 · Kết hợp |
| --- | --- | --- | --- | --- |
| SegFormer-B2 | [S0](segformer_b2/s0.ipynb) | [S1](segformer_b2/s1.ipynb) | [S2](segformer_b2/s2.ipynb) | [S3](segformer_b2/s3.ipynb) |
| DeepLabV3+–ResNet50 | [S0](deeplabv3plus_resnet50/s0.ipynb) | [S1](deeplabv3plus_resnet50/s1.ipynb) | [S2](deeplabv3plus_resnet50/s2.ipynb) | [S3](deeplabv3plus_resnet50/s3.ipynb) |
| SegNeXt-B | [S0](segnext_b/s0.ipynb) | [S1](segnext_b/s1.ipynb) | [S2](segnext_b/s2.ipynb) | [S3](segnext_b/s3.ipynb) |

## Chạy trên Kaggle

1. Tạo notebook Kaggle và import đúng ô muốn chạy. Bật **GPU** và **Internet** để cài thư viện và tải encoder ImageNet. Mỗi lượt dùng một GPU.
2. Gắn **Cityscapes**, **ACDC** và **`project-code-dg-research-acdc.zip`**. Cityscapes cần `leftImg8bit/{train,val}` và `gtFine/{train,val}`. ACDC cần thư mục chứa `rgb_anon_trainvaltest/` và `gt_trainval/`.
3. Giữ `CODE_INPUT = None`, `CITYSCAPES_ROOT = None` và `ACDC_ROOT = None` nếu mỗi loại chỉ có một input hợp lệ. Nếu tìm thấy nhiều bản, dùng **Copy path** ở thanh Input. Lượt train mới giữ `RESUME_INPUT = None`.
4. Chọn **Save Version → Save & Run All**. Lượt hoàn tất sẽ có ZIP huấn luyện `dg_research_<model>_<strategy>_seed42.zip` và ZIP chỉ số `dg_research_<model>_<strategy>_seed42_acdc_val.zip`.

## Đánh giá SegNeXt-B S0 đã train xong

Import [notebook chấm ACDC SegNeXt-B S0](eval_segnext_b_s0_acdc.ipynb) và gắn ZIP code mới, ACDC cùng kết quả SegNeXt-B S0. Notebook kiểm tra niêm phong và mã băm checkpoint ở `run/best`, rồi chấm GPU. Để `RESULT_INPUT = None` để tự tìm một kết quả phù hợp hoặc điền đường dẫn ZIP hay thư mục kết quả. ZIP đánh giá có mIoU gộp, mIoU theo thời tiết, IoU từng lớp và ảnh minh họa. Giữ output riêng tư vì có ảnh ACDC.

## Tiếp tục sau khi ngắt phiên

- Trainer lưu `run/last` sau mỗi epoch hoàn tất, gồm optimizer, scheduler, AMP scaler và trạng thái ngẫu nhiên. `run/best` là checkpoint có mIoU Cityscapes val cao nhất.
- Notebook đóng ZIP sau mỗi epoch và chủ động dừng giữa các epoch nếu thời gian phiên còn ít. Mặc định mỗi phiên lên lịch trong 9,5 giờ. Lượt tiếp tục vẫn học theo lịch 20 epoch ban đầu. Nếu GPU bị tắt giữa epoch, epoch đang chạy sẽ được lặp từ lần lưu gần nhất.
- Mở phiên mới, gắn cùng Cityscapes, ACDC, ZIP code đã dùng để bắt đầu và ZIP kết quả của **đúng notebook**. Đặt `RESUME_INPUT` về ZIP hoặc thư mục output đã giải nén. Trainer kiểm hash của snapshot mã nguồn, cấu hình và manifest khi tiếp tục.
- Lượt hoàn tất báo `training_complete`, có 20 dòng trong `run/history.jsonl`, biểu đồ ở `run/report/` và biên bản `frozen_candidate.json` để dùng cho bước đánh giá.

## Công thức chung

Train toàn bộ **2.975 ảnh Cityscapes**, bao gồm ảnh lẻ cuối epoch, và chấm trên **500 ảnh Cityscapes val**. Khung ảnh 512 × 1024, nhãn 19 lớp, ignore 255, batch 2, tích lũy gradient 4 và AMP FP16. Encoder khởi tạo từ ImageNet và đầu phân đoạn được khởi tạo mới. Cả bốn lượt dùng cùng xác suất ghép cặp augmentation và cùng CE + Dice trên từng phiên bản ảnh. Hai loss bổ sung có trọng số cố định, tăng dần trong bốn epoch đầu. [Cấu hình DG](../../configs/dg/research.yaml) · [Cấu hình tối ưu](../../configs/recipes/source_20epoch.yaml)

S1 dùng một tầng sớm của encoder. S2 lấy đặc trưng trước bộ phân loại của decoder. Tham chiếu từ ảnh gốc được tách gradient ở hai loss phụ để giảm bộ nhớ, đồng thời nhánh ảnh gốc vẫn học CE + Dice. Cả hai cơ chế chỉ tham gia khi train. Khi triển khai, một checkpoint nhận một ảnh RGB. ACDC được dành cho lượt đánh giá sau khi khóa checkpoint.

## Tạo lại notebook và ZIP nguồn từ repo

```powershell
python -m scripts.build_dg_research_notebooks
```

Lệnh sinh notebook và `outputs/kaggle/dg_research/project-code-dg-research-acdc.zip` cho lượt mới. Nếu cần đóng gói lại một lượt cũ để resume, giữ bản code dùng lúc bắt đầu. Có thể truyền bản ZIP code-only gốc qua `--training-code <file.zip>` để ghép với evaluator hiện hành. Lưu ZIP code cùng output của mỗi lượt.
