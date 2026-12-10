# DG dựa trên đặc trưng · Notebook GPU

SegNeXt-B và SegFormer-B2 là hai backbone kiểm chứng. Mỗi lượt chạy độc lập **20 epoch, seed 42**. S0 là đối chứng cho S1–S5. Hiện có kết quả SegNeXt-B S0–S2. Các lượt còn lại có thể chạy song song nếu GPU cho phép.

[Bảng kết quả thực nghiệm](../../results/COMPARISON.md) · [Bằng chứng SegNeXt-B S0–S2](../../results/dg_research_segnext_b_seed42/README.md)

| Mô hình | S0 · Đối chứng | S1 · Căn chỉnh hiệp phương sai | S2 · Tương phản theo lớp | S3 · Kết hợp | S4 · Fourier | S5 · DINOv2 |
| --- | --- | --- | --- | --- | --- | --- |
| SegFormer-B2 | [S0](segformer_b2/s0.ipynb) | [S1](segformer_b2/s1.ipynb) | [S2](segformer_b2/s2.ipynb) | [S3](segformer_b2/s3.ipynb) | [S4](segformer_b2/s4.ipynb) | [S5](segformer_b2/s5.ipynb) |
| SegNeXt-B | [S0](segnext_b/s0.ipynb) | [S1](segnext_b/s1.ipynb) | [S2](segnext_b/s2.ipynb) | [S3](segnext_b/s3.ipynb) | [S4](segnext_b/s4.ipynb) | [S5](segnext_b/s5.ipynb) |

## Chạy trên Kaggle

1. Tạo notebook Kaggle và import đúng ô muốn chạy. Bật **GPU** và **Internet** để cài thư viện và tải encoder ImageNet. Mỗi lượt dùng một GPU.
2. Gắn **Cityscapes**, **ACDC** và **`project-code-dg-research-acdc.zip`**. Cityscapes cần `leftImg8bit/{train,val}` và `gtFine/{train,val}`. ACDC cần thư mục chứa `rgb_anon_trainvaltest/` và `gt_trainval/`.
3. Giữ `CODE_INPUT = None`, `CITYSCAPES_ROOT = None` và `ACDC_ROOT = None` nếu mỗi loại chỉ có một input hợp lệ. Nếu tìm thấy nhiều bản, dùng **Copy path** ở thanh Input. Lượt train mới giữ `RESUME_INPUT = None`.
4. Chọn **Save Version → Save & Run All**. Lượt hoàn tất sẽ có ZIP huấn luyện `dg_research_<model>_<strategy>_seed42.zip` và ZIP chỉ số `dg_research_<model>_<strategy>_seed42_acdc_val.zip`.

## Chấm lại các lượt đã train xong

Import [notebook chấm ACDC](eval_research_acdc.ipynb), gắn ZIP code, ACDC và kết quả train. Chọn `MODEL` và `STRATEGY` tương ứng. Khi có nhiều input, điền `RESULT_INPUT`. Notebook kiểm trạng thái đủ 20 epoch và mã băm của `run/best` trước khi chấm GPU. ZIP đánh giá có mIoU gộp, mIoU theo thời tiết, IoU từng lớp và ảnh minh họa. Giữ output riêng tư vì có ảnh ACDC.

## Tiếp tục sau khi ngắt phiên

- Trainer lưu `run/last` sau mỗi epoch hoàn tất, gồm optimizer, scheduler, AMP scaler và trạng thái ngẫu nhiên. `run/best` là checkpoint có mIoU Cityscapes val cao nhất.
- Notebook đóng ZIP sau mỗi epoch và chủ động dừng giữa các epoch nếu thời gian phiên còn ít. Mặc định mỗi phiên lên lịch trong 9,5 giờ. Lượt tiếp tục vẫn học theo lịch 20 epoch ban đầu. Nếu GPU bị tắt giữa epoch, epoch đang chạy sẽ được lặp từ lần lưu gần nhất.
- Mở phiên mới, gắn cùng Cityscapes, ACDC, ZIP code đã dùng để bắt đầu và ZIP kết quả của **đúng notebook**. Đặt `RESUME_INPUT` về ZIP hoặc thư mục output đã giải nén. Trainer kiểm hash của snapshot mã nguồn, cấu hình và manifest khi tiếp tục.
- Lượt hoàn tất báo `training_complete`, có 20 dòng trong `run/history.jsonl`, biểu đồ ở `run/report/` và biên bản `frozen_candidate.json` để dùng cho bước đánh giá.

## Công thức chung

Train toàn bộ **2.975 ảnh Cityscapes**, bao gồm ảnh lẻ cuối epoch, và chấm trên **500 ảnh Cityscapes val**. Khung ảnh 512 × 1024, nhãn 19 lớp, ignore 255, batch 2, tích lũy gradient 4 và AMP FP16. Encoder khởi tạo từ ImageNet và đầu phân đoạn được khởi tạo mới. Mọi lượt dùng cùng xác suất ghép cặp augmentation và cùng CE + Dice trên từng phiên bản ảnh. Các loss bổ sung tăng dần trọng số trong bốn epoch đầu. [Cấu hình DG](../../configs/dg/research.yaml) · [Cấu hình tối ưu](../../configs/recipes/source_20epoch.yaml)

S1 dùng một tầng sớm của encoder. S2 lấy đặc trưng trước bộ phân loại của decoder. S4 thay một phần view đổi màu bằng view trộn biên độ Fourier của hai ảnh nguồn trong batch. S5 dùng DINOv2-B đóng băng khi huấn luyện, tải checkpoint đã định danh qua Internet. Mọi lượt khi suy luận dùng một checkpoint nhận một ảnh RGB. ACDC được dành cho bước chấm sau khi khóa checkpoint. [Cấu hình S4 và S5](../../configs/dg/research_followups.yaml)

## Tạo lại notebook và ZIP nguồn từ repo

```powershell
python -m scripts.build_dg_research_notebooks
```

Lệnh sinh notebook và `outputs/kaggle/dg_research/project-code-dg-research-acdc.zip` cho lượt mới. Nếu cần đóng gói lại một lượt cũ để resume, giữ bản code dùng lúc bắt đầu. Có thể truyền bản ZIP code-only gốc qua `--training-code <file.zip>` để ghép với evaluator hiện hành. Lưu ZIP code cùng output của mỗi lượt.

Các notebook DeepLab là đối chứng tùy chọn. Thêm `--include-deeplab` khi cần sinh lại. [Lệnh chung cho cả nhóm](../README.md) · [Kế hoạch S4 và S5](../../research/SEGNEXT_B2_FOLLOWUPS.md)
