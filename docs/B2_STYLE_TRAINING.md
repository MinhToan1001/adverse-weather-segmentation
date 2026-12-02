# B2 style trên nền DG v2

Nhánh `feat1`, ghép bàn giao Khang `679f03f`. Notebook12 là một lượt
độc lập20epoch, mặc định `shade_b2`. Chỉ gắn Cityscapes, GPU/Internet, giữ Private.
Mã nguồn nhúng sẵn; không cần code dataset hoặc checkpoint đã train.

| Arm | Ngân hàng | Loss |
| --- | --- | --- |
| `shade_b2` | Style nguồn sạch, trộn Dirichlet | CE + SC + RC |
| `absolute_weather` | Style tuyệt đối K1 | Cùng loss |
| `shuffled_delta` | Delta với ảnh sạch khác recording | Cùng loss |
| `paired_delta` | Delta sạch/thời tiết cùng cảnh | Cùng loss |

Baseline CE v2 của Khang là mốc nền. SHADE thích ứng thêm feature augmentation,
SC và RC đồng thời; chưa tách riêng từng loss. Ba arm thay bank kiểm tra cơ chế
ngân hàng trong cùng loss. Mỗi lượt bắt đầu từ ImageNet encoder/head mới, seed42.

## Giao thức chung và những thay đổi đã công bố

Đúng manifest fit2380/dev595;19lớp/void255;512×1024; batch2×tích lũy4;20epoch;
AdamW/LR/warmup, hình học và chọn best giữ nguyên v2. Paired batch0.5 và RGB
source-style ở styled view giữ như baseline. Khi paired, trung bình CE hai view
+0.1JSD +0.005RC; không paired chỉ CE sạch. RC so cả hai view với feature cuối
của encoder ImageNet sạch đóng băng, purity0.75. Không đọc ACDC.

Tham khảo [SHM tác giả](https://github.com/HeliosZhao/SHADE/blob/master/network/style_hallucination.py)
và [RC tác giả](https://github.com/HeliosZhao/SHADE/blob/master/loss.py).
Khác bản gốc: B2 stage1 LayerNorm thay ResNet; Cityscapes nguồn thay synthetic;
chỉ vùng hợp lệ;128ảnh fit trích thống kê từ ImageNet encoder một lần;
64prototype cố định, FPS chuẩn hóa; Dirichlet tổng concentration1; khớp RMS0.25
cho mọi bank; v2 RGB pairing; không refresh bank theo student. Đây là SHADE
thích ứng theo ngân sách, không phải tái lập nguyên recipe/điểm bài báo.

Ba bank K1 cùng128ảnh, night/rain/snow severity3, không fog thiếu metric depth.
Absolute trộn mean/std tuyến tính; delta trộn hai thành phần delta tuyến tính.
Bank chỉ từ fit, không dev/ACDC; lưu sample/recording và hash fit/bank. Inference
là B2 bình thường, không cần bank, label hoặc teacher.

## Checkpoint và cách chạy

Notebook kiểm batch thật512×1024, CUDA/AMP, gradient và VRAM trước khi train.
Sau mỗi epoch commit: best/last/previous, optimizer/scheduler/scaler/RNG;
history/loss components, resources, CSV, learning_curves.png; fullZIP để resume
và reportZIP nhỏ để gửi lại. Không tự giảm batch/kích thước/epoch khi thiếu tài nguyên.
Khoảng10giờ tự dừng tại biên epoch. Hard-kill có thể bỏ qua finally; epoch dở lặp lại.

Phiên mới: import cùng notebook, gắn fullZIP đúng arm, đặt RESUME_INPUT; cùng mount
Cityscapes và snapshot code đã khóa. ReportZIP nhỏ không dùng để resume. Các arm
khác chạy notebook/session riêng từ cùng snapshot, không học nối checkpoint.
Chỉ hoàn thành khi suite_complete/epochs20; ACDC đánh giá sau khi khóa mô hình.

## Ba notebook độc lập có đánh giá cuối tự động (01/12/2026)

Không sửa hoặc ghi đè phiên SHADE đã hoàn thành. Tạo notebook Kaggle mới cho từng lượt:

| Notebook | ARM cố định |
| --- | --- |
| `13_b2_paired_delta_train_eval.ipynb` | `paired_delta` — phương pháp đề xuất |
| `14_b2_shuffled_delta_train_eval.ipynb` | `shuffled_delta` — đối chứng ghép sai cảnh |
| `15_b2_absolute_weather_train_eval.ipynb` | `absolute_weather` — đối chứng style K1 tuyệt đối |

Gắn **Cityscapes và ACDC** cho cả ba, bật GPU/Internet, giữ Private, rồi Save & Run All.
Không cần checkpoint SHADE: mỗi lượt khởi tạo độc lập từ cùng encoder ImageNet/head seed42.
Có thể chạy song song bằng các phiên GPU riêng nếu Kaggle cấp đủ tài nguyên; nếu không,
ưu tiên paired_delta rồi hai đối chứng. T4×2 trong một phiên không tự động phân phối ba job;
trainer hiện dùng một CUDA device cho mỗi lượt, không phải DDP.

Giữ nguyên source fit2380/dev595, CE,20epoch, optimizer, preprocessing, loss SC/RC và ngân hàng
đã khóa như lượt SHADE. Chỉ đổi ARM. `ACDC_ROOT=None` tự tìm hai cây RGB/GT, kể cả gói nested.
Trước train chỉ kiểm đường dẫn/số lượng cặp, không giải mã pixel/nhãn target. Nếu thiếu input,
dừng sớm để tránh train xong mới phát hiện không thể đánh giá.

Sau đủ20epoch: kiểm best/last commit và checksum, khóa best theo source-dev, rồi tự đánh giá
**Cityscapes official val500 + ACDC official val406** (fog100/night106/rain100/snow100).
Giữ inference FP32, canvas512×1024 giữ tỷ lệ, nhãn native,19lớp/ignore255, không TTA,
cùng evaluator với các kết quả cũ. Không dùng ACDC chọn lại epoch hoặc thay cấu hình.

Output thêm `evaluation/summary.csv`, `per_class.csv`, `evaluation_scores.png`, panel mỗi domain,
ma trận nhầm lẫn từng ảnh, `frozen_best.json`, `evaluation_plan.json`, `evaluation_status.json`.
`*_report.zip` cập nhật cả số liệu train/eval, không chứa weights hoặc mask dataset.
`*_evaluation.zip` chứa báo cáo/caches/panels; full checkpoint ZIP được lưu trước bước eval.
Trạng thái `suite_complete` xác nhận train; chỉ `evaluation_complete` mới xác nhận cả hai tập
đã chấm đủ. Dev selection score không phải mIoU ACDC.

Notebook mới dành tối đa11giờ kể từ setup cho train và chừa1giờ để đánh giá/xuất trong cửa sổ
12giờ GPU của [Kaggle](https://www.kaggle.com/docs/notebooks). Runner vẫn có giới hạn an toàn10giờ
mỗi invocation; notebook tự gọi tiếp từ epoch đã commit nếu invocation đầu dừng sớm và còn thời gian.
Dừng khi không có tiến triển, không lặp vô hạn. Nếu vẫn không đủ thời gian để train trọn20epoch,
lưu checkpoint và bỏ qua đánh giá cuối; resume đúng ARM/snapshot để hoàn tất. Không tự giảm epoch.
Nếu eval lỗi, checkpoint train vẫn còn và chỉ cần chạy lại cell cuối, không train lại.
Cache chỉ được dùng lại khi weights/config/manifest/metrics/từng confusion checksum khớp.
Phiên SHADE cũ đánh giá sau bằng checkpoint đã lưu của chính nó, không cần train lại.

Tái sinh riêng ba notebook: `python -m scripts.build_b2_style_notebook --new-arms`.
