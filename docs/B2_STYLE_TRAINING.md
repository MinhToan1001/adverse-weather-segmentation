# B2 style trên nền DG v2

Nhánh `codex/b2-style-dg-v2`, ghép bàn giao Khang `679f03f`. Notebook12 là một lượt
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
