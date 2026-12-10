# Huấn luyện dùng chung

| Module | Vai trò |
| --- | --- |
| `train.py` | Vòng train, validation, best/last, log và resume |
| `dg.py` | Baseline, hai view CE và consistency KL |
| `research_dg.py`, `research_dg_losses.py` | Cơ chế S0–S3 cho ba kiến trúc và hai loss bổ sung trên đặc trưng |
| `dg_v2.py` | Vòng train và quy tắc chọn checkpoint của các lượt DG v2 trên validation nội bộ |
| `losses.py` | CE dùng trong DG; các loss khác giữ cho thử nghiệm/tương thích |
| `optim.py` | AdamW, nhóm LR encoder/head |
| `strategies.py` | Chế độ BatchNorm và tiện ích data-policy |
| `checkpoints.py` | Ghi checkpoint theo giao dịch, xác minh hash, khôi phục generation trước |

Nghiên cứu DG ba kiến trúc dùng 20 epoch, mỗi batch có hai ảnh, tích lũy gradient qua bốn batch và bật AMP FP16 trên GPU. Trainer học đủ 2.975 ảnh Cityscapes rồi chọn best bằng mIoU trên Cityscapes val500. [Cấu hình chung và cách chạy](../../notebooks/dg_research/README.md)

[run_dg_suite.py](../../scripts/run_dg_suite.py) tự chạy ba chiến thuật độc lập từ ImageNet; xuất ZIP sau mỗi epoch hoàn thành. Checkpoint giữ model/optimizer/scheduler/scaler/RNG; ngắt giữa epoch thì lặp lại epoch đó. [Phương pháp](../../docs/DG_METHOD.md) · [Chạy/resume](../../docs/TRAINING_GUIDE.md).

Trainer vẫn đọc config supervised lịch sử qua opt-in riêng; notebook DG không gọi đường này và protocol guard chặn nó mặc định.
