# DG-09 · Kết quả train CE + Dice

**Đủ 20 epoch trên GPU, chọn epoch 18.** Đã đối chiếu mã băm khởi tạo, danh sách Cityscapes và lịch dùng ảnh tăng cường với baseline. Lượt này giữ cùng B2, seed 42, 2.380 ảnh train, 595 ảnh validation và 512 × 1024. Khác biệt là `CE + 0,5 × soft Dice`. [Biên bản xác minh](verification.json) · [Đường cong huấn luyện](learning_curves.png)

| Cityscapes validation nội bộ | CE | Weighted CE | CE + Dice | CE + Dice so với CE (điểm phần trăm) |
| --- | ---: | ---: | ---: | ---: |
| mIoU ảnh sạch | 74,05% | 73,71% | 74,57% | +0,52 |
| mIoU ảnh tối mô phỏng | 60,67% | 60,28% | 61,05% | +0,38 |
| mIoU ảnh nhiễu mô phỏng | 67,41% | 66,99% | 67,24% | −0,17 |
| mIoU ảnh sương mô phỏng | 73,19% | 72,99% | 73,70% | +0,50 |
| Điểm chọn checkpoint | 70,57% | 70,23% | 70,95% | +0,38 |

Kiểm tra thử 5 batch trên Tesla T4 qua cả loss, gradient và nhãn `255`. VRAM đỉnh do PyTorch cấp phát khi chạy thử khoảng **5,21 GiB**. Tổng thời gian ghi nhận theo epoch khoảng **8 giờ 19 phút**, gồm train và các lượt validation. Trên ACDC, CE + Dice tăng 0,23 điểm mIoU ban đêm và giảm 0,17 điểm mIoU toàn tập so với CE. [Log chạy thử GPU](dg09_gpu_smoke.json) · [Kết quả ACDC đã nghiệm thu](../dg09_acdc_seed42/README.md)

## Chấm ACDC trên Kaggle

1. Import [notebook 15](../../notebooks/dg_followups/15_evaluate_dg09_acdc.ipynb). Gắn **ACDC** và output train từ notebook 14 hoặc ZIP checkpoint rút gọn `dg09_best_seed42.zip`.
2. Chọn GPU, bật Internet và giữ Private. Để `ACDC_ROOT` và `CHECKPOINT_INPUT` ở `None` cho tự tìm. Nếu chạy nền, kiểm tra Accelerator trong Save Version. Khi có `INPUT CHECK PASS`, chạy đến khi notebook xuất **`dg09_acdc_evaluation_seed42.zip`**.
3. Notebook chỉ chạy suy luận cho CE + Dice. Hai mốc CE và Weighted CE đã được tính lại từ các ma trận nhầm lẫn đã xác minh trên cùng 406 ảnh. Bảng kết quả gồm mIoU theo thời tiết, IoU trung bình `rider`, xe máy và xe đạp ban đêm, cùng IoU, precision và recall từng lớp. [Mốc Weighted CE](weighted_ce_reference.json)
