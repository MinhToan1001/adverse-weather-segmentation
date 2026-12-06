# DG-05 · Kết quả huấn luyện SegFormer-B2

Đã xác minh **20/20 epoch** và checkpoint **best ở epoch 18**. DG-05 dùng cùng trọng số khởi tạo, 2.380 ảnh train, 595 ảnh validation, lịch dùng ảnh tăng cường và cấu hình huấn luyện của baseline. Thay đổi nằm ở cách chọn vùng cắt lúc train. [Biên bản xác minh](verification.json) · [Đường cong huấn luyện](learning_curves.png)

| Chỉ số trên Cityscapes validation nội bộ | Baseline | DG-05 | Chênh lệch (điểm phần trăm) |
| --- | ---: | ---: | ---: |
| mIoU ảnh sạch | 74,05% | 73,95% | −0,11 |
| mIoU ảnh tối mô phỏng | 60,67% | 59,81% | −0,86 |
| mIoU ảnh nhiễu mô phỏng | 67,41% | 66,91% | −0,50 |
| mIoU ảnh sương mô phỏng | 73,19% | 73,16% | −0,04 |
| Điểm chọn checkpoint | 70,57% | 70,29% | −0,29 |

Qua 20 epoch, log ghi **14.928 lượt crop ưu tiên đạt ít nhất 64 pixel** thuộc lớp được chọn, gồm **4.096** lượt `rider`, **2.254** lượt xe máy và **8.578** lượt xe đạp. Các lượt được tính qua từng epoch, nên một ảnh có thể xuất hiện nhiều lần. Trên ACDC validation, mIoU giảm 0,31 điểm phần trăm toàn tập và 0,58 điểm ban đêm. IoU `rider` và xe đạp tăng, còn IoU xe máy giảm mạnh. [Thống kê từng epoch](crop_by_epoch.csv) · [Kết quả ACDC](../dg05_acdc_seed42/README.md)

## Chấm ACDC trên Kaggle

1. Import [notebook 13](../../notebooks/dg_followups/13_evaluate_dg05_acdc.ipynb), thêm ACDC và `dg05_best_seed42.zip` hoặc output huấn luyện đầy đủ từ notebook 12. Hai đường dẫn mặc định để `None` cho tự tìm. Mã và điểm baseline đã nhúng.
2. Chọn GPU, bật Internet và giữ Private. Chạy đến `INPUT CHECK PASS`, rồi chọn **Save Version → Save & Run All**.
3. Tải `dg05_acdc_evaluation_seed42.zip`. Notebook chấm checkpoint epoch 18 trên 406 ảnh ACDC validation và xuất mIoU theo thời tiết, IoU, recall, precision từng lớp và ảnh minh họa ban đêm.
