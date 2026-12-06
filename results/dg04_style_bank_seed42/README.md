# DG-04 · SegFormer-B2 với ngân hàng phong cách Cityscapes

Đã xác minh 20/20 epoch từ ZIP Kaggle. Cả DG-04 và baseline dùng cùng trọng số khởi tạo, seed 42 và danh sách ảnh train/validation chia theo thành phố. Checkpoint DG-04 được chọn ở **epoch 18** theo điểm validation nguồn. Tổng thời gian ghi nhận theo epoch là **8 giờ 23 phút**, trong đó các vòng lặp train khoảng **3 giờ 10 phút** và phần còn lại là các lượt validation. [Biên bản xác minh](verification.json) · [Đường cong huấn luyện](learning_curves.png)

| Chỉ số trên 595 ảnh Cityscapes validation nội bộ | Baseline | DG-04 | Chênh lệch (điểm phần trăm) |
| --- | ---: | ---: | ---: |
| mIoU ảnh sạch | 74,05% | 74,16% | +0,11 |
| mIoU ảnh tối mô phỏng | 60,67% | 58,96% | −1,71 |
| mIoU ảnh nhiễu mô phỏng | 67,41% | 67,29% | −0,11 |
| mIoU ảnh sương mô phỏng | 73,19% | 73,19% | 0,00 |
| Điểm chọn checkpoint | 70,57% | 70,32% | −0,25 |

Ảnh sạch cải thiện nhẹ, còn ảnh tối mô phỏng giảm nhiều nhất trong các phép thử nguồn. Khi chấm checkpoint đã khóa trên ACDC, mIoU toàn tập tăng 0,24 điểm phần trăm, mIoU ban đêm tăng 0,47 điểm và IoU bầu trời ban đêm giảm 0,58 điểm. [Kết quả ACDC](../dg04_acdc_seed42/README.md)

## Chấm ACDC trên Kaggle

1. Import [notebook 11](../../notebooks/dg_followups/11_evaluate_dg04_acdc.ipynb) và gắn hai input gồm ACDC và kết quả DG-04. Có thể dùng `dg04_best_seed42.zip` chứa checkpoint `best`, ZIP train đầy đủ hoặc thư mục `best` đã giải nén. Tự tìm khi giữ `None`.
2. Chọn GPU, bật Internet và giữ Private. Chạy đến `INPUT CHECK PASS`, rồi chọn **Save Version → Save & Run All**.
3. Tải `dg04_acdc_evaluation_seed42.zip`. Notebook chấm DG-04 một lần trên 406 ảnh ACDC validation, đối chiếu với điểm baseline đã xác minh, xuất chênh lệch mIoU theo thời tiết, IoU từng lớp và ảnh minh họa. Điều kiện suy luận giữ 512 × 1024, FP32, giữ tỷ lệ, mask gốc, bỏ nhãn 255 và tắt tăng cường lúc suy luận.
