# SegFormer-B2 DG v2 · kết quả seed 42

Ngày 30/11/2026, cả hai ZIP kết quả đã qua kiểm tra và có trạng thái `suite_complete`. Bốn lượt đều đủ **20 epoch**. Hai lượt đã nghiệm thu ngày 29/11 giữ nguyên điểm, epoch được chọn và mã băm trọng số.

[Biên bản xác minh](verification.json) · [Bảng điểm](summary.csv) · [So sánh theo cặp](strategy_deltas.csv) · [Lịch sử 80 epoch](learning_curves.csv) · [IoU từng lớp](per_class_dev.csv).

## Kết quả dùng để chọn checkpoint

Tất cả dùng **595 ảnh Cityscapes val nội bộ**. Ảnh làm tối, thêm nhiễu và sương mờ là các phiên bản tổng hợp của cùng tập ảnh. Điểm chọn bằng 50% mIoU ảnh sạch cộng 50% trung bình mIoU của ba biến thể. Bốn checkpoint đã chọn được chấm trên ACDC ngày 03/12/2026. [Kết quả ACDC DG v2](../dg_v2_acdc_seed42/README.md).

| Lượt B2 | Epoch tốt nhất | Sạch | Làm tối | Nhiễu | Sương mờ | Điểm chọn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 18 | 74,05% | 60,67% | 67,41% | 73,19% | 70,57% |
| Trọng số lớp | 20 | 73,71% | 60,28% | 66,99% | 72,99% | 70,23% |
| Tăng cường thời tiết | 18 | 73,99% | 62,79% | 67,41% | 73,40% | **70,93%** |
| Thời tiết + trọng số lớp | 20 | 73,68% | 62,48% | 66,86% | 73,08% | 70,58% |

- **Thêm tăng cường thời tiết** nâng điểm chọn 0,355 điểm phần trăm so với baseline. Tác động lớn nhất là ảnh làm tối, tăng **2,122 điểm**. Trên nền có trọng số lớp, mức tăng ở ảnh làm tối là **2,202 điểm**.
- **Thêm trọng số lớp** làm điểm chọn giảm **0,341 điểm** so với baseline và **0,349 điểm** so với tăng cường thời tiết. Trên ảnh làm tối của thiết lập tăng cường thời tiết, đèn giao thông tăng 3,92 điểm IoU trong khi xe đạp giảm 3,52 điểm. Mức thay đổi theo lớp khác nhau.
- Đây là các so sánh trên một seed ở epoch được chọn của từng lượt. Mức tăng trên ảnh tối mô phỏng không lặp lại trên ACDC ban đêm. [Đối chiếu trên thời tiết thật](../dg_v2_acdc_seed42/README.md).

![Điểm chọn và mIoU ảnh làm tối của bốn lượt](comparison.png)

## Xác minh ZIP và cấu hình

- Đọc đủ 3.038 tệp trong mỗi ZIP để kiểm CRC và tính SHA-256. Đối chiếu các file đã khóa, checkpoint best/last/previous và source với bản bàn giao.
- Manifest khớp danh sách tham chiếu, 2.380 ảnh train và 595 ảnh val tách theo thành phố. 2.975 mask đã chuyển nhãn trùng byte giữa hai ZIP.
- Bốn lượt dùng cùng trọng số khởi tạo, công thức chọn epoch, lịch ghép ảnh và cấu hình huấn luyện dùng chung. Hai lượt Weighted CE trỏ đúng file trọng số tính từ tập train.
- Nhật ký đủ epoch 1–20 và trạng thái optimizer, scheduler, scaler và RNG khớp checkpoint. Tính lại điểm chọn từng epoch từ số đã ghi. Hai cặp best/last ngày 29/11 giữ nguyên mã băm.
- Nhật ký dùng mIoU tổng hợp nên bước kiểm tra này xác minh tính nhất quán của điểm, không tái chạy suy luận. ZIP không chứa ảnh RGB gốc hay ma trận nhầm lẫn theo từng ảnh. Số lần cập nhật thực tế là 5.958 hoặc 5.959 trên 5.960 dự kiến.

## Thời gian ghi trong nhật ký

| Lượt | Huấn luyện | Chạy val | Tổng thời gian epoch |
| --- | ---: | ---: | ---: |
| Baseline | 3,16 giờ | 5,03 giờ | 8,19 giờ |
| Trọng số lớp | 3,24 giờ | 5,01 giờ | 8,26 giờ |
| Tăng cường thời tiết | 3,26 giờ | 5,15 giờ | 8,42 giờ |
| Thời tiết + trọng số lớp | 3,24 giờ | 5,06 giờ | 8,30 giờ |

Tổng thời gian epoch không gồm chuẩn bị môi trường, đọc lại checkpoint và đóng ZIP. [Bốn checkpoint đã được đánh giá trên cùng ACDC validation](../dg_v2_acdc_seed42/README.md).
