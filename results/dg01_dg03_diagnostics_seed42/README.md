# DG-03 · Kiểm tra ảnh tối mô phỏng Cityscapes

Bốn dòng dưới dùng đúng các checkpoint đã chọn trong vòng DG v2, seed 42. Số trong ngoặc là thứ hạng trong cùng cột, hạng 1 là cao nhất. [Bảng đầy đủ](proxy_rankings.csv) · [Nguồn kết quả ACDC](https://github.com/MinhToan1001/adverse-weather-segmentation/tree/4dda425202fa3c72414f90dc69ed22ace1a6fb4b/results/dg_v2_acdc_seed42).

| Chiến thuật | Cityscapes sạch | Cityscapes làm tối | Điểm chọn checkpoint | ACDC toàn tập | ACDC đêm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 74,05% (1) | 60,67% (3) | 70,57% (3) | 50,86% (1) | 27,10% (2) |
| Trọng số lớp | 73,71% (3) | 60,28% (4) | 70,23% (4) | 50,42% (2) | 27,08% (3) |
| Tăng cường thời tiết | 73,99% (2) | 62,79% (1) | 70,93% (1) | 49,51% (4) | 26,57% (4) |
| Thời tiết + trọng số lớp | 73,68% (4) | 62,48% (2) | 70,58% (2) | 49,68% (3) | 27,35% (1) |

**Kết luận.** Lượt tăng cường thời tiết đứng đầu Cityscapes làm tối và cuối ACDC đêm. Baseline đứng đầu ACDC toàn tập. Với bốn checkpoint đã quan sát, phép thử làm tối hữu ích để mô tả độ bền với đúng phép biến đổi đó. Xếp hạng khả năng xử lý ảnh đêm thực tế cần kết quả ACDC báo riêng.

## Kiểm tra trực quan

Đã tái tạo đúng biến đổi validation `low_light` từ cấu hình đã dùng trên 4 ảnh Cityscapes, mỗi ảnh từ một thành phố của tập validation nội bộ. Hình học và nhãn giữ nguyên. Trong các vùng ảnh thật sau resize, khoảng **59,5–64,6% pixel mô phỏng** có trung bình RGB ≤ 8/255. Tỷ lệ ở 4 ảnh gốc là **0–0,11%**. Các vùng đường, xe và người mất nhiều độ tương phản. Đây là quan sát trên bốn mẫu, còn kết quả xếp hạng ở trên tính từ toàn bộ 595 ảnh validation. [Cấu hình mô phỏng](../../configs/dg_v2/appearance.yaml).

Ảnh mẫu được giữ trong `outputs/reviews/dg01_dg03_private`. Giữ các chỉ số Cityscapes sạch và mô phỏng để theo dõi riêng. Với vòng mới, chốt recipe và checkpoint trên tập nguồn, rồi báo mIoU ACDC tổng, mIoU đêm và độ thay đổi theo lớp mục tiêu. [Phân tích lớp và các ảnh lỗi DG-01](night_error_report.md).
