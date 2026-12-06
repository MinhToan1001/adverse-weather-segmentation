# DG-05 · Kiểm thử giữ lớp mục tiêu trong crop Cityscapes

Kiểm tra cùng **2.380 mask Cityscapes train** với một lần lấy mẫu resize/crop cố định cho mỗi ảnh. Cả ba cột dùng cùng kích thước 512 × 1024 và cùng lần lấy mẫu tỷ lệ resize. Mỗi cột đếm crop có ít nhất 64 pixel thuộc lớp. Cơ chế chọn vùng cắt theo nhãn áp dụng với xác suất 0,5. Bản theo lớp mục tiêu chỉ nhắm `rider`, `bicycle` và `motorcycle`, dùng crop ngẫu nhiên khi ảnh đã resize thiếu lớp phù hợp.

| Lớp | Crop ngẫu nhiên | Crop theo mọi lớp | Crop theo lớp mục tiêu | Chênh lệch mục tiêu so với ngẫu nhiên |
| --- | ---: | ---: | ---: | ---: |
| `rider` | 704 | 708 | 723 | +19 |
| Xe đạp | 1.207 | 1.222 | 1.249 | +42 |
| Xe máy | 339 | 344 | 356 | +17 |
| Xe tải | 275 | 276 | 271 | −4 |
| Người đi bộ | 1.711 | 1.725 | 1.712 | +1 |

Chọn crop có mục tiêu cũng tăng tổng số pixel `rider` khoảng **5,8%**, xe đạp **11,1%** và xe máy **18,4%** so với crop ngẫu nhiên trên lần lấy mẫu này. Số crop xe tải giảm nhẹ. [Số liệu đầy đủ](targeted_crop_support.csv) · [Thiết lập thử](targeted_pilot.json).

Đây là kết quả kiểm tra **mức độ xuất hiện lớp trong dữ liệu đã cắt**. Kết quả mIoU cần một lượt huấn luyện đối chứng. Ứng viên DG-05 là B2 20 epoch với crop theo ba lớp mục tiêu, giữ CE, augmentation baseline, split và khởi tạo như cũ. Chấm cả hai phương pháp ở 512 × 1024, báo mIoU ACDC, IoU/recall ban đêm và kiểm tra ảnh hưởng tới xe tải, người đi bộ. [Ticket DG-05](../../research/DG_IMPROVEMENT_BACKLOG.md#dg-05--chọn-vùng-ảnh-có-lớp-dễ-bỏ-sót)
