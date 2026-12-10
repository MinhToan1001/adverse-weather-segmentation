# Báo cáo ngắn: hướng Foundation Model cho phân đoạn trong thời tiết xấu

*Cập nhật 10/12/2026 · nhánh `Quynh`*

## 1. Vì sao chọn hướng này

- **Các cách cũ chỉ còn tăng rất ít.** Ở DG v2, tăng cường thời tiết chỉ nâng điểm chọn của SegFormer-B2 thêm 0,36 điểm. Thêm trọng số lớp còn làm điểm giảm 0,34 điểm. Ở DG v1, B2 chỉ đạt khoảng 49–52% mIoU trên ACDC, thấp hơn nhiều so với khoảng 74% trên Cityscapes.
- **Nút thắt nằm ở đặc trưng học được.** Backbone chỉ học trên 2.380 ảnh Cityscapes trời đẹp nên dễ học thuộc kiểu ảnh của nguồn. DINOv2 và CLIP đã được huấn luyện trên hàng trăm triệu ảnh rất đa dạng, nên đặc trưng của chúng ít phụ thuộc vào ánh sáng và thời tiết hơn.
- **Đúng xu hướng nghiên cứu hiện nay.** Các phương pháp tổng quát hóa miền mạnh gần đây đều giữ nguyên backbone foundation và chỉ tinh chỉnh một phần nhỏ, ví dụ Rein (CVPR 2024). Một số phương pháp dùng câu mô tả bằng văn bản để mô phỏng thời tiết mà không cần ảnh đích, ví dụ PØDA (ICCV 2023).
- **Phù hợp tài nguyên và giao thức.** Chỉ train 2,4–3,8 triệu tham số, nên chạy được trong quota Kaggle. Không dùng ảnh ACDC khi train hay chọn checkpoint, giữ đúng giao thức chỉ dùng dữ liệu nguồn như các thí nghiệm trước.

## 2. Thiết kế thí nghiệm

Có 4 cấu hình, mỗi cấu hình 20 epoch với seed 42. Foundation và B2 DG v2 dùng cùng bộ chia theo thành phố và công thức điểm chọn checkpoint. Foundation có optimizer riêng và chấm validation định kỳ hai epoch một lần. B2 DG v2 là mốc tham chiếu trên cùng tập nội bộ. [Quy tắc so sánh chính của Project-CV](../results/COMPARISON.md)

| Cấu hình | Câu hỏi cần trả lời |
| --- | --- |
| DINOv2 đóng băng + head | Riêng backbone foundation giúp được bao nhiêu? |
| DINOv2 + Rein | Tinh chỉnh nhẹ bằng adapter có giúp thêm không? |
| CLIP + Rein | Backbone học cùng ngôn ngữ (CLIP) có tốt bằng DINOv2 không? |
| CLIP + Rein + style từ văn bản | Mô phỏng "đêm, sương, mưa, tuyết" bằng câu mô tả có giúp không? |

## 3. Kết quả hiện tại (nhóm DINOv2, đã xác minh)

Đánh giá trên 595 ảnh Cityscapes val nội bộ: bản sạch và 3 biến thể tổng hợp. Điểm chọn = 50% mIoU ảnh sạch + 50% trung bình mIoU của 3 biến thể.

| Mô hình | Tham số train | Sạch | Làm tối | Nhiễu | Sương | **Điểm chọn** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SegFormer-B2 DG v2 baseline | toàn bộ (~27 triệu) | 74,05 | 60,67 | 67,41 | 73,19 | 70,57 |
| DINOv2 đóng băng | 2,4 triệu | 76,94 | 67,65 | 72,34 | 76,63 | 74,57 |
| **DINOv2 + Rein** | 3,8 triệu | **78,00** | **69,62** | **73,55** | **77,70** | **75,81** |

- Riêng **backbone DINOv2** đã tăng **+4,0 điểm** điểm chọn so với B2. Mức tăng lớn nhất là ảnh làm tối (+7,0).
- **Rein** tăng thêm **+1,2 điểm** (ảnh làm tối +2,0). So với B2, Rein cao hơn ở cả 19 lớp.
- Đây là mức cải thiện lớn hơn khoảng 15 lần so với các cách cũ (+0,36), dù số tham số phải train ít hơn nhiều.
- ZIP kết quả đã được kiểm tra đầy đủ: mã băm, nhật ký, checkpoint và việc resume giữa các phiên. Xem [results/foundation_dinov2_seed42](../results/foundation_dinov2_seed42/README.md).

## 4. Giới hạn và việc tiếp theo

- Mới có **1 seed**, và điểm trên đây là **nhiễu tổng hợp**, chưa phải thời tiết thật.
- **Đang chạy:** nhóm CLIP (CLIP + Rein và CLIP + Rein + style từ văn bản) trên Kaggle.
- **Sau đó:** đánh giá cả 4 checkpoint foundation trên **ACDC val406** (đêm, sương, mưa, tuyết thật), so với B2 bằng khoảng tin cậy bootstrap ghép cặp. Đây mới là phép đo quyết định.
