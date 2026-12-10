# Kế hoạch S4 và S5 cho SegNeXt-B và SegFormer-B2

S4 và S5 đã được triển khai trong trainer chung và có notebook GPU. Có thể chạy song song với các lượt còn thiếu của S0–S3. Mỗi lượt S4 hoặc S5 khởi tạo độc lập theo điều kiện S0 của chính backbone đó. Giữ 20 epoch, seed 42, Cityscapes train 2.975 ảnh, CE + Dice làm loss nền và cùng cấu hình suy luận. Chọn best bằng mIoU Cityscapes val500, rồi chấm ACDC val406 sau khi khóa checkpoint. [Ma trận notebook](../notebooks/dg_research/README.md)

## S4 · Trộn phổ Fourier từ ảnh nguồn

Trộn nhẹ biên độ Fourier của hai ảnh Cityscapes và giữ pha, vị trí pixel và mask của ảnh nhận. Với batch có hai ảnh và được chọn tạo hai view, thay view đổi màu bằng view Fourier với xác suất 0,5. Hệ số trộn lấy trong khoảng 0,15–0,35, giảm dần về 0 tại bán kính tần số 0,08 chu kỳ/pixel. Batch cuối có một ảnh dùng view đổi màu như S0. Phép thử giữ cùng số lượt forward của model. Theo dõi mIoU gộp, đêm, sương và Cityscapes. [Xu và cộng sự, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_A_Fourier-Based_Framework_for_Domain_Generalization_CVPR_2021_paper.pdf)

## S5 · Chưng cất đặc trưng từ DINOv2

Dùng một checkpoint DINOv2-B công bố, cố định revision và kiểm mã băm, làm model thầy cho cả hai backbone. Trên batch có hai view, thầy đọc ảnh gốc ở 224 × 448, học trò vẫn học ảnh gốc và ảnh đã đổi ngoại hình bằng CE + Dice. Loss bổ sung khớp độ tương đồng giữa các vị trí trên lưới 16 × 32 của đặc trưng decoder và của thầy. Lưới loại các ô có dưới 50% pixel hợp lệ. Trọng số loss tăng dần trong 4 epoch đầu tới 0,1. Khi triển khai, chỉ chạy SegNeXt-B hoặc SegFormer-B2 như S0. Đây là bản thử một tầng lấy cảm hứng từ GKD. [Lv và cộng sự, CVPR 2026](https://arxiv.org/html/2603.02554v1)

## Đối chứng và tiêu chí đọc kết quả

- Chạy bốn lượt mới, gồm S4 và S5 trên mỗi backbone, tổng cộng 80 epoch. So từng lượt với S0 của chính backbone đó.
- Ghi mIoU Cityscapes val500, mIoU ACDC gộp và theo từng thời tiết, IoU từng lớp, thời gian train và VRAM. Với S5, ghi riêng nguồn checkpoint thầy và chi phí chạy thầy trong lúc huấn luyện.
- Chốt cấu hình trước khi chấm ACDC. Dùng thêm seed hoặc khoảng tin cậy ghép cặp theo đoạn ghi hình để đánh giá chênh lệch nhỏ. Xem xét lượt S4 + S5 sau khi có bằng chứng cho từng chiến thuật độc lập.
