# Hai chiến thuật đề xuất cho SegNeXt-B và SegFormer-B2

Hoàn thành SegNeXt-B S3 và SegFormer-B2 S0–S3 trước. Hai phép thử dưới đây là đề xuất chưa chạy. Mỗi phép thử bắt đầu độc lập từ cùng điều kiện S0 trên cả hai backbone, giữ 20 epoch, seed, split 2.975/500, công thức CE + Dice và evaluator ACDC val406.

## S4 · Trộn phổ Fourier từ ảnh nguồn

Trộn nhẹ biên độ Fourier của hai ảnh Cityscapes và giữ pha của ảnh có mask dùng để train. Pha chứa nhiều thông tin về bố cục, còn biên độ liên quan đến màu và độ tương phản. Thay một phần lượt tạo view màu hiện tại bằng view Fourier để giữ cùng số lượt forward và giữ mask gốc. Thử nghiệm nhắm đến khả năng giữ mIoU khi đổi ánh sáng và ngoại hình, đặc biệt đêm và sương. Theo dõi cả mIoU gộp và mức giảm trên Cityscapes. Đây là phép thích ứng ý tưởng amplitude mix của FACT vào bài toán pixel. [Xu và cộng sự, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_A_Fourier-Based_Framework_for_Domain_Generalization_CVPR_2021_paper.pdf)

## S5 · Giám sát thêm ở pixel khó và ranh giới

Dùng đầu ra hiện có để lấy thêm mẫu pixel dự đoán thiếu chắc chắn quanh ranh giới nhãn Cityscapes, ví dụ cột, biển báo và xe đạp. Giữ CE + Dice trên toàn ảnh, thêm loss nhẹ cho mẫu pixel khó cùng một phần pixel ngẫu nhiên để duy trì độ phủ. Nhãn ignore 255 được loại khi lấy mẫu. Hai backbone dùng chung cơ chế và suy luận ở cấu hình cũ. So IoU các lớp nhỏ, chất lượng ranh giới và mIoU gộp. Phép thử lấy ý tưởng chọn điểm khó từ PointRend và đưa vào loss huấn luyện. [Kirillov và cộng sự, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.pdf)

So S4/S5 trực tiếp với S0 trên từng backbone trước khi phối hợp với S1–S3. Ghi thời gian train, điểm Cityscapes, điểm ACDC, mIoU từng thời tiết và IoU từng lớp. Chênh lệch nhỏ cần thêm seed hoặc khoảng tin cậy ghép cặp trước khi kết luận.
