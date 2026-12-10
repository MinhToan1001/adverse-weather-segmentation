# SegNeXt-B · Nghiên cứu DG · seed 42

S0, S1 và S2 đều đủ 20 epoch. Mỗi lượt học toàn bộ 2.975 ảnh Cityscapes và chọn epoch 18 theo mIoU trên 500 ảnh validation. ACDC chỉ dùng để chấm checkpoint đã khóa. S3 chưa có output đã xác minh.

- **S0** dùng pipeline chung với augmentation và CE + Dice. [Đường học](s0/learning_curves.csv) · [mIoU](s0/metrics.json) · [IoU từng lớp](s0/per-class-iou.csv) · [Kiểm chứng](s0/verification.json)
- **S1** thêm căn chỉnh hiệp phương sai đặc trưng. [Đường học](s1/learning_curves.csv) · [mIoU](s1/metrics.json) · [IoU từng lớp](s1/per-class-iou.csv) · [Kiểm chứng](s1/verification.json)
- **S2** thêm ràng buộc tương phản theo lớp. [Đường học](s2/learning_curves.csv) · [mIoU](s2/metrics.json) · [IoU từng lớp](s2/per-class-iou.csv) · [Kiểm chứng](s2/verification.json)

Mỗi biên bản ghi tên hai ZIP Kaggle, SHA-256 của checkpoint, config, manifest và metrics. Đã đối chiếu cả 20 epoch, kiểm hash của ba checkpoint trực tiếp trong ZIP rồi tính lại mIoU gộp và IoU từng lớp từ 406 ma trận nhầm lẫn mỗi lượt. Notebook chấm bằng FP32, khung 512 × 1024, đưa dự đoán về kích thước gốc và tắt TTA. Kiểm chứng này đọc dữ liệu đã lưu từ lượt chạy GPU.

[Bảng so sánh chung](../COMPARISON.md) · [Cấu hình và notebook của cả ba kiến trúc](../../notebooks/dg_research/README.md)
