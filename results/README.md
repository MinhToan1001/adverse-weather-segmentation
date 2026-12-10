# Kết quả và bằng chứng

**[Bảng kết quả thực nghiệm của cả nhóm](COMPARISON.md)** là bảng tra cứu chung. Chọn đường dẫn ở cột Nguồn để xem số liệu gốc, điểm từng lớp hoặc quy tắc chấm của một lượt.

## Kết quả theo đợt

- **DG dựa trên đặc trưng · Cityscapes train2.975/val500.** Đã lưu SegNeXt-B S0/S1/S2, gồm lịch học, checkpoint đã khóa dưới dạng metadata và chỉ số ACDC. [SegNeXt-B](dg_research_segnext_b_seed42/README.md) · [Ma trận notebook](../notebooks/dg_research/README.md)
- **DG v2 · B2.** Bốn chiến thuật dùng 2.380 ảnh train và 595 ảnh validation nội bộ. [Điểm chọn checkpoint](dg_v2_seed42/README.md) · [Đánh giá ACDC](dg_v2_acdc_seed42/README.md)
- **Các lượt kiểm thử B2 trên cùng đợt.** [DG-02 · Độ phân giải](dg02_resolution_seed42/README.md) · [DG-04 · Ngân hàng phong cách](dg04_acdc_seed42/README.md) · [DG-05 · Crop theo lớp](dg05_acdc_seed42/README.md) · [DG-09 · CE + Dice](dg09_acdc_seed42/README.md)
- **Các đối chứng phong cách và gộp dự đoán.** [Paired Delta, Shuffled Delta và Absolute Weather](b2_style_seed42/README.md) · [Gộp Paired Delta với CE + Dice](b2_ensemble_acdc_seed42/README.md)
- **Foundation.** [DINOv2 đóng băng và Rein, thiết kế CLIP](foundation_dinov2_seed42/README.md) · [Kế hoạch và cấu hình](../research/FOUNDATION_PLAN.md)
- **DG v1 · B2 và DeepLabV3+ (R50).** [Sáu checkpoint và đánh giá hai tập](dg_evaluation_seed42/README.md) · [Đường học B2](dg_segformer_b2_seed42/README.md) · [Đường học DeepLab](dg_deeplabv3plus_resnet50_seed42/README.md)
- **Lịch sử.** [B0 K1/K2](cv_comparison_seed42/README.md) · [B0/B2 có học nhãn ACDC, Mask2Former và checkpoint công bố](legacy/README.md)
- **Chẩn đoán và kiểm thử phần mềm.** [Ảnh đêm và chỉ số proxy](dg01_dg03_diagnostics_seed42/README.md) · [Kiểm chứng trainer DG](dg-implementation/README.md) · [Tự động hóa Kaggle](dg-suite-automation/README.md)

## Khi có output mới

1. Tạo một thư mục kết quả với tên mô hình, chiến thuật hoặc đợt chạy và seed. Ghi nguồn ZIP hoặc phiên Kaggle, split, quyền dùng ACDC, epoch đã train, cách chọn best và cấu hình suy luận.
2. Lưu số liệu nhỏ như lịch sử epoch, mIoU theo tập, IoU từng lớp và biên bản hash. Giữ ZIP gốc, weights, optimizer, ảnh/mask và các gói dự đoán trong `outputs/`, `data/` hoặc kho riêng.
3. Thêm hoặc cập nhật dòng trong [bảng chung](COMPARISON.md) khi có bằng chứng. Giữ địa chỉ nguồn cho từng lượt và để trống ô chưa đủ số liệu. Một điểm chạy thử trên ảnh tổng hợp hoặc một tập con nhỏ chỉ có giá trị kiểm thử phần mềm.
