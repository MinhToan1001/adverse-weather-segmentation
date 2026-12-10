# Kết quả và bằng chứng

**[Bảng kết quả thực nghiệm của cả nhóm](COMPARISON.md)** là bảng tra cứu chung. Chọn đường dẫn ở cột Nguồn để xem số liệu gốc, điểm từng lớp hoặc quy tắc chấm của một lượt.

## Kết quả theo đợt

- **SemSHADE v3.1 · Khớp tham số 3×3 (~26.5M–27.4M, Cityscapes train 2.975/val500, 40e, Sliding-Window).** Đã xác minh 3 baseline (`R50 33.14%`, `B2 48.43%`, `DINOv2-S 62.31%`), ablation `v3.0 (53.72%)` và **`SemSHADE v3.1 (64.67% / MS-TTA 66.36%)`** kèm 95% Paired Bootstrap CI. [Bằng chứng SemSHADE v3.1](semshade_v3_seed42/README.md) · [Ma trận 9 notebook](../notebooks/semshade_v3/README.md)
- **DG dựa trên đặc trưng · Cityscapes train2.975/val500.** Đã lưu SegNeXt-B S0/S1/S2, gồm lịch học, checkpoint đã khóa dưới dạng metadata và chỉ số ACDC. [SegNeXt-B](dg_research_segnext_b_seed42/README.md) · [Ma trận notebook](../notebooks/dg_research/README.md)
- **DG v2 · B2.** Bốn chiến thuật dùng 2.380 ảnh train và 595 ảnh validation nội bộ. [Điểm chọn checkpoint](dg_v2_seed42/README.md) · [Đánh giá ACDC](dg_v2_acdc_seed42/README.md)
- **Các lượt kiểm thử B2 trên cùng đợt.** [DG-02 · Độ phân giải](dg02_resolution_seed42/README.md) · [DG-04 · Ngân hàng phong cách](dg04_acdc_seed42/README.md) · [DG-05 · Crop theo lớp](dg05_acdc_seed42/README.md) · [DG-09 · CE + Dice](dg09_acdc_seed42/README.md)
- **Các đối chứng phong cách và gộp dự đoán.** [Paired Delta, Shuffled Delta và Absolute Weather](b2_style_seed42/README.md) · [Gộp Paired Delta với CE + Dice](b2_ensemble_acdc_seed42/README.md)
- **Foundation.** [DINOv2 đóng băng và Rein, thiết kế CLIP](foundation_dinov2_seed42/README.md) · [Kế hoạch và cấu hình](../research/FOUNDATION_PLAN.md)
- **Lịch sử.** [DG v1, B0 K1/K2, B0/B2 có học nhãn ACDC và checkpoint công bố](legacy/README.md)
- **Chẩn đoán và kiểm thử phần mềm.** [Ảnh đêm và chỉ số proxy](dg01_dg03_diagnostics_seed42/README.md) · [Kiểm chứng trainer DG](dg-implementation/README.md) · [Tự động hóa Kaggle](dg-suite-automation/README.md)

## Khi có output mới

1. Tạo một thư mục kết quả với tên mô hình, chiến thuật hoặc đợt chạy và seed. Ghi nguồn ZIP hoặc phiên Kaggle, split, quyền dùng ACDC, epoch đã train, cách chọn best và cấu hình suy luận.
2. Lưu số liệu nhỏ như lịch sử epoch, mIoU theo tập, IoU từng lớp và biên bản hash. Giữ ZIP gốc, weights, optimizer, ảnh/mask và các gói dự đoán trong `outputs/`, `data/` hoặc kho riêng.
3. Thêm hoặc cập nhật dòng trong [bảng chung](COMPARISON.md) khi có bằng chứng. Giữ địa chỉ nguồn cho từng lượt và để trống ô chưa đủ số liệu. Một điểm chạy thử trên ảnh tổng hợp hoặc một tập con nhỏ chỉ có giá trị kiểm thử phần mềm.
