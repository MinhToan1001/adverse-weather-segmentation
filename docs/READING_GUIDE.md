# Đọc code theo luồng của một ảnh

Bắt đầu từ [README](../README.md) và chọn đúng đợt ở [mục lục notebook](../notebooks/README.md).

1. **Ghép ảnh và mask.** [preparation.py](../src/data/preparation.py) chuẩn bị danh sách ảnh–mask và chuyển nhãn. [labels.py](../src/data/labels.py) định nghĩa 19 lớp và giá trị bỏ qua 255. [Quy ước dữ liệu](DATA_CONTRACT.md)
2. **Tiền xử lý.** [preprocessing.py](../src/data/preprocessing.py) xử lý kích thước, tỷ lệ và normalization. [dataset.py](../src/data/dataset.py) áp dụng hình học đồng bộ cho ảnh và mask. [augmentation](../src/data/augmentations/) thay đổi ngoại hình ảnh nguồn.
3. **Chạy qua kiến trúc.** Chọn file trong [danh mục model](../src/models/README.md). [registry.py](../src/models/registry.py) chọn kiến trúc, khởi tạo encoder và nạp checkpoint.
4. **Huấn luyện và chọn best.** Luồng nghiên cứu ba model ghép cấu hình tại [experiments/dg_research.py](../src/experiments/dg_research.py). [train.py](../src/training/train.py) quản lý vòng lặp, còn [research_dg.py](../src/training/research_dg.py) áp dụng các chiến thuật S0–S3. [checkpoints.py](../src/training/checkpoints.py) lưu và khôi phục best/last.
5. **Đánh giá.** [evaluate_dg_research.py](../scripts/evaluate_dg_research.py) mở checkpoint đã khóa và chạy trên ACDC validation. [runner.py](../src/evaluation/runner.py) xuất metrics và ảnh, [metrics.py](../src/evaluation/metrics.py) tính IoU từ ma trận nhầm lẫn. Kết quả nằm trong [bảng chung](../results/COMPARISON.md).
6. **Xem bản demo.** [web/server.mjs](../web/server.mjs) phục vụ giao diện và API. [web/worker.py](../web/worker.py) nạp weights và gọi [inference.py](../src/inference.py). [Hướng dẫn demo](../web/README.md)

DG v1 có [runner riêng](../scripts/run_dg_suite.py). DG v2 có [cấu hình theo đợt](../configs/dg_v2/) và [trainer riêng](../src/training/dg_v2.py) cho cách chọn checkpoint trên 595 ảnh nguồn nội bộ. Dùng đúng đường dẫn của đợt cũ khi truy vết hoặc resume.
