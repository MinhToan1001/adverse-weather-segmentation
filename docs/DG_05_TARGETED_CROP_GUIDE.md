# DG-05 · Giữ người đi xe, xe máy và xe đạp trong vùng cắt

DG-05 hỏi liệu chọn vùng cắt theo nhãn Cityscapes train có giúp mô hình bỏ sót ít vật thể hơn trên ảnh đêm. Trước khi train, phép thử trên 2.380 mask đã tăng số vùng cắt có đủ 64 pixel của `rider`, xe đạp và xe máy lần lượt **19, 42 và 17** so với cắt ngẫu nhiên. Đây là số đo về dữ liệu đưa vào mô hình. [Kiểm thử trên mask](../results/dg05_crop_pilot_seed42/README.md)

Lượt GPU giữ SegFormer-B2, seed 42, cùng khởi tạo, Cross Entropy, tăng cường màu, cách chia Cityscapes, kích thước 512 × 1024 và 20 epoch của baseline. Với xác suất 0,5, chương trình tìm vùng cắt ưu tiên một trong ba lớp sau resize. Ảnh và nhãn dùng cùng vị trí cắt. Khi ảnh thiếu lớp phù hợp, dùng vùng cắt ngẫu nhiên. Luồng ngẫu nhiên của thao tác chọn theo nhãn tách riêng để giữ cách lấy mẫu resize và lật của baseline. [Cấu hình DG-05](../configs/dg_v2/dg05_targeted_crop.yaml)

## Chạy trên Kaggle

1. Import [notebook 12](../notebooks/dg_followups/12_dg05_targeted_crop.ipynb) và thêm **Cityscapes** chứa `leftImg8bit/train` và `gtFine/train`. Mã nguồn đã nhúng. Chọn GPU, bật Internet và giữ notebook Private vì có ảnh minh họa.
2. Để `CITYSCAPES_ROOT = None` cho tự tìm. Nếu có nhiều bản, dùng Copy path của thư mục `Cityscape` chứa hai thư mục con `leftImg8bit` và `gtFine`. Giữ `RESUME_INPUT = None` khi chạy mới.
3. Chạy đến `INPUT CHECK PASS` và `GPU SMOKE PASS`. Notebook hiển thị ví dụ chọn crop trên ảnh thật và xác minh trọng số khởi tạo khớp baseline. Chọn **Save Version → Save & Run All** để chạy nền.
4. Khi log báo `suite_complete` và `20/20 epoch`, tải **`dg05_targeted_crop_seed42.zip`** ở tab Output. ZIP lưu checkpoint và log sau mỗi epoch hoàn tất. Nếu phiên dừng sớm, gắn ZIP tiến độ vào phiên mới, điền `RESUME_INPUT` và giữ nguyên đường dẫn Cityscapes.

`history.jsonl` ghi số lần mỗi lớp được chọn, số vùng cắt đáp ứng ngưỡng 64 pixel và số pixel của lớp được chọn. Lượt 20 epoch và đánh giá trên 406 ảnh ACDC validation đã hoàn tất. Báo cáo có mIoU toàn tập, mIoU đêm, IoU, recall và precision từng lớp. [Kết quả ACDC đã xác minh](../results/dg05_acdc_seed42/README.md)
