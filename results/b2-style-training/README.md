# SHADE/B2 · audit phiên GPU đầu tiên

Kiểm tra ngày30/11/2026. Kaggle Version1 (`scriptVersionId=375691215`) thất bại
sau665,6giây, ở bước kiểm tra CUDA/tạo ngân hàng, trước vòng train. Chưa có epoch
huấn luyện hoàn tất hoặc mIoU SHADE/B2. Không coi110MB Output là checkpoint đã học.

Lỗi: `TypeError: autocast.__call__() missing 1 required positional argument: 'func'`
tại `make_banks`: context manager đã khởi tạo lại bị gọi như hàm. Sửa thành
`with context:` cho cả CUDA autocast và CPU nullcontext. Thêm regression test
chạy đường tạo ngân hàng thật, roundtrip/hashes, cặp khác recording và chặn target.
Kiểm thử trainer cũ mock ngân hàng nên không bao phủ đường lỗi này.

Main GitHub vẫn `e005ba5`. Nhánh `khang` mới `1fbae1c` bổ sung kết quả bốn lượt
DG-v2 đủ20epoch; không thay trainer, split hoặc optimizer. Đã ghép vào feat1.
Điểm nguồn/dev đó không phải kết quả SHADE và chưa phải ACDC v2.
