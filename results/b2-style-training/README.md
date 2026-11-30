# SHADE/B2 · audit các phiên GPU

## Epoch1 quan sát trong Kaggle editor ngày30/11

Output lưu trong editor xác nhận bank128/128, CUDA preflight đạt (9,12GB peak),
đủ1190batch epoch1 trên Tesla T4, và đã tính dev: sạch60,44%, low-light38,62%,
noise52,17%, haze60,26%; selection55,39%. Đây là số đọc từ output của editor,
chưa được đối chiếu lại với bộ checkpoint/artifact và không phải điểm ACDC.

Sau khi trainer commit epoch1, renderer dùng bảng tên dành riêng cho bốn arm
của Khang nên gặp KeyError shade_b2. Nhánh finally cũ lặp lại lỗi report trước
khi export ZIP. Sửa renderer nhận tên arm mở rộng và bắt buộc export checkpoint
trong finally riêng, kể cả khi report lỗi. Thêm test report/plot thật cho cả
bốn style arm và test giữ ZIP khi report thất bại.

Lệnh kiểm tra trực tiếp tại lần xem này cho thấy kernel hiện tại đã mới:
working rỗng, không có checkpoint.json, ARM chưa chạy. Vì vậy chưa xác nhận
khôi phục được checkpoint epoch1; output cũ hiển thị trong editor không phải
bằng chứng weights còn trong workspace mới. Cần kiểm tra Output đã lưu hoặc
ZIP người dùng tải trước khi quyết định chạy lại.

## Phiên GPU đầu tiên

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
