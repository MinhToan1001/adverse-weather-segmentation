# Bằng chứng chuẩn bị module style trên B2

Đây là kiểm thử phần mềm bằng CPU, model random và tensor giả. Không phải kết quả
huấn luyện Cityscapes, không đo mIoU nghiên cứu và không tiêu quota GPU Kaggle.

Đã kiểm tra các phần độc lập với split/recipe v2 của Khang:

- B2 có stage channels64/128/320/512; ngân hàng và phép biến đổi hỗ trợ kích thước này.
- Năm control nhỏ chạy2epoch trên tensor giả; cùng decoder ban đầu, có checksum
  checkpoint từng epoch. Xem `b2_software_qa.json`.
- Style can thiệp trong encoder truyền sang stage tiếp theo. Hook được dọn cả khi
  forward lỗi; inference thường sau đó cho kết quả khớp trước can thiệp.
- SC đối xứng, bỏ void; RC dùng purity mask, chỉ nhóm lớp đã chỉ định và detach
  reference. Gradient tới encoder B2 hữu hạn/khác0; decoder save/load khớp chính xác.
- Kiểm thử resume chung so hai epoch liên tục với lưu/khôi phục sau epoch1 khớp
  weights; test bank không lấy held vào FPS, đối chứng sai cảnh không cùng recording.

Chưa có full trainer SHADE/B2, dữ liệu v2 hoặc benchmark ACDC của phương pháp mới.
Notebook11 vẫn dành riêng pilot B0; không dùng nó thay notebook B2 bằng cách sửa tên.
Khi nhận code v2 mới ghép manifest, weighted CE, augmentation và quy tắc chọn best
vào chung pipeline. [Hướng làm song song và giao diện bàn giao](../../docs/B2_STYLE_PREPARATION.md).
