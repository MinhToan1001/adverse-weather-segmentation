# DG-04 · Tăng cường bằng màu và tương phản của ảnh nguồn

DG-04 kiểm tra một thay đổi trên SegFormer-B2. Với ảnh được chọn để tăng cường, notebook áp dụng phép đổi màu của baseline, rồi điều chỉnh thêm màu và tương phản theo thống kê RGB của một ảnh train ở thành phố khác. Ví dụ, ảnh đường phố ở Aachen có thể nhận một phần sắc màu và tương phản của ảnh ở Zurich. Nội dung cảnh, vị trí các đối tượng và mặt nạ nhãn đi theo ảnh Aachen.

Ngân hàng lấy thống kê từ 2.380 ảnh train Cityscapes. Mỗi ảnh tham chiếu đóng góp độ sáng trung vị và khoảng phân vị 10–90 của từng kênh RGB. Phép chuyển trộn ở mức 50%, với độ lệch trung vị giới hạn ở ±0,12 trên thang 0–1 và hệ số giãn tương phản giới hạn từ 0,75 đến 1,30 trước khi trộn. Phép này thử độ đa dạng về ngoại hình trong dữ liệu nguồn. Khả năng cải thiện trên ảnh đêm thật cần được kiểm tra bằng kết quả ACDC. [Cấu hình](../configs/dg_v2/dg04_style_bank.yaml)

Lượt đối chứng giữ seed 42, khởi tạo của B2 baseline, 20 epoch, Cross Entropy, độ phân giải 512 × 1024, lịch cập nhật và tỷ lệ lượt dùng ảnh tăng cường. Tập validation gồm 595 ảnh từ bốn thành phố giữ riêng trong Cityscapes train gốc. Điểm chọn checkpoint gồm 50% mIoU ảnh sạch và 50% trung bình mIoU của ba nhóm ảnh mô phỏng tối, nhiễu và sương.

Đã kiểm tra trên Cityscapes thật, xem ba ví dụ tăng cường và thử tự tìm đường dẫn khôi phục với ZIP và thư mục đã giải nén. Lượt Kaggle đã hoàn tất 20 epoch và đã được chấm trên 406 ảnh ACDC validation. [Kết quả đã xác minh](../results/dg04_acdc_seed42/README.md)

## Chạy trên Kaggle

1. Import [notebook 10](../notebooks/dg_followups/10_dg04_style_bank.ipynb), gắn **Cityscapes** có `leftImg8bit/train` và `gtFine/train`, chọn GPU, bật Internet và giữ notebook ở chế độ Private. Mã nguồn đã nhúng trong notebook.
2. Giữ `CITYSCAPES_ROOT = None` để tự tìm. Nếu có nhiều bản Cityscapes, dùng Copy path của thư mục `Cityscape` chứa cả `leftImg8bit` và `gtFine`. Giữ `RESUME_INPUT = None` cho lần train mới.
3. Chạy đến `INPUT CHECK PASS` và `GPU SMOKE PASS`. Xem bốn cột của hình minh họa để kiểm tra ảnh gốc, phép RGB baseline, ảnh cho phong cách và kết quả DG-04. Sau đó chọn **Save Version → Save & Run All**.
4. Khi log có `suite_complete` và `20/20 epoch`, tải **`dg04_style_bank_seed42.zip`** ở tab Output. ZIP có biểu đồ học, log, cấu hình, checkpoint `best` và trạng thái để chạy tiếp. Nếu phiên dừng sớm, tải ZIP tiến độ, thêm nó vào phiên mới, điền `RESUME_INPUT` và giữ đúng đường dẫn Cityscapes cũ.

## Đọc kết quả

Sau khi chốt checkpoint, chấm trên cùng 406 ảnh ACDC validation với độ phân giải 512 × 1024, giữ tỷ lệ ảnh, đưa dự đoán về kích thước nhãn gốc, FP32, bỏ nhãn `255` và tắt tăng cường lúc suy luận. So với baseline seed 42 ở epoch 18, đạt **50,86% mIoU toàn tập**, **27,10% mIoU đêm** và **0,73% IoU bầu trời đêm**. Báo thêm kết quả theo thời tiết và nhóm `rider`, xe đạp, xe máy để nhận ra trường hợp một nhóm tăng điểm trong khi nhóm khác giảm. ACDC validation đã được xem trong các vòng chẩn đoán trước, nên so sánh này là kết quả phát triển. [Chẩn đoán ảnh đêm](../results/dg01_dg03_diagnostics_seed42/night_error_report.md)
