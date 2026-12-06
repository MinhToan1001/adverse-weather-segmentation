# DG-02 · Chạy đối chứng độ phân giải trên Kaggle

Dùng [notebook 08](../notebooks/dg_followups/08_dg02_resolution_comparison.ipynb) để so sánh **512 × 1024** và **768 × 1536** với cùng checkpoint SegFormer-B2 baseline, epoch 18, seed 42. Đây là thử nghiệm suy luận để kiểm tra cải thiện ở ảnh đêm và lớp dễ bị bỏ sót.

## 1. Gắn Input

| Input | Chọn bản nào |
| --- | --- |
| Checkpoint baseline | Output huấn luyện của **notebook 05** chứa `dg_v2_segformer_b2_baseline_weights_seed42 (1).zip`, hoặc thư mục suite đã giải nén. Notebook chấp nhận đường dẫn tới `jobs/baseline/run/best`. |
| Cityscapes | Bản đã dùng khi train DG v2, chứa `leftImg8bit/train` và `gtFine/train`. Notebook lấy đúng 595 ảnh validation nội bộ và chuyển `labelIds` sang `trainIds` trong thư mục làm việc khi cần. |
| ACDC | Dataset đã dùng trong notebook 07, chứa `rgb_anon_trainvaltest` và `gt_trainval`. Notebook dùng 406 ảnh validation. |

Import `08_dg02_resolution_comparison.ipynb` vào Kaggle. Mã đánh giá và danh sách 595 ảnh được nhúng sẵn. Giữ các đường dẫn ở `None` để tự tìm. Nếu Kaggle gắn nhiều bản baseline, notebook đối chiếu SHA-256 của cấu hình và trọng số rồi chọn một bản khớp. Để chọn Input cụ thể, lấy **Copy path** rồi đặt `BASELINE_INPUT`, `CITYSCAPES_ROOT` hoặc `ACDC_ROOT` bằng `Path('...')` trong mục 1.

## 2. Kiểm tra và chạy GPU

1. Chọn **Accelerator → GPU** và bật **Internet** để cài thư viện. Giữ chế độ riêng tư vì kết quả chứa ảnh minh họa của dataset.
2. Chạy đến hết mục 3. Tìm `INPUT CHECK PASS` với **595 Cityscapes + 406 ACDC** và hai dòng `GPU SMOKE PASS` cho `512x1024` và `768x1536`. Nếu thiếu VRAM, log sẽ chỉ rõ kích thước đang thử.
3. Chọn **Save Version → Save & Run All**. Notebook tự chạy 4 lượt theo thứ tự Cityscapes 512, Cityscapes 768, ACDC 512 và ACDC 768. Cả bốn dùng FP32, cùng batch size bằng 1, cùng trọng số và cùng cách tính điểm ở kích thước nhãn gốc.

Sau mỗi lượt, notebook cập nhật `dg02_resolution_progress_seed42.zip`. Nếu cần tiếp tục trong phiên mới, gắn ZIP này làm Input thứ tư và đặt `RESUME_INPUT`. Dùng cùng đường dẫn mount của hai dataset và cùng loại GPU để giữ phép đo thời gian nhất quán. Lượt đã xác minh được bỏ qua, lượt dở chạy lại từ đầu.

## 3. Đọc và bàn giao kết quả

Sau `COMPLETE: 4 evaluations`, tải **`dg02_resolution_comparison_seed42.zip`** ở tab **Output**.

| Tệp | Cách đọc |
| --- | --- |
| `report/miou.csv` và `comparison.png` | mIoU từng tập và từng thời tiết. Δ dương nghĩa là 768 × 1536 đạt điểm cao hơn. |
| `report/per_class.csv` và `target_class_deltas.csv` | IoU, recall, precision và số pixel nhãn chuẩn. Bảng delta tập trung vào `rider`, `bicycle`, `motorcycle`, `truck` và `person`. |
| `report/timing.csv` | Thời gian warmup riêng. Thời gian đánh giá gồm đọc ảnh, dự đoán, chấm điểm và ghi kết quả. VRAM là phần bộ nhớ đỉnh PyTorch cấp phát trong lượt đo. |
| `report/verification.json` | Kiểm tra số ảnh, mã băm checkpoint, cùng số pixel nhãn chuẩn từng ảnh và ma trận nhầm lẫn đã tái tính điểm. |
| `evaluations/*/panels/night.png` | Dùng hai panel ACDC ban đêm để so dự đoán trên cùng một ảnh. |

Lấy **kết quả 512 × 1024 trong ZIP này** làm mốc tính delta. Số 50,86% và 27,10% từ lần đánh giá trước là mốc tham khảo lịch sử. Quyết định sau DG-02 dựa vào IoU và recall của nhóm lớp mục tiêu, mIoU toàn tập và chi phí GPU. [Ticket DG-02](../research/DG_IMPROVEMENT_BACKLOG.md#dg-02--kiểm-thử-độ-phân-giải-trên-cùng-checkpoint)
