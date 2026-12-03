# SegFormer-B2 DG v2 trên ACDC validation

Nghiệm thu ngày 03/12/2026 từ `dg_v2_acdc_evaluation_seed42.zip`. Bốn checkpoint đã được chọn trên Cityscapes validation nội bộ, rồi đánh giá trên cùng 406 ảnh ACDC validation. Mỗi lượt huấn luyện 20 epoch với seed 42 và chỉ dùng ảnh nguồn Cityscapes. [Kết quả huấn luyện và quy tắc chọn checkpoint](../dg_v2_seed42/README.md) · [Notebook đánh giá](../../notebooks/07_evaluate_dg_v2_acdc.ipynb).

| Chiến thuật B2 | Epoch chọn | ACDC tổng | Sương mù (100) | Đêm (106) | Mưa (100) | Tuyết (100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 18 | **50,86%** | 67,18% | 27,10% | **55,62%** | **51,64%** |
| Trọng số lớp | 20 | 50,42% | **67,43%** | 27,08% | 52,99% | 51,34% |
| Tăng cường thời tiết | 18 | 49,51% | 66,47% | 26,57% | 54,56% | 49,71% |
| Thời tiết + trọng số lớp | 20 | 49,68% | 66,12% | **27,35%** | 53,06% | 50,32% |

Điểm toàn tập được tính bằng cách gộp ma trận nhầm lẫn của 406 ảnh rồi lấy trung bình IoU của các lớp có vùng hợp khác 0. Các lượt đều dùng FP32, khung 512 × 1024 giữ tỷ lệ, dự đoán ở kích thước nhãn gốc và bỏ qua nhãn 255. [Bảng tổng](summary.csv) · [IoU từng lớp và số pixel nhãn chuẩn](per_class.csv) · [Chênh lệch giữa các cặp đối chứng](strategy_deltas.csv).

![mIoU theo chiến thuật và thời tiết trên ACDC validation](comparison.png)

## Kết quả đối chứng

- **Baseline đứng đầu toàn tập.** Tăng cường thời tiết riêng giảm **1,35 điểm phần trăm** mIoU và giảm ở cả bốn điều kiện. Trên Cityscapes validation nội bộ, lượt này từng tăng **2,12 điểm** trên ảnh làm tối mô phỏng. Trên ACDC ban đêm, điểm giảm **0,53 điểm** so với baseline.
- **Trọng số lớp có lợi cục bộ.** Dùng riêng, phương pháp tăng **0,25 điểm** ở sương mù và giảm **0,44 điểm** toàn tập. Kết hợp với tăng cường thời tiết, điểm đêm đạt **27,35%**, tăng **0,26 điểm** so với baseline, trong khi điểm toàn tập giảm **1,18 điểm**.
- **Đêm là điều kiện khó nhất ở cả bốn lượt.** Khi kết hợp hai phương pháp, IoU lớp `rider` ban đêm tăng từ **3,20% lên 6,50%**, còn IoU `motorcycle` trên toàn tập giảm từ **31,33% xuống 22,79%**. Bảng từng lớp giúp thấy tác động bị che khuất trong mIoU trung bình.

Đây là kết quả của **một seed trên tập validation**. ACDC đã được xem trong các thử nghiệm lịch sử. Điểm DG v1 dùng cách chia Cityscapes khác, vì vậy so sánh tác động của từng thay đổi dựa trên bốn lượt đối chứng trong bảng này. [Kết quả DG v1](../dg_evaluation_seed42/README.md).

## Kiểm chứng

- Kiểm CRC ZIP và đối chiếu mã băm của bốn checkpoint, cấu hình, danh sách ảnh, metrics và **1.624 ma trận nhầm lẫn**. Xác minh 406 cặp ảnh–nhãn đúng ACDC validation và đối chiếu số pixel từng lớp theo từng ảnh với mask ACDC local.
- Tính lại mIoU, **380 dòng IoU theo lớp và điều kiện**, và mọi chênh lệch trong ba bảng CSV. Kết quả khớp với báo cáo trong ZIP. Phép kiểm chứng dựa trên ma trận lưu từ lượt Kaggle, còn suy luận và độ hiệu chuẩn của xác suất vẫn lấy từ lượt chạy gốc.
- Tổng thời gian bốn bộ chấm điểm là **12,61 phút**, gồm đọc dữ liệu, suy luận, tính điểm và xuất ảnh minh họa. Biên bản ghi mã băm ZIP, checkpoint và metrics. [Biên bản xác minh](verification.json).
