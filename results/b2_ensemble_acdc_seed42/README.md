# SegFormer-B2 · Gộp Paired Delta và CE + Dice

Bản gộp lấy trung bình 50/50 xác suất của hai checkpoint epoch 18 trên cùng 406 ảnh ACDC validation. Cả hai checkpoint đã học Cityscapes theo giao thức DG của nhóm. Notebook 16 suy luận ở 512 × 1024, giữ tỷ lệ, đưa dự đoán về kích thước gốc, dùng FP32 và bỏ nhãn 255. [Notebook đánh giá](../../notebooks/dg_followups/16_evaluate_b2_ensemble.ipynb)

| mIoU | Baseline CE | Paired Delta | CE + Dice | Bản gộp | Chênh so với CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toàn tập, 406 ảnh | 50,86% | 51,13% | 50,69% | **51,31%** | +0,45 điểm |
| Sương mù, 100 ảnh | 67,18% | 66,16% | 67,31% | **67,40%** | +0,22 điểm |
| Ban đêm, 106 ảnh | 27,10% | 27,33% | 27,33% | **27,74%** | +0,64 điểm |
| Mưa, 100 ảnh | 55,62% | 56,65% | 55,80% | **56,76%** | +1,14 điểm |
| Tuyết, 100 ảnh | 51,64% | 51,76% | 52,22% | **52,37%** | +0,73 điểm |

Bản gộp dẫn điểm mIoU so với CE và hai checkpoint thành phần trên toàn tập và cả bốn nhóm thời tiết. Mức hơn checkpoint đơn tốt nhất trên toàn tập là **+0,17 điểm phần trăm**. Tính lại trên 5.000 lượt lấy mẫu theo đoạn ghi hình và phân tầng thời tiết cho khoảng tin cậy 95% **[−0,06; +0,85] điểm** so với CE và **[−0,22; +0,59] điểm** so với Paired Delta. Cả hai khoảng chứa 0. Kết quả mang tính thăm dò trên một seed, với 21 đoạn ghi hình, trong đó có hai đoạn đêm. [Số liệu gốc](summary.csv) · [Khoảng tin cậy](paired_bootstrap.csv) · [Điểm từng đoạn đêm](night_recordings.csv)

## Thay đổi theo lớp và chi phí

| IoU ban đêm | Baseline CE | Bản gộp | Chênh lệch |
| --- | ---: | ---: | ---: |
| Người đi xe (`rider`) | 3,20% | 12,75% | +9,55 điểm |
| Xe máy | 11,22% | 12,16% | +0,94 điểm |
| Xe đạp | 22,51% | 22,46% | −0,06 điểm |
| Trung bình ba lớp | 12,31% | 15,79% | +3,48 điểm |

So với CE, bản gộp đạt **25/33 tiêu chí**. Trên toàn tập, IoU giảm ở mặt đường (−1,08 điểm), xe tải (−2,59), xe buýt (−0,86) và tàu (−0,88). Ban đêm, precision xe máy giảm 3,96 điểm, tức một phần nhỏ hơn trong các pixel dự đoán là xe máy thực sự đúng. Xe đạp giảm nhẹ ở IoU, recall và precision. [Chi tiết 19 lớp](per_class.csv) · [Bảng từng tiêu chí](quality_gates.csv)

Mức bộ nhớ GPU cấp phát đỉnh tăng từ khoảng **1.000 MiB** với Paired Delta lên **1.258 MiB** khi gộp. Thời gian lưu trong ZIP đo cả đọc ảnh, tính điểm và xuất hình, qua một lượt chạy cho mỗi phương án. Chưa có số đo độ trễ suy luận riêng. [Số đo GPU](timing.csv)

Giữ bản gộp làm thí nghiệm kết hợp đã hoàn tất. Mức cải thiện mIoU còn nhỏ, một số lớp giảm và kết quả hiện dựa trên một seed, nên chưa đủ bằng chứng để chọn bản gộp thay cho model đơn mặc định.

Đối chiếu mã băm của hai checkpoint và tính lại chỉ số từ 1.624 ma trận nhầm lẫn của bốn phương án. Tổng pixel từng lớp của mỗi ảnh khớp với 406 mask ACDC gốc. [Biên bản xác minh](verification.json)
