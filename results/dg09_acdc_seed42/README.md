# DG-09 · Kết quả CE + Dice trên ACDC validation

So sánh bốn lượt SegFormer-B2 trên cùng **406 ảnh ACDC validation**, gồm 106 ảnh ban đêm. Giữ suy luận **512 × 1024**, FP32, tỷ lệ ảnh, dự đoán ở kích thước nhãn gốc, bỏ nhãn 255 và tắt tăng cường lúc suy luận. Các checkpoint chọn trên Cityscapes validation nội bộ với seed 42. CE, DG-04 và CE + Dice dùng epoch 18. Weighted CE dùng epoch 20. [Kết quả train DG-09](../dg09_ce_dice_seed42/README.md)

| Chỉ số | CE baseline | Weighted CE | CE + Dice | DG-04 |
| --- | ---: | ---: | ---: | ---: |
| mIoU toàn tập | 50,86% | 50,42% | 50,69% | **51,10%** |
| mIoU sương mù | 67,18% | **67,43%** | 67,31% | 66,97% |
| mIoU đêm | 27,10% | 27,08% | 27,33% | **27,57%** |
| mIoU mưa | 55,62% | 52,99% | 55,80% | **55,99%** |
| mIoU tuyết | 51,64% | 51,34% | **52,22%** | 51,86% |
| IoU trung bình ba lớp mục tiêu ban đêm | 12,31% | 14,43% | **14,96%** | 13,72% |

mIoU toàn tập tính từ ma trận nhầm lẫn gộp của 406 ảnh. Vì mỗi lớp có diện tích và tần suất khác nhau theo thời tiết, điểm gộp có thể giảm ngay cả khi điểm của từng nhóm thời tiết tăng. [Bảng điểm theo điều kiện](summary.csv)

## Ba lớp mục tiêu và bầu trời ban đêm

| Lớp | IoU CE | IoU Weighted CE | IoU CE + Dice | Recall CE → CE + Dice | Precision CE → CE + Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Người đi xe (`rider`) | 3,20% | 6,38% | **12,75%** | 5,07% → 30,96% | 8,00% → 17,81% |
| Xe máy | 11,22% | **12,37%** | 11,80% | 12,85% → 14,88% | 47,02% → 36,25% |
| Xe đạp | 22,51% | **24,53%** | 20,34% | 23,57% → 21,37% | 83,42% → 80,76% |
| Bầu trời | 0,73% | 0,04% | **0,84%** | 0,73% → 0,84% | 90,53% → 84,65% |

CE + Dice tăng **2,65 điểm phần trăm** ở IoU trung bình ba lớp so với CE và **0,53 điểm** so với Weighted CE. Mức tăng chủ yếu đến từ `rider`. Xe đạp giảm so với cả hai đối chứng. Xe máy nhích so với CE, với precision giảm. mIoU ban đêm tăng **0,23 điểm**, còn mIoU toàn tập giảm **0,17 điểm** so với CE. Khi tính riêng hai đoạn ghi hình đêm, mIoU Dice tăng **1,38 điểm** ở một đoạn và giảm **0,17 điểm** ở đoạn còn lại. [IoU, recall và precision của 19 lớp](per_class.csv) · [Điểm theo đoạn](night_sequences.csv)

## Đề xuất cho DG-11 và DG-06

Với mục tiêu ưu tiên mIoU toàn cảnh thời tiết xấu, **giữ B2 + CE làm baseline và đưa DG-04 vào vòng kiểm chứng DG-06**. DG-04 là ứng viên đang dẫn ở mIoU toàn tập và ban đêm của bốn lượt này. CE + Dice được giữ làm bằng chứng về khả năng cải thiện lớp `rider`. DoubleConv vẫn chờ bằng chứng về lỗi viền từ các lượt chẩn đoán. Kết quả hiện tại mang tính thăm dò trên một seed và ACDC validation. [Chẩn đoán DG-10](../dg10_night_diagnostics_seed42/README.md)

Đã kiểm mã băm và tính lại số liệu từ **1.624 ma trận nhầm lẫn**, đối chiếu số pixel nhãn với **406 mask ACDC local**. Nghiệm thu dùng dự đoán GPU đã lưu. [Biên bản xác minh](verification.json) · [Điểm theo hai đoạn ghi hình đêm](night_sequences.csv)
