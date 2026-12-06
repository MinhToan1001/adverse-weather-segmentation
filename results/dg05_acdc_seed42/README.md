# DG-05 · Kết quả ACDC validation

Ba lượt SegFormer-B2 dùng seed 42 và checkpoint epoch 18 đã chọn trên Cityscapes validation nội bộ. Các lượt được chấm trên cùng 406 cặp ACDC validation, với 512 × 1024 giữ tỷ lệ, suy luận FP32, dự đoán ở kích thước nhãn gốc, bỏ nhãn 255 và tắt tăng cường lúc suy luận. DG-05 chỉ thay cách cắt ảnh lúc train. [Kết quả train](../dg05_targeted_crop_seed42/README.md) · [Đối chứng DG-04](../dg04_acdc_seed42/README.md)

| Điều kiện | Số ảnh | Baseline | DG-04 | DG-05 | DG-05 so với baseline (điểm phần trăm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toàn tập | 406 | 50,86% | **51,10%** | 50,55% | −0,31 |
| Sương mù | 100 | 67,18% | 66,97% | 66,91% | −0,27 |
| Ban đêm | 106 | 27,10% | **27,57%** | 26,51% | −0,58 |
| Mưa | 100 | 55,62% | 55,99% | 54,39% | −1,24 |
| Tuyết | 100 | 51,64% | 51,86% | 51,51% | −0,14 |

## Ba lớp mục tiêu ban đêm

| Lớp | IoU baseline → DG-05 | Recall baseline → DG-05 | Precision baseline → DG-05 |
| --- | ---: | ---: | ---: |
| Người đi xe (`rider`) | 3,20% → 6,72% | 5,07% → 11,41% | 8,00% → 14,07% |
| Xe đạp | 22,51% → 28,04% | 23,57% → 29,91% | 83,42% → 81,74% |
| Xe máy | 11,22% → 0,80% | 12,85% → 0,83% | 47,02% → 20,38% |

DG-05 bỏ sót ít pixel `rider` và xe đạp hơn. Xe đạp tăng recall đồng thời giảm nhẹ precision, còn `rider` tăng cả hai. Xe máy giảm mạnh cả recall lẫn precision. Khoảng 45,12% pixel xe máy thật bị gọi là ô tô, tăng từ 37,52% ở baseline. IoU trung bình đều ba lớp mục tiêu ban đêm giảm từ **12,31% xuống 11,85%**. DG-04 đạt **13,72%** với cùng cách tính. [Kết quả 19 lớp](per_class.csv)

Ngoài nhóm mục tiêu, IoU bầu trời ban đêm tăng từ 0,73% lên 9,01%. Khi tách theo đoạn ghi hình, DG-05 tăng 0,19 điểm mIoU ở một đoạn và giảm 0,54 điểm ở đoạn còn lại. Đây là quan sát của một seed. Ưu tiên **DG-04 so với baseline** ở DG-06 vì DG-04 tăng mIoU toàn tập, mIoU đêm và IoU trung bình của nhóm mục tiêu trong lượt này. [Theo từng đoạn ghi hình đêm](night_sequences.csv)

Đã tính lại điểm từ **1.218 ma trận nhầm lẫn** của ba lượt, kiểm mã băm và so số pixel nhãn theo lớp với **406 mask ACDC local**. Biên bản dùng dự đoán GPU đã lưu. [Bảng tổng hợp](summary.csv) · [Biên bản xác minh](verification.json)
