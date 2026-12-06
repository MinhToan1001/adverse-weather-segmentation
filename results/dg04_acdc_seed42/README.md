# DG-04 · Kết quả ACDC validation

Hai checkpoint SegFormer-B2, cùng chọn ở epoch 18 với seed 42, được so trên đúng 406 cặp ảnh–nhãn ACDC validation. Suy luận dùng khung 512 × 1024 giữ tỷ lệ, FP32, trả dự đoán về kích thước nhãn gốc, bỏ qua nhãn 255 và tắt tăng cường lúc suy luận. Cả hai checkpoint được chọn trên Cityscapes validation nội bộ trước khi chấm ACDC. [Kết quả huấn luyện DG-04](../dg04_style_bank_seed42/README.md)

| Điều kiện | Số ảnh | B2 baseline | B2 + DG-04 | Chênh lệch mIoU (điểm phần trăm) |
| --- | ---: | ---: | ---: | ---: |
| Toàn tập | 406 | 50,86% | **51,10%** | **+0,24** |
| Sương mù | 100 | 67,18% | 66,97% | −0,21 |
| Ban đêm | 106 | 27,10% | **27,57%** | **+0,47** |
| Mưa | 100 | 55,62% | 55,99% | +0,36 |
| Tuyết | 100 | 51,64% | 51,86% | +0,22 |

### Các lớp mục tiêu ban đêm

| Lớp | IoU baseline | IoU DG-04 | Chênh lệch (điểm phần trăm) |
| --- | ---: | ---: | ---: |
| `rider` | 3,20% | 5,63% | +2,43 |
| Xe máy | 11,22% | 12,33% | +1,10 |
| Xe đạp | 22,51% | 23,20% | +0,69 |
| Người đi bộ | 31,60% | 30,95% | −0,64 |
| Bầu trời | 0,73% | 0,15% | −0,58 |

Recall và precision đều tăng ở `rider`, xe đạp và xe máy. DG-04 nhận đúng **8,77%** pixel `rider` thật, tăng từ **5,07%**. Tỷ lệ dự đoán `rider` chính xác tăng từ **8,00% lên 13,60%**. Mức tuyệt đối vẫn thấp. Bầu trời giảm cả IoU lẫn recall, nên vấn đề nhầm vùng lớn phát hiện ở DG-01 vẫn còn. [IoU, recall và precision của 19 lớp](per_class.csv)

Mức tăng mIoU ban đêm cùng chiều ở cả hai đoạn ghi hình, **+0,37** và **+0,40** điểm phần trăm khi chấm từng đoạn riêng. Điểm gộp 106 ảnh được tính từ tổng ma trận nhầm lẫn nên có thể khác mức trung bình của hai đoạn. Kết quả vẫn là thăm dò trên một seed và hai đoạn ghi hình đêm của ACDC validation. Giữ baseline làm mốc. Có thể đưa DG-04 vào vòng xác nhận nhiều seed sau khi có kết quả DG-05 trên một lượt chỉ thay cách cắt ảnh. [Điểm theo đoạn](night_sequences.csv)

Đã kiểm CRC, mã băm checkpoint và kết quả, tính lại chỉ số từ **812 ma trận nhầm lẫn** của hai lượt và đối chiếu số pixel nhãn theo lớp với **406 mask ACDC local**. Việc nghiệm thu sử dụng dự đoán đã lưu từ Kaggle. [Bảng mIoU](summary.csv) · [Biên bản xác minh](verification.json)
