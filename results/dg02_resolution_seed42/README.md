# DG-02 · SegFormer-B2 ở hai độ phân giải suy luận

Bốn lượt dùng cùng checkpoint SegFormer-B2 baseline **epoch 18, seed 42**, chạy FP32 trên Tesla T4 và trả dự đoán về kích thước nhãn gốc. So sánh 512 × 1024 và 768 × 1536 trên 595 ảnh Cityscapes validation nội bộ và 406 ảnh ACDC validation. [Notebook 08](../../notebooks/dg_followups/08_dg02_resolution_comparison.ipynb) · [Biên bản xác minh](verification.json).

| Tập đánh giá | 512 × 1024 | 768 × 1536 | Chênh lệch (điểm phần trăm) |
| --- | ---: | ---: | ---: |
| Cityscapes validation nội bộ | 74,05% | 74,92% | +0,86 |
| ACDC toàn tập | **50,86%** | 48,46% | **−2,41** |
| ACDC sương mù | 67,18% | 63,83% | −3,35 |
| ACDC đêm | **27,10%** | 23,61% | **−3,49** |
| ACDC mưa | 55,62% | 54,29% | −1,33 |
| ACDC tuyết | 51,64% | 50,25% | −1,39 |

![So sánh mIoU Cityscapes và ACDC theo độ phân giải](comparison.png)

Trên ảnh ACDC ban đêm, IoU của `rider` tăng từ **3,20% lên 9,70%** và recall tăng từ **5,07% lên 14,30%**. IoU xe đạp giảm từ 22,51% xuống 14,80%, xe máy từ 11,22% xuống 5,78% và người đi bộ từ 31,60% xuống 25,78%. Cùng một thay đổi độ phân giải có tác động khác nhau theo lớp. [Kết quả từng lớp](per_class.csv) · [Chênh lệch ở nhóm lớp mục tiêu](target_class_deltas.csv).

Trên ACDC, thời gian đánh giá sau warmup tăng từ **519 lên 696 ms/ảnh** (khoảng 34%). VRAM đỉnh do PyTorch cấp phát tăng từ **1.001 lên 2.108 MiB** (khoảng 2,1 lần). Thời gian này gồm đọc dữ liệu, suy luận, chấm điểm và ghi kết quả. [Bảng thời gian](timing.csv).

**Quyết định DG-02.** Giữ 512 × 1024 làm cấu hình mặc định cho vòng cải thiện tiếp theo. Ở 768 × 1536, mức tăng của lớp `rider` và của Cityscapes validation đi cùng giảm điểm ở cả bốn điều kiện thật của ACDC và chi phí GPU cao hơn. Phép thử đo tác động của độ phân giải **khi suy luận với checkpoint đã có**.

Đã kiểm CRC của ZIP và tính lại điểm từ **2.002 ma trận nhầm lẫn**. Số pixel nhãn chuẩn của từng ảnh khớp với **1.001 cặp ảnh–nhãn local**. Cả 406 ma trận ACDC ở 512 × 1024 khớp byte với baseline DG v2 đã công bố. ZIP Kaggle giữ các panel dự đoán của cùng cảnh ở hai độ phân giải để nhóm xem riêng. [Bảng mIoU](miou.csv) · [Biên bản xác minh](verification.json).
