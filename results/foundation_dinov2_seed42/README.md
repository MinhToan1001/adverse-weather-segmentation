# Foundation DINOv2 · kết quả seed 42

Ngày 10/12/2026, ZIP `foundation_dinov2_seed42.zip` đã qua kiểm tra, trạng thái `suite_complete`. Cả hai lượt đều đủ **20 epoch**. Lượt Rein chạy qua hai phiên Kaggle (dừng sau epoch 5 và chạy tiếp từ epoch 6).

[Biên bản xác minh](verification.json) · [Bảng điểm](summary.csv) · [Lịch sử 40 epoch](learning_curves.csv) · [IoU từng lớp](per_class_dev.csv) · [Kế hoạch nghiên cứu](../../research/FOUNDATION_PLAN.md)

[Báo cáo](../../research/FOUNDATION_REPORT.md) · [Notebook DINOv2](../../notebooks/foundation/08_foundation_dinov2.ipynb) · [Notebook CLIP](../../notebooks/foundation/09_foundation_clip_text.ipynb) · [Bảng kết quả chung](../COMPARISON.md)

## Kết quả dùng để chọn checkpoint

Cùng giao thức với B2 DG v2: **595 ảnh Cityscapes val nội bộ**, tách theo thành phố. Điểm chọn = 50% mIoU ảnh sạch + 50% trung bình mIoU ba biến thể tổng hợp. Không dùng ảnh ACDC khi train hay chọn checkpoint.

| Mô hình | Tham số train | Epoch tốt nhất | Sạch | Làm tối | Nhiễu | Sương mờ | Điểm chọn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 DG v2 baseline (tham chiếu) | toàn bộ | 18 | 74,05% | 60,67% | 67,41% | 73,19% | 70,57% |
| DINOv2-B/14 đóng băng + head | 2,44 triệu | 20 | 76,94% | 67,65% | 72,34% | 76,63% | 74,57% |
| DINOv2-B/14 + Rein + head | 3,79 triệu | 20 | **78,00%** | **69,62%** | **73,55%** | **77,70%** | **75,81%** |

- **Chỉ backbone DINOv2 đóng băng** đã hơn B2 baseline **4,00 điểm** điểm chọn. Mức tăng lớn nhất là ảnh làm tối (+6,98 điểm).
- **Thêm Rein** (1,35 triệu tham số) tăng thêm **1,24 điểm** điểm chọn, mạnh nhất ở ảnh làm tối (+1,97). Trên ảnh làm tối, motorcycle tăng 7,22 điểm IoU và rider tăng 4,16 điểm. Trên ảnh sạch và ảnh làm tối, không lớp nào giảm quá 0,11 điểm.
- So với B2 baseline, Rein cao hơn ở **cả 19 lớp** trên ảnh sạch lẫn ảnh làm tối. Trên ảnh làm tối, train tăng 24,87 điểm, motorcycle tăng 15,73 điểm và bus tăng 14,96 điểm.
- Cả hai lượt đạt điểm tốt nhất ở epoch cuối. Đường học của Rein chậm lại rõ: 75,34% ở epoch 14 và 75,81% ở epoch 20. Giữ 20 epoch để công bằng với B2.
- Đây là một seed và là điểm val nội bộ trên nhiễu tổng hợp. Cần đánh giá trên ACDC val406 trước khi kết luận về thời tiết thật.

## Xác minh ZIP và cấu hình

- Đọc đủ 3.119 tệp để kiểm CRC. 86 file source khớp mã băm ghi lúc chạy. Từ đó tới nay, repo chỉ đổi `scripts/build_foundation_notebooks.py` (sửa lỗi resume trong notebook, không đụng code train).
- Manifest có 2.380 ảnh train và 595 ảnh val, không trùng thành phố, chỉ có ảnh Cityscapes. Có đủ 2.975 mask đã chuyển nhãn. 4 file đã khóa (2 manifest, 2 cấu hình train) khớp mã băm.
- Hai lượt dùng cùng DINOv2 revision `f9e44c81` và cùng mã băm trọng số. Checkpoint chỉ chứa tham số train (head, cộng Rein ở lượt 2), không chứa backbone. Số tham số khớp `initialization.json`.
- Nhật ký đủ epoch 1–20, có val ở các epoch chẵn. Tính lại điểm chọn từ mIoU từng biến thể khớp số đã ghi. Checkpoint best và last khớp epoch, bước tối ưu và mã băm trong `checkpoint.json`. Best trùng last vì cùng epoch 20.
- Số lần cập nhật: 5.960 (đóng băng) và 5.958 (Rein) trên 5.960 dự kiến. Bước kiểm tra xác minh tính nhất quán của điểm, không chạy lại suy luận.

## Thời gian ghi trong nhật ký

| Lượt | Huấn luyện | Tổng thời gian epoch (gồm val) | Bộ nhớ GPU cao nhất |
| --- | ---: | ---: | ---: |
| DINOv2 đóng băng | 2,48 giờ | 6,40 giờ | 1,61 GiB |
| DINOv2 + Rein | 4,82 giờ | 8,59 giờ | 3,15 GiB |

Tổng thời gian epoch không gồm cài đặt, tải backbone và đóng ZIP. Giữ ZIP gốc trong `outputs/kaggle/` để chạy đánh giá ACDC.

Tái tạo: `python -m scripts.verify_foundation outputs/kaggle/foundation_dinov2_seed42.zip --out results/foundation_dinov2_seed42`.
