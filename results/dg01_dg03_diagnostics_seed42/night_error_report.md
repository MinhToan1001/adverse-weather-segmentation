# DG-01 · Phân tích lỗi ACDC ban đêm

Phân tích cùng 106 ảnh ACDC night validation. So sánh baseline 512 × 1024, lượt thời tiết + trọng số lớp, và cùng checkpoint baseline ở 768 × 1536. Đã xác minh 318 ma trận từng ảnh bằng SHA-256. Ba lượt có cùng số pixel nhãn chuẩn theo lớp và theo ảnh. [Biên bản xác minh](verification.json) · [Số liệu theo lớp](night_per_class.csv).

| Lớp | Ảnh có nhãn lớp này | IoU baseline | Recall | Precision | Hai nhãn hay bị dự đoán nhầm nhất |
| --- | ---: | ---: | ---: | ---: | --- |
| Người điều khiển xe (`rider`) | 25 | 3,20% | 5,07% | 8,00% | Xe máy, tòa nhà |
| Xe đạp | 34 | 22,51% | 23,57% | 83,42% | Vỉa hè, tòa nhà |
| Xe máy | 17 | 11,22% | 12,85% | 47,02% | Ô tô, mặt đường |
| Xe tải | 7 | 2,54% | 12,62% | 3,09% | Tòa nhà, ô tô |
| Người đi bộ | 57 | 31,60% | 45,60% | 50,72% | Tòa nhà, cây cối |

- **Xe đạp hay bị bỏ sót.** Recall 23,57% đi cùng precision 83,42%. Có 130.941 pixel xe đạp bị gán thành vỉa hè và 118.789 pixel bị gán thành tòa nhà.
- **Lớp `rider` gặp cả bỏ sót lẫn báo nhầm.** Kết hợp thời tiết và trọng số lớp nâng recall lên 17,15%, precision lên 9,46%, và IoU lên 6,50%. Mức precision thấp cho thấy lỗi báo nhầm vẫn đáng kể.
- **Tăng độ phân giải có tác động khác nhau giữa các lớp.** 768 × 1536 tăng IoU `rider` lên 9,70%. Recall xe đạp giảm xuống 15,41% và recall xe máy giảm xuống 6,65%. [Đối chứng DG-02](../dg02_resolution_seed42/README.md).

## Kết quả rà 9 panel từ Kaggle

ZIP `dg01_night_review_seed42.zip` có đủ 9 panel đúng [danh sách ảnh đã chốt](night_error_samples.csv) gồm 5 ảnh có nhiều pixel bị bỏ sót, 3 ảnh lấy mẫu cố định và một cảnh tham chiếu. Metadata khớp checkpoint baseline epoch 18 và canvas 512 × 1024. Số liệu bên dưới lấy từ ma trận baseline đã xác minh trong lượt đánh giá ACDC, rồi đối chiếu số pixel nhãn với mask local của từng ảnh. [Kiểm tra ZIP](night_review_verification.json) · [Số liệu theo ảnh](night_review_examples.csv).

| Cảnh | Lớp mục tiêu | Quan sát và đối chiếu ma trận |
| --- | --- | --- |
| `GOPR0356_frame_000339` | `rider` | Có xe và người điều khiển ở bên phải. Vùng dự đoán giữ hình xe rõ hơn hình người. 5.420/5.654 pixel `rider` bị gán thành xe máy. |
| `GOPR0351_frame_000141` | Xe đạp | Dãy xe đạp sát mặt tiền và vỉa hè bị mất nhiều vùng dù nhìn thấy dưới ánh đèn. 72.321/132.914 pixel xe đạp bị gán thành vỉa hè. |
| `GOPR0356_frame_000458` | Xe máy | Xe đỗ bên phải bị gộp vào nền. Toàn bộ 33.080 pixel xe máy bị bỏ sót, trong đó 22.091 pixel bị gán thành mặt đường. |
| `GOPR0351_frame_000745` | Xe tải | Cảnh có nhiều nguồn sáng và các phương tiện gần nhau. Xe tải mất nhãn, với 3.499/9.756 pixel bị gán thành xe buýt. |
| `GOPR0356_frame_000452` | Người đi bộ | Người ở rìa phải hiện rõ trên nhãn nhưng phần lớn mất trong dự đoán. Baseline chỉ nhận đúng 59/50.231 pixel của lớp này trong ảnh. |

Các panel `GOPR0356_frame_000414`, `GOPR0351_frame_000071`, `GOPR0351_frame_000047` và `GOPR0351_frame_000033` còn cho thấy nhiều vùng trời tối bị gán thành cây hoặc hòa vào tòa nhà. Trên toàn bộ 106 ảnh đêm, baseline đạt **0,73% IoU bầu trời**. Trong pixel bầu trời thật, **61,77% bị gán thành tòa nhà** và **33,75% thành cây cối**. Cùng baseline đạt **90,07% IoU bầu trời** trên Cityscapes làm tối mô phỏng. [Thống kê bầu trời trên bốn lượt](night_sky_diagnostic.csv) · [Điểm từng lớp trên Cityscapes](../dg_v2_seed42/per_class_dev.csv).

## Quyết định sau DG-01

**Ưu tiên DG-04** nếu mục tiêu là cải thiện mIoU toàn cảnh đêm. Lỗi xuất hiện cả ở các vùng lớn như bầu trời, đường và vỉa hè. Với DG-04, giữ 512 × 1024 và thay riêng phép tăng cường bằng phong cách lấy từ Cityscapes train. Theo dõi mIoU đêm và IoU bầu trời cùng mIoU toàn tập ACDC. DG-05 giữ vai trò đối chứng riêng cho `rider`, xe đạp và xe máy. Các panel gợi ý vấn đề khác biệt ánh sáng và hình ảnh, còn hiệu quả của từng thay đổi cần đo bằng lượt đối chứng.

[Notebook 09](../../notebooks/dg_followups/09_dg01_night_error_review.ipynb) tái tạo panel với baseline và ACDC. Ảnh mẫu và ZIP được lưu riêng tư. Repo lưu số liệu tổng hợp và biên bản xác minh.
