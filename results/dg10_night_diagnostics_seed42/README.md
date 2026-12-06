# DG-10 · Rà lỗi nhầm lớp và mất chi tiết ở ảnh đêm

Đã kiểm mã băm của **424 ma trận nhầm lẫn từng ảnh** từ bốn lượt cùng seed 42 (baseline, Weighted CE, DG-04 và DG-05). Cả bốn dùng cùng 106 ảnh ACDC đêm và khớp số pixel nhãn chuẩn theo ảnh. Đếm ảnh có lớp trong nhãn nhưng mô hình nhận đúng **0 pixel** của lớp đó. [Bảng theo lớp và ngưỡng recall](class_presence.csv)

| Lớp | Baseline | Weighted CE | DG-04 | DG-05 |
| --- | ---: | ---: | ---: | ---: |
| Người đi xe (`rider`) | 21/25 | 19/25 | 20/25 | 21/25 |
| Xe máy | 15/17 | 14/17 | 15/17 | 16/17 |
| Xe đạp | 22/34 | 18/34 | 20/34 | 22/34 |

## Ba ảnh lỗi đã xem

Ba panel dưới đây lấy từ lượt baseline, được chọn vì có nhiều pixel bỏ sót trong DG-01. Các lượt khác được đối chiếu bằng ma trận trên cùng ảnh. [Panel và cách chọn ảnh](../dg01_dg03_diagnostics_seed42/night_error_report.md) · [Số pixel nhận đúng ở từng lượt](selected_frames.csv)

| ID ảnh | Quan sát đối chiếu ảnh, nhãn và dự đoán baseline |
| --- | --- |
| `GOPR0356_frame_000339` | Vùng người đi xe bị gộp phần lớn vào lớp xe máy. Baseline gán **5.420/5.654** pixel `rider` thành xe máy. DG-05 nhận đúng nhiều hơn trên ảnh này, với recall **33,92%** so với **3,36%** của baseline. |
| `GOPR0351_frame_000141` | Dãy xe đạp bị nhầm thành các lớp nền ở nhiều vùng. Baseline gán **72.321/132.914** pixel xe đạp thành vỉa hè. Recall ở bốn lượt dao động từ **12,23% đến 20,17%** trên ảnh này. |
| `GOPR0356_frame_000458` | Xe máy đỗ bên phải bị gộp vào nền. Baseline gán **22.091/33.080** pixel xe máy thành mặt đường. Cả bốn lượt nhận đúng **0 pixel xe máy** trong ảnh. |

**Kết luận cho kế hoạch hôm nay.** Có bằng chứng rõ về nhầm lớp và bỏ sót vùng lớn trong ba ví dụ, đồng thời nhiều ảnh chứa lớp mục tiêu có recall bằng 0. Ưu tiên kiểm tra loss bằng DG-09. DoubleConv ở decoder vẫn là một giả thuyết nếu các mask đã nhận đúng lớp thường xuyên mất chi tiết ở viền. Ba panel thiên về ảnh khó đã chọn trước. Ma trận nhầm lẫn cho biết bao nhiêu pixel sai và sai sang lớp nào, còn lỗi riêng ở đường viền cần dự đoán theo pixel để đo trực tiếp.
