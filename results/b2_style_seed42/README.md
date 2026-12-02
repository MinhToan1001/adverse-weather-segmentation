# B2 style — bằng chứng và bảng đối chứng seed42

Ngày 02/12/2026: đã xác minh paired_delta đủ20epoch, best18; suy luận FP32,
không TTA, Cityscapes val500 / ACDC val406. Tính lại mIoU từ906 ma trận từng ảnh
khớp summary và các checksum. Full weights không tải về; hash checkpoint được
đối chiếu qua metadata của run và evaluation.

Nguồn cố định: [Kaggle Version2](https://www.kaggle.com/code/nguyenminhtoan/b2-paired-delta-resume20-final-eval-seed42?scriptVersionId=377026677).
[Biên bản](paired_delta_verification.json) · [Bảng chung](model_comparison.csv) ·
[Train/dev](training_summary.csv) · [Lịch sử20epoch](training_history.csv) ·
[Từng thời tiết](per_weather.csv) · [Từng lớp](per_class.csv) ·
[Metric chi tiết](detailed_metrics.csv) · [Ảnh hưởng chiến thuật](strategy_effects.csv).

| Phạm vi | mIoU |
| --- | ---: |
| Cityscapes official val500 | 72,86% |
| ACDC official val406 | 51,13% |
| Fog / night / rain / snow | 66,16 / 27,33 / 56,65 / 51,76% |

Bố cục báo cáo tham khảo phần E của notebook NLP do người dùng gửi: dữ liệu,
thiết kế đối chứng, bảng chung, metric từng lớp, confusion, biểu đồ, delta/CI,
ví dụ lỗi và kết luận. Dữ liệu/mô hình/điểm NLP không được đưa vào bảng CV.

**Hiện chỉ có artifact final eval của paired_delta trong bảng này.** Dòng missing
của baseline/SHADE/shuffled/absolute nói về artifact đưa vào lần tổng hợp này,
không phải bằng chứng rằng chưa từng train ở nơi khác. Chưa có đủ đối chứng để
khẳng định phương án hiệu quả. Bảng strategy_effects giữ pending, không tự gán
lợi ích cho một kỹ thuật khi thiếu run hoặc khác recipe.

B2 CE v2 và SHADE đã có checkpoint: chỉ cần evaluate bằng cùng công cụ.
Không dùng ACDC49,02% của baseline v1 làm đối chứng chính vì split/selection khác.
Train/dev vẫn phục vụ báo cáo quá trình học; kết quả cuối giữ riêng.

**Chưa có điểm official test.** Val406 không phải test2000. Exporter mới chuẩn bị
predictions labelTrainIds cho ACDC test để nộp máy chủ; điểm test phải được nhận
về trước khi điền cột test. Bootstrap val theo recording của một seed không thay
thế nhiều seed hoặc test độc lập.

![Learning curves](training_curves.png)
![Class IoU](class_iou.png)
![Weather](weather_comparison.png)

HTML/ZIP chứa các ví dụ RGB/GT/pred đã lưu được tạo cục bộ tại
outputs/b2_strategy_report_review/ và outputs/b2_strategy_report_review.zip.
Chỉ thống kê/biểu đồ tổng hợp được đưa vào Git, không đưa RGB dataset hoặc weights.
