# B2 style — bằng chứng và đối chứng seed42

Cập nhật 04/12/2026. Paired delta, shuffled delta và absolute weather đã đủ
20 epoch, best epoch18; FP32, khung512×1024 giữ tỷ lệ, native GT, không TTA.
Đã kiểm CRC/checksum của report và evaluation ZIP; tính lại mIoU gộp và từng
thời tiết từ906 confusion matrix mỗi arm, khớp kết quả lưu trên Kaggle.
Full weights không tải về; hash checkpoint đối chiếu qua metadata.

| Phương án | Cityscapes val500 | ACDC val406 |
| --- | ---: | ---: |
| Paired delta | 72,86% | 51,13% |
| Shuffled delta | 72,89% | 50,96% |
| Absolute weather | 72,91% | 50,87% |

Baseline CE v2 đã được nhóm xác minh trên ACDC: **50,8609%**.
[Audit baseline và ba đối chứng](../dg_v2_acdc_seed42/README.md).
[Bảng ACDC chung](acdc_overview.csv) tổng hợp bảy run từ các artifact đã kiểm;
paired/shuffled/absolute hơn baseline lần lượt0,2740 /0,0952 /0,0085 điểm %.
Đây là chênh lệch mô tả; chưa có bootstrap so với baseline trong bảng này.
Không dùng49,02% của baseline v1 làm control chính vì split/selection khác.

[Train/dev](training_summary.csv) · [Lịch sử60epoch](training_history.csv) ·
[Từng thời tiết](per_weather.csv) · [Từng lớp](per_class.csv) ·
[Metric chi tiết](detailed_metrics.csv) · [Ảnh hưởng chiến thuật](strategy_effects.csv).

Các đối chứng style đã khớp recipe, khởi tạo, source split, bank budget,
ảnh đánh giá và inference. Paired hơn shuffled0,179 điểm % và absolute0,265
điểm % trên ACDC. Bootstrap95% theo recording/thời tiết của một seed lần lượt
[-0,497;0,634] và [-0,182;0,748]; đều chứa0, chưa chứng minh cải thiện ổn định.
Không nhận là vượt SHADE vì chưa có artifact final eval của SHADE trong đợt tổng hợp.

`model_comparison.csv` và `report_manifest.json` mô tả ba full report đã nhập
vào reporter; baseline thiếu trong hai tệp này nghĩa là chưa nhập full artifact
baseline vào reporter, không có nghĩa baseline chưa được đánh giá. Điểm baseline
và provenance chính thức nằm ở `acdc_overview.csv` và audit DG-v2 liên kết trên.

Biên bản và nguồn phiên cố định:

- [Paired](paired_delta_verification.json) · [Kaggle V2](https://www.kaggle.com/code/nguyenminhtoan/b2-paired-delta-resume20-final-eval-seed42?scriptVersionId=377026677).
- [Shuffled](shuffled_delta_verification.json) · [Kaggle V1](https://www.kaggle.com/code/thanhtung815vs1/notebookc1674e4878?scriptVersionId=377036595).
- [Absolute](absolute_weather_verification.json) · [Kaggle V1](https://www.kaggle.com/code/thanhtung815vs1/notebook7f07f3844d?scriptVersionId=377479938).

**Chưa có điểm official test.** Absolute đã xuất đủ2000PNG ACDC test,500 mỗi
thời tiết; kiểm toàn bộ PNG1920×1080, nhãn0..18, CRC và SHA khớp log Kaggle.
Gói `labelTrainIds/` sẵn sàng nộp máy chủ, chưa tự nộp hay có test mIoU.
Val406 vẫn ghi là val; CI một seed không thay thế nhiều seed hoặc test độc lập.

![Đường cong train/dev](training_curves.png)
![Ảnh hưởng chiến thuật](strategy_effects.png)
![IoU theo lớp](class_iou.png)
![Kết quả thời tiết](weather_comparison.png)

Bố cục báo cáo tham khảo phần E notebook NLP người dùng cung cấp; không dùng
 dữ liệu/mô hình/điểm NLP. HTML/ZIP có ví dụ RGB/GT/pred được tạo cục bộ ở
`outputs/b2_strategy_report_review/`; Git chỉ giữ thống kê/biểu đồ tổng hợp,
không đưa ảnh dataset, weights, optimizer hay gói dự đoán test vào Git.
