# Bốn notebook huấn luyện style — SegFormer-B2, seed42

| Notebook | Chiến thuật | Mặc định |
| --- | --- | --- |
| [01_shade_b2.ipynb](01_shade_b2.ipynb) | SHADE thích ứng: style nguồn sạch | evaluate checkpoint đã train |
| [02_paired_delta_b2.ipynb](02_paired_delta_b2.ipynb) | Đề xuất: delta thời tiết cùng cảnh | evaluate checkpoint đã train |
| [03_shuffled_delta_b2.ipynb](03_shuffled_delta_b2.ipynb) | Đối chứng: delta ghép sai cảnh | train_eval |
| [04_absolute_weather_b2.ipynb](04_absolute_weather_b2.ipynb) | Đối chứng: style K1 tuyệt đối | train_eval |

Mỗi notebook chỉ chạy một arm. Cùng B2, ImageNet, fit2380/dev595,20epoch,
batch2×accum4, loss và quy tắc chọn checkpoint; chỉ bank thay đổi.
Baseline B2 CE v2 chạy đánh giá qua BASELINE_INPUT hoặc CLI, không cần notebook thứ năm.

Code train baseline, weighting, weather và code đánh giá bốn checkpoint DG v2
của nhóm vẫn được giữ đầy đủ. Khi cần chạy lại các luồng này, dùng generator
theo [hướng dẫn](../docs/LEGACY_NOTEBOOKS.md); notebook sinh vào thư mục output cục bộ.

## Ba chế độ

- MODE='train_eval': train mới hoặc resume đúng arm/snapshot; tự lưu best/last,
  optimizer/RNG, loss/dev CSV, biểu đồ và ZIP sau mỗi epoch.
- MODE='evaluate': gắn full checkpoint đã train, đặt RESUME_INPUT; khóa best theo
  dev nguồn rồi đánh giá. Không gọi trainer.
- MODE='report': chỉ đọc REPORT_INPUTS; thêm EVALUATION_INPUTS nếu cần toàn bộ
  per-image confusions và CI. Chọn CPU, không train hay inference lại.

SHADE và paired_delta mặc định evaluate để tránh train lại. Nếu chủ động train
một lượt mới, đổi MODE='train_eval' trong phiên sạch.

## Phần thống kê và thuyết trình

Bố cục tham khảo notebook NLP do người dùng cung cấp; không dùng dữ liệu, mô hình
hoặc điểm NLP:

1. Thống kê dữ liệu, phân bố 19 lớp và ma trận thiết kế chiến thuật.
2. Loss, dev mIoU, điểm chọn checkpoint, thời gian và lịch sử20epoch.
3. Bảng baseline + bốn chiến thuật trên Cityscapes val500 / ACDC val406.
4. mIoU chính; Pixel Accuracy và Macro Precision/Recall/F1/Specificity bổ sung;
   chỉ số từng lớp, support là **pixel**, không phải số ảnh.
5. Confusion matrix, biểu đồ thời tiết, panel RGB/GT/dự đoán/lỗi thực đã lưu.
6. Delta theo cặp đối chứng phù hợp; CI bootstrap theo recording ACDC của một seed.
7. Ảnh khó, kết luận theo số đo và ZIP báo cáo nhẹ.

Hàng chưa đo để trống. Val chính thức vẫn ghi đúng là val. ACDC test2000 và
Cityscapes test1525 ẩn nhãn: EXPORT_TEST=True xuất dự đoán PNG; điểm test lấy từ
máy chủ benchmark. TEST_DATASETS=['acdc'] mặc định, thêm 'city' nếu có đủ ảnh.

Xem [hướng dẫn](../docs/B2_STYLE_TRAINING.md).
Notebook lịch sử chỉ tạo lại cục bộ theo [hướng dẫn cũ](../docs/LEGACY_NOTEBOOKS.md).

## Notebook kiểm thử DG v2

Các notebook dưới đây đi kèm những thử nghiệm trên Cityscapes và ACDC của nhóm. Notebook 16 dùng hai checkpoint đã huấn luyện và chấm bản gộp trên GPU. [Kết quả nghiệm thu](../results/b2_ensemble_acdc_seed42/README.md)

| Notebook | Phép thử |
| --- | --- |
| [07_evaluate_dg_v2_acdc.ipynb](dg_followups/07_evaluate_dg_v2_acdc.ipynb) | Đánh giá bốn checkpoint tốt nhất của DG v2 trên 406 ảnh ACDC validation. Gắn hai output huấn luyện đã hoàn tất và ACDC. |
| [08_dg02_resolution_comparison.ipynb](dg_followups/08_dg02_resolution_comparison.ipynb) | So sánh 512 × 1024 và 768 × 1536 trên cùng checkpoint B2 baseline. [Hướng dẫn chạy DG-02](../docs/DG_02_RESOLUTION_GUIDE.md). |
| [09_dg01_night_error_review.ipynb](dg_followups/09_dg01_night_error_review.ipynb) | Xuất ảnh gốc, nhãn, dự đoán và vùng sai cho 9 ảnh đêm ACDC đã chọn. Gắn output baseline notebook 05 và ACDC. |
| [10_dg04_style_bank.ipynb](dg_followups/10_dg04_style_bank.ipynb) | Train một lượt B2 đối chứng 20 epoch với ngân hàng phong cách. Mã đã nhúng, gắn Cityscapes. [Hướng dẫn DG-04](../docs/DG_04_STYLE_BANK_GUIDE.md). |
| [11_evaluate_dg04_acdc.ipynb](dg_followups/11_evaluate_dg04_acdc.ipynb) | Chấm checkpoint DG-04 epoch 18 trên ACDC validation. Gắn ACDC và kết quả notebook 10 hoặc gói `best` rút gọn. [Kết quả train và cách chạy](../results/dg04_style_bank_seed42/README.md). |
| [12_dg05_targeted_crop.ipynb](dg_followups/12_dg05_targeted_crop.ipynb) | Train một lượt SegFormer-B2 20 epoch với crop ưu tiên `rider`, xe máy và xe đạp. Gắn Cityscapes. [Hướng dẫn DG-05](../docs/DG_05_TARGETED_CROP_GUIDE.md). |
| [13_evaluate_dg05_acdc.ipynb](dg_followups/13_evaluate_dg05_acdc.ipynb) | Chấm checkpoint DG-05 epoch 18 trên ACDC validation. Gắn ACDC và output notebook 12 hoặc ZIP `best` rút gọn. [Kết quả train và cách chạy](../results/dg05_targeted_crop_seed42/README.md). |
| [14_dg09_ce_dice.ipynb](dg_followups/14_dg09_ce_dice.ipynb) | Kiểm thử năm batch GPU rồi chạy một lượt B2 20 epoch với CE + Dice. Gắn Cityscapes. [Kế hoạch kiểm thử](../research/DG_WORK_2026-12-05.md#dg-09--phép-thử-mới-ưu-tiên). |
| [15_evaluate_dg09_acdc.ipynb](dg_followups/15_evaluate_dg09_acdc.ipynb) | Chấm CE + Dice tại epoch 18 trên ACDC, đối chiếu CE và Weighted CE. [Kết quả train và cách chạy](../results/dg09_ce_dice_seed42/README.md). |
| [16_evaluate_b2_ensemble.ipynb](dg_followups/16_evaluate_b2_ensemble.ipynb) | Gộp 50/50 xác suất từ checkpoint Paired Delta và CE + Dice. Chấm 406 ảnh ACDC validation trên GPU. Gắn ACDC và hai output đã huấn luyện. Mã nguồn đã nhúng. |
