# Bốn notebook hiện hành — SegFormer-B2, seed42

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
