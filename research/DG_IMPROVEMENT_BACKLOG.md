# Ticket cải thiện SegFormer-B2 sau đánh giá ACDC

Mốc đối chứng là checkpoint **SegFormer-B2 DG v2 baseline, epoch 18, seed 42**. Ở độ phân giải 512 × 1024, checkpoint đạt **50,86% mIoU toàn tập** và **27,10% mIoU ban đêm** trên 406 ảnh ACDC validation. Tăng cường thời tiết v2 cải thiện ảnh tối mô phỏng trên Cityscapes thêm 2,12 điểm phần trăm. Khi chấm ACDC thật, lượt đó giảm 1,35 điểm toàn tập và 0,53 điểm ban đêm. [Báo cáo ACDC đã xác minh](https://github.com/MinhToan1001/adverse-weather-segmentation/tree/4dda425202fa3c72414f90dc69ed22ace1a6fb4b/results/dg_v2_acdc_seed42)

**DG-01 đến DG-05 đã hoàn tất.** Giữ 512 × 1024. DG-05 tăng IoU `rider` và xe đạp ban đêm, còn IoU xe máy và mIoU toàn tập giảm. DG-04 là ứng viên ưu tiên hiện tại cho DG-06 nếu mục tiêu là mIoU toàn cảnh. Quyết định chạy thêm seed chờ đối chiếu loss và rà ảnh lỗi. [Kết quả DG-04](../results/dg04_acdc_seed42/README.md) · [Kết quả DG-05](../results/dg05_acdc_seed42/README.md)

Các ticket **DG-08 đến DG-12** nằm trong kế hoạch ngày 05/12. DG-09 đã nghiệm thu ACDC ngày 06/12. CE + Dice nổi bật ở `rider`, còn DG-04 vẫn là phương án ưu tiên nếu mục tiêu là mIoU toàn cảnh và ban đêm. [Kế hoạch và tiến độ](DG_WORK_2026-12-05.md) · [Kết quả DG-09](../results/dg09_acdc_seed42/README.md)

| Ticket | Ưu tiên | Công việc | Điều kiện bắt đầu |
| --- | --- | --- | --- |
| DG-01 | Đã xong | Phân tích lỗi trên ảnh đêm | [Đã xem 9 panel và đối chiếu ma trận](../results/dg01_dg03_diagnostics_seed42/night_error_report.md) |
| DG-02 | Đã xong | Kiểm thử độ phân giải cao hơn trên cùng checkpoint | [Bốn lượt đã xác minh](../results/dg02_resolution_seed42/README.md) |
| DG-03 | Đã xong | Kiểm tra Cityscapes validation mô phỏng phản ánh ACDC đến đâu | [Bảng xếp hạng và kiểm tra ảnh](../results/dg01_dg03_diagnostics_seed42/README.md) |
| DG-04 | Đã xong | Đối chứng một ngân hàng phong cách từ Cityscapes | [ACDC toàn tập +0,24 điểm, đêm +0,47 điểm](../results/dg04_acdc_seed42/README.md) |
| DG-05 | Đã xong | Đối chứng cách chọn vùng ảnh chứa lớp dễ bị bỏ sót | [ACDC toàn tập −0,31 điểm, đêm −0,58 điểm](../results/dg05_acdc_seed42/README.md) |
| DG-06 | Chờ chốt | Xác nhận cải thiện lặp lại được | Chờ DG-11 chọn ứng viên. DG-04 là phương án ưu tiên hiện tại |
| DG-07 | Chờ chốt | Chốt báo cáo và cập nhật demo | Chuẩn bị bảng từ kết quả cũ. Chốt checkpoint demo sau DG-11 |

## DG-01 · Phân tích lỗi trên ảnh đêm

**Câu hỏi.** Mô hình bỏ qua đối tượng, nhầm sang lớp nào, hay tô quá nhiều vùng thành lớp đó?

Bước rà sơ bộ từ 106 ảnh đêm cho thấy baseline nhận đúng **23,57% pixel xe đạp** theo recall. Trong các pixel mô hình gọi là xe đạp, **83,42%** là đúng theo precision. Xe đạp thật thường bị gán thành vỉa hè hoặc tòa nhà. Với `rider`, recall là **5,07%** và precision là **8,00%**, cho thấy cần xem cả lỗi bỏ sót lẫn lỗi nhận nhầm. Kích thước vật thể và chất lượng ánh sáng là hai giả thuyết cần kiểm tra qua ảnh.

- [x] Tính sơ bộ từ ma trận nhầm lẫn lưu trong ZIP ACDC, dùng cùng 106 ảnh đêm.
- [x] Lập bảng IoU, precision, recall và lớp bị nhầm. Chọn 5 ảnh lỗi, 3 ảnh ngẫu nhiên cố định và một cảnh đã có panel. [Báo cáo lỗi ban đêm](../results/dg01_dg03_diagnostics_seed42/night_error_report.md).
- [x] Nghiệm thu ZIP từ [notebook 09](../notebooks/dg_followups/09_dg01_night_error_review.ipynb). Kiểm tra 9 panel, đối chiếu ID ảnh, metadata của checkpoint, nhãn local và ma trận baseline. [Báo cáo trực quan](../results/dg01_dg03_diagnostics_seed42/night_error_report.md).

**Kết luận.** Xe đạp, xe máy và `rider` bị bỏ sót hoặc gộp vào lớp khác. Lỗi vùng lớn cũng rõ trên ACDC đêm, với IoU bầu trời 0,73% ở baseline và khoảng 95,5% pixel bầu trời bị gán thành tòa nhà hoặc cây cối. Ưu tiên đối chứng ngoại hình nguồn ở DG-04 khi mục tiêu là mIoU toàn cảnh. DG-05 kiểm tra riêng nhóm lớp mục tiêu.

## DG-02 · Kiểm thử độ phân giải trên cùng checkpoint

**Câu hỏi.** Khi tăng kích thước ảnh vào, B2 có giữ được chi tiết vật thể nhỏ hơn trong điều kiện đêm?

- [x] Tạo [notebook đánh giá DG-02](../notebooks/dg_followups/08_dg02_resolution_comparison.ipynb) và [hướng dẫn Kaggle](../docs/DG_02_RESOLUTION_GUIDE.md). Hai lượt cùng xác minh SHA-256 checkpoint, dùng cùng danh sách ảnh, FP32, giữ tỷ lệ, trả dự đoán về kích thước nhãn gốc và bỏ nhãn `255`.
- [x] Hai cấu hình hoàn tất đánh giá trên Tesla T4. ZIP có panel đối chiếu cùng một cảnh đêm ở cả hai độ phân giải.
- [x] Đối chiếu hai cấu hình trên cùng 595 ảnh Cityscapes validation nội bộ và 406 ảnh ACDC validation. Đã xác minh mIoU, IoU và recall lớp mục tiêu, thời gian xử lý và VRAM đỉnh. Thời gian warmup được ghi riêng.

**Kết luận.** 768 × 1536 làm mIoU ACDC giảm từ 50,86% xuống 48,46% và mIoU ban đêm giảm từ 27,10% xuống 23,61%. Giữ 512 × 1024 cho vòng tiếp theo. [Bảng delta, thời gian và biên bản xác minh](../results/dg02_resolution_seed42/README.md)

## DG-03 · Kiểm tra tập validation mô phỏng

**Câu hỏi.** Vì sao mô phỏng làm tối xếp hạng hai lượt khác với ảnh đêm thật?

- [x] Đối chiếu thứ hạng Cityscapes sạch, mô phỏng làm tối, ACDC tổng và ACDC đêm. Đã kiểm trực quan bốn ảnh từ bốn thành phố, xác nhận giữ nguyên nhãn và hình học. [Báo cáo DG-03](../results/dg01_dg03_diagnostics_seed42/README.md).

**Kết luận.** Hạng nhất trên ACDC đêm thuộc lượt kết hợp, trong khi lượt tăng cường thời tiết đứng đầu phép thử làm tối và cuối ACDC đêm. Giữ điểm mô phỏng như số đo riêng cho phép biến đổi ảnh. Vòng cải tiến tiếp theo dùng checkpoint chốt trên nguồn và báo riêng kết quả ACDC.

## DG-04 · Thử ngân hàng phong cách từ Cityscapes

**Câu hỏi.** Dùng sự khác biệt về màu, độ sáng và tương phản giữa các ảnh nguồn có giúp B2 tổng quát tốt hơn công thức augmentation hiện tại?

- [x] Cài phép chuyển thống kê RGB có giới hạn giữa các ảnh train ở hai thành phố. Khóa ngân hàng vào manifest của 2.380 ảnh train. Kiểm thử ảnh gốc và mask giống baseline khi dùng cùng phép cắt. [Công thức và cấu hình](../docs/DG_04_STYLE_BANK_GUIDE.md).
- [x] Tạo notebook xem ảnh trước/sau, thử một cặp ảnh trên GPU và chạy 20 epoch có lưu tiến độ. Giữ seed 42, CE, chia tập theo thành phố, lịch cập nhật và cách chọn checkpoint của baseline.
- [x] Nghiệm thu 20 epoch GPU, checkpoint epoch 18 và trọng số khởi tạo trùng baseline. [Bảng Cityscapes](../results/dg04_style_bank_seed42/README.md).
- [x] Chấm biến thể ở 512 × 1024 trên 406 ảnh ACDC validation. mIoU toàn tập từ 50,86% lên 51,10% và mIoU ban đêm từ 27,10% lên 27,57%. [Bảng so sánh](../results/dg04_acdc_seed42/README.md).
- [x] IoU bầu trời ban đêm giảm từ 0,73% xuống 0,15%. IoU `rider`, xe máy và xe đạp tăng. [Kết quả theo lớp](../results/dg04_acdc_seed42/per_class.csv).

**Đóng ticket khi** có config, log 20 epoch, checkpoint xác minh bằng SHA-256 và bảng so sánh cặp. Tên phương pháp mô tả đúng phần đã cài. [Bài báo ISSA về trộn phong cách nguồn](https://openaccess.thecvf.com/content/WACV2023/papers/Li_Intra-Source_Style_Augmentation_for_Improved_Domain_Generalization_WACV_2023_paper.pdf)

## DG-05 · Chọn vùng ảnh có lớp dễ bỏ sót

**Câu hỏi.** Giữ các vật thể mục tiêu trong vùng ảnh đưa vào train có giúp nhận ra chúng tốt hơn?

- [x] Đo crop trên 2.380 mask Cityscapes train. So với crop ngẫu nhiên, bản nhắm `rider`, xe đạp và xe máy tăng số crop đủ 64 pixel của ba lớp lần lượt **19, 42 và 17**. [Báo cáo kiểm thử crop](../results/dg05_crop_pilot_seed42/README.md) · [Hàm chọn lớp mục tiêu](../src/data/augmentations/class_aware_crop.py).
- [x] Chuẩn bị notebook Kaggle để xem mẫu train, xác minh khởi tạo ở GPU và lưu tiến độ mỗi epoch. [Cách chạy](../docs/DG_05_TARGETED_CROP_GUIDE.md).
- [x] Nghiệm thu lượt huấn luyện 20 epoch chỉ đổi cách chọn vùng cắt. Cả 14.928 lượt crop ưu tiên trong log đều đạt ngưỡng 64 pixel cho lớp được chọn. [Kết quả train](../results/dg05_targeted_crop_seed42/README.md).
- [x] Báo IoU, recall và precision trên ACDC. Recall `rider` và xe đạp ban đêm tăng. Xe máy giảm cả recall lẫn precision. mIoU toàn tập từ 50,86% xuống 50,55%, mIoU đêm từ 27,10% xuống 26,51%. [Bảng so sánh](../results/dg05_acdc_seed42/README.md).

**Đóng ticket khi** có log mức độ xuất hiện của lớp trong crop, bảng theo lớp và mIoU toàn tập. Nếu thống kê nguồn hoặc ảnh lỗi chưa ủng hộ giả thuyết này, ghi lý do và hoãn lượt train.

## DG-06 · Xác nhận cải thiện qua nhiều lần chạy

- [x] Xác định DG-04 và B2 baseline là cặp ưu tiên hiện tại theo mIoU seed 42. [Đối chiếu DG-04 và DG-05](../results/dg05_acdc_seed42/README.md).
- [ ] Sau DG-11, chạy cặp ứng viên được chọn và baseline trên hai seed bổ sung. Chốt seed trước khi chạy và giữ cùng điều kiện đánh giá.
- [ ] Báo điểm từng seed, chênh lệch giữa hai phương pháp và độ dao động. Chốt thiết lập trước khi dùng tập kiểm thử độc lập nếu có. Trong báo cáo, gọi ACDC validation đã dùng qua nhiều vòng là tập đánh giá phát triển.

**Đóng ticket khi** có bảng kết quả lặp lại và kết luận về mức ổn định, hoặc ghi rõ phần nào còn được xem là kết quả thăm dò nếu nguồn lực chưa đủ.

## DG-07 · Chốt báo cáo và demo

- [ ] Cập nhật bảng kết quả và hình minh họa với đúng checkpoint, độ phân giải, split, seed và chi phí. Ghi lại cả thay đổi có ích và thay đổi làm giảm điểm. Đưa CSV, biểu đồ tổng hợp và đường dẫn notebook vào repo.
- [ ] Kiểm thử demo với ảnh sáng và ảnh thời tiết xấu. Xác minh checkpoint, thứ tự 19 lớp, kích thước mask, overlay và thời gian xử lý. Nếu baseline vẫn dẫn đầu, dùng baseline làm bản trình diễn.

**Đóng ticket khi** người khác đọc báo cáo và đối chiếu được mọi điểm số với artifact, rồi chạy demo bằng đúng cấu hình được mô tả.
