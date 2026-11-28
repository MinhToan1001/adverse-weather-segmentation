# Kết quả đối chứng CV đã đo — seed42

Đây là snapshot số đo từ các artifact đã hoàn thành, không phải một đợt train mới.
Cách trình bày tham khảo notebook NLP `SA_Giữa_kì.ipynb`; mô hình, dữ liệu và chỉ số
giữ đúng bài toán phân đoạn CV. Không tạo tài liệu Word.

| Mô hình | Cityscapes val mIoU (%) | ACDC val mIoU (%) |
|---|---:|---:|
| B0 | 64.734 | 38.255 |
| B0 + K1 | 61.182 | 37.916 |
| B0 + K1 + FiLM | 61.267 | 37.818 |
| B0 + K1 + FiLM + loss điều kiện | 60.679 | 37.127 |

Bốn run dùng MiT-B0, seed42, 20 epoch, recipe legacy_v1, cùng khởi tạo và
canvas 512×1024. Audit nguồn/khởi tạo đã qua. Cityscapes train2975 để học,
val500 để chọn checkpoint; ACDC val406 được đánh giá bằng FP32, single-scale,
không TTA hoặc cập nhật weights. Đây là DG. ACDC val đã được xem trong quá trình
phát triển, vì vậy các so sánh này là exploratory, không gọi là hidden test.

| Thay đổi so với control trực tiếp | Δ Cityscapes (điểm %) | Δ ACDC (điểm %) |
|---|---:|---:|
| Thêm K1 vào B0 | −3.551 | −0.338 |
| Thêm FiLM vào B0+K1 | +0.084 | −0.099 |
| Thêm loss điều kiện vào B0+K1+FiLM | −0.588 | −0.690 |

Chưa có bằng chứng tăng mIoU ACDC tổng trong các run này. Không lấy chênh lệch
rất nhỏ ở một điều kiện làm bằng chứng cải thiện tổng thể. CI trong
`technique_effects.csv` là bootstrap ghép cặp theo recording, phân tầng thời tiết,
1.000 lần; chỉ phản ánh bất định tập đánh giá khi đã cố định một seed huấn luyện.
Nó không thay thế chạy nhiều seed và không bảo đảm khả năng khái quát ngoài val.

## Xem bảng và hình

Mở [notebook kết quả](../../notebooks/10_cv_results_review.ipynb), Run All bằng CPU.
Nếu thiếu thư viện hiển thị, cài `pip install -r requirements-report.txt`.
Notebook chia các bảng/hình thành từng cell: kết quả chính, thời tiết, ablation,
IoU/Precision/Recall/F1 từng lớp, confusion matrix, ví dụ dự đoán và kết quả còn thiếu.
Trong snapshot Git này không kèm panel ảnh dữ liệu; chúng có trong ZIP báo cáo local
khi cache đánh giá có panel đã lưu.

- `measured_b0_comparison.csv`: bốn run B0 đã đối chứng, kèm hash checkpoint.
- `technique_effects.csv`: chênh lệch từng kỹ thuật và CI.
- `per_weather.csv`, `per_class.csv`: phân tích điều kiện/lớp.
- `acdc_confusions.npz`: confusion tổng từ dự đoán đã đo; không chứa weights.
- `source_suites_separate.csv`: B2/DeepLab nguồn từ các bản ghi Git, chưa có
  ACDC trong các artifact này. Run chưa đủ horizon không được xếp hạng.
- `missing_experiments.csv`: phần chưa đo, không điền số tác giả vào kết quả nhóm.
- `report_manifest.json`: nguồn và hash để kiểm tra truy xuất kết quả.

Để tái tạo từ cache đánh giá đầy đủ đang lưu local:

```powershell
python -m scripts.build_cv_comparison
python -m scripts.build_cv_results_notebook
```

Lệnh đầu kiểm hash manifest và từng confusion 19×19, tính lại mIoU toàn tập/từng
thời tiết, kiểm audit các run rồi xuất `outputs/cv-comparison-report/` và ZIP khoảng
1 MB. Không train hoặc tải checkpoint. Cần các thư mục cache B0/control gốc được
chỉ định trong `--help`; snapshot này không thay thế cache từng ảnh.

## Bảng nghiên cứu cuối cùng vẫn còn thiếu gì?

| Run cần có | Vai trò | Trạng thái hiện tại |
|---|---|---|
| B0 ERM | Mốc kiến trúc | Đã có theo recipe cũ |
| B0 + phương pháp DG của bài báo P | Baseline phương pháp | Chưa có số đo; phải chốt P, cài đặt và chạy |
| B0 + P + cải tiến A | Proposed dựa trên khoảng trống của P | Chưa có số đo |
| Proposed bỏ A hoặc từng thành phần của A | Kiểm chứng đóng góp | Chưa có số đo |

Bốn run K1/K2 ở trên là ablation ban đầu của nhóm, chưa hoàn thành bảng đối chiếu
phương pháp bài báo. Khi chốt P cần chạy ERM/P/proposed cùng backbone, dữ liệu,
khởi tạo, horizon và chính sách đánh giá; nếu recipe thay đổi phải có ERM cùng
recipe đó. Phương pháp chuyển sang B0 phải ghi rõ là triển khai thích ứng, không
gọi là tái lập nguyên cấu hình bài báo. Điểm tác giả công bố được trình bày riêng.

Không tiêu giờ GPU để chạy thêm một kỹ thuật khi chưa có baseline phương pháp P
và câu hỏi ablation rõ ràng. Giờ GPU thực tế còn lại cần kiểm tra trên Kaggle,
không suy ra từ ngân sách 30 giờ ban đầu.
