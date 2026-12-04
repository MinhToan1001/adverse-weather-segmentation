> Luồng lịch sử: notebook được tạo cục bộ trong outputs/legacy_notebooks/. Xem [cách tạo lại](LEGACY_NOTEBOOKS.md); bốn notebook hiện hành ở [đây](../notebooks/README.md).

# Pilot ngân hàng chênh lệch style

Code pilot đã hợp nhất vào main ngày 04/12/2026; nền ban đầu là e005ba5. Đây là bước
đầu kiểm tra giả thuyết cùng cảnh; không sửa main, không chạy lại cohort B2/DeepLab.
Pilot không phải triển khai đầy đủ SHADE hoặc bằng chứng có tính mới trên toàn lĩnh vực.

## Cơ chế và đối chứng

Lấy mean/log-std feature trên vùng không void. Từ cùng cảnh sạch và K1, tính
`d_mu=(mu_weather-mu_clean)/sigma_clean`, `d_logsigma=log(sigma_weather/sigma_clean)`.
Ngân hàng tương đối áp dụng `mu'=mu+sigma*d_mu`, `sigma'=sigma*exp(d_logsigma)`.
Code chênh lệch log-std được chặn [-5,5] để tránh overflow. Đây là ước lượng biến đổi,
không phải tách nội dung/thời tiết hoàn hảo hoặc chứng minh quan hệ nhân quả.

| Arm | Ngân hàng | Câu hỏi |
|---|---|---|
| clean | Hai lượt feature sạch giống nhau | Mốc cùng số forward/update |
| absolute_clean | Mean/log-std nguồn sạch | Mốc style tuyệt đối |
| absolute_weather | Mean/log-std ảnh K1 | Có phải chỉ cần thêm style K1? |
| shuffled_delta | Ảnh thời tiết trừ ảnh sạch khác recording | Đúng cặp có cần thiết? |
| paired_delta | Ảnh thời tiết trừ đúng ảnh sạch | Phương pháp cần kiểm tra |

Mỗi ngân hàng có cùng32 phần tử, chọn FPS theo thống kê fit; tổng candidate count
khớp nhờ lặp clean theo số weather views. Với mọi arm có style, chênh lệch feature
được chuẩn hóa RMS về0.25 lần RMS feature gốc trên vùng hợp lệ. Lưu actual RMS trong
log; vector chênh lệch0 giữ identity. Như vậy so sánh ngân hàng có kiểm soát thêm
cường độ, không gán ưu thế chỉ do nhiễu mạnh/yếu hơn. Các phép chuẩn hóa/clamp này
là lựa chọn của pilot, không được nhận là nguyên bản SHM của SHADE.

## Phạm vi huấn luyện đầu tiên

- B0 nguồn hoàn thành20epoch được audit trước khi nạp; không nhận checkpoint
  đã học nhãn ACDC. Cùng decoder ban đầu ở mọi arm.
- Chỉ **decoder học**, encoder cố định và cache FP32. Biến đổi chỉ ở skip stage1
  vào decoder; chưa truyền style qua các stage encoder tiếp theo.
- Không có RC của SHADE, EMA, FiLM hoặc loss điều kiện. Loss mọi arm là
  `0.5 CE(clean)+0.5 CE(styled)+0.1 JSD(clean,styled)`; clean lặp feature sạch.
- Decoder BN buffers và dropout cố định; weights/affine decoder vẫn học.
- 64 fit/32 held ảnh trong Cityscapes TRAIN, ít nhất hai recording group mỗi phía,
  tách group trước chọn ảnh. B0 tham chiếu đã thấy toàn bộ train; held chỉ độc lập
  với fit ngân hàng/decoder, không gọi là test độc lập chưa từng thấy.
- K1 night/rain/snow; fit severity1/3, held1/3/5. Không sinh fog thiếu metric depth.
- Cùng thứ tự scene, bank index, LR, weight decay,3epoch. Dùng epoch cuối cố định;
  đường cong held để mô tả, không chọn best hoặc tune bằng ACDC.

Probe ridge được fit trên fit groups, đánh giá held groups: dự đoán phân bố lớp,
loại K1 và severity. Không chọn ngân hàng từ held. Giảm dự đoán nội dung đơn độc
không đủ kết luận tách style: có thể code chỉ mất thông tin nói chung. Các probe
không chứng minh chuyển giao sang thời tiết thật hoặc loại bỏ artifact K1.

## Chạy Kaggle và lưu báo cáo

Import [notebook11](LEGACY_NOTEBOOKS.md), gắn Cityscapes
và output Version2 của `nguyenminhtoan/k2-frozen-evaluation-cityscapes-acdc` có
`k2_baseline_comparison_bundle.zip`. Code được nhúng trong notebook và kiểm SHA256;
không cần clone main hoặc upload code bổ sung. Notebook mặc định PHASE='train'.
Bật GPU/Internet và Save Version → Save & Run All. CUDA software QA dùng model
random nhỏ và tensor giả trước; không đưa điểm QA vào bảng kết quả.

Output `paired_style_seed42` gồm:

- `plan.json`, `source.zip`, `bank_members.json`, `banks.safetensors`: cấu hình,
  nguồn, chọn ngân hàng và hash/provenance; thay cấu hình phải dùng workspace mới.
- `diagnosis.json`, `bank_diagnostics.png`: các probe cơ chế.
- `controls/<arm>/epochNNN/`: model.safetensors, optimizer.pt, record.json.
- `controls/<arm>/last.json`: con trỏ epoch đã commit và checksum. Resume kiểm hash;
  epoch dở lặp lại. Bài này dùng epoch cuối, không có checkpoint best chọn bằng held.
- `comparison.csv/json`, `training_curves.png`: so cùng horizon, trạng thái đầy đủ,
  mIoU sạch/thời tiết; record mỗi epoch có loss, từng condition/severity, thời gian/VRAM.
- `paired_style_review.zip`: gói nhỏ để gửi xem kết quả, không weights.
- `paired_style_checkpoints.zip`: có encoder tham chiếu, decoder/optimizer từng epoch,
  source và plan để tiếp tục. Không chứa RGB/mask/cache.

Giữ output Kaggle riêng tư. Muốn resume gắn checkpoint ZIP cùng input gốc và đặt
RESUME_INPUT; feature cache được dựng lại nếu thiếu, ngân hàng dựng lại phải khớp.
Lưu toàn bộ output WORK cũng giữ cache. Ba giờ là cửa sổ dự kiến của pilot;
deadline chỉ kiểm giữa epoch, không tự cắt cache/epoch dở hoặc bảo đảm đủ quota.

Chỉ ghi hoàn thành khi `status=pilot_complete` và đủ5arm×3epoch. CLI cố ý không có
đầu vào ACDC; điểm này không so trực tiếp với ACDC38.25% hoặc Cityscapes val64.73%.

## Sau pilot

Nếu paired không hơn các control trên held source, phân tích hoặc dừng cơ chế;
không đổi tên nó thành cải thiện đã thành công. Nếu có tín hiệu, mới tích hợp vào
SHADE thích ứng trên B0 (encoder-stage propagation, SC, RC), khóa recipe và chạy
baseline/proposed đầy đủ trên cùng ngân sách rồi đánh giá Cityscapes val/ACDC.
Kiểm tra thêm generator độc lập trước khi kết luận tổng quát hóa thời tiết thật.

Tham chiếu: [SHADE ECCV2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880530.pdf),
[bản mở rộng IJCV2024](https://link.springer.com/article/10.1007/s11263-023-01911-w).
Pilot hiện tại không được ghi nhãn là tái lập hai bài này.
