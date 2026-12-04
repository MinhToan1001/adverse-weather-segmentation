> Luồng lịch sử: notebook được tạo cục bộ trong outputs/legacy_notebooks/. Xem [cách tạo lại](LEGACY_NOTEBOOKS.md); bốn notebook hiện hành ở [đây](../notebooks/README.md).

# Pilot học hướng sai lệch feature do thời tiết

Code đã hợp nhất vào main ngày 04/12/2026. Các mốc nhánh bên dưới là lịch sử;
generator mới dùng main hoặc snapshot gốc của run khi resume.

## Mốc đồng bộ và phạm vi riêng

Ngày 28/11/2026, đã fetch GitHub và hợp nhất `origin/main` tại **e005ba5** vào
nhánh **codex/weather-drift-pilot**, dựa trên nhánh K1/K2 **ed623e6**.
Không cập nhật hoặc push nhánh main.

Main đã có B2/DeepLab baseline, RGB augmentation và KL tự tham chiếu; B2 đã có
ba run 20 epoch được nghiệm thu, DeepLab trong record Git có consistency 4/20
và notebook resume. Đây là trạng thái được lưu trong Git, không phải kiểm tra
trực tiếp một phiên Kaggle mới. Main chưa có cơ chế basis từ cặp sạch–thời tiết,
adapter bù theo basis, đối chứng random/shuffled và kiểm tra captured energy.
Không chạy lại suite B2/DeepLab, không sửa cohort hoặc artifact đã nghiệm thu.

## Giả thuyết và cổng quyết định

Từ cùng ảnh nguồn và cùng encoder cố định, lấy `delta = F_clean - F_weather`.
Ước lượng các hướng sai lệch bằng eigen decomposition của second moment
`sum(delta.T @ delta)`; không center vì gốc 0 biểu diễn không sai lệch.
Đây là SVD của chênh lệch feature, không phải SVD ma trận weight.

Phân tích trước: hướng từ đúng cặp có thu được sai lệch trên recording khác tốt
hơn random, ghép sai cảnh và PCA feature sạch không? Nếu không, chưa có cơ sở
cho giả thuyết không gian sai lệch hạng thấp có khả năng chuyển giao.
Captured energy cao không đồng nghĩa với ngữ nghĩa được bảo toàn hoặc mIoU tăng.
Không gọi delta là "feature thời tiết thuần"; nó có thể chứa thông tin vật thể mất đi.

Pilot huấn luyện: `F_corrected = F + U a(F)`, tùy nhánh thêm cổng không gian.
Encoder giữ nguyên; adapter chỉ sửa bốn skip đầu vào decoder (mặc định stage1/2).
Nó CHƯA sửa feature truyền sang stage encoder kế tiếp như K2 FiLM cũ.
Thiết kế này giữ tọa độ feature cố định, giúp cô lập tác dụng basis và cache.
Nếu pilot thành công, phase tiếp theo mới kiểm tra stage propagation/end-to-end.

## Tách ảnh hưởng bằng đối chứng

| Arm | Thành phần | So sánh chính |
| --- | --- | --- |
| clean | Decoder học hai view sạch giống nhau | Mốc cùng số view/update |
| aug | Decoder học sạch và K1 | aug − clean: ảnh hưởng K1 |
| film | aug + FiLM thống kê ở decoder skips | film − aug: FiLM |
| free | aug + adapter hạng r, basis được học | Mốc low-rank tự do |
| random | aug + basis trực chuẩn ngẫu nhiên cố định | Mốc giới hạn hạng, không học hướng thời tiết |
| shuffled | aug + basis từ các cảnh ghép sai recording | Kiểm tra giá trị đúng cặp |
| paired | aug + basis từ đúng cặp | paired − random và paired − shuffled |
| paired_global_gate | paired + cổng toàn ảnh | Đối chứng cùng tham số cho cổng không gian |
| paired_gated | paired + cổng không gian | Ảnh hưởng cổng, gồm chi phí tham số cổng |

Random/shuffled/paired có cùng rank, cấu trúc, khởi tạo coefficient và số tham số
trainable. Global gate và spatial gate có cùng khởi tạo, số tham số và cấu trúc;
chỉ khác pooling không gian của đầu vào gate. So sánh hai nhánh để kiểm tra giá
trị điều khiển theo vị trí. Free có thêm C×r tham số basis/stage; gate có thêm C+1/stage. FiLM có
budget khác. Ghi actual counts, không gán mọi đối chứng là "cùng tham số".
Tất cả dùng cùng decoder gốc, cache, thứ tự view, optimizer, LR, horizon và loss
`0.5 CE(clean,y) + 0.5 CE(weather,y) + lambda_id identity(clean)`.
Clean lặp view sạch với cùng số update. Identity áp dụng cùng lambda cho mọi
adapter. Chưa có ablation lambda_id; muốn giải thích riêng loss này phải tạo
workspace mới, đối chiếu lambda0 và lambda>0 với các yếu tố còn lại giữ nguyên.
Decoder BN buffers và dropout cố định ở mọi arm; weights/affine decoder vẫn học.
Không có K3 EMA, K4, condition-head loss hay feature consistency khác trong pilot.

## Dữ liệu và giới hạn

- Chỉ nhận kết quả plain B0 baseline source-only đã hoàn thành, kiểm hash plan,
  history, checkpoint/frozen candidate và nguồn ImageNet. Không nhận B2/K2 hoặc
  checkpoint fine-tune ACDC. Không deserialize training-state từ ZIP tham chiếu.
- Manifest mới phải đúng cùng 2.975 tên ảnh nguồn. Chia recording group trước
  khi chọn mặc định 64 fit / 32 holdout; ghi hash ảnh/mask từng scene.
- Group lấy theo `city_sequence` trong tên file; chưa xác minh độc lập theo
  chuyến xe/tuyến đường. Không nhận đây là tách địa lý hoặc tuyến đường độc lập.
- Holdout là độc lập với fit basis/adapter; B0 gốc đã học toàn bộ Cityscapes train.
  Vì vậy không gọi đây là ảnh hoàn toàn chưa được model thấy hoặc test độc lập.
- K1 night/rain/snow, preset 1/3/5, cùng hình học và mask; không suy đoán metric
  depth để sinh sương. Preset không phải mức thời tiết thực được hiệu chuẩn.
- Ảnh aspect-fit 256×512, encoder features FP32 lưu cache; không resize/average
  feature để giảm cache. Không có random crop ở pilot. Cache có thể chiếm vài GB.
- Scores cộng confusion matrices theo tập/điều kiện rồi tính mIoU; không lấy
  trung bình IoU từng ảnh. Báo clean và từng weather/severity. Feature MSE bỏ void.
- Không mở ACDC, không chọn checkpoint bằng target; dùng epoch cuối cố định.
  Chưa đo latency end-to-end hoặc chất lượng Cityscapes val500/ACDC thật.
- Một seed exploratory, chưa CI hoặc ý nghĩa thống kê. Các severity của cùng
  scene không được coi là những cảnh độc lập khi thiết kế bootstrap sau này.

## Chạy Kaggle

Import **notebooks/09_weather_drift_pilot.ipynb**; thêm Cityscapes và
`k2_baseline_comparison_bundle.zip` từ kết quả B0 cũ. Không cần train lại B0.
Bật GPU/Internet. Notebook tự tìm input duy nhất; nếu nhiều bản phải điền path.
Notebook kiểm tra identity/gradient/checkpoint trên CUDA với model random nhỏ
trước khi mở pipeline pilot. QA này không phải kết quả chất lượng mô hình.

1. Giữ PHASE='diagnose', Save & Run All. Lưu `diagnosis.json`, `basis_transfer.png`
   và `weather_drift_review.zip` để xem cơ chế trước.
2. Trong cùng session, đổi duy nhất PHASE='controls' và chạy cell cuối; hoặc dùng
   lại workspace từ output ở phiên khác (giữ nguyên source snapshot và plan).
   Code cache kiểm checksum; checkpoint resume theo epoch cuối đã commit.
3. Đọc `comparison.json`, `control_comparison.png`, các loss và feature MSE.
   Chưa dùng những điểm này so với ACDC 38.25% của B0 cũ.

CLI tương ứng:

```powershell
.venv/Scripts/python.exe -m scripts.run_weather_drift --reference <B0-result.zip> --manifest <cityscapes_train.csv> --out outputs/weather_drift_seed42 --phase diagnose --device cuda
```

Đổi phase sang controls giữ nguyên các lựa chọn khác. `--session-hours` chỉ dừng
giữa epoch sau khi lưu; không đảm bảo một epoch đầu không vượt thời gian. Cache
được commit từng scene. Dừng trong epoch có thể chạy lại epoch đó; không làm mất
epoch trước. Review ZIP nhỏ không chứa ảnh, mask, cache, weights hoặc optimizer;
giữ full WORK folder để resume. CLI không tự tải checkpoint hoặc gửi dữ liệu.

## Lộ trình tiếp sau pilot

1. **Đã triển khai:** phân tích basis nguồn và các đối chứng decoder-side.
2. **Chưa thực nghiệm GPU:** chạy diagnosis, quyết định có đủ bằng chứng để train
   controls; chưa được khẳng định phương pháp giúp.
3. **Sau cổng pilot:** dùng generator đã công bố làm nguồn kiểm tra độc lập,
   xác minh class map/giữ nhãn, tránh chỉ sửa artifact của K1. Hiện chưa tích hợp
   generator ngoài, không gọi cross-generator validation là đã có.
4. **Sau khi khóa thiết kế:** full Cityscapes train2975, val500 selection, seeds
   42/43/44; kiểm tra encoder propagation và so cùng budget. Giai đoạn này cần
   protocol/recipe mới, không sửa cohort cũ main.
5. **Đánh giá cuối:** ACDC, benchmark thật độc lập (do ACDC val đã có feedback),
   bootstrap theo scene/group, calibration và latency/VRAM. MIC-UDA là track riêng;
   REIN gốc là mốc khác backbone/pretraining. Chưa tái lập hai bài này.

Đây là giả thuyết nghiên cứu; không bảo đảm novelty ở hội thảo hoặc tăng mIoU.
