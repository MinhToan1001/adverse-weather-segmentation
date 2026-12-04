# B2 style — bốn chiến thuật và báo cáo đối chứng

Đã hợp nhất vào main ngày 04/12/2026. Chỉ bốn notebook style được giữ trong Git;
code baseline DG-v2 và các generator lịch sử vẫn được bảo toàn:

| File | Arm | Vai trò |
| --- | --- | --- |
| [01_shade_b2.ipynb](../notebooks/01_shade_b2.ipynb) | shade_b2 | Mốc phương pháp SHADE thích ứng |
| [02_paired_delta_b2.ipynb](../notebooks/02_paired_delta_b2.ipynb) | paired_delta | Đề xuất delta thời tiết cùng cảnh |
| [03_shuffled_delta_b2.ipynb](../notebooks/03_shuffled_delta_b2.ipynb) | shuffled_delta | Đối chứng ghép sai cảnh |
| [04_absolute_weather_b2.ipynb](../notebooks/04_absolute_weather_b2.ipynb) | absolute_weather | Đối chứng style K1 tuyệt đối |

Baseline kiến trúc là B2 CE của DG-v2; checkpoint đã có, không train lại chỉ để
đánh giá. Đặt BASELINE_INPUT trong notebook01 để đánh giá baseline cùng evaluator.
Baseline v1 dùng split/selection khác không được coi là đối chứng cơ chế cùng recipe.

## Cấu hình được giữ nguyên

B2 encoder ImageNet + head19 lớp mới; source fit2380/dev595 tách theo thành phố;
512×1024, batch2×accum4,20epoch; AdamW encoder6e-5/head×10, warmup20updates;
void255; cùng augmentation hình học, paired RGB0.5 và source-dev selection.
Điểm chọn là 0.5 sạch +0.5 trung bình low_light/noise/haze trên dev595.
Không dùng ACDC để train, trích thống kê style, cập nhật tham số hay chọn lại epoch.
Lịch sử phản hồi ACDC từ các vòng phát triển cũ phải được công bố khi viết báo cáo.

Cả bốn arm dùng CE+0.1SC+0.005RC; chỉ thay ngân hàng. Bank được trích một lần từ
128ảnh fit qua encoder ImageNet cố định,64prototype, stage0, khớp RMS0.25,
Dirichlet tổng concentration1. K1 dùng night/rain/snow severity3; không fog khi
thiếu metric depth. RC so feature với encoder ImageNet sạch cố định, không EMA.
Đây là SHADE thích ứng B2 theo ngân sách, không phải tái lập nguyên recipe/điểm bài báo.
Inference là B2 thường, không cần bank/teacher, không TTA hoặc adaptation.

## Chạy mới, tiếp tục và đánh giá checkpoint cũ

Bốn notebook nhúng source, không cần code dataset. Gắn Cityscapes + ACDC,
giữ Private, GPU và Internet bật. Chỉ gửi một Save & Run All cho mỗi arm.
Draft Session tương tác và bản Save & Run All là hai phiên khác nhau; kiểm
Active Events trước khi cấp thêm GPU. Màu xanh Draft Session không xác nhận
rằng bản Save đã chạy nền.

- MODE='train_eval': train mới hoặc RESUME_INPUT là full ZIP/folder đúng arm.
  Resume khôi phục source.zip gốc và kiểm SHA để không đổi recipe giữa chừng.
- MODE='evaluate': RESUME_INPUT trỏ full checkpoint đã đủ20epoch. Không train,
  không khởi tạo lại head, không optimizer update. Dùng công cụ đánh giá mới
  tách riêng khỏi snapshot trainer gốc để thêm báo cáo mà vẫn giữ nguyên train.
- MODE='report': REPORT_INPUTS ánh xạ arm tới full run hoặc report ZIP.
  EVALUATION_INPUTS ánh xạ arm tới evaluation ZIP nếu report nhỏ không có cache.
  Chọn CPU; chỉ đọc artifacts, không inference lại.

SHADE/paired_delta đã train nên notebook01/02 mặc định evaluate. Notebook03/04
mặc định train_eval. Nếu chủ động đổi sang một lượt train mới, dùng phiên sạch.
Không học nối từ SHADE sang paired/shuffled/absolute; các arm khởi tạo độc lập.

## Train metrics vẫn được giữ để báo cáo

Sau mỗi epoch commit: best/last/previous, optimizer/scheduler/scaler/RNG,
history.jsonl, resources.jsonl, train loss và thành phần loss, dev mIoU,
selection score, CSV, learning_curves.png, full ZIP và report ZIP nhẹ.
Chỉ báo hoàn tất khi đủ20epoch. An toàn thời gian ở biên epoch, không tự giảm
batch/cỡ ảnh/epoch. Training deadline11h trong phiên GPU12h, chừa thời gian đánh
giá/xuất. Nếu không đủ thời gian, lưu checkpoint và tiếp tục đúng arm ở phiên mới.
Điểm dev là bằng chứng quá trình học/chọn checkpoint, không thay thế final eval.

## Đánh giá độc lập và test chính thức

1. Kiểm20epoch và checksum best/last; khóa best theo source dev.
2. Chấm Cityscapes official val500 và ACDC official val406 cùng FP32,
   canvas512×1024 giữ tỷ lệ, native GT,19lớp, không TTA.
3. EXPORT_TEST=True xuất native PNG cho ACDC **test2000** (500 mỗi thời tiết).
   TEST_DATASETS=['acdc','city'] thêm Cityscapes **test1525**, nếu có đủ ảnh.
4. Test ẩn nhãn: chỉ xuất dự đoán, không tính hoặc bịa local test mIoU.
   Nộp ZIP lên máy chủ chính thức và bổ sung điểm trả về vào bảng test cuối.
   Luồng này không tự đăng ký tài khoản hoặc nộp benchmark thay người dùng.

ACDC semantic dùng labelTrainIds/ và nhãn0..18; Cityscapes dùng nhãn labelIds
7,8,11,…,33. Exporter giữ kích thước RGB gốc, kiểm đủ ảnh, checksum/cached PNG,
khóa checkpoint trước khi đọc test, và không thay weights. Mất phiên khi export
thì chạy lại evaluate mode với output còn đủ, cache hợp lệ được dùng tiếp.
Test export lỗi không mất checkpoint hoặc số liệu val; xem test_predictions/status.json.

Nguồn định dạng và nhãn ẩn: [ACDC benchmark](https://acdc.vision.ee.ethz.ch/benchmarks),
[ACDC submission](https://acdc.vision.ee.ethz.ch/other/2104.13395.pdf),
[Cityscapes benchmark](https://www.cityscapes-dataset.com/benchmarks/).
Val406 vẫn ghi là val, không đổi tên thành test2000. Không trộn điểm dev595,
val500, val406 và test chính thức trong cùng cột.

## Báo cáo theo cấu trúc notebook NLP

Phần E của mỗi notebook chỉ đọc số đo có sẵn, chia thành cell riêng:

- Dữ liệu: số ảnh fit/dev, phân bố pixel19 lớp, nguồn gốc dữ liệu/augmentation.
- Thiết kế: bốn bank, cùng backbone/khởi tạo/ngân sách/loss; baseline CE là mốc nền riêng.
- Train: loss/đường cong học, epoch tốt nhất và thời gian có cả val (không gọi là FPS).
- Bảng chung: baseline và bốn arm; mIoU Cityscapes/ACDC, cột test chờ máy chủ.
- Chi tiết: Pixel Accuracy, Macro Precision/Recall/F1/Specificity từ confusions;
  IoU/P/R/F1/support **pixel** từng lớp/thời tiết; mIoU vẫn là chỉ số chính.
- Hình: normalized confusion, đường cong train/dev, class balance, weather mIoU,
  panel RGB/GT/pred/confidence/error thật. Panel là ví dụ đầu theo domain đã lưu;
  danh sách ảnh khó được xếp riêng từ per-image confusions, không giả là ảnh minh họa lỗi lớn nhất.
- Ảnh hưởng: SHADE−CE; absolute−SHADE; paired−absolute; paired−shuffled; paired−SHADE.
  Chỉ tính khi recipe, khởi tạo, split, ảnh đánh giá và inference khớp.
- CI: paired weather-stratified recording bootstrap từ confusions từng ảnh;
  chỉ nói về một seed trên validation, không phải độ ổn định qua nhiều seed.
- Kết luận: sinh từ số đo, giữ dòng thiếu/pending; không khẳng định cải thiện khi
  thiếu đối chứng hoặc CI chưa rõ. Điểm bài báo nằm ngoài bảng số đo của nhóm.

Xuất HTML/CSV/PNG/ZIP nhẹ, không có weights, ảnh dataset gốc hoặc optimizer.
Report ZIP nhỏ đủ bảng/ảnh nhưng không có confusions thì P/R/F1/CI cần thêm
EVALUATION_INPUTS. Không suy ra Precision hoặc CI từ một số mIoU.

## Lệnh CLI

Tạo đúng bốn notebook: python -m scripts.build_b2_style_notebook --all

Đánh giá checkpoint đã có, không train:
python -m scripts.evaluate_b2_style --root FULL_RUN --arm shade_b2 --city CITY --acdc ACDC

Xuất ACDC test:
python -m scripts.export_b2_test --root FULL_RUN --arm paired_delta --city CITY --acdc ACDC

Tổng hợp CPU:
python -m scripts.report_b2_style --run paired_delta=REPORT.zip --evaluation paired_delta=EVALUATION.zip --out outputs/b2_report

Thêm --run/--evaluation cho các arm khác. Với baseline phải dùng suite B2
cityscapes_groupdev_dg_v2, không nhận suite v1 hoặc checkpoint đã học ACDC.

Notebook lịch sử: [cách tạo lại cục bộ](LEGACY_NOTEBOOKS.md).
