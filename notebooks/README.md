# Notebook: bắt đầu với B2 DG v2

**Hiện chạy notebook05 và06 song song, mỗi notebook hai thí nghiệm B2 ×20epoch.** Dùng chung code ZIP mới `project-code-dg-v2.zip` + Cityscapes train2975; không ACDC hoặc checkpoint cũ. [Cách chạy, input và resume](../docs/DG_V2_GUIDE.md).

| Notebook | Quy trình tự chạy |
| --- | --- |
| [01_dg_segformer_b2.ipynb](01_dg_segformer_b2.ipynb) | Profile GPU → baseline20 → aug20 → consistency20 |
| [02_dg_deeplabv3plus_resnet50.ipynb](02_dg_deeplabv3plus_resnet50.ipynb) | Profile GPU → baseline20 → aug20 → consistency20 |
| [04_evaluate_dg_cohort.ipynb](04_evaluate_dg_cohort.ipynb) | Đánh giá sáu best checkpoint đã khóa trên Cityscapes val500 + ACDC val406; không train |
| [05_dg_v2_segformer_b2.ipynb](05_dg_v2_segformer_b2.ipynb) | Tài khoản1: B2 `baseline` → `class_weights`, mỗi lượt20epoch |
| [06_dg_v2_b2_weather.ipynb](06_dg_v2_b2_weather.ipynb) | Tài khoản2: B2 `weather_aug` → `weather_aug_class_weights`, mỗi lượt20epoch |

**DG v2:** hai notebook dùng cùng split/seed/recipe; mỗi nhóm giữ ZIP riêng và chỉ resume đúng notebook của nhóm đó. Đây là vòng phát triển chưa có kết quả GPU, tách khỏi sáu kết quả v1 đã nghiệm thu.

**Training đã hoàn thành:** dùng notebook04 cho bước đánh giá. Thêm hai suite kết quả hoàn chỉnh `(1)` + Cityscapes + ACDC, không cần code ZIP. [Hướng dẫn import và input](../docs/KAGGLE_EVALUATION.md).

## Các notebook của nhánh K1/K2 và style

| Notebook | Quy trình |
| --- | --- |
| [12_b2_style_dg_v2.ipynb](12_b2_style_dg_v2.ipynb) | SHADE thích ứng trên B2 và các control bank,20epoch/lượt; nhúng code, chỉ gắn Cityscapes |
| [03_k1_weather_preview.ipynb](03_k1_weather_preview.ipynb) | K1 độc lập: CPU preview thời tiết mức1–5; không train |
| [04_k2_weatherseg_b0_train.ipynb](04_k2_weatherseg_b0_train.ipynb) | Một arm B0/K2 mỗi phiên; mặc định baseline; ZIP đầy đủ + ZIP nhẹ |
| [05_k2_balanced_train_eval.ipynb](05_k2_balanced_train_eval.ipynb) | Recipe ứng viên40epoch,640×1280; khóa best rồi đánh giá Cityscapes/ACDC và vẽ hình |
| [06_k2_evaluate_report.ipynb](06_k2_evaluate_report.ipynb) | Đọc ZIP checkpoint đã hoàn thành để chỉ evaluate và xuất PNG/SVG; không train lại |
| [07_k2_aug_legacy_train_eval.ipynb](07_k2_aug_legacy_train_eval.ipynb) | Đối chứng B0+K1, legacy20epoch/seed42; tự audit với B0 rồi đánh giá |
| [08_k2_film_legacy_train_eval.ipynb](08_k2_film_legacy_train_eval.ipynb) | Đối chứng B0+K1+FiLM, không loss điều kiện; cùng recipe20epoch |
| [09_weather_drift_pilot.ipynb](09_weather_drift_pilot.ipynb) | Pilot nguồn: phân tích hướng sai lệch feature, sau đó chín đối chứng decoder-side với encoder cố định |
| [10_cv_results_review.ipynb](10_cv_results_review.ipynb) | CPU: bảng kết quả đã đo, ablation, từng thời tiết/lớp, confusion matrix và phần thí nghiệm còn thiếu; không train |
| [11_paired_style_bank_pilot.ipynb](11_paired_style_bank_pilot.ipynb) | Source-only: ngân hàng style tuyệt đối/ghép sai/đúng cặp; năm đối chứng decoder3epoch, checkpoint và biểu đồ; code snapshot nhúng sẵn |

Notebook11 trên nhánh `codex/paired-style-pilot` dùng Cityscapes và B0 nguồn đã hoàn
thành; không đọc ACDC. Đây là pilot cơ chế với encoder cố định, chưa phải baseline
SHADE đầy đủ. [Cơ chế, phạm vi và cách lưu/resume](../docs/PAIRED_STYLE_PILOT.md).

Notebook10 tham khảo cách báo cáo của notebook NLP do nhóm cung cấp. Mở local và Run All
để đọc snapshot [kết quả B0 đã đo](../results/cv_comparison_seed42/README.md), hoặc thêm
`cv_comparison_report.zip` vào Kaggle Input. Sinh lại báo cáo từ cache đánh giá đầy đủ
bằng `python -m scripts.build_cv_comparison`; không suy diễn điểm của baseline bài báo
chưa chạy hoặc dùng thời gian train làm FPS.

Notebook09 nằm trên nhánh `codex/weather-drift-pilot`, đã đồng bộ main tại e005ba5.
Mặc định chỉ diagnosis; không train lại B0/B2/DeepLab, không đọc ACDC. Gắn Cityscapes
và ZIP baseline B0 đã hoàn thành. Đây là pilot 64fit/32holdout recording-disjoint
trong Cityscapes TRAIN, không phải benchmark val500/ACDC. [Phạm vi, đối chứng và cổng
quyết định](../docs/WEATHER_DRIFT_PILOT.md). Không tự chạy các control trước khi đọc diagnosis.

K1 là phần mở rộng trên nhánh riêng. Notebook03 chỉ cần CPU + Internet, có demo với khoảng cách tổng hợp đã biết và preview ảnh Cityscapes train nếu được gắn vào input. Fog cần metric distance hoặc disparity/camera; thiếu độ sâu thì bỏ riêng fog. [Cách chạy và giới hạn](../docs/K1_WEATHER.md).

Notebook04 nằm **cùng nhánh K1** và dùng trực tiếp generator K1. Mặc định train một arm `baseline` trong20epoch; chọn `film_clean`, `aug`, `film`, `k2` trong các phiên độc lập để làm ablation. `WEATHER_MODE=no-fog` giữ bốn điều kiện như pilot đã chạy; đặt `full` và cung cấp depth để train đủ năm nhãn trong một đợt thí nghiệm riêng. Chỉ gắn Cityscapes để train/chọn best; ACDC đánh giá sau khi khóa candidate. K3/K4 chưa nằm trong notebook này. [Cách chuẩn bị dữ liệu, ablation và resume](../docs/K2_TRAINING.md).

Notebook05/06 là luồng K2 riêng, không thay cohort B2/DeepLab. Notebook06 dùng được ngay với checkpoint20epoch cũ. Notebook05 có recipe ứng viên mới, chưa chứng minh tăng mIoU; cần baseline cùng recipe40epoch để đối chứng. ACDC được gắn làm input cho bước **đánh giá sau train**, không truyền vào loss hoặc dùng chọn checkpoint. [Cách chạy, khác biệt validation/test và các biểu đồ](../docs/K2_OPTIMIZATION.md).

**Hai đối chứng còn thiếu cho pilot cũ:** dùng notebook07 (`aug`) và08 (`film`), mỗi notebook một phiên riêng. Gắn Cityscapes, ACDCdataset và output **Version2** của notebook `nguyenminhtoan/k2-frozen-evaluation-cityscapes-acdc`, trong đó có `k2_baseline_comparison_bundle.zip`. Chọn GPU + Internet rồi **Save Version → Save & Run All**. Không đổi ARM,20epoch,seed42,batch2,canvas512×1024 hoặc K1 no-fog/severity1–5; không dùng recipe40epoch để đối chiếu với B0/K2 cũ. Checkpoint best/last và full/share ZIP lưu sau mỗi epoch. ACDC chỉ đọc sau khi train đủ horizon và audit cùng nguồn/khởi tạo B0 thành công. Nếu không đủ9giờ phiên, tiếp tục bằng full ZIP của đúng arm; không cần train lại B0/K2. K3/K4 chưa chạy.


DeepLab có đủ aug như B2. Không còn phải đổi ARM hoặc PROFILE_ONLY trong notebook. Chỉ khai báo CODE_INPUT/CITYSCAPES_ROOT khi auto-find không rõ và RESUME_INPUT nếu tiếp tục kết quả trước. Run All sẽ lần lượt chạy ba chiến thuật độc lập của model đó, mỗi chiến thuật20epoch; không dùng weights baseline để học nối proposed.

Mỗi suite chuẩn bị/chuyển nhãn Cityscapes một lần, cùng train2975/val500, không ACDC input. Một ZIP chung lưu profile, source, dữ liệu đã chuẩn bị và checkpoint cả ba arm sau mỗi epoch. Gần hết cửa sổ phiên10giờ thì dừng an toàn; mở phiên mới, gắn ZIP và đặt RESUME_INPUT rồi Run All. Profile/epoch đã chốt được kiểm tra và tái sử dụng.

Hai model có tổng6lượt. Quota30giờ chung không được đọc tự động từ Kaggle; chưa bảo đảm đủ cả6lượt. Queue không tự giảm20epoch hoặc bỏ aug nếu chưa xong. Khi hết quota cần tiếp tục từ ZIP lúc có tài nguyên.

Sinh lại bằng `python -m scripts.build_kaggle_notebooks`, dùng **cùng code ZIP mới** cho hai notebook. [Hướng dẫn](../docs/TRAINING_GUIDE.md) · [Phương pháp](../docs/DG_METHOD.md)

## Thành viên chạy tiếp DeepLab consistency

**Cập nhật 24/11/2026: đã nhận ZIP DeepLab đủ 20/20/20; không cần chạy lại notebook03.** Hướng dẫn dưới đây được giữ để truy vết lượt resume từ epoch4. [Kết quả hoàn chỉnh](../results/dg_deeplabv3plus_resnet50_seed42/README.md) · [Bước đánh giá ACDC](../results/dg_cohort_seed42/README.md).

Dùng **[03_resume_deeplab_consistency.ipynb](03_resume_deeplab_consistency.ipynb)** cho ZIP DeepLab đã nghiệm thu có baseline20, aug20 và consistency4. Đây là wrapper resume độc lập; hai notebook phía trên phục vụ chạy suite mới hoặc resume thủ công.

1. Pull repo rồi import notebook03 vào một notebook Kaggle mới.
2. Thêm đúng Cityscapes với mount `/kaggle/input/datasets/kavithak1388/cityscapes/Cityscape`, cùng version đã dùng, có ảnh và gtFine train/val. Không cần ACDC hoặc code ZIP riêng.
3. Checkpoint `20/20/4` được chia thành các file dưới2GiB tại [GitHub Release](https://github.com/MinhToan1001/adverse-weather-segmentation/releases/tag/deeplab-dg-seed42-resume-e4). Giữ `RESUME_INPUT=None`: nếu không có input kết quả DeepLab, notebook tự tải các phần, kiểm SHA256 và ghép ZIP. Git pull chỉ lấy code/notebook; weights được tải lúc chạy, không nằm trong lịch sử Git.
4. Nếu đã có ZIP `dg_deeplabv3plus_resnet50_suite_seed42.zip` hoặc thư mục kết quả đã giải nén trong input, wrapper ưu tiên bản đó. Có nhiều bản DeepLab thì đặt RESUME_INPUT theo Copy path; không chọn tùy ý. Tải/kiểm hash thất bại sẽ dừng, không bắt đầu train mới.
5. Bật GPU/Internet và Save Version → Save & Run All. Với ZIP hiện tại, log phải báo tiếp tục consistency từepoch5 đến20; baseline/aug được kiểm tra và bỏ qua.
6. Khi có `suite_complete`, ba nhánh20/20, tải ZIP DeepLab mới và gửi lại để nghiệm thu.

Gói Release giữ weights/optimizer/RNG/log/config/source, loại ảnh và3.475mask Cityscapes khỏi gói công khai. Notebook tạo lại mask từ input Cityscapes của người chạy rồi kiểm SHA256 của từng bản đồ pixel, giữ nguyên manifest/config đã khóa. Điều kiện [Cityscapes](https://www.cityscapes-dataset.com/license/) hạn chế phân phối lại dữ liệu và phiên bản sửa đổi; checkpoint được bàn giao riêng với dataset.

Notebook lấy source snapshot đã khóa trong ZIP và kiểm hash, giữ nguyên config/LR/seed/20epoch. Wrapper03 được lưu trực tiếp trong repo, không thay source training và không sinh lại bằng generator của hai notebook train. [Chi tiết checkpoint và thời gian dự kiến](../results/dg_deeplabv3plus_resnet50_seed42/README.md).
