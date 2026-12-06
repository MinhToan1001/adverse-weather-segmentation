# Trạng thái kết quả và bằng chứng

**B2 DG v2:** đã xác minh bốn lượt huấn luyện và đánh giá cả bốn checkpoint trên ACDC val406. Baseline đạt **50,86% mIoU**, cao nhất trong bốn lượt. [Bảng điểm ACDC và kiểm chứng](dg_v2_acdc_seed42/README.md) · [Điểm Cityscapes dùng chọn checkpoint](dg_v2_seed42/README.md) · [Bằng chứng triển khai DG v2](dg_v2_implementation/README.md).

**B2 style, cập nhật 04/12/2026:** paired_delta / shuffled_delta / absolute_weather
đã đủ20epoch, best18 và đánh giá Cityscapes val500 + ACDC val406. ACDC lần lượt
**51,13% / 50,96% / 50,87%**. Các chênh lệch nhỏ, CI paired–shuffled và
paired–absolute còn chứa0 trong một seed. SHADE chưa có artifact final eval
trong bảng này. Absolute đã xuất đủ2000ảnh test; chưa có điểm máy chủ.
[Bảng tổng hợp, biểu đồ và audit](b2_style_seed42/README.md).

**Kết quả kết hợp B2:** [Paired Delta + CE + Dice](b2_ensemble_acdc_seed42/README.md) đạt 51,31% mIoU trên ACDC val406, cao hơn CE 0,45 điểm phần trăm. Xem bảng theo thời tiết, từng lớp và khoảng tin cậy trong báo cáo.

## DG v1 đã hoàn thành

**Đã nghiệm thu sáu lượt đủ 20 epoch**, cập nhật ngày 24/11/2026. Cả hai model đủ baseline/aug/consistency. [Biên bản khóa sáu checkpoint](dg_cohort_seed42/README.md); **đã đánh giá đủ 12 job ngày 26/11**. [Kết quả ACDC và kiểm chứng](dg_evaluation_seed42/README.md).

| Model | baseline20 | aug20 | Consistency trong ZIP đã nhận |
| --- | ---: | ---: | --- |
| [B2](dg_segformer_b2_seed42/README.md) | 73,98% | 74,37% | 20/20epoch;74,44% |
| [DeepLabV3+R50](dg_deeplabv3plus_resnet50_seed42/README.md) | 71,82% | 72,08% | 20/20epoch; 71,58% |

Các điểm trên là Cityscapes val500 dùng chọn checkpoint; không phải điểm ACDC hoặc test độc lập. B2 consistency hơn aug 0,071 điểm phần trăm, DeepLab consistency thấp hơn aug 0,507 điểm. Một seed chưa chứng minh ổn định hay ưu thế trên thời tiết xấu. ACDC val406 đã nghiệm thu: B2 baseline/aug/consistency đạt **49,02%/52,47%/52,46%**, DeepLab đạt **34,26%/40,35%/42,20%**. Aug giúp cả hai, consistency không tăng mIoU gộp ở B2 nhưng tăng ở DeepLab trong seed này. Điểm tiny CPU probe không được dùng làm độ chính xác của model.

| Bằng chứng | Phạm vi |
| --- | --- |
| [Suite tự động](dg-suite-automation/README.md) | Queue ba chiến thuật, resume, bootstrap notebook, profile seal và source preflight |
| [DG CPU QA](dg-implementation/README.md) | Loss/gradient/geometry; hai model chạy thử nhỏ và save/resume khớp chạy liền |

Test record ghi rõ phiên bản và thời điểm kiểm tra. Kết quả tests xác nhận phần mềm ở phạm vi đã thử, không thay thế mIoU hay timing GPU. [Kế hoạch còn lại](../research/PROJECT_COMPLETION_PLAN.md).

## Pilot K1 + K2 trên B0 — nhóm thí nghiệm riêng

Đã có bốn run B0, B0+K1, B0+K1+FiLM, B0+K1+FiLM+loss điều kiện, cùng20epoch/seed42. Audit nguồn/khởi tạo khớp; đã đánh giá đủ Cityscapes val500 và ACDC val406. ACDC mIoU lần lượt **38,25% /37,92% /37,82% /37,13%**: chưa có cải thiện tổng so với B0. K1 khi train bật clean/night/rain/snow, không fog; ACDC đánh giá đủ bốn thời tiết thật.

[Bảng so sánh, ablation và giới hạn](cv_comparison_seed42/README.md) · [Notebook trình bày kết quả](../docs/LEGACY_NOTEBOOKS.md). Bảng có IoU từng lớp/thời tiết và CI theo recording, chỉ một seed huấn luyện. Không gộp vào cohort sáu lượt B2/DeepLab, không nhận đây là tái lập baseline phương pháp bài báo. Bản ghi pilot cũ giữ nguyên tại [summary.json](k2-kaggle-seed42/summary.json).

## Kết quả lịch sử — ngoài bảng DG

Các run dưới từng học ảnh và nhãn ACDC. Giữ nguyên báo cáo/weights để truy vết và phục vụ demo; không sử dụng điểm đó để chứng minh DG. B0 đã bỏ khỏi lượt train mới.

| Run | Cityscapes monitor188, source best | ACDC dev402, adapted best | Official validation của run này |
| --- | ---: | ---: | --- |
| [B0 lịch sử](segformer_b0_seed42/README.md) | 65,13% | 51,65% | Chưa nghiệm thu |
| [B2 lịch sử](segformer_b2_seed42/README.md) | 74,74% | 63,02% | Chưa nghiệm thu |

Đây là điểm chọn checkpoint trên split nội bộ, không phải ACDC val406. Demo Node.js hiện dùng B2 source/adapted của các run này. ACDC đã được xem trong phát triển là giới hạn phải công bố của đánh giá DG tiếp theo.

## Quy tắc lưu kết quả

- Git giữ config/tài liệu, bảng số nhỏ và báo cáo kiểm chứng.
- Dataset, weights, optimizer/RNG state, ZIP, ảnh dataset/panel và log lớn nằm local trong `data/`, `outputs/` hoặc input Kaggle; không commit.
- Giữ ZIP gốc để resume, cả snapshot code của run. Không thay config/đổi tên kết quả cũ thành protocol mới.
- Các log XML/TXT và báo cáo phần mềm cũ đã thay thế được gỡ khỏi cây hiện hành; xem lịch sử Git khi cần.
