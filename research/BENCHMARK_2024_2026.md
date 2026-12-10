# So sánh chuẩn khoa học 2022–2026 · Cityscapes $\rightarrow$ ACDC (Phân tầng theo số tham số)

Tài liệu này khóa **quy tắc so sánh công bằng** cho báo cáo cuối kỳ và bài báo khoa học, nhằm tránh lỗi so sánh khập khiễng giữa mô hình nhẹ (~27M tham số) với Vision Foundation Model khổng lồ (~304M tham số), đồng thời cô lập rạch ròi **độ tăng do học biểu diễn tốt hơn** với **độ tăng do thêm tham số**.

## 1. Quy tắc so sánh công bằng (chống bắt bẻ khi bảo vệ)

1. **Cùng nguồn dữ liệu:** 100% mô hình trong bảng thực nghiệm chính chỉ huấn luyện trên **Cityscapes train (2.975 ảnh)**, **không dùng ảnh, nhãn hay thống kê ACDC** trong lúc train hoặc chọn checkpoint (*Source-Only Domain Generalization*).
2. **Cùng không gian nhãn & chỉ số:** 19 lớp Cityscapes, bỏ qua void `255`, tính mIoU bằng cách gộp toàn bộ ma trận nhầm lẫn trên **406 ảnh ACDC val** (hoặc **2.000 ảnh ACDC official test** qua máy chủ ETH Zurich), không TTA.
3. **Ma trận đối xứng 2×3 cô lập tham số (0% biến nhiễu):** Trong cùng mỗi kiến trúc, cả 3 chiến lược (`Baseline → Tuned SHADE → SemSHADE`) giữ nguyên **0 tham số thêm**, **0 giáo viên ngoài**, cùng 40 epoch, `CE + 0.35 Dice`, `EMA 0.995` và `Sliding-Window Inference`.
4. **Tách rõ 3 tầng kích thước mô hình:** Không trộn con số công bố từ mô hình 88M–304M vào cùng cột thực nghiệm nội bộ 26,5M–27,4M.

---

## 2. Bảng thực nghiệm nội bộ — Ma trận đối xứng 2×3 ở tầng tương đồng tham số (~26,5M – 27,4M)

Cả **3 thế hệ kiến trúc** trong repo đều nằm trong đúng khoảng **26,52M – 27,36M tổng tham số** (chênh lệch dưới 3,1%):

| Nhóm / Phương pháp | Kiến trúc | Pretraining | Tổng Params | Trainable | Thêm Params | ACDC Val All | Fog | Night | Rain | Snow | Night Sky |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepLabV3+ ERM *(v1 đã đo)* | ResNet-50 (CNN) | ImageNet-1K | 26,70M | 26,70M | — | 34,26% | 54,95% | 15,80% | 40,50% | 40,13% | — |
| DeepLabV3+ Aug + KL *(v1 đã đo)* | ResNet-50 (CNN) | ImageNet-1K | 26,70M | 26,70M | +0 | 42,20% | 57,01% | 23,47% | 43,08% | 45,61% | — |
| SegFormer-B2 CE *(v2 cũ, 20e, 2.380 ảnh)* | MiT-B2 (ViT) | ImageNet-1K | 27,36M | 27,36M | — | 50,86% | 67,18% | 27,10% | 55,62% | 51,64% | **0,73%** |
| SegFormer-B2 Paired-Delta *(v2 cũ, damped)* | MiT-B2 (ViT) | ImageNet-1K | 27,36M | 27,36M | +0 | 51,13% | 66,16% | 27,33% | 56,65% | 51,76% | **1,72%** |
| **NB 01 · B2 Baseline (v3, 40e, 2.975 ảnh)** | MiT-B2 (ViT) | ImageNet-1K | **27,36M** | 27,36M | Mốc R1 | *Chờ chạy* | — | — | — | — | — |
| **NB 02 · B2 + Tuned SHADE (v3)** | MiT-B2 (ViT) | ImageNet-1K | **27,36M** | 27,36M | **+0** | *Chờ chạy* | — | — | — | — | — |
| **NB 03 · B2 + SemSHADE (v3, Đề xuất)** | MiT-B2 (ViT) | ImageNet-1K | **27,36M** | 27,36M | **+0** | *Chờ chạy* | — | — | — | — | *Kỳ vọng bật mạnh* |
| **NB 04 · DINOv2-S + Freq-Rein Baseline (v3)** | ViT-S/14 + PEFT | LVD-142M (SSL) | **26,52M** | **4,46M** | **−0,84M** | *Chờ chạy* | — | — | — | — | — |
| **NB 05 · DINOv2-S + Tuned SHADE (v3)** | ViT-S/14 + PEFT | LVD-142M (SSL) | **26,52M** | **4,46M** | **+0** | *Chờ chạy* | — | — | — | — | — |
| **NB 06 · DINOv2-S + SemSHADE (v3, Đề xuất)** | ViT-S/14 + PEFT | LVD-142M (SSL) | **26,52M** | **4,46M** | **+0** | *Chờ chạy* | — | — | — | — | — |

*(Nhánh ablation tùy chọn ngoài bảng 2×3 chính: `b2_semshade_vfmrc` dùng thêm DINOv2-S đóng băng chỉ lúc huấn luyện để đo riêng hiệu ứng chưng cất chéo VFM-RC lên B2 mà vẫn giữ 27,36M / 0% chi phí test.)*

---

## 3. Tham chiếu các bài báo DGSS công bố 2022–2026 (Phân tách rõ tầng kích thước)

> **Lưu ý khi trình bày trước hội đồng:** Các con số bên dưới là **số công bố từ bài báo gốc** (khác quy mô tham số / nguồn pretraining / độ phân giải hoặc có TTA/multiscale), tuyệt đối **không trộn vào cột thực nghiệm nội bộ** mà đặt ở **phần tham chiếu theo tầng kích thước**.

| Bài báo | Hội nghị / Năm | Ý tưởng cốt lõi liên hệ trực tiếp với dự án | Backbone | Tổng Params | Cityscapes $\rightarrow$ ACDC mIoU (công bố) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **SHADE** *(Zhao et al.)* | ECCV 2022 | Style Hallucination (SHM) + SC + RC | ResNet-50/101 | ~40–60M | Cơ sở khởi điểm của dự án *(bản gốc đánh giá chính trên GTA5→CS/BDD/MV)* |
| **ISSA** *(Li et al.)* | WACV 2023 | Trộn phong cách nội nguồn (StyleGAN/masked noise) | SegFormer / HRNet | ~27–84M | Chứng minh tăng đa dạng nội nguồn cải thiện CS→ACDC |
| **ReVT** *(Termöhlen et al.)* | ICCVW 2023 | Weight-averaging cho MiT-B2 không tăng chi phí test | **MiT-B2** | **~27,4M** | Cùng tầng nhẹ MiT-B2 (~43,8–50,1% avg đa miền OOD) |
| **CMFormer** *(Bi et al.)* | AAAI 2024 | Content-enhanced Mask Transformer cho thời tiết xấu | Swin-B | ~88M | **60,9%** ACDC avg *(Fog 77,8 / Night 33,7 / Rain 67,6 / Snow 64,3)* |
| **Rein** *(Wei et al.)* | CVPR 2024 | Đóng băng VFM + học token hạng thấp (<1% tham số) | DINOv2-L | ~304M | **77,6%** ACDC test *(tầng VFM lớn — dự án chuyển thể sang tầng 26,5M `DINOv2-S`!)* |
| **FADA** *(Bi et al.)* | NeurIPS 2024 | Phân tách **Haar Wavelet** (LL nội dung vs LH/HL/HH phong cách) trên VFM | DINOv2-L | ~304M | Đưa trực tiếp cơ chế Haar DWT vào `HaarFrequencyGate` & `SemSHADE` |
| **VLTSeg** *(Hümmer et al.)* | ACCV 2024 | Transfer EVA-02-CLIP ViT-L + Mask2Former | EVA-02-L/14 | ~304M | **73,3%** ACDC val / **77,9%** ACDC test *(multiscale 4 tỉ lệ + TTA)* |
| **SoMA** *(CVPR 2025)* | CVPR 2025 | SVD minor-component adaptation trên VFM | DINOv2-L | ~304M | **78,75%** ACDC test *(tầng VFM lớn)* |

---

## 4. Điểm khác biệt khoa học của **SemSHADE** (Trả lời câu hỏi *"Em đóng góp gì mới?"*)

1. **Phát hiện thực nghiệm có định lượng (Diagnostic Discovery):**
   - Chứng minh *Global-Style Fallacy* trên Cityscapes $\rightarrow$ ACDC: mọi phép tăng cường tối toàn cục hay style affine toàn cục (SHADE gốc) không thể đảo cực tính độ sáng giữa trời và nhà ban đêm (Night Sky sụp còn **0,73%**, kéo precision của Building xuống **51,5%**) và làm lộ ra nghịch đảo thứ hạng giữa ảnh tối mô phỏng với ảnh đêm thật (`DG-03`).
2. **Nâng cấp đồng bộ cả 3 trụ cột SHADE mà không thêm tham số (+0 params):**
   - **CC-SHM (Semantic Optical-Group Style Hallucination):** Tận dụng miễn phí mask nguồn Cityscapes *chỉ lúc train* (với biên mềm *feathered*) để đảo cực tính độ sáng bầu trời đêm, dịch chuyển albedo tuyết chọn lọc bề mặt ngang, kết hợp **Haar Wavelet** (cảm hứng FADA, NeurIPS 2024) và ngân hàng style động theo nhóm quang học ở cả tầng pixel lẫn đặc trưng (`Stages 0,1` của B2 và `Layers 2,5` của DINOv2-S).
   - **EMA-SC + RCS:** Thay JSD yếu ($\lambda=0.1$) bằng EMA Teacher KL cân bằng lớp ($\lambda=2.0$ có warmup) + Rare-Class Sampling mượt theo 19 lớp.
   - **Self-Anchored Cosine RC:** Neo hồi tưởng chuẩn hóa cosine về chính encoder tiền huấn luyện đóng băng của từng kiến trúc (`ImageNet MiT-B2` cho Row 1, `Frozen DINOv2-S` cho Row 2) — giữ tính nhất quán phương pháp mà không đưa thêm giáo viên ngoài vào bảng 2×3 chính.
3. **Thực nghiệm đối xứng 2×3 tách rạch ròi "học tốt hơn" với "thêm tham số":**
   - Trong cùng mỗi hàng (`01→02→03` và `04→05→06`): `delta_params_m = 0.00`, `delta_trainable_m = 0.00`.
   - Giữa hai hàng (`DINOv2-S + Freq-Rein` vs `SegFormer-B2`): `delta_params_m = -0.84M` (**ít tham số hơn**), `delta_trainable_m = -22.90M` (**train ít hơn 6,1×**), đi kèm kiểm định **Bootstrap 95% CI**, **ECE**, và **FPS thực tế**.
