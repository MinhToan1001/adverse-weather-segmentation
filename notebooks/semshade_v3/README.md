# SemSHADE v3.1 · Ma trận đối xứng 3×3 khớp tham số (~26.5M–27.4M)

[Trang dự án](../../README.md) · [Bảng kết quả chung](../../results/COMPARISON.md) · [Bằng chứng SemSHADE v3.1](../../results/semshade_v3_seed42/README.md)

Mỗi notebook dưới đây **tự chứa toàn bộ mã nguồn (`src/`, `scripts/`, `configs/`)**, không cần upload file code ZIP rời. Chỉ cần upload file `.ipynb` lên Kaggle, gắn dataset **Cityscapes** và **ACDC**, bật **GPU T4 + Internet**, rồi nhấn **Save Version → Save & Run All**.

## Ma trận 9 Notebook (tất cả đều `+0` tham số thêm theo từng hàng)

| Kiến trúc (Tham số / Train) | Cột 1: Baseline ERM | Cột 2: + Tuned SHADE v3.1 *(+0)* | Cột 3: + SemSHADE v3.1 *(+0)* |
| :--- | :--- | :--- | :--- |
| **1. SegFormer-B2** (`27.36M / 27.36M`) | ✅ [01_v3_b2_baseline.ipynb](01_v3_b2_baseline.ipynb) *(`48.43%`)* | [02_v3_b2_shade_tuned.ipynb](02_v3_b2_shade_tuned.ipynb) *(~7.8h)* | 🔥 [03_v3_b2_semshade.ipynb](03_v3_b2_semshade.ipynb) *(~8.5h)* |
| **2. DINOv2-S/14 + Freq-Rein** (`26.52M / 4.46M`) | ✅ [04_v3_dinov2s_baseline.ipynb](04_v3_dinov2s_baseline.ipynb) *(`62.31%`)* | 🔥 [05_v3_dinov2s_shade_tuned.ipynb](05_v3_dinov2s_shade_tuned.ipynb) *(~5.0h)* | ✅ [06_v3_dinov2s_semshade.ipynb](06_v3_dinov2s_semshade.ipynb) *(`64.67%` / MS-TTA `66.36%`)* |
| **3. DeepLabV3+ ResNet-50** (`26.70M / 26.70M`) | ✅ [07_v3_r50_baseline.ipynb](07_v3_r50_baseline.ipynb) *(`33.14%`)* | [08_v3_r50_shade_tuned.ipynb](08_v3_r50_shade_tuned.ipynb) *(~6.5h)* | 🔥 [09_v3_r50_semshade.ipynb](09_v3_r50_semshade.ipynb) *(~6.8h)* |

## Tóm tắt chiến lược SemSHADE v3.1 (so với SHADE ECCV 2022 gốc)

1. **Mask-Free Optical Weather Augmentation** (`src/data/augmentations/optical_weather.py`): mô phỏng `night`, `snow`, `fog`, `rain`, `photometric` không đụng biên nhãn GT (tránh shortcut `Night Sky`).
2. **Smooth CC-SHM + Online FIFO Style Bank** (`src/research/semshade.py`): trộn thống kê đặc trưng độc lập theo 4 nhóm quang học có làm mịn biên `5×5`, đặt ở `stage 0` (và đặt **sau `LayerNorm`** trên `DINOv2-S` để bảo toàn `100%` backbone đóng băng `LVD-142M`).
3. **Haar 2D Wavelet Frequency Perturbation**: giữ nguyên cấu trúc tần số thấp `LL`, chỉ nhiễu nhẹ dải tần số cao `LH/HL/HH` (`0.82–1.18×`).
4. **Confidence-Gated EMA-SC + Cosine RC + Source-Only RCS**: dùng EMA Teacher (`0.995`) lọc pixel tin cậy `conf >= 0.5` (`sc_weight = 0.20`, `T = 1.0`, `clean_loss_weight = 0.65`), Cosine RC bám chính encoder đóng băng (`0` giáo viên ngoài), và lấy mẫu lớp hiếm vừa phải (`RCS T = 0.25, prob = 0.35`).
5. **Đảm bảo đủ output test trong 1 phiên Kaggle**: khóa `SESSION_HOURS = 9.5` (luôn chừa `>= 2.5h` cho eval), bật `EVAL_ON_PARTIAL = True`, tự chạy **Sliding-Window FP32** + **Multi-Scale Flip TTA (`0h train`)** và xuất đầy đủ `*_report.zip` & `*_evaluation.zip`.

## Sinh lại toàn bộ 9 notebook sau khi sửa code

```powershell
python -m scripts.build_v3_notebooks --all
```
