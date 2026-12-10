# SemSHADE v3.1 · Ma trận đối xứng 3×3 khớp tham số (~26.5M–27.4M) · seed 42

[Trang dự án](../../README.md) · [Bảng so sánh chung](../COMPARISON.md) · [Notebook SemSHADE v3.1](../../notebooks/semshade_v3/README.md) · [Hướng dẫn kỹ thuật](../../docs/SEMSHADE_V3_GUIDE.md)

## Giao thức đồng nhất tuyệt đối (Source-Only DGSS)

- **Dữ liệu huấn luyện:** 100% `Cityscapes train` (**2.975 ảnh**), chọn checkpoint tốt nhất theo `Cityscapes val500` (**500 ảnh**), **ZERO ảnh/nhãn ACDC** trong lúc train hay chọn checkpoint.
- **Lịch train & mất mát:** `40 epoch` (`eff_bs = 8`, `~14.875 iterations`), `CE + 0.35 Dice`, `EMA (decay = 0.995)`, crop độ phân giải gốc (`native_scale_crop`), AMP FP16 (riêng loss tính FP32).
- **Đánh giá độc lập:** Sliding-Window FP32 bảo toàn tỉ lệ ảnh (`short_edge = 768`, không thanh đen letterbox) trên `Cityscapes val500` và `ACDC val406` (100 Fog, 106 Night, 100 Rain, 100 Snow) + tùy chọn tầng 3 **Multi-Scale Flip TTA (`0h train`)**.
- **Chứng minh nguồn gốc độ tăng (học biểu diễn vs. tham số):** Trong cùng một kiến trúc, `Baseline`, `SHADE Tuned` và `SemSHADE v3.1` có **cùng chính xác số tham số đến từng tham số đơn lẻ (`+0` tham số phụ, `0` giáo viên ngoài)**; giữa 3 kiến trúc (`R50 26.70M`, `B2 27.36M`, `DINOv2-S 26.52M`), chênh lệch tổng tham số dưới `3.2%`.

## Kết quả đã xác minh (`seed 42`)

Chi tiết đầy đủ: [summary.csv](summary.csv) · [paired_bootstrap_ci.csv](paired_bootstrap_ci.csv) · [per_class_dinov2s.csv](per_class_dinov2s.csv) · [verification.json](verification.json)

| Cấu hình | Tổng tham số (Train) | Best ep | City val500 | **ACDC val406** | Fog | Night | Rain | Snow | **ACDC MS-TTA** | ECE ↓ | FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `07 · r50_baseline` *(DeepLabV3+ R50)* | `26.70M` (`26.70M`) | 40 | `76.48%` | `33.14%` | `54.45%` | `13.50%` | `39.28%` | `36.68%` | `35.36%` | `0.1434` | `14.99` |
| `01 · b2_baseline` *(SegFormer-B2)* | `27.36M` (`27.36M`) | 35 | `78.64%` | `48.43%` | `65.38%` | `24.68%` | `54.31%` | `50.07%` | — | `0.1138` | `7.39` |
| `04 · dinov2s_baseline` *(DINOv2-S + Freq-Rein)* | `26.52M` (`4.46M`) | 30 | `79.54%` | `62.31%` | `74.07%` | `41.79%` | `64.64%` | `67.33%` | — | `0.0568` | `17.66` |
| `06 · dinov2s_semshade` *(v3.0 quá chuẩn hóa)* | `26.52M` (`4.46M`) | 30 | `69.21%` | `53.72%` | `67.78%` | `34.35%` | `53.66%` | `58.85%` | — | `0.0598` | `16.47` |
| **`06 · dinov2s_semshade` (v3.1 chốt)** | **`26.52M` (`4.46M`)** | **38** | **`79.96%`** | **`64.67%`** | **`76.40%`** | **`43.41%`** | **`66.50%`** | **`68.14%`** | **`66.36%`** | `0.0614` | `16.12` |

## Kiểm định thống kê Paired Recording Bootstrap (2.000 mẫu, phân tầng theo thời tiết & clip)

- **`dinov2s_semshade_v31` vs `dinov2s_baseline` (`+0` tham số):** **`+2.365 pp`**, 95% CI **`[+1.239, +3.263] pp`** → cải thiện có ý nghĩa thống kê chặt chẽ, 100% đến từ chiến lược học.
- **`dinov2s_semshade_v31` vs `dinov2s_semshade_v30` (`+0` tham số):** **`+10.948 pp`**, 95% CI **`[+9.258, +12.299] pp`** → chứng minh định lượng tác động của tinh chỉnh v3.1 (đặt SHM sau `LayerNorm`, bỏ rò rỉ biên GT, cân bằng `sc_weight=0.20` + lọc độ tin cậy EMA).
- **`dinov2s_semshade_v31` vs `b2_baseline` (`-0.84M` tham số):** **`+16.239 pp`**, 95% CI **`[+13.752, +17.562] pp`**.
- **`dinov2s_semshade_v31` vs `r50_baseline` (`-0.18M` tham số):** **`+31.528 pp`**, 95% CI **`[+29.222, +32.886] pp`**.

## Các lượt còn trống trong ma trận 3×3 (nếu nhóm có thêm giờ GPU Kaggle)

1. `05_v3_dinov2s_shade_tuned.ipynb` (~5.0h): cột đối chứng SHADE gốc (ECCV 2022) trên DINOv2-S.
2. `09_v3_r50_semshade.ipynb` (~6.8h): chứng minh SemSHADE v3.1 trên CNN ResNet-50.
3. `03_v3_b2_semshade.ipynb` (~8.5h): chứng minh SemSHADE v3.1 trên SegFormer-B2.
4. `08_v3_r50_shade_tuned.ipynb` (~6.5h) và `02_v3_b2_shade_tuned.ipynb` (~7.8h): lấp kín 100% ma trận `3 × 3`.
