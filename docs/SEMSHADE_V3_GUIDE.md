# Hướng dẫn chạy Ma trận Đối xứng 2×3 SemSHADE v3 (Kế hoạch 1 tuần trên Kaggle T4)

## 1. Sáu notebook đối xứng 2×3 đã tạo sẵn (cùng 40 epoch, cùng 2.975 ảnh Cityscapes)

| Ưu tiên | File Notebook | Mô hình (Tổng / Trainable) | Tham số thêm | Thời gian (1× T4) | Mục tiêu khoa học |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | [01_v3_b2_baseline.ipynb](../notebooks/01_v3_b2_baseline.ipynb) | SegFormer-B2 (27,36M / 27,36M) | Mốc Row 1 | ~2,2–2,6h | Cải thiện code B2 Baseline (tách rõ phần tăng do kỹ thuật train/eval so với v2 50,86%) |
| **2** | [03_v3_b2_semshade.ipynb](../notebooks/03_v3_b2_semshade.ipynb) | SegFormer-B2 (27,36M / 27,36M) | **+0** | ~4,5–5,2h | Chứng minh **SemSHADE** cứu sụp đổ Night Sky và tăng mạnh ACDC trên B2 mà **không thêm tham số hay giáo viên ngoài** |
| **3** | [04_v3_dinov2s_baseline.ipynb](../notebooks/04_v3_dinov2s_baseline.ipynb) | DINOv2-S/14 + Freq-Rein (26,52M / 4,46M) | **−0,84M** so với B2 | ~1,6–2,0h | Mốc Baseline của mô hình VFM-PEFT (ít tham số hơn B2 và train ít hơn 6,1×) |
| **4** | [06_v3_dinov2s_semshade.ipynb](../notebooks/06_v3_dinov2s_semshade.ipynb) | DINOv2-S/14 + Freq-Rein (26,52M / 4,46M) | **+0** so với `04` | ~3,4–4,0h | Chứng minh **cùng chiến lược SemSHADE** bật tiếp hiệu năng trên mô hình VFM-PEFT |
| **5** | [02_v3_b2_shade_tuned.ipynb](../notebooks/02_v3_b2_shade_tuned.ipynb) | SegFormer-B2 (27,36M / 27,36M) | **+0** | ~4,2–4,8h | Mốc trung gian **Tuned SHADE** trên B2 để tách rạch ròi độ tăng `Baseline → SHADE → SemSHADE` |
| **6** | [05_v3_dinov2s_shade_tuned.ipynb](../notebooks/05_v3_dinov2s_shade_tuned.ipynb) | DINOv2-S/14 + Freq-Rein (26,52M / 4,46M) | **+0** | ~3,2–3,8h | Mốc trung gian **Tuned SHADE** trên DINOv2-S để hoàn thiện 100% bảng 2×3 đối xứng |

- **Đợt 1 — 4 lượt cốt lõi (`01, 03, 04, 06`):** chỉ mất **~12–13,5 giờ GPU T4** (chạy xong trong 2 ngày đầu) — đã đủ chứng minh cả 2 mô hình Baseline vs SemSHADE!
- **Đợt 2 — 2 lượt hoàn thiện ma trận 2×3 (`02, 05`):** thêm **~7,5–8,5 giờ GPU T4** (ngày 3–4) — hoàn tất toàn bộ 6 ô đối xứng trong **~19–22,5 giờ**, vẫn còn dư 7–10 giờ trong hạn mức miễn phí 30 giờ/tuần của Kaggle!
- *(Tùy chọn nếu còn dư giờ GPU)*: Mở `03_v3_b2_semshade.ipynb` và đổi dòng đầu `ARM = 'b2_semshade_vfmrc'` để chạy thêm nhánh ablation chưng cất *training-only* `DINOv2-S → B2` (0% tham số thêm lúc suy luận).

## 2. Chứng minh trước hội đồng: "Tăng điểm là do học tốt hơn hay do thêm tham số?"

Khi chạy chế độ `MODE = 'report'` với 6 file `*_evaluation.zip`, `scripts/report_v3.py` tự động xuất `paired_bootstrap_ci.csv` gồm cả 95% CI và hai cột **`delta_params_m`**, **`delta_trainable_m`**:

1. **Trong hàng SegFormer-B2 (`02 vs 01`, `03 vs 01`, `03 vs 02`):** `delta_params_m = 0.00`, `delta_trainable_m = 0.00`, `external_teacher = none`, cùng FPS suy luận → **100% chứng minh phần tăng đến từ chất lượng biểu diễn học được của chiến lược huấn luyện**.
2. **Trong hàng DINOv2-S (`05 vs 04`, `06 vs 04`, `06 vs 05`):** `delta_params_m = 0.00`, `delta_trainable_m = 0.00` → **chứng minh chiến lược tổng quát được trên kiến trúc thứ hai mà không thêm tham số**.
3. **Giữa Hàng 2 và Hàng 1 (`04 vs 01`, `05 vs 02`, `06 vs 03`):** `delta_params_m = -0.84` (**ít hơn 3,1%**), `delta_trainable_m = -22.90` (**ít hơn 6,1×**) → **bác bỏ hoàn toàn giả thuyết phình to mô hình**.

## 3. Cách chạy trên Kaggle

1. Upload notebook lên Kaggle → gắn dataset **Cityscapes** và **ACDC** *(tùy chọn gắn **BDD100K**)*.
2. Trong **Settings**: chọn **Accelerator = GPU T4 x1**, bật **Internet = On**, giữ **Private**.
3. Nhấn **Save Version → Save & Run All**.
4. Nếu cần resume: tải `v3_<arm>_seed42.zip`, gắn làm Input ở phiên mới, điền đường dẫn vào `RESUME_INPUT` rồi chạy tiếp.
5. Tổng hợp kết quả sau khi chạy xong: mở bất kỳ notebook nào, đặt `MODE = 'report'` và điền `REPORT_INPUTS = {'b2_baseline': '...', 'b2_shade_tuned': '...', 'b2_semshade': '...', 'dinov2s_baseline': '...', 'dinov2s_shade_tuned': '...', 'dinov2s_semshade': '...'}` để xuất `comparison_table.csv`, `paired_bootstrap_ci.csv`, `comparison_table.tex` và `matched_param_comparison.png`.

## 4. Kiểm thử cục bộ trước khi đẩy lên Kaggle

```powershell
.venv/Scripts/python.exe -m scripts.build_kaggle_notebooks
.venv/Scripts/python.exe -m pytest -q
npm.cmd test
```
