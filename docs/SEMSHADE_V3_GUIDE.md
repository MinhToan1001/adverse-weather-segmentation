# Hướng dẫn chạy Ma trận Đối xứng 3×3 SemSHADE v3.1 (Khớp tham số ~26,5M–27,4M)

## 1. Chín notebook đối xứng 3×3 tự chứa code (cùng 40 epoch, cùng 2.975 ảnh Cityscapes)

Toàn bộ 9 notebook nằm trong [`notebooks/semshade_v3/`](../notebooks/semshade_v3/), đã nhúng sẵn toàn bộ mã nguồn `src/`, `scripts/`, `configs/` (không cần upload code ZIP rời), khóa `SESSION_HOURS = 9.5` + `EVAL_ON_PARTIAL = True` để **100% luôn in & xuất đủ output test/val** (gồm `Cityscapes val500`, `ACDC val406`, `MS-Flip TTA` và `ACDC test2000`) trong 1 phiên Kaggle T4.

| # | File Notebook | Kiến trúc (Tổng / Trainable) | Tham số thêm | Thời gian T4 | Trạng thái / Kết quả ACDC val406 |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 01 | [01_v3_b2_baseline.ipynb](../notebooks/semshade_v3/01_v3_b2_baseline.ipynb) | SegFormer-B2 (`27,36M / 27,36M`) | Mốc Row 1 | `6,09h` | ✅ **Đã xong:** `48,43%` *(CS `78,64%`)* |
| 02 | [02_v3_b2_shade_tuned.ipynb](../notebooks/semshade_v3/02_v3_b2_shade_tuned.ipynb) | SegFormer-B2 (`27,36M / 27,36M`) | **`+0`** | `~7,8h` | ⏳ Chưa chạy *(ưu tiên 2)* |
| 03 | [03_v3_b2_semshade.ipynb](../notebooks/semshade_v3/03_v3_b2_semshade.ipynb) | SegFormer-B2 (`27,36M / 27,36M`) | **`+0`** | `~8,5h` | 🔥 Chưa chạy *(ưu tiên 1)* |
| 04 | [04_v3_dinov2s_baseline.ipynb](../notebooks/semshade_v3/04_v3_dinov2s_baseline.ipynb) | DINOv2-S/14 + Freq-Rein (`26,52M / 4,46M`) | **`−0,84M`** vs B2 | `3,55h` | ✅ **Đã xong:** `62,31%` *(CS `79,54%`)* |
| 05 | [05_v3_dinov2s_shade_tuned.ipynb](../notebooks/semshade_v3/05_v3_dinov2s_shade_tuned.ipynb) | DINOv2-S/14 + Freq-Rein (`26,52M / 4,46M`) | **`+0`** vs `04` | `~5,0h` | 🔥 Chưa chạy *(ưu tiên 1)* |
| 06 | [06_v3_dinov2s_semshade.ipynb](../notebooks/semshade_v3/06_v3_dinov2s_semshade.ipynb) | DINOv2-S/14 + Freq-Rein (`26,52M / 4,46M`) | **`+0`** vs `04` | `6,28h` | ✅ **Đã xong:** **`64,67%`** *(MS-TTA **`66,36%`**, CS `79,96%`)* |
| 07 | [07_v3_r50_baseline.ipynb](../notebooks/semshade_v3/07_v3_r50_baseline.ipynb) | DeepLabV3+ ResNet-50 (`26,70M / 26,70M`) | Mốc Row 3 | `3,56h` | ✅ **Đã xong:** `33,14%` *(MS-TTA `35,36%`, CS `76,48%`)* |
| 08 | [08_v3_r50_shade_tuned.ipynb](../notebooks/semshade_v3/08_v3_r50_shade_tuned.ipynb) | DeepLabV3+ ResNet-50 (`26,70M / 26,70M`) | **`+0`** vs `07` | `~6,5h` | ⏳ Chưa chạy *(ưu tiên 2)* |
| 09 | [09_v3_r50_semshade.ipynb](../notebooks/semshade_v3/09_v3_r50_semshade.ipynb) | DeepLabV3+ ResNet-50 (`26,70M / 26,70M`) | **`+0`** vs `07` | `~6,8h` | 🔥 Chưa chạy *(ưu tiên 1)* |

*(Ghi chú: ngoài 4 ô hoàn tất trên, nhóm còn lưu thêm bản ablation quá chuẩn hóa `dinov2s_semshade v3.0 = 53,72%` tại [`results/semshade_v3_seed42/`](../results/semshade_v3_seed42/README.md) để chứng minh hiệu quả tinh chỉnh v3.1 `+10,95 pp`.)*

## 2. Chứng minh trước hội đồng: "Tăng điểm là do học tốt hơn hay do thêm tham số?"

Khi chạy `scripts/report_v3.py`, bảng `paired_bootstrap_ci.csv` tự động xuất 95% CI kèm `delta_params_m` và `delta_trainable_m`:

1. **Trong từng hàng kiến trúc (`+0` tham số):** `dinov2s_semshade v3.1` (`64,67%`) và `dinov2s_baseline` (`62,31%`) cùng có chính xác **`26.518.035`** tổng tham số, **`4.461.459`** tham số huấn luyện, `extra_train_only_params = 0`, `external_teacher = none` → mức tăng **`+2,37 pp` (95% CI `[+1,24, +3,26]`)** 100% đến từ chiến lược học.
2. **Giữa 3 thế hệ kiến trúc (`< 3,2%` chênh tham số):** `DINOv2-S + Freq-Rein` (`26,52M`) ít tổng tham số hơn cả `DeepLabV3+ R50` (`26,70M`) lẫn `SegFormer-B2` (`27,36M`), và ít tham số huấn luyện hơn gấp `6,1×` (`4,46M` vs `27,36M`).

## 3. Cách chạy trên Kaggle (4 bước)

1. Import đúng file `.ipynb` từ [`notebooks/semshade_v3/`](../notebooks/semshade_v3/) lên Kaggle *(không cần upload code ZIP rời)*.
2. Gắn 2 dataset **Cityscapes** (`leftImg8bit` + `gtFine`) và **ACDC** (`rgb_anon` + `gt`) *(tùy chọn gắn **BDD100K**)*.
3. Bật **Accelerator = GPU T4 x1**, bật **Internet = On**, giữ **Private** → nhấn **Save Version → Save & Run All**.
4. Chạy xong, tải 2 file **`*_report.zip`** và **`*_evaluation.zip`** trong `/kaggle/working/` gửi vào nhóm để cập nhật bảng tổng hợp [`results/COMPARISON.md`](../results/COMPARISON.md).

## 4. Sinh lại notebook & kiểm thử cục bộ

```powershell
.venv\Scripts\python.exe -m scripts.build_gpu_notebooks --track semshade
.venv\Scripts\python.exe -m pytest -q
npm.cmd test
```
