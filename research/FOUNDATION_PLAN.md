# Hướng foundation model cho DG: DINOv2/CLIP đóng băng + Rein + style từ văn bản

Đây là nhánh nghiên cứu riêng, code nằm ở [src/foundation/](../src/foundation/). Code DG v1/v2 **không bị sửa**. Nhánh này chỉ import lại phần dữ liệu, loss, metric và checkpoint dùng chung.

## Câu hỏi nghiên cứu

1. **Backbone học từ dữ liệu cực lớn có bền với thời tiết xấu hơn backbone ImageNet không?** So DINOv2 đóng băng với SegFormer-B2 v2, dùng cùng dữ liệu nguồn và cùng cách chọn checkpoint.
2. **Tinh chỉnh ít tham số kiểu Rein có giúp hơn so với để backbone đứng yên không?** So `dinov2_rein` với `dinov2_frozen`.
3. **Mô tả bằng văn bản ("driving at night"…) có thay được ảnh thời tiết thật để tăng cường feature không?** So `clip_rein_text` với `clip_rein`. Đây là điểm nhấn của đồ án: không cần ảnh đích, chỉ cần câu chữ.

## Thiết kế

| Arm | Backbone (đóng băng) | Phần được train | Mục đích |
| --- | --- | --- | --- |
| `dinov2_frozen` | DINOv2-B/14 | head | Mốc: foundation model không thích nghi |
| `dinov2_rein` | DINOv2-B/14 | Rein + head | Tác động của Rein |
| `clip_rein` | CLIP ViT-B/16 | Rein + head | Mốc cho nhánh văn bản; so DINOv2 với CLIP |
| `clip_rein_text` | CLIP ViT-B/16 | Rein + head + style văn bản | Tác động của style điều khiển bằng văn bản |

Cả 4 arm dùng chung các điểm sau. Điều kiện này giữ cho so sánh với 4 lượt B2 v2 là công bằng:
- fit2380/dev595 chia theo thành phố, lấy từ [configs/dg_v2/splits](../configs/dg_v2/splits)
- augmentation RGB ghép cặp như arm `baseline` của v2
- canvas 512×1024, seed 42, 20 epoch
- điểm chọn checkpoint `0,5·clean + 0,5·trung bình(low-light, noise, haze)` trên dev

**Rein** (Wei et al., CVPR 2024): sau mỗi layer của backbone, cộng thêm `s·MLP(Softmax(f·Tᵀ/√c)·MLP(T) + f)`. Trong đó T là 100 token low-rank (rank 16) riêng cho từng layer, còn MLP dùng chung giữa các layer. Scale khởi tạo bằng 1e-3, nên lúc đầu model gần như chính là backbone gốc. Module được viết lại từ công thức trong bài báo, không chép code của tác giả.

**Head**: lấy 4 layer (3, 6, 9, 12), dựng pyramid kiểu ViTDet ở các stride p/4, p/2, p, 2p, rồi trộn kiểu SegFormer để ra 19 lớp ở stride 4. Bài báo Rein dùng Mask2Former, nặng hơn nhiều so với GPU Kaggle. Vì vậy **điểm số không so trực tiếp được với bảng của bài báo**.

**Style từ văn bản** (lấy ý tưởng từ PØDA, Fahes et al., ICCV 2023):
1. Với 256 ảnh fit, lấy token CLIP sau layer 3.
2. Tối ưu mean/std theo từng kênh sao cho embedding ảnh CLIP tiến gần embedding của 1 trong 4 câu: "driving at night / in fog / in rain / in snow".
3. Ta được một bank gồm 256 style. Khi train, mỗi ảnh có 50% cơ hội bị thay thống kê của token bằng một style trong bank (AdaIN).

Khác với bài báo: dùng token ViT thay cho feature map ResNet, dùng Adam trên log-std, và tối ưu ở độ phân giải 256×512. Không đọc ảnh, nhãn hay thống kê nào của ACDC.

## Chi phí và cách chạy

- Hai notebook có thể chạy song song. [DINOv2](../notebooks/foundation/08_foundation_dinov2.ipynb) chạy `dinov2_frozen → dinov2_rein`. [CLIP](../notebooks/foundation/09_foundation_clip_text.ipynb) chạy `clip_rein → clip_rein_text`.
- Input: `outputs/kaggle/project-code-foundation.zip` (tạo bằng `python -m scripts.build_foundation_notebooks`) cùng Cityscapes train. Notebook cần Internet để tải backbone.
- Chỉ train khoảng 3–5 triệu tham số. Gradient vẫn phải đi ngược qua backbone để tới Rein, nhưng không cập nhật weights của backbone.
- Dev chạy mỗi 2 epoch và epoch cuối. Ở v2, dev chiếm hơn 60% thời gian mỗi epoch.
- Notebook có bước đo 1 batch thật trên GPU trước khi train dài. **Thời gian cụ thể cần đo trên Kaggle.**

## Ranh giới kết luận

- Một seed. CI bootstrap trên ACDC chỉ đo biến thiên theo ảnh, không thay được việc chạy nhiều seed.
- ACDC chỉ được đánh giá sau khi cả 4 arm đã chốt checkpoint theo dev. Kết quả v1 trên ACDC đã ảnh hưởng tới việc chọn hướng này, nên phải nêu rõ khi báo cáo.
- "Style từ văn bản" là một augmentation tổng hợp. Câu prompt mô tả điều kiện đích nhưng không chứa dữ liệu đích. Vẫn cần nêu rằng việc chọn 4 câu dựa trên hiểu biết về 4 điều kiện của ACDC.

## Bước tiếp theo

1. Chạy notebook 08/09 rồi nghiệm thu 2 ZIP: điểm dev, thời gian, số tham số.
2. Đánh giá 4 best checkpoint trên ACDC val406 và Cityscapes val500. Notebook đánh giá cho foundation sẽ viết sau khi có checkpoint thật.
3. Nếu Rein và style văn bản có lợi, chạy thêm seed cho arm tốt nhất và baseline B2.
