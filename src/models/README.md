# Kiến trúc mô hình

| Mô hình | Triển khai | Kết quả |
| --- | --- | --- |
| SegFormer-B2 · MiT-B2 | [segformer_b2.py](segformer_b2.py) | [Bảng chung](../../results/COMPARISON.md) |
| SegNeXt-B · MSCAN-B | [segnext_b.py](segnext_b.py) | [S0/S1/S2](../../results/dg_research_segnext_b_seed42/README.md) |
| DeepLabV3+ · ResNet50 | [deeplabv3plus_resnet50.py](deeplabv3plus_resnet50.py) | [DG v1](../../results/dg_evaluation_seed42/README.md) |
| SegFormer-B0 · MiT-B0 | [legacy/segformer_b0.py](legacy/segformer_b0.py) | [B0 K1/K2](../../results/cv_comparison_seed42/README.md) |
| DINOv2 ViT-B/14 và CLIP ViT-B/16 | [Module Foundation trên nhánh Quỳnh](https://github.com/MinhToan1001/adverse-weather-segmentation/tree/deeed5167b9a878fa9e4aa839d9a5d0e5480d9d1/src/foundation) | [Kết quả DINOv2 và thiết kế CLIP](../../results/foundation_dinov2_seed42/README.md) |
| Mask2Former · Swin-Tiny | Checkpoint công bố, kiểm thử lịch sử | [Bằng chứng](../../results/legacy/README.md) |

[registry.py](registry.py) chọn kiến trúc, xác minh khởi tạo và nạp checkpoint của các model local. [segformer.py](segformer.py) giữ helper dùng chung cho họ SegFormer. Mỗi model local trả logits cho 19 lớp. Tiền xử lý, loss, tối ưu và đánh giá nằm trong các module dùng chung. [Nguồn code và giấy phép](../../THIRD_PARTY_NOTICES.md)
