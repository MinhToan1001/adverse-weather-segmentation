# Foundation · DINOv2 và CLIP

DINOv2 ViT-B/14 có hai lượt đủ 20 epoch, gồm đóng băng backbone và thêm adapter Rein. Hai lượt học 2.380 ảnh Cityscapes, chọn checkpoint trên 595 ảnh Cityscapes validation nội bộ với biến thể ảnh sạch, tối, nhiễu và sương mô phỏng. Chưa có điểm ACDC cho DINOv2 trong bản kiểm kê. Hai cấu hình CLIP ViT-B/16 có thiết kế và notebook, chưa có sản phẩm đo đã xác minh trong bản kiểm kê.

Các tệp số liệu được lấy nguyên byte từ nhánh `Quynh`, commit `deeed51`. [Báo cáo hướng nghiên cứu](https://github.com/MinhToan1001/adverse-weather-segmentation/blob/deeed5167b9a878fa9e4aa839d9a5d0e5480d9d1/research/FOUNDATION_REPORT.md)

- [Điểm nội bộ](summary.csv) · [Đường học](learning_curves.csv) · [IoU từng lớp](per_class_dev.csv) · [Biên bản xác minh](verification.json)
- [Notebook DINOv2](https://github.com/MinhToan1001/adverse-weather-segmentation/blob/deeed5167b9a878fa9e4aa839d9a5d0e5480d9d1/notebooks/08_foundation_dinov2.ipynb) · [Notebook CLIP](https://github.com/MinhToan1001/adverse-weather-segmentation/blob/deeed5167b9a878fa9e4aa839d9a5d0e5480d9d1/notebooks/09_foundation_clip_text.ipynb)

[Bảng kết quả chung](../COMPARISON.md)
