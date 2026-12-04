# Chuẩn bị B2 song song với DG v2 của Khang

Phần chuẩn bị này xuất phát từ nhánh pilot; code đã được hợp nhất vào main
ngày 04/12/2026. Kết quả và snapshot của các run cũ được giữ nguyên.
Mục tiêu là làm trước các thành phần không phụ thuộc split/recipe v2 chưa được nhận.

## Đã chuẩn bị độc lập

- Ngân hàng style tuyệt đối, K1, ghép sai recording và đúng cặp ở
  `src/research/paired_style.py` không cố định số kênh B0. B2 dùng64/128/320/512 kênh;
  style code stage1 có128 phần tử.
- `src/research/segformer_style.py` chèn biến đổi tại đầu ra LayerNorm của một
  stage encoder. Biến đổi truyền qua các stage tiếp theo và decoder; khác pilot11
  chỉ thay decoder skip khi encoder cố định. Hook được tháo cả khi có exception;
  inference thường không nhận label, code hoặc ngân hàng style.
- `src/research/shade_losses.py` có SC bằng JSD và RC bằng khoảng cách feature
  tới reference đã detach. RC chọn dominant class trong nhóm6/7/11..18 với purity
  tối thiểu0.75; bỏ void và block trộn lớp không đủ purity. CE/weighted CE vẫn dùng
  loss chung của nhóm. Caller phải cấp đúng encoder ImageNet đóng băng, không dùng
  checkpoint B2 đã học Cityscapes làm retrospective reference thay thế.
- SC/RC, đường gradient encoder, kích thước B2, inference sau hook và checkpoint
  được kiểm tra CPU với mô hình random/tensor giả; không phải bằng chứng chất lượng.

Đây là các thành phần cho bản SHADE thích ứng trên B2. Chưa có trainer SHADE đầy đủ,
sampling SHM nguyên bản, lịch cập nhật bank hoặc kết quả Cityscapes/ACDC mới.
RC lấy trung bình loss hai view như helper code chính thức; phải ghi rõ reduction
và hệ số khi chốt recipe, tránh nhầm với ký hiệu tổng hai view trong Eq2 của paper.

## Việc của Toàn trong lúc chờ

1. Hoàn thiện các module và kiểm thử phần mềm B2, không tải hoặc dùng ACDC.
2. Chuẩn bị câu hỏi ablation: style tuyệt đối K1 so với delta ghép sai/đúng,
   giữ số mẫu ngân hàng, mức biến đổi, loss và số cập nhật giống nhau.
3. Chuẩn bị log/checkpoint/resume và báo cáo nhỏ để nghiệm thu pilot.
4. Rà soát khác biệt so với SHADE và các phương pháp style augmentation liên quan;
   không gọi mean/std hoặc FPS tự nó là phát minh mới của nhóm.

## Khi nhận code v2

Cần đúng commit, manifest fit/dev2380/595, danh sách thành phố, class map19/void255,
preprocessing, weights ImageNet/revision, class weights có hash fit, seed/optimizer/
LR/số update và cấu hình corruption dev cùng điểm chọn best50/50. Hai bên dùng
chung các artifact này, không tự tạo một split595 khác rồi so chéo.

Chỉ lấy bank từ fit2380. Dev dùng đánh giá/chọn checkpoint theo quy tắc đã khóa.
Ảnh cùng nguồn qua nhiều hiệu ứng không trở thành các scene độc lập mới. Không
dùng checkpoint v1 đã học đủ2975 ảnh để nhận dev595 là dữ liệu chưa thấy trong v2.

Đợt train cuối: nền B2 đã chốt → SHADE thích ứng → cùng nền và loss nhưng thay
ngân hàng đề xuất → các control cơ chế. Không học nối các arm từ nhau. Chốt số run
và horizon bằng profiling/quota thực trước khi train dài. Notebook11 cũ vẫn chỉ
nhận B0; chưa đổi notebook đó thành B2 bằng cách thay một tên model.

## Kiểm tra không dùng GPU

```powershell
python -m pytest tests/test_shade_losses.py tests/test_paired_style.py -q
python -m scripts.verify_paired_style --model segformer_b2 --device cpu --output outputs/paired-style-b2-software-qa.json
```

Lệnh QA thứ hai chạy năm control nhỏ trên tensor giả, dùng đúng kiến trúc B2,
không huấn luyện trên Cityscapes và không cung cấp mIoU nghiên cứu.

Tham chiếu: [SHADE ECCV2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880530.pdf),
[loss chính thức](https://github.com/HeliosZhao/SHADE/blob/master/loss.py).
