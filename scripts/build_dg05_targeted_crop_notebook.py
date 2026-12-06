"""Build a standalone Kaggle notebook for the targeted crop comparison."""

from scripts.build_dg04_style_bank_notebook import ROOT, write_training_notebook


SETTINGS = '''from pathlib import Path

CITYSCAPES_ROOT = None  # Tự tìm hoặc dùng Copy path của thư mục chứa leftImg8bit và gtFine.
RESUME_INPUT = None     # Tuỳ chọn: ZIP tiến độ từ chính notebook 12.

GROUP = 'dg05_targeted_crop'
ARM = 'targeted_crop'
TICKET = 'DG-05'
PREVIEW = 'dg05_crop_preview.png'
'''

INTRO = '''# DG-05 · Cắt ảnh ưu tiên người đi xe, xe máy và xe đạp

Chạy **một lượt SegFormer-B2, 20 epoch** từ cùng khởi tạo với B2 baseline. Trong lúc train, DG-05 thử chọn vùng cắt có đủ 64 pixel của `rider`, xe máy hoặc xe đạp. Cùng một cửa sổ được áp dụng lên ảnh và nhãn. Khi phép ưu tiên không được chọn hoặc nhãn thiếu lớp phù hợp, dùng crop ngẫu nhiên. Giữ Cross Entropy, tăng cường màu của baseline, 512 × 1024 và cách chọn checkpoint trên 595 ảnh Cityscapes validation.

**Gắn một Input Cityscapes** đã dùng ở notebook 05. Mã đã nhúng. Chọn GPU, bật Internet và giữ notebook Private vì có ảnh minh họa. Khi có `suite_complete` và `20/20 epoch`, tải `dg05_targeted_crop_seed42.zip`. ACDC được dùng ở lượt đánh giá sau khi đã chốt checkpoint.
'''


if __name__ == '__main__':
    write_training_notebook(ROOT / 'notebooks/dg_followups/12_dg05_targeted_crop.ipynb', 'dg05', SETTINGS, INTRO)
