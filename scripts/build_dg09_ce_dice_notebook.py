"""Build the source-only CE + Dice trial for Kaggle GPU."""

from scripts.build_dg04_style_bank_notebook import ROOT, write_training_notebook


SETTINGS = '''from pathlib import Path

CITYSCAPES_ROOT = None  # Tự tìm hoặc điền thư mục có leftImg8bit và gtFine.
RESUME_INPUT = None     # ZIP tiến độ của notebook 14 nếu phiên trước đã chạy.

GROUP = 'dg09_ce_dice'
ARM = 'ce_dice'
TICKET = 'DG-09'
PREVIEW = 'preview.png'
'''

INTRO = '''# DG-09 · Đối chứng CE + Dice trên SegFormer-B2

Thí nghiệm dùng cùng khởi tạo, Cityscapes, tăng cường và cách chọn checkpoint với baseline seed 42. Thay hàm mất mát thành **CE + 0,5 × soft Dice**. Lượt thử GPU chạy năm batch ở kích thước thật và kiểm tra nhãn `255`, loss, gradient và VRAM. Kết quả chính là lượt 20 epoch.

Gắn **Cityscapes** đã dùng với notebook 05, chọn GPU, bật Internet và giữ notebook Private. Mã nguồn đã nhúng. Chấm ACDC ở lượt sau khi đã khóa checkpoint. Cuối phiên tải `dg09_ce_dice_seed42.zip` tại Output.
'''

SMOKE = '''run('-m', 'scripts.smoke_dg09_ce_dice', WORK / 'jobs' / ARM / 'train.yaml',
    WORK / 'dg09_gpu_smoke.json')
shutil.copy2(WORK / 'dg09_gpu_smoke.json', ARCHIVE.parent / 'dg09_gpu_smoke.json')
'''


if __name__ == '__main__':
    write_training_notebook(ROOT / 'notebooks/dg_followups/14_dg09_ce_dice.ipynb', 'dg09', SETTINGS, INTRO, smoke_cell=SMOKE)
