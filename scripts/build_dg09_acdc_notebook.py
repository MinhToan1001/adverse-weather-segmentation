"""Build the Three-Loss ACDC comparison for DG-09 on Kaggle."""

from scripts.build_dg04_acdc_notebook import ROOT, write_evaluation_notebook


INTRO = '''# DG-09 · So sánh CE, Weighted CE và CE + Dice trên ACDC

Chấm checkpoint **CE + Dice epoch 18** trên **406 ảnh ACDC validation**. Điểm CE và Weighted CE từ cùng tập đánh giá đã được xác minh và nhúng sẵn. Notebook xuất mIoU theo thời tiết và IoU, recall, precision theo lớp. Bảng xem nhanh tập trung vào `rider`, xe máy, xe đạp và bầu trời ban đêm.

Gắn **ACDC** và `dg09_best_seed42.zip` hoặc output huấn luyện notebook 14. Chọn GPU, bật Internet và giữ Private. Suy luận dùng 512 × 1024 giữ tỷ lệ, FP32, bỏ nhãn 255 và tắt tăng cường ảnh. Tải `dg09_acdc_evaluation_seed42.zip` sau khi hoàn tất.
'''


if __name__ == '__main__':
    write_evaluation_notebook(ROOT / 'notebooks/dg_followups/15_evaluate_dg09_acdc.ipynb', 'dg09', INTRO)
