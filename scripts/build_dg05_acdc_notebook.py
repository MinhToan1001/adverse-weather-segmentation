"""Build the ACDC evaluation notebook for the DG-05 checkpoint."""

from scripts.build_dg04_acdc_notebook import ROOT, write_evaluation_notebook


INTRO = '''# DG-05 · Đánh giá crop theo lớp trên ACDC

Chấm checkpoint DG-05 đã khóa ở **epoch 18** trên đúng **406 ảnh ACDC validation**. Bảng kết quả so với baseline DG v2 đã xác minh. Xem mIoU theo thời tiết và IoU, recall, precision của người đi xe (`rider`), xe đạp và xe máy ở ảnh đêm.

Gắn **ACDC** và `dg05_best_seed42.zip` hoặc output train đầy đủ của notebook 12. Chọn GPU, bật Internet và giữ notebook Private. Mã và điểm baseline đã nhúng. Suy luận ở 512 × 1024, giữ tỷ lệ, FP32, bỏ nhãn 255 và tắt tăng cường ảnh.
'''


if __name__ == '__main__':
    write_evaluation_notebook(ROOT / 'notebooks/dg_followups/13_evaluate_dg05_acdc.ipynb', 'dg05', INTRO)
