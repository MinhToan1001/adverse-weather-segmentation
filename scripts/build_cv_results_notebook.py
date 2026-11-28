"""CPU-only presentation notebook for measured CV tables, inspired by NLP layout."""
from scripts.build_k2_workflow import _write


def build():
    return _write('10_cv_results_review.ipynb',[
        ('markdown', '''# CV — kết quả thực nghiệm và ảnh hưởng từng kỹ thuật

Notebook chỉ đọc báo cáo đã đo, **không train, không dùng GPU, không tạo Word**.
Tham khảo cách tổ chức bảng/ablation của notebook NLP; không dùng dữ liệu, mô hình
hoặc số liệu NLP. Giữ giao thức CV: Cityscapes nguồn, ACDC đánh giá (DG).

Thêm `cv_comparison_report.zip` vào Kaggle Input rồi Run All, hoặc mở local sau
`python -m scripts.build_cv_comparison`. Mỗi phần bảng/hình là một cell riêng.
Các baseline phương pháp bài báo và proposed mới CHƯA có số đo; không tự điền điểm.
'''),
        ('code', '''from pathlib import Path
import io, json, zipfile
import pandas as pd
from IPython.display import display, Image

REPORT_INPUT = None  # Path tới cv_comparison_report.zip hoặc thư mục báo cáo.
if REPORT_INPUT is None:
    roots = [Path.cwd(), *list(Path.cwd().parents)[:2]]
    candidates = [r/folder for r in roots for folder in
                  ['outputs/cv-comparison-report','results/cv_comparison_seed42']]
    local = next((p for p in candidates if (p/'report_manifest.json').is_file()),None)
    found = sorted(Path('/kaggle/input').rglob('cv_comparison_report.zip')) if Path('/kaggle/input').exists() else []
    if local is not None: REPORT_INPUT = local
    else:
        assert len(found)==1, f'Thêm ZIP báo cáo hoặc đặt REPORT_INPUT: {found}'
        REPORT_INPUT = found[0]
REPORT_INPUT = Path(REPORT_INPUT)
def read_report(name):
    assert '/' not in name and '\\\\' not in name
    if REPORT_INPUT.is_dir(): return (REPORT_INPUT/name).read_bytes()
    with zipfile.ZipFile(REPORT_INPUT) as z: return z.read(name)
def table(name): return pd.read_csv(io.BytesIO(read_report(name)))
def figure(name): display(Image(data=read_report(name)))
metadata=json.loads(read_report('report_manifest.json'))
print('Báo cáo:',REPORT_INPUT)
print('Phạm vi:',metadata['main_comparison'])
print('Đánh giá:',metadata['target_scope'])
print('Không khởi chạy huấn luyện trong notebook này.')
'''),
        ('markdown','''## A. Bảng chính — các mô hình ĐÃ ĐO trên cùng bộ ảnh

Bốn run B0 có audit cùng recipe/seed/khởi tạo; Cityscapes val500 và ACDC val406.
Các hàng này là kết quả cũ đã chạy thật, chưa phải baseline MIC/REIN/CISS hoặc
phương pháp bù feature mới. `train_val_hours` không phải latency inference.
'''),
        ('code', '''measured=table('measured_b0_comparison.csv')
display(measured.drop(columns=['checkpoint_sha256']).round(3))
figure('model_comparison.png')
'''),
        ('markdown','''## B. Bảng từng thời tiết — sương, đêm, mưa, tuyết

Điểm ACDC tổng được tính từ confusion gộp toàn bộ ảnh; không lấy trung bình
bốn điểm thời tiết thay cho điểm tổng. Bảng này giúp nhận ra kỹ thuật giúp
riêng điều kiện nào, dù điểm tổng có thể giảm.
'''),
        ('code', '''weather=table('per_weather.csv')
display(weather.pivot(index='model',columns='condition',values='miou_pct').round(3))
figure('weather_comparison.png')
'''),
        ('markdown','''## C. Ablation — kỹ thuật nào làm điểm thay đổi?

K1 so B0; FiLM so K1; loss điều kiện so K1+FiLM. Chênh lệch là điểm phần trăm.
CI được bootstrap theo recording, phân tầng thời tiết, dùng cặp dự đoán trên cùng
ảnh. Đây là bất định của tập đánh giá, **không phải** độ ổn định qua nhiều seed.
ACDC validation đã được xem trong phát triển: kết quả exploratory.
'''),
        ('code', '''effects=table('technique_effects.csv')
display(effects.round(4))
print('Số nhóm recording theo thời tiết:',metadata['recording_groups'])
figure('technique_effects.png')
for row in effects.to_dict('records'):
    print(row['technique'], f": Δ ACDC={row['acdc_delta_pp']:+.3f} điểm %, "
          f"CI [{row['ci_low_pp']:+.3f}, {row['ci_high_pp']:+.3f}]. Một seed; chưa kết luận ổn định huấn luyện.")
'''),
        ('markdown','''## D. Chỉ số từng lớp và confusion matrix

CV phân đoạn dùng **IoU/mIoU** làm chính. Precision/Recall/F1 tính theo pixel và
báo theo lớp; không thay bằng Macro-F1 phân loại câu của bài NLP. Support ở đây
là số pixel, không phải số ảnh độc lập. Ma trận chuẩn hóa theo nhãn thật.
'''),
        ('code', '''per_class=table('per_class.csv')
target_classes=per_class[per_class['split'].eq('acdc_val')]
class_order=target_classes['class_name'].drop_duplicates().tolist()
print('ACDC IoU (%) theo từng lớp:')
display(target_classes.pivot(index='class_name',columns='model',values='iou_pct')
        .reindex(index=class_order,columns=measured['model']).round(3))
print('Precision/Recall/F1 và support chi tiết nằm trong per_class.csv.')
figure('confusion_matrices.png')
'''),
        ('markdown','''## E. Ảnh minh họa đã lưu từ evaluator

Mỗi mô hình dùng panel đầu tiên theo thứ tự tên file, không chọn theo lợi thế
mô hình. Chỉ là ví dụ minh họa, không thay thế số đo toàn bộ 406 ảnh.
'''),
        ('code', '''for arm in ['baseline','aug','film','k2']:
    try:
        print(arm)
        figure(f'example_{arm}.png')
    except (FileNotFoundError,KeyError): print('Không có panel trong báo cáo này.')
'''),
        ('markdown','''## F. B2/DeepLab — bảng riêng vì chưa có cùng kết quả ACDC

Chỉ trình bày nguồn Cityscapes và trạng thái run. Hàng chưa đủ20 epoch không có
điểm để xếp hạng. Không dùng bảng này quy chênh lệch B0/B2 cho một kỹ thuật.
'''),
        ('code', "display(table('source_suites_separate.csv').round(3))\n"),
        ('markdown','''## G. Những kết quả còn thiếu để hoàn thành mục tiêu nghiên cứu

Bảng cuối cùng cần có: baseline kiến trúc → 1–2 phương pháp DG bài báo chạy trong
khung đã chốt → phương pháp gốc + cải tiến của nhóm → ablation. Số liệu công bố
của tác giả không được biến thành số đo của nhóm. Bảng dưới ghi trạng thái thật.
'''),
        ('code', "display(table('missing_experiments.csv'))\nprint('Notebook đã đọc báo cáo; không tiêu giờ GPU.')\n"),
    ])


if __name__=='__main__':
    print(build())
