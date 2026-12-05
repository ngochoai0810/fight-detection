"""Build a self-contained Kaggle notebook for controlled M3 tuning."""
from hashlib import sha256
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from build_kaggle_notebook import PROJECT, SETUP, TRAINING_SCRIPTS, training_requirements


INTRO = """# Tối ưu M3 trên đúng bộ dữ liệu đã duyệt

**Import file .ipynb bằng File → Import Notebook; không dán JSON vào một cell.**

Thêm hai Input:
1. RWF-2000 (`vulamnguyen/rwf2000`).
2. Dataset riêng tư được tạo từ `m3_baseline_input.zip` (Kaggle giải nén), hoặc thư mục kết quả
   của lần chạy 80,46%, chứa m3/best.pt, m3/metrics.json, splits.csv và data_review/.

Bật GPU và Internet; chạy trong phiên mới rồi Save Version → Save & Run All.
Không cần upload lại gói ảnh/video 4 GB hay tự điền lại quyết định.
Nếu có nhiều bộ kết quả trong Input, đặt FIGHT_BASELINE trỏ đúng thư mục gốc ở đầu cell setup.

Notebook giữ nguyên chính xác các clip train/val/test của checkpoint mốc, không chia lại theo seed.
Chỉ huấn luyện M3. Hai cấu hình cố định: CNN lr=3e-5/LSTM+head lr=1e-4;
và CNN lr=1e-5/LSTM+head lr=1e-4, warmup head 2 epoch, giữ thống kê BatchNorm.
Cả hai dùng scheduler ReduceLROnPlateau, gradient clipping và tối đa 25 epoch với patience 7.
Mỗi trial khởi tạo lại từ ImageNet pretrained và seed được đặt trước khi tạo mô hình.

Checkpoint và ngưỡng được chọn bằng **Accuracy trên validation**, hòa thì xét F1.
Checkpoint mốc được dự đoán lại trên cùng crop validation và tham gia lựa chọn;
nếu các trial không tốt hơn trên validation thì giữ mốc. Chọn xong mới đánh giá test một lần.
Không bảo đảm test vượt 80,46%/81%; test đã được xem ở lần trước, cần thêm camera độc lập để xác nhận khả năng tổng quát hóa.
Test đã duyệt có 394 clip; không so trực tiếp với test gốc 400 clip.

Không ghi đè bộ kết quả trong Input. Tải **results_m3_tuned.zip** ở Output sau khi hoàn tất.
"""

BASELINE_SETUP = """
if not torch.cuda.is_available():
    raise RuntimeError('Hay bat GPU trong Settings truoc khi chay; chua bat dau chuan bi du lieu.')
baseline_override = os.environ.get('FIGHT_BASELINE')
if baseline_override:
    BASELINE = Path(baseline_override)
else:
    candidates = [p.parent.parent for p in Path('/kaggle/input').rglob('best.pt')
                  if p.parent.name == 'm3' and (p.parent / 'metrics.json').is_file()
                  and (p.parent.parent / 'splits.csv').is_file()
                  and (p.parent.parent / 'data_review' / 'inventory.csv').is_file()]
    if len(candidates) != 1:
        raise ValueError('Can dung mot bo baseline; them Input hoac dat FIGHT_BASELINE.')
    BASELINE = candidates[0]
REVIEW = BASELINE / 'data_review'
provenance = json.loads((REVIEW / 'data_provenance.json').read_text())
import hashlib
baseline_split_sha = hashlib.sha256((BASELINE / 'splits.csv').read_bytes()).hexdigest()
if baseline_split_sha != provenance['splits_sha256']:
    raise ValueError('Hash split baseline khong khop provenance')
for directory in [DATA / 'frames', DATA / 'crops', WORK / 'results', WORK / 'clean_data', WORK / 'experiments']:
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f'Thu muc da co du lieu: {directory}; hay dung phien/duong dan moi')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
if (BASELINE / 'yolo11n.pt').is_file():
    shutil.copy2(BASELINE / 'yolo11n.pt', WORK / 'yolo11n.pt')
print('Baseline:', BASELINE)
print('Saved split SHA-256:', baseline_split_sha)
"""

PREPARE = """run('duplicate_review.py', 'prepare', '--root', ROOT, '--review', REVIEW,
    '--decisions', REVIEW / 'decisions.csv', '--frames', DATA / 'frames',
    '--out', WORK / 'clean_data', '--seed', provenance['seed'],
    '--num-frames', provenance['num_frames'], '--test-policy', provenance.get('test_policy', 'official'),
    '--saved-splits', BASELINE / 'splits.csv')
import pandas as pd
saved = pd.read_csv(BASELINE / 'splits.csv').sort_values('relpath').reset_index(drop=True)
rebuilt = pd.read_csv('clean_data/splits.csv').sort_values('relpath').reset_index(drop=True)
membership = ['relpath', 'video', 'label', 'source_split', 'split', 'group_id']
pd.testing.assert_frame_equal(saved[membership], rebuilt[membership])
Path('splits').mkdir(exist_ok=True)
shutil.copy2(BASELINE / 'splits.csv', 'splits/splits.csv')
Path('results').mkdir(exist_ok=True)
shutil.copytree(REVIEW, WORK / 'results/data_review')
shutil.copy2(BASELINE / 'splits.csv', 'results/splits.csv')
sys.path.insert(0, str(SRC))
from duplicate_review import assert_frame_manifest
assert_frame_manifest(DATA / 'frames', saved, provenance['num_frames'])
print(saved.groupby(['split', 'label']).size())
"""

STEPS = [
    ('## 1. Dựng đúng tập sạch của lần chạy trước, không chia lại', PREPARE),
    ('## 2. Crop người một lần cho mọi trial',
     "run('crop_persons.py', '--frames', DATA / 'frames', '--out', DATA / 'crops', '--size', IMAGE_SIZE)\n"
     "assert_frame_manifest(DATA / 'crops', saved, provenance['num_frames'])\n"),
    ('## 3. Thử hai cấu hình M3 và chọn bằng validation; chưa đọc test',
     "run('tune_m3.py', '--baseline', BASELINE / 'm3', '--frames', DATA / 'crops',\n"
     "    '--splits', WORK / 'splits/splits.csv', '--out', WORK / 'experiments/m3_tune',\n"
     "    '--export', WORK / 'results/m3', '--epochs', os.environ.get('FIGHT_TUNE_EPOCHS', '25'),\n"
     "    '--image-size', IMAGE_SIZE, '--patience', 7, '--seed', 42)\n"
     "selection = json.loads(Path('experiments/m3_tune/selection.json').read_text())\n"
     "display(pd.DataFrame([dict(name=c['name'], **c['validation']) for c in selection['candidates']]))\n"
     "print('Selected:', selection['selected'])\n"),
    ('## 4. Đánh giá test sau khi đã chọn; không đổi trial theo điểm test',
     "run('evaluate.py', '--model', 'm3', '--frames', DATA / 'crops', '--full-frames', DATA / 'frames',\n"
     "    '--yolo-weights', 'yolo11n.pt', '--image-size', IMAGE_SIZE,\n"
     "    '--splits', WORK / 'splits/splits.csv', '--threshold-strategy', 'accuracy')\n"
     "display(pd.read_csv('results/comparison.csv'))\n"),
    ('## 5. Đóng gói kết quả — tải đúng results_m3_tuned.zip',
     "shutil.copytree('experiments/m3_tune', 'results/tuning')\n"
     "environment = {'python': platform.python_version(), 'platform': platform.platform(),\n"
     "    'packages': {name: version(name) for name in TRAIN_REQUIREMENTS}, 'torch_cuda': torch.version.cuda,\n"
     "    'device': torch.cuda.get_device_name(0)}\n"
     "Path('results/environment.json').write_text(json.dumps(environment, indent=2))\n"
     "if Path('yolo11n.pt').is_file():\n"
     "    Path('results/detector_sha256.txt').write_text(hashlib.sha256(Path('yolo11n.pt').read_bytes()).hexdigest())\n"
     "shutil.make_archive('results_m3_tuned', 'zip', 'results')\n"
     "print('Da tao /kaggle/working/results_m3_tuned.zip')\n"),
]


def main():
    setup = SETUP.replace('__TRAIN_REQUIREMENTS__', repr(training_requirements()))
    cells = [new_markdown_cell(INTRO), new_code_cell(setup + BASELINE_SETUP)]
    for name in (*TRAINING_SCRIPTS, 'tune_m3.py'):
        source = (PROJECT / 'src' / name).read_text(encoding='utf-8')
        cells.append(new_code_cell(f"(SRC / {name!r}).write_text({source!r}, encoding='utf-8');"))
    # display is explicit: this notebook never depends on running an EDA cell first.
    cells.append(new_code_cell('from IPython.display import display\n'))
    for title, code in STEPS:
        cells += [new_markdown_cell(title), new_code_cell(code)]
    notebook = new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    for cell in notebook.cells:
        cell['id'] = sha256(f'{cell.cell_type}\n{cell.source}'.encode()).hexdigest()[:12]
    nbformat.validate(notebook)
    with (PROJECT / 'notebooks/kaggle_tune_m3.ipynb').open('w', encoding='utf-8', newline='\n') as stream:
        nbformat.write(notebook, stream)


if __name__ == '__main__':
    main()
