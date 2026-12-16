# Phát hiện đánh nhau qua video giám sát

Dự án Python/PyTorch phân loại **Fight / NonFight**, hỗ trợ phân tích video và camera trực tiếp trên dashboard.

| Model | Phương pháp |
| --- | --- |
| M1 | ResNet18 phân loại từng frame |
| M2 | YOLO11 classification |
| M3 | YOLO crop vùng người → ResNet18 → LSTM |

## Cài đặt và chạy nhanh (Windows)

**1. Chuẩn bị:** cài Python 3.11 (chọn **Add Python to PATH**), tải và giải nén dự án. Mở PowerShell tại thư mục dự án rồi chạy:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Chép trọng số đã huấn luyện** do người bàn giao cung cấp vào đúng vị trí bên dưới. Nếu nhận `results.zip`, giải nén để có `results/m3/best.pt`, tránh lồng thành `results/results/`.

```text
fight-detection/
├── results/
│   └── m3/
│       ├── best.pt
│       └── metrics.json
└── yolo11n.pt
```

Đây là bộ tối thiểu để chạy M3. Muốn dùng M1/M2, chép thêm `best.pt` và `metrics.json` tương ứng vào `results/m1/` hoặc `results/m2/`. Trọng số không đi kèm khi tải mã nguồn từ Git; dùng checkpoint và metrics cùng một bộ kết quả.

**3. Chạy ứng dụng:**

```powershell
.\.venv\Scripts\python.exe src/dashboard.py
```

Mở **http://127.0.0.1:8501**, chọn **M3**, sau đó:

- **Video:** chọn file → **Phân tích video** → xem kết quả.
- **Camera trực tiếp:** chọn camera `0` (thử `1` nếu dùng USB) → **Bật camera**. Chờ mô hình lấy đủ 16 frame trong cửa sổ mặc định 5 giây trước khi nhận diện.

Bấm **Tắt camera** để kết thúc camera; nhấn `Ctrl+C` trong PowerShell để dừng ứng dụng. Đóng tab trình duyệt không dừng camera. Kết quả lưu tại `runs/live/`.

**Lần sau mở lại:** chỉ cần mở PowerShell tại thư mục dự án và chạy lệnh ở bước 3.

**Telegram (tùy chọn):** chạy lệnh dưới đây, nhập bot token và chat ID của người nhận, rồi khởi động lại ứng dụng. Xem hướng dẫn tạo bot ở [Cảnh báo Telegram](#cảnh-báo-telegram).

```powershell
.\.venv\Scripts\python.exe tools/setup_telegram.py
```

Không chia sẻ file `.env.telegram` của bạn khi bàn giao dự án.

**Lỗi thường gặp:** thiếu model → kiểm tra đường dẫn ở bước 2; không mở được camera → đóng ứng dụng đang dùng camera và thử chỉ số khác; cổng bận → thêm `--port 8502` vào lệnh chạy rồi mở `http://127.0.0.1:8502`.

Các gói bổ sung dành cho huấn luyện, kiểm thử và notebook nằm trong `requirements/`. Phiên bản thư viện local đã kiểm thử nằm ở `requirements/constraints-local.txt` (không phải bản khóa toàn bộ môi trường).

## Đo bằng video ghi sẵn

Mở **http://127.0.0.1:8501/benchmark** hoặc bấm **Đo kiểm** trên dashboard.
Trang đo kiểm tách riêng khỏi trang dashboard.

1. Chọn video (tối đa 1 GB); có thể xem video gốc trên trang để xác định mốc thời gian.
2. Nhập nhãn thực tế trước khi đo, mỗi dòng `giây bắt đầu,giây kết thúc,nhãn`, không có dòng tiêu đề. Ví dụ:

   ```text
   0,20,NonFight
   20,30,Fight
   30,60,NonFight
   ```

3. Chọn mô hình và cấu hình M3, bấm **Bắt đầu đo**. Telegram tự tắt trong phiên đo.
4. Xem video kết quả, số Fight phát hiện/bỏ sót, cảnh báo giả/giờ, độ trễ theo thời gian video và FPS xử lý. Tải báo cáo/JSON/CSV frame/nhãn/cấu hình ngay trên trang.

Các đoạn nhãn phải tăng theo thời gian và không chồng lấn. Khoảng trống, `Unknown` và thời gian mô hình khởi động được loại khỏi thời lượng đo; nhãn vượt cuối video được cắt và ghi cảnh báo. Các đoạn cùng nhãn liền nhau được gộp. Giới hạn nhãn trên dashboard là 8 KB.

Báo cáo lưu ở `runs/live/benchmarks/<id>/`. Độ trễ cảnh báo tính theo giây trong video, FPS tính theo thời gian xử lý các frame có nhãn trên máy (không gồm tải mô hình). Đây là phép đo video ghi sẵn, chưa đại diện độ trễ camera trực tiếp hoặc Telegram. Đừng lấy nhãn từ đầu ra AI. Dashboard vẫn chỉ xử lý một video hoặc một camera mỗi lần.

## Đo camera thật có gán nhãn

Dùng chính `python src/dashboard.py`, mở **http://127.0.0.1:8501/benchmark#camera** → **Đo camera có gán nhãn**. Phần gán nhãn, chỉ số đo và tải báo cáo nằm ở trang Đo kiểm; dashboard chỉ có camera quan sát thông thường.

1. Chọn camera USB (ví dụ 1), M3, để ngưỡng tự động và cửa sổ 5 giây, rồi bật camera. Trang này luôn bật chế độ đo có gán nhãn và tắt Telegram trong phiên đo.
2. Chờ mô hình sẵn sàng, bấm **NonFight** khi quan sát hành vi bình thường. Bấm **Bắt đầu Fight** đúng lúc bắt đầu xô xát mô phỏng an toàn; nên có người thứ hai phụ trách gán nhãn theo tình huống thật, không theo dự đoán AI.
3. Kết thúc tình huống thì chuyển về NonFight. Dùng **Tạm loại khỏi đo** khi chuẩn bị hoặc không chắc nhãn. Chờ cảnh báo tắt trước thử nghiệm Fight kế tiếp.
4. Thu thăm dò tối thiểu 10 phút NonFight và 5 thử nghiệm Fight (10–15 giây/lần). 30–60 phút NonFight cho ước lượng cảnh báo giả hữu ích hơn. Ghi chú điều kiện ánh sáng, khoảng cách, số người và kịch bản.
5. Bấm **Tắt camera**, chờ hoàn tất, tải báo cáo/JSON/CSV/nhãn/cấu hình ngay trong vùng đo. File được lưu tại `runs/live/benchmarks/<id>/`; bằng chứng nằm trong thư mục output của dashboard.

FPS là throughput xử lý trong khoảng có nhãn, không phải FPS danh định cảm biến. Độ trễ từ lúc máy chủ nhận nhãn Fight đến cảnh báo mới được xác nhận/xuất frame, có sai số gán nhãn và chưa gồm hiển thị trình duyệt/nhận Telegram. Fight không phát hiện trong khoảng gán nhãn được tính bỏ sót; cảnh báo đã bật từ trước không tính thành phát hiện mới. Tỷ lệ cảnh báo giả = số đợt cảnh báo mới trong NonFight / số giờ NonFight, không lấy tỷ lệ clip đã duyệt trên dashboard làm chỉ số này. Unknown và khởi động được loại khỏi đo. CSV và JSON lưu đồng hồ monotonic cùng UTC bắt đầu để kiểm tra lại. Không tự gán nhãn từ đầu ra AI.

## M3: tăng tốc và đo lại có đối chứng

Camera ở cả M1/M2/M3 hiện yêu cầu tối thiểu 3 dự đoán mới liên tiếp; điểm mới nhất và điểm trung bình đều phải vượt ngưỡng trong thời gian xác nhận đã chọn. Các frame dùng lại điểm cũ không được tính là dự đoán mới. Khi dự đoán gián đoạn quá 2 giây, hệ thống tắt cảnh báo, bỏ điểm cũ và bắt đầu xác nhận lại; M3 phải lấy lại toàn bộ cửa sổ. Ngay cả khi đặt xác nhận 0 giây, camera vẫn cần 3 dự đoán mới. Dashboard hiển thị số dự đoán và thời gian đã xác nhận. Cơ chế này chặn cảnh báo do điểm cũ, nhưng chưa chứng minh mức giảm báo nhầm trên camera thật; có thể tăng độ trễ hoặc bỏ sót. Ngưỡng và trọng số được giữ theo cấu hình đã chọn. Video ghi sẵn ở cấu hình Gốc/Tăng tốc giữ cách xác nhận cũ để đối chứng; JSON cấu hình phiên lưu `alert_policy`, `min_alert_predictions` và `max_prediction_gap` để phân biệt.

Trong trang **Đo kiểm** → **Đo camera có gán nhãn** (`/benchmark#camera`), chọn M3 và cấu hình:

| Cấu hình | Xử lý CNN | Ngưỡng khi để trống | Xác nhận khi để trống |
| --- | --- | --- | --- |
| Gốc | Tính lại 16 frame mỗi cửa sổ | Từ metrics (hiện 0,286507) | 1 giây |
| Tăng tốc | Mỗi frame mới chỉ tính CNN một lần, dùng lại đặc trưng | Từ metrics | 1 giây |
| Tăng tốc + xác nhận chặt | Dùng lại đặc trưng | max(0,50, ngưỡng metrics) | 2 giây và ít nhất 3 dự đoán mới liên tiếp |

Cả ba vẫn dùng 16 frame / 5 giây, YOLO với cấu hình cũ, và cùng checkpoint. Cache chỉ dùng ở chế độ eval; LSTM được tính lại trên toàn cửa sổ và reset trạng thái mỗi lần. Gốc và Tăng tốc có cùng đầu ra khi đưa vào đúng cùng chuỗi frame; luồng camera thực có thể lấy được các frame khác do tốc độ xử lý khác nhau. Khởi động cache phải tính đặc trưng cho các frame đầu cửa sổ. Cấu hình chặt yêu cầu cả điểm mới nhất lẫn điểm trung bình vượt ngưỡng, chỉ đếm dự đoán mới và reset xác nhận nếu cách nhau quá 2 giây. Ngưỡng nhập rõ ràng hoặc thời gian xác nhận nhập rõ ràng được ưu tiên; xóa ô xác nhận khi đổi cấu hình để dùng mặc định. M1/M2 không dùng cấu hình M3.

Ngưỡng 0,50 là cấu hình thử, chưa được xác nhận trên camera. Các số thử ngưỡng 0,286507 và 0,50 trước đây thuộc bộ kết quả cũ; không áp dụng cho bộ hiện tại từ `results (3).zip`. Ngưỡng validation của M3 hiện tại là 0,438088. Đây là kết quả cấp clip trên validation, không chứng minh mức giảm cảnh báo giả của camera. Tăng ngưỡng và thời gian xác nhận có thể tăng bỏ sót hoặc độ trễ. Kết quả test cũ trong `results/` vẫn được giữ nguyên.

Sau khi cập nhật mã, tắt camera, dừng dashboard bằng Ctrl+C, chạy lại `python src/dashboard.py` và Ctrl+F5 trên trình duyệt. Không cần mở web/cổng khác. Đo ba phiên riêng theo thứ tự: Gốc, Tăng tốc, Tăng tốc + xác nhận chặt, cùng camera USB 1 và điều kiện/kịch bản. Với hai phiên đầu để ngưỡng trống và xác nhận 1 giây; phiên thứ ba để cả hai ô trống (thử 0,50 / 2 giây). Trong mỗi phiên: bật đo có nhãn, chờ sẵn sàng, ít nhất 10 phút NonFight và 5 lần Fight mô phỏng an toàn 10–15 giây. Chỉ bắt đầu Fight khi cảnh báo đã tắt; chương trình từ chối nhãn Fight nếu cảnh báo đã bật sẵn. Đừng thay đổi ngưỡng trong phiên đánh giá. Nếu cần chỉnh ngưỡng, dùng một phiên hiệu chỉnh riêng, rồi chốt cấu hình trước khi đo lại trên kịch bản mới.

Tắt camera và tải **Báo cáo / JSON / CSV frame / Nhãn / Cấu hình** ngay trong vùng đo, không dùng nút xuất lịch sử ở đầu trang. `config.json` lưu cấu hình, ngưỡng thực dùng, thiết bị và độ phân giải thực lấy từ frame đầu tiên. So sánh FPS có nhãn cùng định nghĩa, cảnh báo giả/giờ NonFight, số Fight hợp lệ phát hiện/bỏ sót và độ trễ trên các lần phát hiện. Không coi một lần phát hiện là đủ để kết luận P95. Nếu cảnh báo luôn bật ngay trong NonFight, ghi nhận vấn đề đó và hiệu chỉnh riêng; không chuyển nhãn sang Fight để làm đẹp kết quả.

Có thể đo riêng chi phí tính toán bằng `python tools/benchmark_m3_cache.py --out runs/m3_cache_benchmark.json`. Công cụ dùng checkpoint thật nhưng ảnh tổng hợp, không có camera/YOLO/ghi clip; số tăng tốc này không phải FPS toàn pipeline.

## Chạy nhận diện bằng terminal (tùy chọn)

```powershell
python src/inference.py --source 0 --model m1 --weights results/m1/best.pt --device cpu
```

Thay `--source 0` bằng chỉ số camera khác hoặc đường dẫn video. Dùng `--threshold 0.5` để đặt ngưỡng, `--no-voice` để tắt giọng nói, `--save output.mp4` để ghi video có kết quả. Nhấn `q` trong cửa sổ video để thoát. Xem toàn bộ tùy chọn bằng `python src/inference.py --help`.

## Thử nghiệm tăng Accuracy của M3 trên Kaggle

Dùng `notebooks/kaggle_tune_m3.ipynb` cho thử nghiệm tiếp theo, thay vì chạy lại y nguyên notebook ba mô hình.
Import bằng File → Import Notebook. Thêm RWF-2000 và Dataset riêng tư từ `m3_baseline_input.zip`
(hoặc bộ results sạch chứa m3/best.pt, m3/metrics.json, splits.csv và data_review/). Bật GPU/Internet, dùng phiên mới.
Notebook chứa toàn bộ mã, không cần GitHub hoặc mở từng file src trên Kaggle.

Giữ đúng membership train/validation/test của baseline, kể cả khi phiên bản sklearn thay đổi.
`duplicate_review.py prepare --saved-splits ...` vẫn xác minh SHA-256 video, quyết định duyệt,
tập clip được giữ và các nhóm nguồn; không tự chia lại dữ liệu.
Checkpoint mốc được dự đoán lại trên cùng validation crop trước khi so với hai trial:

| Trial | CNN LR | LSTM/head LR | Warmup | BatchNorm |
| --- | ---: | ---: | ---: | --- |
| low_backbone_lr | 3e-5 | 1e-4 | Không | Cập nhật |
| warmup_frozen_bn | 1e-5 | 1e-4 | 2 epoch chỉ học LSTM/head | Giữ thống kê pretrained |

Cả hai dùng AdamW (weight decay 1e-4), ReduceLROnPlateau (factor 0,5, patience 2),
gradient clipping 1, AMP trên CUDA, seed 42 đặt trước khi tạo mô hình, tối đa 25 epoch, early stopping patience 7.
Chọn checkpoint/ngưỡng bằng Accuracy trên validation; hòa xét F1, hòa hoàn toàn giữ baseline.
Không nạp dataset test trong module tune_m3.py; chỉ đánh giá test sau khi đã xuất checkpoint được chọn.
Không tự thay model theo kết quả test. Kết quả validation tốt hơn không bảo đảm test/camera tốt hơn;
cần dữ liệu camera độc lập để xác nhận sau khi đã thử nhiều cấu hình.

Tải đúng `results_m3_tuned.zip` từ Output. Trong gói có checkpoint được chọn ở m3/,
metrics/predictions test, split và data_review gốc, cùng tuning/selection.json, cấu hình/lịch sử/checkpoint từng trial.
Bộ trong Input được giữ nguyên; không ghi đè baseline. Gói input thu gọn đóng băng thêm yolo11n.pt,
notebook dùng file này khi có và ghi hash detector trong kết quả.

Sinh lại notebook:

```powershell
python tools/build_m3_tuning_notebook.py
```

## Kiểm tra nghi trùng trước khi huấn luyện lại trên Kaggle

Luồng mặc định của `notebooks/kaggle_train.ipynb` nay yêu cầu gói duyệt dữ liệu.
Không chạy lại `fight-detection-v1.ipynb` để huấn luyện sạch: đó là notebook lịch sử.

### Lượt 1: xuất bằng chứng để duyệt

Upload `notebooks/kaggle_audit.ipynb`, thêm Input RWF-2000 (`vulamnguyen/rwf2000`), bật Internet rồi Run All.
Không cần GPU. Notebook tạo `duplicate_review.zip` trong Output, không huấn luyện.
Tải và giải nén, mở `index.html`. Mỗi cặp có ảnh tại 10/30/50/70/90% và liên kết video gốc để xem đầy đủ.
Ứng viên được tìm bằng SHA-256 file, dHash giống nhau ở ít nhất 3/5 vị trí, dHash khung giữa,
hoặc trùng tên nhưng khác nhãn. Phép dò không bao phủ mọi trường hợp lệch thời gian/crop/biến đổi;
kết quả âm tính không chứng minh không còn trùng nội dung.

Chỉ sửa cột `action` và `notes` trong `decisions.csv`, giữ UTF-8 và toàn bộ hàng/cột định danh:

| action | Ý nghĩa |
| --- | --- |
| pending | Chưa duyệt; chặn huấn luyện |
| independent | Khác nội dung/nguồn; giữ cả hai. Không áp dụng cho file giống hệt SHA-256 |
| related | Cùng nguồn/sự kiện; gom cùng nhóm, có thể giữ các đoạn khác nhau |
| exclude_a | Loại clip ở cột a, đồng thời ghi nhận quan hệ nguồn |
| exclude_b | Loại clip ở cột b, đồng thời ghi nhận quan hệ nguồn |
| exclude_both | Loại cả hai clip phát triển, đồng thời ghi nhận quan hệ nguồn |

Với bản trùng hoàn toàn trong train/validation, dùng exclude_a hoặc exclude_b để giữ một bản.
Với đoạn khác nhau của cùng sự kiện, dùng related để giữ cùng nhóm. Cặp khác nhãn cần xem video đầy đủ;
chưa rõ thì giữ pending để chặn train, không tự sửa nhãn.
Có hai chính sách test: `official` giữ nguyên test gốc và từ chối quyết định loại test;
`reviewed` tôn trọng quyết định loại clip test đã được duyệt trước huấn luyện.
Notebook huấn luyện mặc định dùng `reviewed` (đổi qua biến FIGHT_TEST_POLICY nếu cần).
Không đổi quyết định loại thành related chỉ để vượt kiểm tra: related mô tả quan hệ nguồn/sự kiện,
không khắc phục nhãn sai. Khi bỏ clip test, kết quả thuộc tập test đã duyệt, không so trực tiếp với test gốc 400 clip.
Với mọi nhóm liên quan test gốc, toàn bộ clip phát triển của nhóm vẫn bị loại, kể cả khi chính clip test đó bị loại;
không chuyển các clip cùng nguồn của test bị loại sang train/validation.
Quyết định không được chọn theo lỗi dự đoán của mô hình trên test.

### Lượt 2: huấn luyện từ dữ liệu đã duyệt

Tạo Kaggle Dataset **riêng tư** chứa `inventory.csv`, `pairs.csv`, `decisions.csv` đã duyệt;
ảnh/video trong gói chỉ phục vụ xem lại, không bắt buộc upload lại.
Thêm Dataset này và RWF-2000 vào Input của `notebooks/kaggle_train.ipynb`.
Bật GPU, Internet, chạy trong phiên mới. Nếu có nhiều gói, đặt `FIGHT_REVIEW` trỏ đúng thư mục
chứa inventory.csv/pairs.csv, và tùy chọn `FIGHT_DECISIONS` trỏ tới CSV quyết định, trước setup.

Notebook xác minh toàn bộ SHA-256 với inventory, kiểm tra quyết định đầy đủ, gom nhóm liên thông
bằng tên nguồn và quan hệ đã duyệt, áp dụng chính sách test và tách train/validation theo nhóm.
`data_provenance.json` lưu test_policy, số clip test gốc/còn lại, danh sách test bị loại và hash split.
metrics.json/comparison.csv ghi rõ evaluation_dataset, official_test_preserved và excluded_test_count.
Chế độ reviewed không tự sửa nhãn; chỉ loại các clip theo quyết định của người duyệt.
Frame trung gian nằm mặc định ở `/tmp/fight/frames`, crop ở `/tmp/fight/crops`;
kết quả nằm trong `/kaggle/working/results`.
Các thư mục frame/crop/kết quả phải trống; notebook không tự xóa dữ liệu cũ.
Nếu chạy lại, mở phiên mới hoặc đặt FIGHT_DATA/FIGHT_WORK sang đường dẫn mới trước setup.
Trước khi học, danh sách ảnh được kiểm tra khớp tuyệt đối với split sạch (không thiếu/thừa frame).
M1/M3 bắt đầu từ backbone pretrained ImageNet; M2 từ YOLO11n-cls pretrained; không resume best.pt cũ.
Ngưỡng chọn trên validation, không dùng test để chọn cấu hình.

Tải `results.zip`. Ngoài checkpoint/metrics/predictions/splits, gói có `data_review/` gồm inventory,
pairs, quyết định, danh sách clip loại, split sạch và provenance. Lưu bộ cũ riêng để so sánh;
không trộn checkpoint mới với metrics cũ. Accuracy có thể giảm sau khi loại rò rỉ.
Notebook `kaggle_evaluate.ipynb` nhận biết `data_review/` để dựng lại đúng tập sạch trước đánh giá.
Chạy từ phiên mới cho cả notebook đánh giá.

Sinh lại notebook sau khi sửa mã:

```powershell
python tools/build_kaggle_notebook.py --audit-only
python tools/build_kaggle_notebook.py
python tools/build_kaggle_notebook.py --evaluate-only
```

Chạy công cụ trực tiếp nếu cần:

```powershell
python src/duplicate_review.py audit --root D:/RWF-2000 --out runs/review_new
python src/duplicate_review.py prepare --root D:/RWF-2000 --review runs/review_new --decisions runs/review_new/decisions.csv --frames data/frames_clean --out runs/clean_new --test-policy reviewed
```

## Huấn luyện và đánh giá

Huấn luyện sạch và đánh giá trên **Kaggle GPU** bằng `notebooks/kaggle_train.ipynb` sau lượt duyệt nêu trên;
local chỉ cần checkpoint để chạy dashboard. Notebook dùng nhóm dependency huấn luyện,
không ép phiên bản PyTorch/CUDA của local lên Kaggle, và lưu phiên bản thực tế vào
`results/environment.json` cùng kết quả. Khi hoàn tất, tải `results.zip` và giải nén vào `results/`.

Nếu sửa mã huấn luyện hoặc dependency, cài `requirements/notebooks.txt` rồi sinh lại notebook:

```powershell
python tools/build_kaggle_notebook.py
```

Các lệnh bên dưới mô tả quy trình mà notebook thực hiện; không cần chạy lại trên máy local.

Chuẩn bị [RWF-2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) theo cấu trúc:

```text
RWF-2000/
├── train/
│   ├── Fight/
│   └── NonFight/
└── val/
    ├── Fight/
    └── NonFight/
```

Chuẩn bị dữ liệu và huấn luyện từng model:

```powershell
python src/prepare_data.py --root D:/RWF-2000 --frames data/frames
python src/train_cnn.py
python src/train_yolo_cls.py
python src/crop_persons.py --weights yolo11n.pt
python src/train_cnn_lstm.py
```

Chỉ huấn luyện model cần sử dụng; M3 cần chạy crop trước. GPU được khuyến nghị cho huấn luyện. Dữ liệu được chia theo video; thư mục `val` gốc của RWF-2000 được giữ làm tập test.

Đánh giá sau khi chốt model; ngưỡng được chọn trên validation theo F1 (mặc định hiện tại), các chỉ số được tính ở cấp clip trên test:

```powershell
python src/evaluate.py --model m1
python src/evaluate.py --model m2
python src/evaluate.py --model m3 --yolo-weights yolo11n.pt
```

Checkpoint và báo cáo nằm trong `results/m1/`, `results/m2/`, `results/m3/`; bảng so sánh được ghi vào `results/comparison.csv`.

## Kết quả và giới hạn đo lường

Nguồn kết quả hiện tại là `results/m{1,2,3}/metrics.json` và `preds_test.csv`, chi tiết trong [RESULTS.md](RESULTS.md). Accuracy hiện tại: M1 **77,41%**, M2 **71,83%**, M3 **80,46%** trên tập test đã rà soát gồm 394 video; bộ đang dùng lấy từ `results (3).zip`. Các báo cáo lịch sử ở gốc (`m1/`, `m2/`, `m3/`, `eda/`, `comparison.csv`, `environment.json`, `splits.csv`) đã được dọn; dùng bộ kết quả trong `results/`.

- Video tải lên dùng thời gian video và FPS nguồn để lưu pre/post-roll và chia clip, độc lập tốc độ xử lý. Camera dùng thời gian thực.
- `pipeline_fps` đo tốc độ xử lý của phiên. `processing_p95_ms` bao gồm đọc frame, suy luận, vẽ, ghi bằng chứng và callback xuất frame dashboard; không bao gồm truyền mạng/hiển thị trình duyệt hoặc thời gian chờ nhận Telegram. Chưa phải độ trễ từ lúc hành vi bắt đầu đến khi người vận hành nhận cảnh báo.
- Phiên lỗi sau khi tạo phiên được ghi `failed` và có log `SESSION_FAILED`; phiên kết thúc bình thường được ghi `completed`. Lỗi trước khi tạo phiên (ví dụ không mở được camera) được trả cho CLI/dashboard.
- SHA-256 phát hiện thay đổi so với hash tham chiếu. SQLite và JSONL hiện chưa có chữ ký, cơ chế chống sửa hoặc phân quyền người dùng; JSONL là log ghi nối tiếp, không phải log bất biến. Dashboard chỉ lắng nghe `127.0.0.1`.
- Còn 14 nhóm nghi trùng trong EDA, 7 nhóm xuyên tập; cần xác minh trực quan và xử lý trước khi tuyên bố đã loại bỏ data leakage.

## Kiểm thử

```powershell
python -m pip install -r requirements/test.txt
python -m pytest
```

Mặc định bỏ qua smoke test. Chạy toàn bộ luồng trên dữ liệu tổng hợp bằng `python -m pytest -m smoke`; lần đầu có thể cần tải trọng số YOLO. Smoke test kiểm tra luồng chạy, không đo độ chính xác trên dữ liệu thực.

## Xử lý lỗi thường gặp

- **Không mở được camera:** đóng ứng dụng khác đang dùng camera, kiểm tra quyền Camera của Windows và thử chỉ số camera khác. Với CLI, có thể thử `--camera-backend dshow` hoặc `msmf`.
- **Thiếu checkpoint:** kiểm tra đường dẫn `results/<model>/best.pt`; M3 cần thêm `yolo11n.pt` tại thư mục gốc.
- **Không thấy giao diện mới:** khởi động lại dashboard và nhấn `Ctrl+F5` trên trình duyệt.

## Cấu trúc mã dashboard

- `src/dashboard.py`: HTTP API, dữ liệu và điều khiển tác vụ.
- `src/templates/dashboard.html`: bố cục giao diện.
- `src/assets/dashboard.css`: kiểu dáng; `detection.js`, `camera.js`, `evidence.js`: các luồng giao diện.
- `src/live_camera.py`, `src/inference.py`, `src/monitoring.py`: camera, nhận diện và lưu bằng chứng.

## Cảnh báo Telegram

Tạo bot bằng Telegram @BotFather (https://t.me/BotFather): gửi `/newbot`, đặt tên và lưu token riêng.
Mở cuộc trò chuyện với bot vừa tạo và bấm Start (hoặc gửi `/start`).

Trong PowerShell tại thư mục dự án, nhập token kín, rồi lấy chat ID:

```powershell
$botSecret = Read-Host 'Bot token' -AsSecureString
$env:TELEGRAM_BOT_TOKEN = [System.Net.NetworkCredential]::new('', $botSecret).Password
$botUpdates = Invoke-RestMethod -Uri "https://api.telegram.org/bot$($env:TELEGRAM_BOT_TOKEN)/getUpdates"
$botUpdates.result | ForEach-Object { $_.message.chat } | Select-Object id, type
$env:TELEGRAM_CHAT_ID = Read-Host 'Nhap chat ID cua ban'
```

Không chia sẻ token hoặc ảnh chụp chứa token. Nếu danh sách trống, gửi tin nhắn mới cho bot rồi chạy lại lệnh lấy updates.
Không mở URL chứa token trên trình duyệt hoặc chia sẻ lỗi PowerShell có URL này.

Kiểm tra gửi một tin (chỉ chạy khi bạn muốn gửi thật):

```powershell
python -c "import sys,os; sys.path.insert(0,'src'); from telegram_alerts import send_message; send_message(os.environ['TELEGRAM_BOT_TOKEN'],os.environ['TELEGRAM_CHAT_ID'],'Kiem tra canh bao Telegram')"
```

Sau đó chạy lệnh camera hoặc dashboard hiện có trong **cùng cửa sổ PowerShell**.
Cấu hình áp dụng cho cả hai; không có token/chat ID thì Telegram tắt.
Các biến trên chỉ tồn tại trong phiên PowerShell. Dự án cũng đọc hai khóa Telegram từ `.env.telegram` do `tools/setup_telegram.py` tạo; biến môi trường được ưu tiên. File `.env` chung không được đọc. `.env.telegram` chứa bí mật dạng văn bản, được bỏ qua bởi Git; cần bảo vệ quyền truy cập file.

Mỗi đợt cảnh báo đã xác nhận gửi một tin văn bản gồm thời gian, nguồn và điểm mô hình;
hai tin cách nhau tối thiểu 60 giây. Đợt mới trong thời gian chờ bị bỏ qua.
Gửi chạy nền với timeout 10 giây, không tự thử lại khi lỗi và không gửi ảnh/clip.
Đợt cảnh báo kéo dài không gửi nhắc lại. Hãy giữ ứng dụng chạy và bật thông báo Telegram trên điện thoại.
Tin đang gửi có thể bị ngắt khi thoát chương trình.

Tài liệu chính thức: https://core.telegram.org/bots/tutorial và https://core.telegram.org/bots/api#sendmessage.
