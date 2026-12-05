# Kết quả phát hiện đánh nhau qua video giám sát

Bộ kết quả hiện tại được khôi phục nguyên bộ từ `results (3).zip` ngày 03/12/2026. Checkpoint, metrics, predictions, splits và data_review đi cùng nhau.

## Dữ liệu và cách đánh giá

Giữ 1.897 video, loại 103 video theo quyết định rà soát của lần huấn luyện này. Đây là bộ decision trước lần lọc lại 29 dòng; không phải bộ 1.933 video mới đề xuất.

| Tập | Fight | NonFight | Tổng |
| --- | ---: | ---: | ---: |
| Train | 663 | 648 | 1311 |
| Validation | 101 | 91 | 192 |
| Test | 200 | 194 | 394 |

Đánh giá cấp clip, Fight là lớp dương. Ngưỡng chọn theo F1 trên validation. Test là tập đã rà soát gồm 394 video (200 Fight, 194 NonFight), đã loại 6 video khỏi test gốc 400; không so sánh trực tiếp với benchmark test gốc.

## Kết quả hiện tại

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 77.41% | 73.82% | 86.00% | 0.7945 | 0.8488 | 172 | 61 | 28 | 133 |
| M2 | 71.83% | 67.59% | 85.50% | 0.7550 | 0.7921 | 171 | 82 | 29 | 112 |
| M3 | 80.46% | 79.71% | 82.50% | 0.8108 | 0.8702 | 165 | 42 | 35 | 152 |

M3 có accuracy, F1 và ROC-AUC cao nhất trong bộ này. M1 có recall cao nhất. Các số liệu được tính lại từ preds_test.csv; SHA-256 của cả ba checkpoint khớp metrics.json. Chưa chạy lại suy luận toàn bộ video tại máy này.

## Ngưỡng và tốc độ đã lưu

| Model | Ngưỡng | FPS đã lưu (Tesla T4) |
| --- | ---: | ---: |
| M1 | 0.257480 | 203.6 |
| M2 | 0.199517 | 87.8 |
| M3 | 0.438088 | 89.6 |

FPS là giá trị đã lưu từ lần đánh giá trên Kaggle, không phải FPS camera hay toàn pipeline đo tại máy này. Hồ sơ camera có thể dùng ngưỡng hoặc cơ chế xác nhận riêng.

## Giới hạn

- Rà soát dữ liệu chưa bảo đảm phát hiện mọi trường hợp trùng hoặc cùng sự kiện. Không khẳng định loại bỏ hoàn toàn data leakage.
- Không ghép checkpoint này với metrics hoặc splits từ lần chạy khác.
- Các báo cáo lịch sử ở gốc đã được dọn; ứng dụng dùng `results/<model>/best.pt` và báo cáo tương ứng trong `results/`.
- Cần kiểm thử độc lập trên camera có gán nhãn để đo cảnh báo giả và độ trễ.

Bộ results trước khi thay được giữ nguyên tại `results_backup_20261203_233948/`.
