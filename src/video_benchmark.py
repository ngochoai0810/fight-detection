"""Independent annotations for recorded video; event time is media time."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time

from camera_benchmark import summarize


def parse_intervals(text):
    if not isinstance(text, str) or len(text.encode('utf-8')) > 65536:
        raise ValueError('Nhãn video tối đa 64 KB')
    intervals = []
    for row in csv.reader(io.StringIO(text)):
        if not row or all(not v.strip() for v in row):
            continue
        try:
            start, end, label = row
            start, end, label = float(start), float(end), label.strip()
        except (ValueError, TypeError):
            raise ValueError('Mỗi dòng: giây bắt đầu,giây kết thúc,Fight hoặc NonFight hoặc Unknown') from None
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError('Mốc nhãn phải hữu hạn, không âm và bắt đầu < kết thúc')
        if label not in ('Fight', 'NonFight', 'Unknown'):
            raise ValueError('Nhãn phải là Fight, NonFight hoặc Unknown')
        if intervals and start < intervals[-1]['end']:
            raise ValueError('Các đoạn nhãn phải theo thứ tự, không chồng lấn')
        if intervals and start == intervals[-1]['end'] and label == intervals[-1]['label']:
            intervals[-1]['end'] = end
        else:
            intervals.append(dict(start=start, end=end, label=label))
    if not any(x['label'] != 'Unknown' for x in intervals):
        raise ValueError('Cần ít nhất một đoạn Fight hoặc NonFight được gán nhãn trước khi đo')
    return intervals


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class VideoMeasurement:
    def __init__(self, root, args, annotation_text):
        self.intervals = parse_intervals(annotation_text)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.samples = []
        self.config = dict(vars(args), measurement_kind='recorded_video', event_clock='media_seconds',
                           label_method='pre-annotated intervals; gaps are Unknown', telegram=False,
                           source_sha256=sha256(args.source), checkpoint_sha256=sha256(args.weights))
        (self.root / 'labels.json').write_text(json.dumps(self.intervals, indent=2), encoding='utf-8')
        self.file = (self.root / 'frames.csv').open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file, fieldnames=['started', 'captured', 'completed', 'media_seconds',
                                                           'ready', 'active', 'score', 'threshold', 'frame_index'])
        self.writer.writeheader()

    def record(self, frame, telemetry):
        completed = time.monotonic()
        if not self.samples:
            self.config['runtime'] = {k: telemetry[k] for k in ('source_fps', 'resolution', 'device', 'threshold',
                                                               'm3_profile', 'alert_hold', 'min_alert_predictions')}
        sample = dict(started=telemetry['frame_started_monotonic'], captured=telemetry['captured_monotonic'],
                      completed=completed, media_seconds=telemetry['media_seconds'], ready=bool(telemetry['ready']),
                      active=bool(telemetry['active']), score=telemetry['score'], threshold=telemetry['threshold'],
                      frame_index=telemetry['frame_index'])
        self.samples.append(sample)
        self.writer.writerow(sample)

    def finish(self, status='completed'):
        self.file.close()
        fps = self.config.get('runtime', {}).get('source_fps', 25.)
        end = self.samples[-1]['media_seconds'] + 1 / fps if self.samples else 0
        ready = next((s['media_seconds'] for s in self.samples if s['ready']), end)
        labels = []
        for interval in self.intervals:
            start, stop = interval['start'], min(end, interval['end'])
            if stop > start:
                labels.extend([dict(t=start, label=interval['label']), dict(t=stop, label='Unknown')])
        labels = list({x['t']: x for x in labels}.values())
        summary = summarize(self.samples, labels, end, media_clock=True, exposure_start=ready)
        if self.intervals[-1]['end'] > end + 1e-6:
            summary['warnings'].append('Có nhãn vượt thời lượng video đã đọc; phần vượt bị loại khỏi phép đo.')
        if ready > 0:
            summary['warnings'].append(f'Loại {ready:.3f} giây khởi động đầu video khỏi thời lượng có nhãn.')
        if any(x['label'] == 'Fight' and x['start'] < ready < x['end'] for x in self.intervals):
            summary['warnings'].append('Có Fight bắt đầu trong lúc khởi động: độ trễ vẫn tính từ mốc Fight gốc; các đoạn kết thúc trước khi sẵn sàng không được đánh giá.')
        self.config['decoded_duration_seconds'] = end
        result = dict(status=status, config=self.config, summary=summary)
        (self.root / 'config.json').write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding='utf-8')
        (self.root / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        lines = ['# Đo bằng video ghi sẵn có gán nhãn', '', f'Trạng thái: {status}. Model: {self.config["model"]}.', '',
                 'Nhãn và độ trễ cảnh báo dùng giây trong video. Khoảng không gán nhãn và khởi động được loại khỏi đo.',
                 'Đây là phép đo bằng video ghi sẵn; không đại diện cho độ trễ camera trực tiếp, trình duyệt hay Telegram.',
                 'FPS xử lý = số frame sẵn sàng có nhãn / tổng thời gian xử lý các frame đó (đọc, suy luận, ghi video/bằng chứng; không gồm tải mô hình).',
                 'Cảnh báo giả đếm lần bật mới trong NonFight. Fight không có cảnh báo mới trong đoạn nhãn được tính bỏ sót; cảnh báo bật sẵn không tính là phát hiện mới.', '',
                 '| Chỉ số | Giá trị |', '| --- | ---: |']
        for title, key in [('FPS xử lý', 'pipeline_fps'), ('Xử lý trung bình (ms)', 'processing_mean_ms'),
                           ('Xử lý P95 (ms)', 'processing_p95_ms'), ('Số đoạn Fight', 'fight_trials'),
                           ('Fight phát hiện', 'detected_fight_trials'), ('Fight bỏ sót', 'missed_fight_trials'),
                           ('Recall theo sự kiện', 'event_recall'), ('Số đợt cảnh báo giả', 'false_alert_events'),
                           ('Cảnh báo giả/giờ NonFight', 'false_alerts_per_hour'),
                           ('Độ trễ cảnh báo trung bình theo video (s)', 'alert_latency_mean_seconds'),
                           ('Độ trễ cảnh báo P95 theo video (s)', 'alert_latency_p95_seconds')]:
            value = summary[key]
            lines.append(f'| {title} | {"Chưa có dữ liệu" if value is None else value} |')
        lines += ['', f'Thời gian có nhãn (giây): {summary["labeled_seconds"]}', '']
        lines += ['- ' + warning for warning in summary['warnings']]
        (self.root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
