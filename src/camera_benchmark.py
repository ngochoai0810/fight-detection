"""Human-annotated camera measurements. All times use the same monotonic clock."""
import bisect
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    left = int(position)
    return values[left] + (values[min(left + 1, len(values) - 1)] - values[left]) * (position - left)


def summarize(samples, labels, end, media_clock=False, exposure_start=0):
    """Count alert rising edges, not evidence segments or positive frames.

    Fight trial detection requires a NEW alert after onset; pre-existing alerts do
    not count as a successful detection. No post-trial grace period is applied.
    """
    label_times = [x['t'] for x in labels]
    def event_time(sample):
        return sample['media_seconds'] if media_clock else sample['completed']
    intervals = []
    for i, label in enumerate(labels):
        stop = min(end, labels[i + 1]['t'] if i + 1 < len(labels) else end)
        if stop > label['t']:
            intervals.append(dict(label, end=stop))
    durations = {name: sum(max(0, x['end'] - max(x['t'], exposure_start)) for x in intervals if x['label'] == name)
                 for name in ('Fight', 'NonFight')}
    rising = []
    previous = False
    for sample in samples:
        if sample['ready'] and sample['active'] and not previous:
            rising.append(event_time(sample))
        previous = bool(sample['active']) if sample['ready'] else False
    false_alerts = sum(any(x['label'] == 'NonFight' and x['t'] <= t < x['end'] for x in intervals) for t in rising)
    trials = []
    for x in intervals:
        if x['label'] != 'Fight' or x['end'] <= exposure_start:
            continue
        detections = [t for t in rising if x['t'] <= t < x['end']]
        prior = [s for s in samples if event_time(s) < x['t']]
        trials.append(dict(onset=x['t'], end=x['end'], note=x.get('note', ''),
                           detected=bool(detections), already_active=bool(prior and prior[-1]['active']),
                           latency_seconds=detections[0] - x['t'] if detections else None))
    evaluated = []
    for sample in samples:
        captured = sample['media_seconds'] if media_clock else sample['captured']
        i = bisect.bisect_right(label_times, captured) - 1
        if i >= 0 and sample['ready'] and event_time(sample) <= end and labels[i]['label'] in durations:
            evaluated.append(sample)
    latencies = [(s['completed'] - s['started']) * 1000 for s in evaluated]
    delays = [x['latency_seconds'] for x in trials if x['detected']]
    exposure = sum(durations.values())
    ready_times = [s['completed'] for s in samples if s['ready']]
    valid_times = [s['completed'] for s in evaluated]
    # Inter-frame throughput; do not divide a single first frame by near-zero time.
    fps = (len(valid_times) - 1) / exposure if len(valid_times) > 1 and exposure > 0 else None
    if media_clock:
        processing_seconds = sum(latencies) / 1000
        fps = len(evaluated) / processing_seconds if processing_seconds > 0 else None
    detected = sum(x['detected'] for x in trials)
    warnings = []
    if durations['NonFight'] < 600:
        warnings.append('NonFight dưới 10 phút: tỷ lệ cảnh báo giả chỉ là số đo thăm dò.')
    if len(trials) < 5:
        warnings.append('Dưới 5 thử nghiệm Fight: chưa đủ để kết luận ổn định.')
    if any(x['already_active'] for x in trials):
        warnings.append('Có thử nghiệm Fight bắt đầu khi cảnh báo đã bật; cần lặp lại sau khi cảnh báo tắt.')
    if false_alerts == 0 and durations['NonFight']:
        warnings.append('Không quan sát cảnh báo giả trong khoảng đo không chứng minh tỷ lệ thực bằng 0.')
    return dict(labeled_seconds=durations, labeled_frames=len(evaluated), pipeline_fps=fps,
                processing_mean_ms=statistics.mean(latencies) if latencies else None,
                processing_p95_ms=percentile(latencies, .95),
                false_alert_events=false_alerts,
                false_alerts_per_hour=false_alerts * 3600 / durations['NonFight'] if durations['NonFight'] else None,
                zero_false_alert_95pct_upper_per_hour=2.996 * 3600 / durations['NonFight'] if durations['NonFight'] and not false_alerts else None,
                fight_trials=len(trials), detected_fight_trials=detected,
                missed_fight_trials=len(trials)-detected,
                event_recall=detected/len(trials) if trials else None,
                alert_latency_mean_seconds=statistics.mean(delays) if delays else None,
                alert_latency_p95_seconds=percentile(delays,.95),
                trials=trials, warnings=warnings)


class Measurement:
    def __init__(self, root, config):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.config = dict(config)
        self.samples, self.labels = [], []
        self.lock = threading.RLock()
        self.closed = False
        self.status = 'running'
        self.created_utc = datetime.now(timezone.utc).isoformat()
        self.sample_file = (self.root/'frames.csv').open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.sample_file, fieldnames=['started','captured','completed','ready','active','score','threshold','frame_index'])
        self.writer.writeheader()
        (self.root/'config.json').write_text(json.dumps(dict(config, created_utc=self.created_utc), ensure_ascii=False, indent=2), encoding='utf-8')

    def record(self, telemetry, completed=None):
        with self.lock:
            if self.closed:
                return
            sample = dict(started=telemetry['frame_started_monotonic'], captured=telemetry['captured_monotonic'],
                          completed=time.monotonic() if completed is None else completed,
                          ready=bool(telemetry['ready']), active=bool(telemetry['active']),
                          score=telemetry['score'], threshold=telemetry['threshold'], frame_index=telemetry['frame_index'])
            if not self.samples:
                self.config["runtime"] = {key: telemetry[key] for key in
                    ("threshold", "device", "resolution", "source_fps", "m3_profile", "alert_hold", "min_alert_predictions", "max_prediction_gap", "alert_policy") if key in telemetry}
                (self.root/'config.json').write_text(json.dumps(dict(self.config, created_utc=self.created_utc), ensure_ascii=False, indent=2), encoding='utf-8')
            self.samples.append(sample)
            self.writer.writerow(sample)
            if len(self.samples) % 30 == 0:
                self.sample_file.flush()

    def label(self, label, note='', now=None):
        if label not in ('Fight','NonFight','Unknown'):
            raise ValueError('Nhãn không hợp lệ')
        with self.lock:
            if self.closed or not self.samples or not self.samples[-1]['ready']:
                raise ValueError('Hãy chờ mô hình sẵn sàng trước khi gán nhãn')
            if label == 'Fight' and self.samples[-1]['active']:
                raise ValueError('Cảnh báo đang bật. Chờ cảnh báo tắt rồi mới bắt đầu thử nghiệm Fight.')
            if self.labels and self.labels[-1]['label'] == label:
                raise ValueError('Nhãn này đang được áp dụng')
            self.labels.append(dict(t=time.monotonic() if now is None else now, label=label, note=str(note)[:500]))
            (self.root/'labels.json').write_text(json.dumps(self.labels, ensure_ascii=False, indent=2), encoding='utf-8')

    def snapshot(self):
        with self.lock:
            # Cut exposure at the last completed frame, not at a stalled camera's wall clock.
            end = self.samples[-1]['completed'] if self.samples else 0
            return dict(status=self.status, config=self.config, label=self.labels[-1]['label'] if self.labels else 'Unknown',
                        directory=str(self.root), summary=summarize(self.samples,self.labels,end))

    def finish(self, status='completed'):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.status = status
            self.sample_file.close()
            state = self.snapshot()
            (self.root/'summary.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
            s=state['summary']
            def value(key):
                v=s[key]
                return 'Chưa có dữ liệu' if v is None else f'{v:.3f}' if isinstance(v,float) else str(v)
            text = ['# Đo camera thật có gán nhãn', '', f'Trạng thái: {status}. Model: {self.config["model"]}. Camera: {self.config["source"]}.',
                    f'Bắt đầu UTC: {self.created_utc}.', f'Cấu hình: {json.dumps(self.config, ensure_ascii=False)}', '', '| Chỉ số | Giá trị |','| --- | ---: |']
            for title,key in [('FPS xử lý trong thời gian có nhãn','pipeline_fps'),('Xử lý trung bình (ms)','processing_mean_ms'),('Xử lý P95 (ms)','processing_p95_ms'),('Số thử nghiệm Fight','fight_trials'),('Fight được phát hiện','detected_fight_trials'),('Fight bỏ sót','missed_fight_trials'),('Recall theo thử nghiệm','event_recall'),('Độ trễ cảnh báo trung bình (s)','alert_latency_mean_seconds'),('Độ trễ cảnh báo P95 (s)','alert_latency_p95_seconds'),('Số đợt cảnh báo giả','false_alert_events'),('Cảnh báo giả/giờ NonFight','false_alerts_per_hour')]:
                text.append(f'| {title} | {value(key)} |')
            text += ['', f'Thời gian gán nhãn: {s["labeled_seconds"]}.', '', 'Độ trễ từ lúc máy chủ nhận nhãn Fight đến lần cảnh báo mới được xác nhận và xuất frame; có sai số thao tác gán nhãn, không bao gồm thời gian nhận Telegram hoặc trình duyệt hiển thị. Không phát hiện trong đoạn Fight được tính bỏ sót, không đưa vào trung bình độ trễ. Cảnh báo có sẵn ở đầu Fight không được coi là phát hiện mới. Cảnh báo giả đếm cạnh bật trong NonFight, không đếm từng frame hoặc từng clip bằng chứng; cảnh báo kéo dài từ Fight sang NonFight không được tính là đợt giả mới.', '', 'FPS = (số frame sẵn sàng có nhãn − 1) / tổng số giây có nhãn; bao gồm thời gian đọc/ghi và callback, không phải FPS danh định cảm biến. Nhãn Unknown loại khỏi thời lượng đo.', '', 'Dữ liệu gốc: frames.csv, labels.json, config.json; thư mục bằng chứng được ghi trong config.json.', '']
            text += ['- '+w for w in s['warnings']]
            if status != 'completed':
                text.append('- Phiên không hoàn tất bình thường; chỉ dùng chẩn đoán, không coi là kết quả báo cáo chính thức.')
            (self.root/'report.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
