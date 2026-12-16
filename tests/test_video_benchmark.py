from argparse import Namespace
import json
from pathlib import Path
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from video_benchmark import parse_intervals, VideoMeasurement


@pytest.mark.parametrize('text', ['', '0,1,Unknown', '0,2,Fight\n1,3,NonFight',
                                  'nan,2,Fight', '0,inf,Fight', '-1,2,Fight',
                                  '2,1,Fight', '0,2,wrong', '0,1', '0,2,Fight,extra'])
def test_invalid_annotations_rejected(text):
    with pytest.raises(ValueError):
        parse_intervals(text)


def test_adjacent_same_label_is_one_event():
    assert parse_intervals('0,2,Fight\n2,3,Fight') == [dict(start=0., end=3., label='Fight')]


def test_media_metrics_do_not_use_wall_clock_and_exclude_warmup_gaps(tmp_path, monkeypatch):
    import video_benchmark
    source = tmp_path / 'source.avi'; source.write_bytes(b'video')
    weights = tmp_path / 'best.pt'; weights.write_bytes(b'weights')
    measurement = VideoMeasurement(tmp_path / 'report', Namespace(source=str(source), weights=str(weights), model='m3'),
                                   '0,4,NonFight\n4,7,Fight\n8,10,Fight\n10,11,NonFight')
    for index in range(11):
        wall = 1000 + index * .1  # Processing much faster than media time.
        monkeypatch.setattr(video_benchmark.time, 'monotonic', lambda: wall + .05)
        measurement.record(None, dict(frame_started_monotonic=wall, captured_monotonic=wall+.01,
            media_seconds=float(index), source_fps=1., frame_index=index+1, ready=index >= 2,
            active=index in (3, 5, 6, 7, 10), score=.8, threshold=.5, resolution=[64,48], device='cpu',
            m3_profile='original', alert_hold=1., min_alert_predictions=1))
    measurement.finish()
    result = json.loads((measurement.root / 'summary.json').read_text(encoding='utf-8'))
    summary = result['summary']
    assert summary['labeled_seconds'] == {'Fight':5., 'NonFight':3.}
    assert summary['fight_trials'] == 2
    assert summary['detected_fight_trials'] == 1
    assert summary['missed_fight_trials'] == 1
    assert summary['false_alert_events'] == 2
    assert summary['alert_latency_mean_seconds'] == 1.
    assert summary['pipeline_fps'] == pytest.approx(20.)
    assert summary['processing_mean_ms'] == pytest.approx(50.)
    assert result['config']['event_clock'] == 'media_seconds'
    assert (measurement.root / 'frames.csv').read_text().count('\n') == 12


def test_real_video_pipeline_records_media_time_and_disables_telegram(tmp_path, monkeypatch):
    import inference
    import torch
    source = tmp_path / 'source.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10., (64,48))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.zeros((48,64,3), dtype=np.uint8))
    writer.release()
    weights = tmp_path / 'best.pt'; weights.write_bytes(b'weights')
    annotations = tmp_path / 'labels.csv'; annotations.write_text('0,2,NonFight')
    report = tmp_path / 'benchmark'
    monkeypatch.setattr('sys.argv', ['inference.py', '--source', str(source), '--model', 'm1',
        '--weights', str(weights), '--threshold', '.5', '--device', 'cpu', '--no-boxes', '--no-voice', '--headless',
        '--image-size', '32', '--output-dir', str(tmp_path / 'evidence'),
        '--measurement-labels', str(annotations), '--measurement-output', str(report)])
    monkeypatch.setattr(inference, 'load_model', lambda *args: lambda tensor: torch.tensor([-10.]))
    monkeypatch.setattr(inference.TelegramAlert, 'from_env', lambda: pytest.fail('Benchmark must disable Telegram'))
    inference.main()
    result = json.loads((report / 'summary.json').read_text(encoding='utf-8'))
    assert result['status'] == 'completed'
    assert result['config']['decoded_duration_seconds'] == pytest.approx(2.)
    assert result['summary']['false_alert_events'] == 0
    assert result['summary']['labeled_seconds']['NonFight'] == pytest.approx(1.9)
    assert result['summary']['pipeline_fps'] > 0


def test_fight_onset_before_ready_keeps_original_latency():
    from camera_benchmark import summarize
    samples = [dict(started=100+t, captured=100+t, completed=100+t+.1,
                    media_seconds=t, ready=t>=2, active=t>=3) for t in range(5)]
    summary = summarize(samples, [dict(t=0,label='Fight')], 5, media_clock=True, exposure_start=2)
    assert summary['labeled_seconds']['Fight'] == 3
    assert summary['alert_latency_mean_seconds'] == 3


def test_dedicated_page_upload_and_report_download(tmp_path, monkeypatch):
    import dashboard
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        report = Path(command[command.index('--measurement-output') + 1])
        report.mkdir(parents=True)
        (report / 'summary.json').write_text('{"summary": {}}')
        (report / 'report.md').write_text('Video benchmark report')
        Path(command[command.index('--save') + 1]).write_bytes(b'result')
        labels = Path(command[command.index('--measurement-labels') + 1]).read_text(encoding='utf-8')
        assert labels == '0,2,NonFight'
        return Namespace(returncode=0)
    monkeypatch.setattr(dashboard.subprocess, 'run', fake_run)
    server = ThreadingHTTPServer(('127.0.0.1',0), dashboard.handler(tmp_path))
    thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        page = urlopen(base+'/benchmark').read().decode('utf-8')
        assert 'id="detectLabels"' in page and 'id="detectPreview"' in page
        assert 'id="cameraMeasure" type="checkbox" checked hidden' in page
        assert 'id="cameraMeasurementPanel"' in page
        assert 'data-camera-label="Fight"' in page
        assert '/api/camera/measurement/report.md' in page
        main_page = urlopen(base+'/').read().decode('utf-8')
        assert 'href="/benchmark"' in main_page and 'id="detectLabels"' not in main_page
        assert 'id="cameraMeasure"' not in main_page
        assert 'id="cameraMeasurementPanel"' not in main_page
        assert 'data-camera-label=' not in main_page
        assert 'id="cameraStream"' in main_page and 'id="cameraForm"' in main_page
        assert 'href="/benchmark#camera"' in main_page
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base+'/api/detection?model=m1', data=b'video', headers={'X-Video-Labels':json.dumps('0,2,invalid')}))
        assert error.value.code == 400
        response = json.load(urlopen(Request(base+'/api/detection?model=m1&profile=fast', data=b'video',
            headers={'X-Video-Labels':json.dumps('0,2,NonFight')})))
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            state = json.load(urlopen(base+'/api/detection'))
            if state['status'] in ('completed','failed'): break
            time.sleep(.01)
        assert state['status'] == 'completed'
        assert calls[0][calls[0].index('--m3-profile') + 1] == 'fast'
        assert urlopen(base+state['measurement']+'/report.md').read() == b'Video benchmark report'
        assert state['id'] == response['id']
        assert not (tmp_path / (state['id']+'.upload')).exists()
    finally:
        server.shutdown(); server.server_close(); thread.join()
