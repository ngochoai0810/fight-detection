import pytest
from camera_benchmark import summarize, Measurement


def sample(t,active=False,ready=True):
    return dict(started=t-.05,captured=t-.03,completed=t,ready=ready,active=active,score=.9 if active else .1,threshold=.5,frame_index=int(t*10))


def test_event_metrics_exclude_unknown_and_count_edges_and_misses():
    samples=[sample(0),sample(1),sample(2,True),sample(3,True),sample(4),sample(5),sample(6,True),sample(7,True),sample(8),sample(9),sample(10),sample(11),sample(12)]
    labels=[dict(t=1,label='NonFight'),dict(t=5,label='Fight'),dict(t=8,label='Unknown'),dict(t=9,label='Fight')]
    s=summarize(samples,labels,12)
    assert s['labeled_seconds']=={'NonFight':4,'Fight':6}
    assert s['false_alert_events']==1
    assert s['false_alerts_per_hour']==900
    assert s['fight_trials']==2 and s['missed_fight_trials']==1
    assert s['event_recall']==.5
    assert s['alert_latency_mean_seconds']==1
    assert s['processing_mean_ms']==pytest.approx(50)


def test_existing_alert_is_not_successful_fight_detection():
    s=summarize([sample(1,True),sample(2,True),sample(3,True)], [dict(t=1.5,label='Fight')],3)
    assert s['trials'][0]['already_active']
    assert s['missed_fight_trials']==1
    assert s['alert_latency_mean_seconds'] is None
    assert s['false_alerts_per_hour'] is None


def test_empty_measurement_does_not_invent_zero_metrics_and_persists(tmp_path):
    import json
    m=Measurement(tmp_path/'run',dict(model='m3',source=1))
    with pytest.raises(ValueError):m.label('NonFight')
    m.finish('failed')
    s=json.loads((m.root/'summary.json').read_text(encoding='utf-8'))
    assert s['status']=='failed'
    assert s['summary']['pipeline_fps'] is None
    assert s['summary']['false_alerts_per_hour'] is None
    assert (m.root/'report.md').is_file()


def test_labels_reject_duplicates_and_unknown_is_excluded(tmp_path):
    m=Measurement(tmp_path/'run',dict(model='m3',source=1))
    def record(t):
        m.record(dict(frame_started_monotonic=t-.05,captured_monotonic=t-.03,ready=True,active=False,score=.1,threshold=.5,frame_index=int(t)),completed=t)
    record(1)
    m.label('NonFight',now=1.1)
    with pytest.raises(ValueError):m.label('NonFight',now=1.2)
    record(2)
    m.label('Unknown',now=2.1)
    record(3)
    assert m.snapshot()['summary']['labeled_seconds']['NonFight']==pytest.approx(1.)
    m.finish()


def test_dashboard_measurement_labels_exports_and_disables_telegram(tmp_path, monkeypatch):
    import time
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen
    import threading
    import json
    import numpy as np
    import dashboard
    from live_camera import LiveCamera

    seen=[]
    def runner(args,on_frame,stop_event):
        seen.append(args.no_telegram)
        index=0
        while not stop_event.is_set():
            index+=1
            now=time.monotonic()
            on_frame(np.zeros((48,64,3),dtype=np.uint8),dict(frame_started_monotonic=now-.01,captured_monotonic=now-.005,frame_index=index,ready=True,active=False,pending=False,score=.1,threshold=.5,fps=20.,model='m1'))
            stop_event.wait(.02)
    camera=LiveCamera(tmp_path,runner=runner)
    camera.project=tmp_path
    weights=tmp_path/'results/m3/best.pt';weights.parent.mkdir(parents=True);weights.touch()
    (tmp_path/'yolo11n.pt').touch()
    monkeypatch.setattr(dashboard,'LiveCamera',lambda root:camera)
    server=ThreadingHTTPServer(('127.0.0.1',0),dashboard.handler(tmp_path))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    def post(route,body):return json.load(urlopen(Request(base+route,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=3))
    try:
        post('/api/camera/start',dict(model='m3',source=1,measure=True,m3_profile='guarded',alert_hold=2.))
        deadline=time.monotonic()+3
        while not camera.measurement.samples and time.monotonic()<deadline:time.sleep(.01)
        post('/api/camera/label',dict(label='NonFight',note='test only'))
        time.sleep(.06)
        post('/api/camera/stop',{})
        camera.stop(wait=True)
        state=json.load(urlopen(base+'/api/camera/measurement'))
        assert seen==[True]
        assert state['config']['m3_profile']=='guarded'
        assert state['config']['alert_hold']==2.
        assert state['status']=='completed'
        assert state['summary']['labeled_seconds']['NonFight']>0
        assert state['summary']['false_alert_events']==0
        assert 'NonFight' in urlopen(base+'/api/camera/measurement/labels.json').read().decode()
        assert 'FPS' in urlopen(base+'/api/camera/measurement/report.md').read().decode()
    finally:
        camera.stop(wait=True);server.shutdown();server.server_close();thread.join()


def test_camera_rejects_fight_onset_when_alert_is_already_active(tmp_path):
    m=Measurement(tmp_path/'run',dict(model='m3',source=1))
    m.record(dict(frame_started_monotonic=1.,captured_monotonic=1.01,ready=True,active=True,score=.9,threshold=.5,frame_index=1),completed=1.02)
    with pytest.raises(ValueError,match='Fight'):
        m.label('Fight',now=1.03)
    m.finish()
