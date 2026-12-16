from argparse import Namespace
import json

import pytest
import torch

from inference import load_model, resolve_threshold
from models import CNNLSTM, FrameCNN


@pytest.mark.parametrize("kind,key,arch", [("m1", "state_dict", "mobilenet_v2"), ("m1", "model", "resnet18"), ("m3", "state_dict", "resnet18")])
def test_load_training_and_legacy_checkpoints(tmp_path, kind, key, arch):
    model = FrameCNN(arch, pretrained=False) if kind == "m1" else CNNLSTM(arch, hidden_size=8, pretrained=False)
    path = tmp_path / "best.pt"
    torch.save({key: model.state_dict(), "config": {"arch": arch}}, path)
    loaded = load_model(Namespace(model=kind, weights=str(path)), torch.device("cpu"))
    assert not loaded.training
    assert all(torch.equal(value, loaded.state_dict()[name]) for name, value in model.state_dict().items())


def test_threshold_uses_validation_metrics_and_allows_override(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"threshold": 0.08}))
    args = Namespace(weights=str(tmp_path / "best.pt"), metrics=None, threshold=None)
    assert resolve_threshold(args) == pytest.approx(0.08)
    args.threshold = 0.7
    assert resolve_threshold(args) == 0.7


def test_camera_falls_back_after_first_frame_failure(monkeypatch):
    import inference
    import numpy as np
    monkeypatch.setattr(inference.os, "name", "nt")
    calls = []
    class Capture:
        released = False
        def __init__(self, source, backend):
            self.backend = backend
            calls.append(self)
        def isOpened(self):
            return True
        def read(self):
            return (False, None) if self.backend == inference.cv2.CAP_MSMF else (True, np.zeros((2, 2, 3)))
        def release(self):
            self.released = True
        def getBackendName(self):
            return "mock"
    monkeypatch.setattr(inference.cv2, "VideoCapture", Capture)
    cap, frame = inference.open_capture(0)
    assert calls[0].released
    assert cap is calls[1]
    assert frame.shape == (2, 2, 3)


@pytest.mark.parametrize("failure", ["empty", "exception"])
def test_camera_reopens_with_defaults_if_requested_format_fails(monkeypatch, failure):
    import inference
    import numpy as np
    calls = []

    class Capture:
        def __init__(self, source, backend):
            self.configured = False
            self.released = False
            calls.append(self)
        def isOpened(self):
            return True
        def set(self, *args):
            self.configured = True
        def read(self):
            if self.configured:
                if failure == "exception":
                    raise inference.cv2.error("Unsupported format")
                return False, None
            return True, np.zeros((2, 2, 3))
        def release(self):
            self.released = True
        def getBackendName(self):
            return "mock"

    monkeypatch.setattr(inference.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(inference.time, "sleep", lambda seconds: None)
    cap, frame = inference.open_capture(0, "dshow", 640, 480, True)
    assert len(calls) == 2
    assert calls[0].released
    assert cap is calls[1] and not cap.released
    assert not cap.configured
    assert frame.shape == (2, 2, 3)


def test_camera_retries_when_device_is_temporarily_unavailable(monkeypatch):
    import inference
    import numpy as np
    captures = []

    class Capture:
        def __init__(self, *args):
            self.available = bool(captures)
            self.released = False
            captures.append(self)
        def isOpened(self):
            return self.available
        def read(self):
            return True, np.zeros((2, 2, 3))
        def release(self):
            self.released = True
        def getBackendName(self):
            return "mock"

    delays = []
    monkeypatch.setattr(inference.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(inference.time, "sleep", delays.append)
    cap, _ = inference.open_capture(0, "msmf")
    assert cap is captures[1]
    assert captures[0].released
    assert delays == [.3]


def test_camera_waits_for_startup_frames(monkeypatch):
    import inference
    import numpy as np

    class Capture:
        reads = 0
        def isOpened(self):
            return True
        def read(self):
            self.reads += 1
            return (False, None) if self.reads < 3 else (True, np.zeros((2, 2, 3)))
        def getBackendName(self):
            return "mock"
        def release(self):
            pytest.fail("Working camera was released")

    capture = Capture()
    monkeypatch.setattr(inference.cv2, "VideoCapture", lambda *args: capture)
    monkeypatch.setattr(inference.time, "sleep", lambda seconds: None)
    assert inference.open_capture(0, "dshow")[0] is capture
    assert capture.reads == 3


def test_dashboard_pipeline_callback_stop_releases_camera_and_finalizes_session(tmp_path, monkeypatch):
    import inference
    import numpy as np
    import threading
    from monitoring import connect
    from live_camera import LiveCamera

    class Capture:
        released = False
        def get(self, prop):
            return 10.
        def read(self):
            return True, np.zeros((96, 128, 3), dtype=np.uint8)
        def release(self):
            self.released = True

    cap = Capture()
    monkeypatch.setattr(inference, "open_capture", lambda *args: (cap, cap.read()[1]))
    monkeypatch.setattr(inference, "load_model", lambda *args: lambda tensor: torch.tensor([-10.]))
    seen = []

    def runner(args, on_frame, stop_event):
        args.device = "cpu"
        args.stride = 1
        args.no_boxes = True
        def callback(frame, telemetry):
            seen.append(telemetry)
            on_frame(frame, telemetry)
            if len(seen) == 2:
                stop_event.set()
        inference.run_inference(args, callback, stop_event)

    camera = LiveCamera(tmp_path, runner=runner)
    camera.project = tmp_path
    weights = tmp_path / "results/m1/best.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    camera.start("m1")
    camera.thread.join(timeout=10)
    assert not camera.thread.is_alive()
    assert len(seen) == 2 and seen[-1]["ready"]
    assert cap.released
    assert camera.snapshot()["status"] == "stopped"
    with connect(tmp_path) as db:
        assert db.execute("SELECT status FROM sessions").fetchone()[0] == "completed"


def test_m3_file_clock_waits_for_five_second_window_in_fast_batch(tmp_path, monkeypatch):
    import inference
    import numpy as np
    from live_camera import LiveCamera
    from threading import Event

    class Capture:
        index = 0
        released = False
        def get(self, prop):
            return 30.
        def read(self):
            self.index += 1
            return self.index <= 180, np.full((64, 64, 3), self.index - 1, dtype=np.uint8)
        def release(self):
            self.released = True

    camera = LiveCamera(tmp_path)
    camera.project = tmp_path
    weights = tmp_path / "results/m3/best.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    (tmp_path / "yolo11n.pt").touch()
    source = tmp_path / "input.mp4"
    source.touch()
    cap, stop = Capture(), Event()
    inputs = []

    def model(tensor):
        inputs.append(tensor.clone())
        return torch.tensor([-10.])

    monkeypatch.setattr(inference, "load_model", lambda *args: model)
    monkeypatch.setattr(inference, "open_capture", lambda *args: (cap, cap.read()[1]))
    monkeypatch.setattr(inference, "make_person_locator", lambda **kwargs: lambda image: [])
    monkeypatch.setattr(inference, "preprocess_frame", lambda image, size: torch.tensor(float(image[0, 0, 0])).reshape(1, 1, 1))

    def runner(args, on_frame, stop_event):
        args.source = str(source)
        args.device = "cpu"
        args.threshold = .5
        def callback(frame, state):
            if state["ready"]:
                assert state["window_coverage"] >= 4.8
                stop_event.set()
        inference.run_inference(args, callback, stop_event)

    camera.runner = runner
    camera.start("m3")
    camera.thread.join(timeout=15)
    assert not camera.thread.is_alive()
    assert camera.snapshot()["status"] == "stopped", camera.snapshot()
    assert cap.released and len(inputs) == 1
    selected = inputs[0].flatten().tolist()
    assert len(selected) == 16
    assert (max(selected) - min(selected)) / 30 >= 4.4
    assert cap.index >= 145


def test_pipeline_failure_marks_session_failed_and_releases_capture(tmp_path, monkeypatch):
    import inference
    import numpy as np
    from live_camera import LiveCamera
    from monitoring import connect

    class Capture:
        released = False
        def get(self, prop):
            return 10.
        def read(self):
            raise RuntimeError("Camera unplugged")
        def release(self):
            self.released = True

    cap = Capture()
    monkeypatch.setattr(inference, "open_capture", lambda *args: (cap, np.zeros((64, 64, 3), dtype=np.uint8)))
    monkeypatch.setattr(inference, "load_model", lambda *args: lambda tensor: torch.tensor([-10.]))
    camera = LiveCamera(tmp_path)
    camera.project = tmp_path
    weights = tmp_path / "results/m1/best.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    camera.start("m1", threshold=.5)
    camera.thread.join(timeout=10)
    assert not camera.thread.is_alive()
    assert camera.snapshot()["status"] == "failed"
    assert cap.released
    with connect(tmp_path) as db:
        assert db.execute("SELECT status FROM sessions").fetchone()[0] == "failed"


def test_processing_latency_includes_recording_and_callback(tmp_path, monkeypatch):
    import inference
    import numpy as np
    from live_camera import LiveCamera
    from threading import Event

    clock = [100.]
    samples = []
    monkeypatch.setattr(inference.time, "perf_counter", lambda: clock[0])

    class Monitor:
        def __init__(self, *args, **kwargs):
            pass
        def record(self, *args, **kwargs):
            clock[0] += .020
        def record_processing(self, milliseconds):
            samples.append(milliseconds)
        def close(self, status="completed"):
            assert status == "completed"

    class Capture:
        def get(self, prop):
            return 10.
        def release(self):
            pass

    monkeypatch.setattr(inference, "Monitor", Monitor)
    monkeypatch.setattr(inference, "open_capture", lambda *args: (Capture(), np.zeros((64, 64, 3), dtype=np.uint8)))
    monkeypatch.setattr(inference, "load_model", lambda *args: None)
    camera = LiveCamera(tmp_path)
    camera.project = tmp_path
    weights = tmp_path / "results/m1/best.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()

    def runner(args, on_frame, stop_event):
        def callback(frame, telemetry):
            clock[0] += .030
            stop_event.set()
        inference.run_inference(args, callback, stop_event)

    camera.runner = runner
    camera.start("m1", threshold=.5)
    camera.thread.join(timeout=10)
    assert camera.snapshot()["status"] == "stopped", camera.snapshot()
    assert samples == pytest.approx([50.])


def test_guarded_cached_pipeline_waits_for_window_and_three_fresh_predictions(tmp_path, monkeypatch):
    import inference
    import numpy as np
    from live_camera import LiveCamera
    from monitoring import connect

    class Model:
        training=False
        calls=0
        def encode_frames(self,tensor):
            self.calls+=len(tensor)
            return torch.ones((len(tensor),2))
        def classify_features(self,features):
            assert features.shape==(1,16,2)
            return torch.tensor([5.])

    class Capture:
        index=0
        released=False
        def get(self,prop):return 10.
        def read(self):
            self.index+=1
            return self.index<=100,np.zeros((64,64,3),dtype=np.uint8)
        def release(self):self.released=True

    model,cap=Model(),Capture()
    monkeypatch.setattr(inference,'load_model',lambda *args:model)
    monkeypatch.setattr(inference,'open_capture',lambda *args:(cap,cap.read()[1]))
    monkeypatch.setattr(inference,'make_person_locator',lambda **kwargs:lambda image:[])
    monkeypatch.setattr(inference,'preprocess_frame',lambda *args:torch.ones((1,1,1)))
    source=tmp_path/'file.mp4';source.touch()
    camera=LiveCamera(tmp_path)
    camera.project=tmp_path
    weights=tmp_path/'results/m3/best.pt';weights.parent.mkdir(parents=True);weights.touch()
    (tmp_path/'yolo11n.pt').touch()
    seen=[]
    def runner(args,on_frame,stop_event):
        args.source=str(source)
        args.device='cpu'
        def callback(frame,state):
            seen.append(state)
            on_frame(frame,state)
            if state['active']:stop_event.set()
        inference.run_inference(args,callback,stop_event)
    camera.runner=runner
    camera.start('m3',m3_profile='guarded',measure=True)
    camera.thread.join(timeout=15)
    assert camera.snapshot()['status']=='stopped',camera.snapshot()
    assert cap.released
    assert seen[-1]['active']
    assert seen[-1]['frame_index']>=70
    assert seen[-1]['threshold']==.5
    assert seen[-1]['alert_hold']==2.
    assert seen[-1]['min_alert_predictions']==3
    assert model.calls==seen[-1]['frame_index']//2
    assert camera.measurement.config['runtime']['threshold']==.5
    assert camera.measurement.config['m3_profile']=='guarded'
    with connect(tmp_path) as db:
        config=json.loads(db.execute('SELECT config FROM sessions').fetchone()[0])
    assert config['m3_profile']=='guarded' and config['threshold']==.5
