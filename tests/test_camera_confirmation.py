from argparse import Namespace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import inference


@pytest.mark.parametrize("hold", [0., 1.])
@pytest.mark.parametrize("model,profile,window_seconds", [
    ("m1", "original", .5), ("m2", "original", .5), ("m3", "original", .5),
    ("m3", "fast", .5), ("m3", "guarded", .5), ("m3", "guarded", 5.),
])
def test_live_alert_rejects_low_latest_score_and_resets_after_stall(tmp_path, monkeypatch, model, profile, window_seconds, hold):
    low_at = window_seconds + (2 if window_seconds == .5 else 2.1)
    resume_at = low_at + 3.5
    times = ([i / 10 for i in range(round((low_at + .5) * 10))]
             + [resume_at + i / 10 for i in range(round((window_seconds + 3) * 10))])
    clock = [0.0]

    class Capture:
        index = 0
        released = False

        def get(self, prop):
            return 10.0

        def read(self):
            self.index += 1
            clock[0] = times[self.index]
            return True, np.zeros((64, 64, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    class Model:
        training = False

        def __call__(self, tensor):
            return torch.tensor([-3.0 if low_at <= clock[0] < resume_at else 3.0])

        def encode_frames(self, tensor):
            return torch.ones((len(tensor), 2))

        def classify_features(self, features):
            return self(features)

        def predict(self, *args, **kwargs):
            score = torch.sigmoid(self(None)).item()
            return [SimpleNamespace(names={0: "NonFight", 1: "Fight"},
                                    probs=SimpleNamespace(data=torch.tensor([1 - score, score])))]

    cap, stop, seen = Capture(), Event(), []
    monkeypatch.setattr(inference.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(inference, "open_capture", lambda *args: (cap, np.zeros((64, 64, 3), dtype=np.uint8)))
    monkeypatch.setattr(inference, "load_model", lambda *args: Model())
    monkeypatch.setattr(inference, "make_person_locator", lambda **kwargs: lambda image: [])
    monkeypatch.setattr(inference, "preprocess_frame", lambda *args: torch.ones((1, 1, 1)))

    args = Namespace(source="0", model=model, m3_profile=profile, threshold=.5,
                     alert_hold=hold, device="cpu", weights="unused", yolo_weights="unused",
                     no_boxes=True, no_voice=True, voice_cooldown=10, no_telegram=True,
                     camera_backend="auto", camera_width=64, camera_height=64, camera_mjpg=False,
                     seq_len=16, window_seconds=window_seconds, stride=2, image_size=32, save=None,
                     output_dir=str(tmp_path), pre_seconds=0, headless=True)

    def callback(frame, state):
        seen.append((clock[0], state))
        if len(seen) == len(times):
            stop.set()

    inference.run_inference(args, callback, stop)
    assert cap.released
    assert any(s["active"] for t, s in seen if t < low_at)
    # The average remains high at the first low prediction, but must not keep an alert on.
    first_low = next(s for t, s in seen if t == low_at)
    assert first_low["score"] > .5
    assert not first_low["active"] and not first_low["pending"]
    # The first frame after a gap is skipped by inference: stale state must clear anyway.
    after_gap = next(s for t, s in seen if t == resume_at)
    assert not after_gap["ready"] and not after_gap["active"]
    new_predictions = [(t, s) for t, s in seen if t >= resume_at and s["ready"] and s["frame_index"] % 2 == 0]
    first_active = next(i for i, (_, s) in enumerate(new_predictions) if s["active"])
    assert first_active >= 2
    assert new_predictions[first_active][0] - new_predictions[0][0] >= hold
    if model == "m3":
        assert new_predictions[0][0] - resume_at >= window_seconds - window_seconds / 32
    assert any(s["active"] for t, s in seen if t >= resume_at)
    assert all(s["min_alert_predictions"] == 3 for _, s in seen)
    assert all(s["alert_policy"] == "fresh_predictions" for _, s in seen)
