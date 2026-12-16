"""Reuse CNN features in overlapping M3 windows without changing checkpoint keys."""
import torch
from temporal import TemporalWindow


class CachedM3:
    def __init__(self, model, steps=16, seconds=5.0):
        if model.training:
            raise ValueError('Feature caching requires an eval model')
        self.model = model
        self.window = TemporalWindow(steps, seconds)
        self.encoded_frames = 0

    @torch.inference_mode()
    def update(self, timestamp, tensor):
        feature = self.model.encode_frames(tensor.unsqueeze(0)).squeeze(0)
        self.encoded_frames += 1
        self.window.add(timestamp, feature)
        sequence = self.window.sample()
        if sequence is None:
            return None
        features = torch.stack(sequence).unsqueeze(0)
        return self.model.classify_features(features)
