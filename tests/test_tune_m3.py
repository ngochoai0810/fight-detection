import argparse
import json

import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import tune_m3


class TinyM3(nn.Module):
    def __init__(self, arch='tiny', hidden_size=4, pretrained=False, dropout=.3):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
        self.lstm = nn.LSTM(4, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)
        self.freeze_backbone = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, inputs):
        b, steps, _ = inputs.shape
        features = self.backbone(inputs.flatten(0, 1)).view(b, steps, -1)
        _, (hidden, _) = self.lstm(features)
        return self.head(hidden[-1]).squeeze(-1)


class TinyClips(Dataset):
    calls = []

    def __init__(self, frames, split, image_size=224, augment=False):
        assert split != 'test', 'Tuning must never load test examples'
        self.calls.append(split)
        self.clips = [dict(video=split + '_f', label=1), dict(video=split + '_n', label=0)]

    def __len__(self):
        return 2

    def __getitem__(self, index):
        item = self.clips[index]
        return torch.full((2, 3), float(index)), item['label'], item['video']


def flat_predictions(*args):
    return pd.DataFrame(dict(video=['val_f', 'val_n'], label=[1, 0], prob=[.5, .5]))


def test_validation_accuracy_can_choose_different_threshold_than_f1():
    clips = pd.DataFrame(dict(video=list('abcdef'), label=[1, 1, 0, 0, 0, 0],
                              prob=[.9, .3, .8, .7, .1, .05]))
    selected = tune_m3.validation_point(clips)
    assert selected['threshold'] == .9
    assert selected['accuracy'] == pytest.approx(5 / 6)
    assert selected['recall'] == .5


def test_candidate_selection_uses_only_validation_and_keeps_baseline_on_ties():
    rows = [dict(name='baseline', validation={'accuracy': .85, 'f1': .86}, test_accuracy=0),
            dict(name='trial', validation={'accuracy': .84, 'f1': .99}, test_accuracy=1)]
    assert tune_m3.choose_candidate(rows)['name'] == 'baseline'
    rows[1]['validation'] = dict(rows[0]['validation'])
    assert tune_m3.choose_candidate(rows)['name'] == 'baseline'
    rows[1]['validation']['accuracy'] = .86
    assert tune_m3.choose_candidate(rows)['name'] == 'trial'


def test_warmup_unfreezes_parameters_and_freezes_bn_when_requested():
    model = TinyM3()
    config = dict(warmup_epochs=2, freeze_bn=True)
    assert tune_m3.set_training_phase(model, 1, config)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert not model.backbone.training
    assert not tune_m3.set_training_phase(model, 3, config)
    assert all(p.requires_grad for p in model.backbone.parameters())
    assert model.backbone.training
    assert not model.backbone[1].training


def test_training_scheduler_reduces_both_lrs_and_frozen_weights_stay_fixed(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_m3, 'predict_clips', flat_predictions)
    model = TinyM3()
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    data = DataLoader(TinyClips(None, 'train'), batch_size=2)
    config = dict(tune_m3.TRIALS[0], warmup_epochs=10, arch='tiny', hidden_size=4)
    _, history = tune_m3.fit_trial(model, data, data, tmp_path / 'trial', config,
                                  epochs=4, patience=7, device='cpu')
    assert history[-1]['backbone_lr'] == pytest.approx(config['backbone_lr'] / 2)
    assert history[-1]['head_lr'] == pytest.approx(config['head_lr'] / 2)
    assert all(torch.equal(value, before[key]) for key, value in model.backbone.state_dict().items())
    assert (tmp_path / 'trial/best.pt').is_file()


def test_tuning_smoke_exports_winner_without_loading_test(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_m3, 'CNNLSTM', TinyM3)
    monkeypatch.setattr(tune_m3, 'ClipDataset', TinyClips)
    TinyClips.calls.clear()
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    torch.save({'state_dict': TinyM3().state_dict(), 'config': {'arch': 'tiny', 'hidden_size': 4}}, baseline / 'best.pt')
    (baseline / 'metrics.json').write_text(json.dumps({'checkpoint_sha256': tune_m3.file_hash(baseline / 'best.pt')}))
    (baseline / 'config.json').write_text('{}')
    rows = [dict(video=f'{split}_{name}', label=label, split=split)
            for split in ['train', 'val', 'test'] for name, label in [('f', 'Fight'), ('n', 'NonFight')]]
    split = tmp_path / 'splits.csv'
    pd.DataFrame(rows).to_csv(split, index=False)
    args = argparse.Namespace(baseline=baseline, frames=tmp_path/'crops', splits=split,
                              out=tmp_path/'trials', export=tmp_path/'results/m3', epochs=1,
                              patience=1, batch_size=2, image_size=16, workers=0, seed=42,
                              allow_cpu=True, no_amp=True)
    report = tune_m3.tune(args)
    assert len(report['candidates']) == 3
    assert not report['test_used_for_selection']
    assert set(TinyClips.calls) == {'train', 'val'}
    assert (tmp_path / 'results/m3/best.pt').is_file()
    assert tune_m3.file_hash(tmp_path / 'results/m3/best.pt') == next(
        c['checkpoint_sha256'] for c in report['candidates'] if c['name'] == report['selected'])
