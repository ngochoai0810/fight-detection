"""Two controlled M3 trials; select against an existing baseline on validation only.

Test images/predictions are never loaded by this module. Export the validation
winner to results/m3, then evaluate it once in a separate notebook cell.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from fight_data import ClipDataset
from metrics import select_operating_point, threshold_sweep
from models import CNNLSTM
from prediction_analysis import file_hash
from train_utils import predict_clips, set_seed


TRIALS = [
    dict(name='low_backbone_lr', backbone_lr=3e-5, head_lr=1e-4,
         warmup_epochs=0, freeze_bn=False, dropout=.3),
    dict(name='warmup_frozen_bn', backbone_lr=1e-5, head_lr=1e-4,
         warmup_epochs=2, freeze_bn=True, dropout=.3),
]


def validation_point(clips):
    return select_operating_point(threshold_sweep(clips.label, clips.prob), 'accuracy')


def score_key(point):
    return point['accuracy'], point['f1']


def choose_candidate(rows):
    """Stable ties retain the first candidate (the baseline). No test metrics."""
    return max(rows, key=lambda row: score_key(row['validation']))


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def set_training_phase(model, epoch, config):
    frozen = epoch <= config['warmup_epochs']
    model.freeze_backbone = frozen
    model.backbone.requires_grad_(not frozen)
    model.train()
    if config['freeze_bn']:
        for module in model.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    return frozen


def fit_trial(model, train_loader, val_loader, out, config, epochs=25, patience=7,
              device='cpu', amp=False):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Trial output must be empty')
    out.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {'params': list(model.backbone.parameters()), 'lr': config['backbone_lr']},
        {'params': list(model.lstm.parameters()) + list(model.head.parameters()), 'lr': config['head_lr']},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=.5, patience=2, threshold=1e-8,
        threshold_mode='abs', min_lr=[1e-7, 1e-6])
    enabled_amp = amp and torch.device(device).type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=enabled_amp)
    loss_fn = nn.BCEWithLogitsLoss()
    best, stale, history = None, 0, []
    for epoch in range(1, epochs + 1):
        frozen = set_training_phase(model, epoch, config)
        loss_sum, count = 0., 0
        for inputs, labels, _ in train_loader:
            inputs, labels = inputs.to(device), labels.float().to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(device).type, enabled=enabled_amp):
                loss = loss_fn(model(inputs), labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss; trial aborted')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
        clips = predict_clips(model, val_loader, device)
        point = validation_point(clips)
        scheduler.step(point['accuracy'])
        row = dict(epoch=epoch, train_loss=loss_sum / count, val_acc=point['accuracy'],
                   val_f1=point['f1'], val_threshold=point['threshold'],
                   backbone_frozen=frozen, backbone_lr=optimizer.param_groups[0]['lr'],
                   head_lr=optimizer.param_groups[1]['lr'])
        history.append(row)
        pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
        print(row, flush=True)
        if best is None or score_key(point) > score_key(best):
            best, stale = point, 0
            model_config = dict(arch=config.get('arch', 'resnet18'),
                                hidden_size=config.get('hidden_size', 256))
            torch.save({'state_dict': model.state_dict(), 'config': model_config}, out / 'best.pt')
            clips.to_csv(out / 'preds_val.csv', index=False)
            (out / 'validation.json').write_text(json.dumps(point, indent=2))
        else:
            stale += 1
            if stale >= patience:
                break
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    return best, history


def validation_loaders(frames, splits, image_size=224, batch_size=8, workers=2, seed=42):
    """Intentionally construct only train/val datasets, and check exact membership."""
    datasets = {}
    for split in ('train', 'val'):
        ds = ClipDataset(frames, split, image_size, augment=split == 'train')
        expected = set(zip(splits.loc[splits.split == split, 'video'],
                           (splits.loc[splits.split == split, 'label'] == 'Fight').astype(int)))
        actual = {(c['video'], c['label']) for c in ds.clips}
        if actual != expected or len(ds) != len(expected):
            raise ValueError(f'{split} crops do not match saved split')
        if {c['label'] for c in ds.clips} != {0, 1}:
            raise ValueError(f'{split} requires both classes')
        datasets[split] = ds
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(datasets['train'], batch_size, shuffle=True, num_workers=workers,
                       worker_init_fn=seed_worker, generator=generator, pin_memory=True)
    val = DataLoader(datasets['val'], batch_size, num_workers=workers)
    return train, val


def tune(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda' and not args.allow_cpu:
        raise RuntimeError('Enable Kaggle GPU before running tuning')
    out, export, baseline = map(Path, (args.out, args.export, args.baseline))
    for directory in (out, export):
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f'Output must be empty: {directory}')
    baseline_sha = file_hash(baseline / 'best.pt')
    expected_sha = json.loads((baseline / 'metrics.json').read_text())['checkpoint_sha256']
    if baseline_sha != expected_sha:
        raise ValueError('Baseline checkpoint hash mismatch')
    splits = pd.read_csv(args.splits)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Read only baseline weights/config. Recompute validation on the exact same crops.
    checkpoint = torch.load(baseline / 'best.pt', map_location='cpu', weights_only=True)
    model_config = checkpoint['config']
    set_seed(args.seed)
    train_loader, val_loader = validation_loaders(args.frames, splits, args.image_size,
                                                 args.batch_size, args.workers, args.seed)
    model = CNNLSTM(model_config['arch'], model_config['hidden_size'], pretrained=False)
    model.load_state_dict(checkpoint['state_dict'])
    del checkpoint
    model.to(device)
    baseline_clips = predict_clips(model, val_loader, device)
    point = validation_point(baseline_clips)
    out.mkdir(parents=True, exist_ok=True)
    baseline_clips.to_csv(out / 'baseline_preds_val.csv', index=False)
    candidates = [dict(name='baseline', validation=point,
                       checkpoint=str(baseline / 'best.pt'), checkpoint_sha256=baseline_sha)]
    print('BASELINE VALIDATION:', point, flush=True)
    del model, train_loader, val_loader
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    for trial in TRIALS:
        # Seed BEFORE model construction, including LSTM/head initialization.
        set_seed(args.seed)
        config = dict(trial, arch=model_config['arch'], hidden_size=model_config['hidden_size'],
                      seed=args.seed, image_size=args.image_size, epochs=args.epochs,
                      early_stopping_patience=args.patience, batch_size=args.batch_size,
                      weight_decay=1e-4, grad_clip=1., amp=not args.no_amp,
                      selection_metric='validation_accuracy', threshold_selected_on='val')
        model = CNNLSTM(config['arch'], config['hidden_size'], pretrained=True, dropout=config['dropout'])
        train_loader, val_loader = validation_loaders(args.frames, splits, args.image_size,
                                                     args.batch_size, args.workers, args.seed)
        target = out / trial['name']
        point, _ = fit_trial(model, train_loader, val_loader, target, config,
                             args.epochs, args.patience, device, amp=not args.no_amp)
        candidates.append(dict(name=trial['name'], validation=point,
                               checkpoint=str(target / 'best.pt'), checkpoint_sha256=file_hash(target / 'best.pt')))
        del model, train_loader, val_loader
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
    winner = choose_candidate(candidates)
    export.mkdir(parents=True, exist_ok=True)
    winner_path = Path(winner['checkpoint'])
    shutil.copy2(winner_path, export / 'best.pt')
    config_file = winner_path.parent / 'config.json'
    if config_file.is_file():
        shutil.copy2(config_file, export / 'config.json')
    for name in ('history.csv', 'preds_val.csv'):
        source = winner_path.parent / name
        if source.is_file():
            shutil.copy2(source, export / name)
    report = dict(selection_metric='validation_accuracy', tie_break='validation_f1; stable ties keep baseline',
                  seed=args.seed, saved_splits_sha256=file_hash(args.splits),
                  selected=winner['name'], candidates=candidates,
                  test_used_for_selection=False,
                  note='Validation improvement is not a guarantee of test/camera improvement')
    (out / 'selection.json').write_text(json.dumps(report, indent=2))
    print('SELECTED:', winner['name'], winner['validation'], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, help='Directory containing baseline M3 checkpoint and metrics')
    parser.add_argument('--frames', required=True, help='Crop root with the saved train/val split')
    parser.add_argument('--splits', required=True)
    parser.add_argument('--out', default='experiments/m3_tune')
    parser.add_argument('--export', default='results/m3')
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.image_size) < 1 or args.workers < 0:
        parser.error('Epochs, patience, batch size and image size must be positive; workers nonnegative')
    tune(args)


if __name__ == '__main__':
    main()
