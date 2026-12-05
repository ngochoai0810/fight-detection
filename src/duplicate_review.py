"""Audit RWF videos, review candidate pairs, then build an isolated clean split.

No originals are deleted. Perceptual matches are candidates, never auto-deletions.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd

from prepare_data import scan_dataset, source_id, make_splits, extract_frames, write_image, probe_video

PAIR_COLUMNS = ['pair_id', 'a', 'b', 'reason', 'matching_samples', 'sha256_a', 'sha256_b']
ACTIONS = {'independent', 'related', 'exclude_a', 'exclude_b', 'exclude_both'}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path):
    """Sample five positions without retaining an entire video in memory."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or count < 1:
            raise ValueError(f'Cannot read video: {path}')
        for fraction in (.1, .3, .5, .7, .9):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(count - 1, int(count * fraction)))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Cannot read sampled frame: {path}')
            frames.append(frame)
    finally:
        cap.release()
    hashes = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8))
        hashes.append(int(''.join('1' if x else '0' for x in (small[:, 1:] > small[:, :-1]).flat), 2))
    return hashes, frames


def candidate_pairs(index):
    records = list(index.sort_values('relpath').to_dict('records'))
    signatures = {row['relpath']: json.loads(row['dhashes']) for row in records}
    pairs = []
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            ha, hb = signatures[a['relpath']], signatures[b['relpath']]
            matches = sum(x == y for x, y in zip(ha, hb))
            reasons = []
            if a['sha256'] == b['sha256']:
                reasons.append('identical_file')
            if matches >= 3:
                reasons.append('multi_frame_dhash')
            if ha[2] == hb[2]:
                reasons.append('middle_frame_dhash')
            if a['video'] == b['video'] and a['label'] != b['label']:
                reasons.append('same_name_conflicting_labels')
            if reasons:
                pair_id = hashlib.sha256((a['relpath'] + '\n' + b['relpath']).encode()).hexdigest()[:20]
                pairs.append(dict(pair_id=pair_id, a=a['relpath'], b=b['relpath'],
                                  reason=','.join(reasons), matching_samples=matches,
                                  sha256_a=a['sha256'], sha256_b=b['sha256']))
    return pd.DataFrame(pairs, columns=PAIR_COLUMNS)


def audit(root, out):
    root, out = Path(root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Audit output must be empty; choose a new review directory')
    out.mkdir(parents=True, exist_ok=True)
    index = scan_dataset(root)
    if index.duplicated(['video', 'label']).any():
        raise ValueError('Ambiguous video/label IDs; resolve duplicate names before auditing')
    hashes, signatures = [], []
    for row in index.itertuples():
        signature, _ = fingerprint(root / row.relpath)
        hashes.append(sha256_file(root / row.relpath))
        signatures.append(json.dumps(signature))
    index['sha256'], index['dhashes'] = hashes, signatures
    pairs = candidate_pairs(index)
    index.to_csv(out / 'inventory.csv', index=False)
    pairs.to_csv(out / 'pairs.csv', index=False)
    decisions = pairs.copy()
    decisions['action'], decisions['notes'] = 'pending', ''
    decisions.to_csv(out / 'decisions.csv', index=False)
    (out / 'images').mkdir()
    (out / 'videos').mkdir()
    assets = {}
    for relpath in sorted(set(pairs.a) | set(pairs.b)):
        token = hashlib.sha256(relpath.encode()).hexdigest()[:20]
        _, frames = fingerprint(root / relpath)
        strip = np.concatenate([cv2.resize(frame, (256, 144)) for frame in frames], axis=1)
        write_image(out / 'images' / f'{token}.jpg', strip)
        video_name = token + Path(relpath).suffix
        shutil.copy2(root / relpath, out / 'videos' / video_name)
        assets[relpath] = (token, video_name)
    sections = []
    for row in pairs.itertuples():
        parts = [f'<section><h2>{row.pair_id}</h2><p>{html.escape(row.reason)}</p>']
        for relpath in (row.a, row.b):
            token, video_name = assets[relpath]
            parts.append(f'<p>{html.escape(relpath)}</p><img width="100%" src="images/{token}.jpg">'
                         f'<p><a href="videos/{video_name}" download>Download original video to inspect</a></p>')
        sections.append(''.join(parts) + '</section>')
    (out / 'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Duplicate review</title>'
        '<style>body{font:16px sans-serif;max-width:1400px;margin:30px auto}section{border-bottom:2px solid #999;padding:20px}</style>'
        '<h1>Review candidate video pairs</h1><p>Images: 10%, 30%, 50%, 70%, 90%. '
        'Watch originals before deciding. Edit only action/notes in decisions.csv. '
        'Actions: independent (unrelated), related (same source/event), exclude_a, exclude_b, exclude_both. '
        'Exclusion also groups the pair as related. Excluding official test videos requires '
        'the reviewed test policy and produces a different evaluation set. '
        'All pending rows block training. Similar hashes are not proof of duplicates. '
        'This scan does not detect all crops, shifts or transformed duplicates.</p>' + ''.join(sections), encoding='utf-8')
    print(f'{len(index)} videos; {len(pairs)} candidate pairs. Review {out / "index.html"}')
    return index, pairs


def reviewed_splits(index, pairs, decisions, seed=42, test_policy='official', saved_splits=None):
    """Validate decisions and group transitive source/event relationships."""
    if test_policy not in ('official', 'reviewed'):
        raise ValueError('test_policy must be official or reviewed')
    if not set(PAIR_COLUMNS + ['action', 'notes']) <= set(decisions):
        raise ValueError('Decisions CSV is missing required columns')
    if decisions.pair_id.duplicated().any() or set(decisions.pair_id) != set(pairs.pair_id):
        raise ValueError('Decisions must contain every candidate pair exactly once')
    expected = pairs.set_index('pair_id')
    actual = decisions.set_index('pair_id')
    for column in PAIR_COLUMNS[1:]:
        if not expected[column].astype(str).equals(actual.loc[expected.index, column].astype(str)):
            raise ValueError(f'Decision identity changed: {column}')
    if not set(decisions.action) <= ACTIONS:
        raise ValueError('Pending/invalid decisions: review every pair before training')
    parent = {rel: rel for rel in index.relpath}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    first_source = {}
    for row in index.itertuples():
        source = source_id(row.video)
        if source in first_source:
            union(row.relpath, first_source[source])
        first_source[source] = row.relpath
    excluded = {}
    official_test = set(index.loc[index.source_split == 'val', 'relpath'])
    for row in decisions.itertuples():
        if row.action == 'independent' and 'identical_file' in row.reason:
            raise ValueError('Byte-identical files cannot be marked independent')
        if row.action != 'independent':
            union(row.a, row.b)
        for key in ({'exclude_a': [row.a], 'exclude_b': [row.b],
                     'exclude_both': [row.a, row.b]}.get(row.action, [])):
            if key in official_test and test_policy == 'official':
                raise ValueError('Cannot exclude an official test video under official policy; use reviewed policy for a separately reported curated test')
            excluded[key] = f'review:{row.pair_id}:{row.action}'
    groups = {rel: find(rel) for rel in parent}
    test_groups = {groups[rel] for rel in official_test}
    for row in index.itertuples():
        if row.source_split != 'val' and groups[row.relpath] in test_groups:
            excluded[row.relpath] = 'related_to_official_test'
    kept = index[~index.relpath.isin(excluded)].copy()
    kept['group_id'] = kept.relpath.map(groups)
    if saved_splits is None:
        splits = make_splits(kept, seed=seed)
    else:
        keys = ['relpath', 'video', 'label', 'source_split']
        if not set(keys + ['split']) <= set(saved_splits):
            raise ValueError('Saved clean split is missing required columns')
        if saved_splits.relpath.duplicated().any() or not saved_splits.split.isin(['train', 'val', 'test']).all():
            raise ValueError('Invalid/duplicate saved clean split')
        if set(map(tuple, kept[keys].to_numpy())) != set(map(tuple, saved_splits[keys].to_numpy())):
            raise ValueError('Saved clean split does not match reviewed retained videos')
        # Preserve membership exactly across sklearn versions, never repartition a baseline.
        splits = kept.copy()
        splits['split'] = splits.relpath.map(saved_splits.set_index('relpath')['split'])
    if splits.groupby('group_id').split.nunique().max() > 1:
        raise ValueError('A source/event group crosses splits')
    expected_test = official_test - set(excluded)
    if set(splits.loc[splits.split == 'test', 'relpath']) != expected_test:
        raise ValueError('Test set does not match reviewed exclusions')
    if any(splits.loc[splits.split == s, 'label'].nunique() != 2 for s in ('train', 'val', 'test')):
        raise ValueError('Each split must retain both classes')
    removed = index[index.relpath.isin(excluded)].copy()
    removed['exclusion_reason'] = removed.relpath.map(excluded)
    return splits, removed


def assert_frame_manifest(root, splits, num_frames=16):
    root = Path(root)
    expected = {f'{r.split}/{r.label}/{r.video}/frame_{i:02d}.jpg'
                for r in splits.itertuples() for i in range(num_frames)}
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*.jpg')}
    if actual != expected:
        raise ValueError(f'Frame manifest mismatch: {len(expected - actual)} missing, {len(actual - expected)} extra')


def prepare_clean(root, review, decisions_path, frames, out, seed=42, num_frames=16, test_policy='official', saved_splits=None):
    root, review, frames, out = map(Path, (root, review, frames, out))
    inventory = pd.read_csv(review / 'inventory.csv')
    required = {'video', 'label', 'relpath', 'source_split', 'sha256', 'dhashes'}
    if not required <= set(inventory) or inventory.relpath.duplicated().any():
        raise ValueError('Invalid audit inventory')
    current = scan_dataset(root)
    columns = ['relpath', 'video', 'label', 'source_split']
    for column in columns:
        left = inventory.sort_values('relpath')[column].reset_index(drop=True)
        right = current.sort_values('relpath')[column].reset_index(drop=True)
        if not left.equals(right):
            raise ValueError('Dataset differs from reviewed inventory')
    # Reject changed media and unsafe inventory paths before using reviewed decisions.
    for row in inventory.itertuples():
        path = (root / row.relpath).resolve()
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != row.sha256:
            raise ValueError(f'Changed/unsafe video: {row.relpath}')
    pairs = pd.read_csv(review / 'pairs.csv').fillna('')
    regenerated = candidate_pairs(inventory)
    if not pairs.equals(regenerated):
        raise ValueError('Candidate manifest changed; rerun audit')
    decisions = pd.read_csv(decisions_path).fillna('')
    saved = pd.read_csv(saved_splits) if saved_splits is not None else None
    splits, removed = reviewed_splits(inventory, pairs, decisions, seed, test_policy, saved)
    for directory in (frames, out):
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f'Output must be empty to prevent stale data: {directory}')
    # The audit inventory contains identities/hashes, not necessarily media metadata.
    # Persist real metadata with the clean split for EDA and prediction analysis.
    metadata = pd.DataFrame([probe_video(root / rel) for rel in splits.relpath], index=splits.index)
    if not metadata['readable'].all() or (metadata['fps'] <= 0).any():
        raise ValueError('Retained video is unreadable or has invalid FPS; review source media')
    splits = splits.drop(columns=list(metadata.columns), errors='ignore').join(metadata)
    out.mkdir(parents=True, exist_ok=True)
    frames.mkdir(parents=True, exist_ok=True)
    for row in splits.itertuples():
        extract_frames(root / row.relpath, frames / row.split / row.label / row.video, num_frames)
    assert_frame_manifest(frames, splits, num_frames)
    splits.to_csv(out / 'splits.csv', index=False)
    removed.to_csv(out / 'excluded.csv', index=False)
    inventory.to_csv(out / 'inventory.csv', index=False)
    pairs.to_csv(out / 'pairs.csv', index=False)
    decisions.to_csv(out / 'decisions.csv', index=False)
    excluded_test = sorted(removed.loc[removed.source_split == 'val', 'relpath'])
    provenance = dict(seed=seed, num_frames=num_frames, test_policy=test_policy,
                      splits_sha256=sha256_file(out / 'splits.csv'),
                      inventory_sha256=sha256_file(review / 'inventory.csv'),
                      decisions_sha256=sha256_file(decisions_path), retained=len(splits), excluded=len(removed),
                      candidate_pairs=len(pairs), official_test_preserved=not excluded_test,
                      official_test_original_count=int((inventory.source_split == 'val').sum()),
                      test_count=int((splits.split == 'test').sum()), excluded_test=excluded_test,
                      evaluation_note=('Reviewed test subset; not directly comparable to the original official test benchmark'
                                       if excluded_test else 'Original official test retained'),
                      limitation='Human-reviewed candidates; not proof that all content leakage is eliminated')
    (out / 'data_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(splits.groupby(['split', 'label']).size())
    print(provenance['evaluation_note'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    audit_parser = sub.add_parser('audit')
    audit_parser.add_argument('--root', required=True)
    audit_parser.add_argument('--out', default='duplicate_review')
    clean = sub.add_parser('prepare')
    clean.add_argument('--root', required=True)
    clean.add_argument('--review', required=True)
    clean.add_argument('--decisions', required=True)
    clean.add_argument('--frames', required=True)
    clean.add_argument('--out', default='clean_data')
    clean.add_argument('--seed', type=int, default=42)
    clean.add_argument('--num-frames', type=int, default=16)
    clean.add_argument('--test-policy', choices=('official', 'reviewed'), default='official',
                       help='reviewed permits explicit test exclusions and records a changed evaluation set')
    clean.add_argument('--saved-splits', help='Reuse exact clean split membership from a baseline result bundle')
    args = parser.parse_args()
    if args.command == 'audit':
        audit(args.root, args.out)
    else:
        prepare_clean(args.root, args.review, args.decisions, args.frames, args.out, args.seed, args.num_frames, args.test_policy, args.saved_splits)


if __name__ == '__main__':
    main()
