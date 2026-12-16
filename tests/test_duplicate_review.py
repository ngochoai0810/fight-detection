import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from duplicate_review import (
    audit, candidate_pairs, reviewed_splits, prepare_clean, assert_frame_manifest,
)


def index_fixture():
    rows = []
    for label in ('Fight', 'NonFight'):
        for i in range(40):
            rows.append(dict(video=f'{label}{i}_0', label=label, source_split='train',
                             relpath=f'train/{label}/{label}{i}_0.avi'))
        for i in range(4):
            rows.append(dict(video=f'{label}test{i}_0', label=label, source_split='val',
                             relpath=f'val/{label}/{label}test{i}_0.avi'))
    frame = pd.DataFrame(rows)
    frame['sha256'] = [f'{i:064x}' for i in range(len(frame))]
    frame['dhashes'] = [json.dumps([i * 10 + j for j in range(5)]) for i in range(len(frame))]
    return frame


def with_pairs(index, edges, action='related'):
    # Use an equal middle hash to create exactly the requested candidates.
    from duplicate_review import PAIR_COLUMNS
    import hashlib
    rows = []
    for a, b in edges:
        a, b = sorted([a, b])
        rows.append(dict(pair_id=hashlib.sha256((a + '\n' + b).encode()).hexdigest()[:20],
                         a=a, b=b, reason='middle_frame_dhash', matching_samples=1,
                         sha256_a=index.set_index('relpath').loc[a, 'sha256'],
                         sha256_b=index.set_index('relpath').loc[b, 'sha256']))
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    decisions = pairs.assign(action=action, notes='reviewed')
    return pairs, decisions


def test_pending_tampered_missing_and_duplicate_decisions_block_training():
    index = index_fixture()
    pairs, decisions = with_pairs(index, [(index.relpath[0], index.relpath[1])])
    with pytest.raises(ValueError, match='Pending'):
        reviewed_splits(index, pairs, decisions.assign(action='pending'))
    with pytest.raises(ValueError, match='identity'):
        reviewed_splits(index, pairs, decisions.assign(sha256_a='changed'))
    with pytest.raises(ValueError, match='every candidate'):
        reviewed_splits(index, pairs, decisions.iloc[:0])
    with pytest.raises(ValueError, match='every candidate'):
        reviewed_splits(index, pairs, pd.concat([decisions, decisions]))


def test_transitive_review_and_source_groups_cannot_leak_into_official_test():
    index = index_fixture()
    # Two reviewed edges plus another clip of the same named source.
    index.loc[2, 'video'] = 'Fight1_1'
    index.loc[2, 'relpath'] = 'train/Fight/Fight1_1.avi'
    a, b, sibling = index.relpath[:3]
    test = index.loc[index.source_split == 'val', 'relpath'].iloc[0]
    pairs, decisions = with_pairs(index, [(a, b), (b, test)])
    splits, removed = reviewed_splits(index, pairs, decisions)
    assert {a, b, sibling} <= set(removed.relpath)
    assert test in set(splits.relpath)
    assert splits.groupby('group_id').split.nunique().max() == 1
    assert set(splits.loc[splits.split == 'test', 'relpath']) == set(index.loc[index.source_split == 'val', 'relpath'])


def test_related_development_clips_grouped_and_false_positive_kept():
    index = index_fixture()
    a, b = index.relpath[:2]
    pairs, decisions = with_pairs(index, [(a, b)])
    splits, removed = reviewed_splits(index, pairs, decisions)
    assert removed.empty
    selected = splits[splits.relpath.isin([a, b])]
    assert selected.group_id.nunique() == selected.split.nunique() == 1
    splits, removed = reviewed_splits(index, pairs, decisions.assign(action='independent'))
    assert len(splits) == len(index) and removed.empty
    assert splits[splits.relpath.isin([a, b])].group_id.nunique() == 2


def test_reusing_saved_clean_split_is_exact_and_never_repartitions(monkeypatch):
    import duplicate_review
    index = index_fixture()
    pairs, decisions = with_pairs(index, [(index.relpath[0], index.relpath[1])])
    saved, _ = reviewed_splits(index, pairs, decisions, seed=7)
    monkeypatch.setattr(duplicate_review, 'make_splits', lambda *a, **k: pytest.fail('Must not repartition baseline'))
    rebuilt, _ = reviewed_splits(index, pairs, decisions, seed=999, saved_splits=saved)
    assert rebuilt.set_index('relpath').split.to_dict() == saved.set_index('relpath').split.to_dict()
    with pytest.raises(ValueError, match='does not match'):
        reviewed_splits(index, pairs, decisions, saved_splits=saved.iloc[:-1])
    wrong = saved.copy()
    a, b = index.relpath[:2]
    wrong.loc[wrong.relpath == a, 'split'] = 'train'
    wrong.loc[wrong.relpath == b, 'split'] = 'val'
    with pytest.raises(ValueError, match='group crosses'):
        reviewed_splits(index, pairs, decisions, saved_splits=wrong)


def test_test_exclusion_and_identical_independent_are_rejected():
    index = index_fixture()
    test = index.loc[index.source_split == 'val', 'relpath'].iloc[0]
    pairs, decisions = with_pairs(index, [(index.relpath[0], test)])
    target_action = 'exclude_a' if decisions.iloc[0].a == test else 'exclude_b'
    with pytest.raises(ValueError, match='official test'):
        reviewed_splits(index, pairs, decisions.assign(action=target_action))
    pairs['reason'] = 'identical_file'
    decisions = pairs.assign(action='independent', notes='')
    with pytest.raises(ValueError, match='Byte-identical'):
        reviewed_splits(index, pairs, decisions)


def test_reviewed_policy_honors_test_exclusion_without_promoting_its_source_to_train():
    index = index_fixture()
    test = index.loc[index.source_split == 'val', 'relpath'].iloc[0]
    # A development sibling of the excluded test must still be excluded.
    index.loc[0, 'video'] = 'Fighttest0_1'
    index.loc[0, 'relpath'] = 'train/Fight/Fighttest0_1.avi'
    sibling = index.relpath[0]
    pairs, decisions = with_pairs(index, [(sibling, test)])
    action = 'exclude_a' if decisions.iloc[0].a == test else 'exclude_b'
    decisions['action'] = action
    splits, removed = reviewed_splits(index, pairs, decisions, test_policy='reviewed')
    assert test not in set(splits.relpath)
    assert sibling not in set(splits.relpath)
    assert {test, sibling} <= set(removed.relpath)
    assert (splits.split == 'test').sum() == 7
    assert splits.groupby('group_id').split.nunique().max() == 1
    with pytest.raises(ValueError, match='test_policy'):
        reviewed_splits(index, pairs, decisions, test_policy='typo')


def test_candidates_include_multiframe_midpoint_file_and_label_conflicts():
    index = index_fixture().iloc[:5].copy()
    index.loc[1, 'sha256'] = index.loc[0, 'sha256']
    index.loc[2, 'dhashes'] = json.dumps([0, 1, 2, 90, 91])
    index.loc[3, 'dhashes'] = json.dumps([50, 51, 2, 53, 54])
    index.loc[4, 'video'] = index.loc[0, 'video']
    index.loc[4, 'label'] = 'NonFight'
    reasons = ','.join(candidate_pairs(index).reason)
    for reason in ('identical_file', 'multi_frame_dhash', 'middle_frame_dhash', 'same_name_conflicting_labels'):
        assert reason in reasons


def test_stale_frame_is_detected(tmp_path):
    index = index_fixture().iloc[:1].assign(split='train')
    p = tmp_path / 'train/Fight/stale/frame_00.jpg'
    p.parent.mkdir(parents=True)
    p.write_bytes(b'stale')
    with pytest.raises(ValueError, match='manifest mismatch'):
        assert_frame_manifest(tmp_path, index)


def test_audit_prepare_real_videos_and_reject_changes(tmp_path):
    root = tmp_path / 'rwf'
    for label in ('Fight', 'NonFight'):
        for source, count in (('train', 16), ('val', 2)):
            folder = root / source / label
            folder.mkdir(parents=True)
            for i in range(count):
                path = folder / f'{label}{source}{i}_0.avi'
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
                rng = np.random.default_rng(len(list(root.rglob('*.avi'))))
                for _ in range(10):
                    writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
                writer.release()
    # A real identical-file pair across train/test.
    a = root / 'train/NonFight/NonFighttrain0_0.avi'
    b = root / 'val/NonFight/NonFightval0_0.avi'
    shutil.copyfile(b, a)
    review = tmp_path / 'review'
    inventory, pairs = audit(root, review)
    assert 'identical_file' in ','.join(pairs.reason)
    assert (review / 'index.html').is_file()
    decisions = pd.read_csv(review / 'decisions.csv')
    decisions['action'] = 'related'
    decisions.to_csv(review / 'decisions.csv', index=False)
    frames, out = tmp_path / 'frames', tmp_path / 'clean'
    prepare_clean(root, review, review / 'decisions.csv', frames, out, num_frames=4)
    splits = pd.read_csv(out / 'splits.csv')
    assert {'readable', 'fps', 'width', 'height', 'n_frames', 'duration_s'} <= set(splits)
    assert (splits.duration_s == 1.0).all()
    # Regression: actual clean-preparation output must feed the full EDA stage.
    from eda import run_eda
    eda_result = run_eda(root, out / 'splits.csv', tmp_path / 'eda')
    assert int(eda_result['summary']['clips'].sum()) == len(splits)
    assert (tmp_path / 'eda' / 'samples.png').is_file()
    assert a.relative_to(root).as_posix() not in set(splits.relpath)
    assert (splits.split == 'test').sum() == 4
    assert_frame_manifest(frames, splits, 4)
    with pytest.raises(ValueError, match='must be empty'):
        prepare_clean(root, review, review / 'decisions.csv', frames, out, num_frames=4)
    # The same reviewed pair can explicitly exclude a test clip under a separate policy.
    decisions.loc[decisions.b == b.relative_to(root).as_posix(), 'action'] = 'exclude_b'
    decisions.to_csv(review / 'decisions.csv', index=False)
    reviewed_frames, reviewed_out = tmp_path / 'reviewed_frames', tmp_path / 'reviewed_out'
    prepare_clean(root, review, review / 'decisions.csv', reviewed_frames, reviewed_out,
                  num_frames=4, test_policy='reviewed')
    provenance = json.loads((reviewed_out / 'data_provenance.json').read_text())
    assert provenance['test_policy'] == 'reviewed'
    assert provenance['official_test_preserved'] is False
    assert provenance['official_test_original_count'] == 4
    assert provenance['test_count'] == 3
    assert provenance['excluded_test'] == [b.relative_to(root).as_posix()]
    assert 'not directly comparable' in provenance['evaluation_note']
    assert provenance['splits_sha256']
    a.write_bytes(b'changed video')
    with pytest.raises(ValueError, match='Changed/unsafe'):
        prepare_clean(root, review, review / 'decisions.csv', tmp_path / 'newframes', tmp_path / 'newout')
