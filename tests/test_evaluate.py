import pytest
import evaluate
import json
import pandas as pd


@pytest.mark.parametrize("device,expected_syncs", [("cpu", 0), ("cuda:0", 2)])
def test_benchmark_synchronizes_only_cuda(device, expected_syncs, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate.torch.cuda, "synchronize", lambda target: calls.append(("sync", target)))
    ticks = iter([10., 12.])
    monkeypatch.setattr(evaluate.time, "perf_counter", lambda: next(ticks))
    result = evaluate.per_second(lambda: calls.append(("forward", None)), repeats=4, device=device)
    assert result == 2.
    assert sum(kind == "sync" for kind, _ in calls) == expected_syncs
    if expected_syncs:
        assert calls[0][0] == "forward"  # warmup, then wait before timing
        assert calls[1] == ("sync", device)
        assert calls[-1] == ("sync", device)


def test_reviewed_test_metadata_discloses_subset_and_rejects_wrong_test(tmp_path):
    review = tmp_path / 'data_review'
    review.mkdir()
    split_path = tmp_path / 'splits.csv'
    pd.DataFrame([{'video': 'a', 'label': 'Fight', 'split': 'test'},
                  {'video': 'b', 'label': 'NonFight', 'split': 'test'}]).to_csv(split_path, index=False)
    provenance = dict(test_policy='reviewed', official_test_preserved=False,
                      official_test_original_count=3, excluded_test=['val/NonFight/c.avi'],
                      splits_sha256=evaluate.file_hash(split_path),
                      evaluation_note='Reviewed test subset; not directly comparable to original test')
    (review / 'data_provenance.json').write_text(json.dumps(provenance))
    predictions = pd.DataFrame([{'video': 'a', 'label': 1}, {'video': 'b', 'label': 0}])
    metadata = evaluate.reviewed_test_metadata(tmp_path, split_path, predictions)
    assert metadata['evaluation_dataset'] == 'reviewed_test_subset'
    assert metadata['excluded_test_count'] == 1
    assert metadata['official_test_preserved'] is False
    with pytest.raises(ValueError, match='do not match'):
        evaluate.reviewed_test_metadata(tmp_path, split_path, predictions.iloc[:1])
    split_path.write_text(split_path.read_text() + '\n')
    with pytest.raises(ValueError, match='differs from reviewed provenance'):
        evaluate.reviewed_test_metadata(tmp_path, split_path, predictions)


def test_old_results_without_review_metadata_remain_supported(tmp_path):
    assert evaluate.reviewed_test_metadata(tmp_path, tmp_path / 'missing.csv', pd.DataFrame()) == {}
