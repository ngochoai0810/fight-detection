import pytest

from dashboard import load_dashboard_state
from monitoring import connect, remove_evidence_clip


@pytest.mark.parametrize("has_clip,has_thumbnail", [(False, False), (False, True), (True, True)])
def test_remove_completed_evidence(tmp_path, has_clip, has_thumbnail):
    event_id = "a" * 32
    clip = tmp_path / f"{event_id}.mp4"
    thumbnail = tmp_path / f"{event_id}.jpg"
    with connect(tmp_path) as db:
        db.execute(
            "INSERT INTO events (id, clip, thumbnail, duration, review) VALUES (?, ?, ?, ?, ?)",
            (event_id, clip.name, thumbnail.name, 14.8, "false_alert"),
        )
    if has_clip:
        clip.write_bytes(b"clip")
    if has_thumbnail:
        thumbnail.write_bytes(b"thumbnail")

    assert remove_evidence_clip(tmp_path, event_id)
    assert not clip.exists() and not thumbnail.exists()
    archive = tmp_path / "_deleted_evidence"
    assert (archive / clip.name).exists() == has_clip
    assert (archive / thumbnail.name).exists() == has_thumbnail
    assert not load_dashboard_state(tmp_path)["events"]
    with connect(tmp_path) as db:
        assert db.execute("SELECT deleted_at FROM events").fetchone()[0]
        assert db.execute("SELECT code FROM alert_logs").fetchone()[0] == "CLIP_DELETED"
    assert not remove_evidence_clip(tmp_path, event_id)


def test_cannot_remove_recording_evidence(tmp_path):
    event_id = "b" * 32
    with connect(tmp_path) as db:
        db.execute("INSERT INTO events (id, clip) VALUES (?, ?)", (event_id, f"{event_id}.mp4"))
    assert not remove_evidence_clip(tmp_path, event_id)
