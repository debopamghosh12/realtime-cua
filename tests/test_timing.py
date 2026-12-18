import csv
import threading

import pytest

from realtime_cua.timing import STAGES, StageTimer


def test_stage_names():
    assert STAGES == ("speech_start", "first_partial", "stable_partial", "speech_end", "capture", "stt",
                      "infer_start", "first_token", "action_ready", "executed")


def test_mark_uses_clock_and_records_task():
    t = StageTimer(clock=iter([1.0, 1.25]).__next__)
    t.mark("t1", "capture")
    t.mark("t1", "stt")
    assert [(r.task_id, r.stage, r.ts) for r in t.records()] == [("t1", "capture", 1.0), ("t1", "stt", 1.25)]


def test_mark_accepts_explicit_ts():
    t = StageTimer()
    assert t.mark("t1", "stt", ts=3.5).ts == 3.5


def test_unknown_stage_rejected():
    with pytest.raises(ValueError, match="unknown stage"):
        StageTimer().mark("t1", "warp_drive")


def test_first_and_all_for_repeated_stage():
    t = StageTimer()
    t.mark("t1", "executed", ts=2.0)
    t.mark("t1", "executed", ts=3.0)
    t.mark("t2", "executed", ts=1.0)
    assert t.first("t1", "executed").ts == 2.0
    assert [r.ts for r in t.all("t1", "executed")] == [2.0, 3.0]
    assert t.first("t1", "stt") is None


def test_elapsed_ms_between_first_marks():
    t = StageTimer()
    t.mark("t1", "speech_end", ts=10.0)
    t.mark("t1", "executed", ts=10.42)
    assert t.elapsed_ms("t1", "speech_end", "executed") == pytest.approx(420.0)
    assert t.elapsed_ms("t1", "speech_end", "first_token") is None


def test_marks_from_threads_are_all_kept():
    t = StageTimer()
    threads = [threading.Thread(target=lambda: [t.mark("t1", "capture") for _ in range(200)]) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(t.records()) == 800


def test_to_csv_columns_and_relative_ms(tmp_path):
    t = StageTimer()
    t.mark("t1", "speech_end", ts=100.0)
    t.mark("t1", "executed", ts=100.5)
    t.mark("t2", "capture", ts=200.0)
    path = t.to_csv(tmp_path / "out" / "timings.csv")
    rows = list(csv.DictReader(path.open(newline="")))
    assert list(rows[0].keys()) == ["task_id", "stage", "seq", "ts", "rel_ms"]
    assert [(r["task_id"], r["stage"], r["seq"]) for r in rows] == [
        ("t1", "speech_end", "0"), ("t1", "executed", "0"), ("t2", "capture", "0")]
    assert float(rows[1]["rel_ms"]) == pytest.approx(500.0)
    assert float(rows[2]["rel_ms"]) == 0.0


def test_to_csv_seq_counts_repeats(tmp_path):
    t = StageTimer()
    for ts in (1.0, 2.0, 3.0):
        t.mark("t1", "executed", ts=ts)
    rows = list(csv.DictReader(t.to_csv(tmp_path / "t.csv").open(newline="")))
    assert [r["seq"] for r in rows] == ["0", "1", "2"]


def test_to_csv_is_utf8(tmp_path):
    t = StageTimer()
    t.mark("任务-ü", "capture", ts=1.0)
    path = t.to_csv(tmp_path / "t.csv")
    assert "任务-ü" in path.read_bytes().decode("utf-8")
