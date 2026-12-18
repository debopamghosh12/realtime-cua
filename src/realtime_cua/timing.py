"""Per-task stage timestamps, exported to CSV for the benchmark."""

from __future__ import annotations

import csv
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# stt = final transcript ready
STAGES = ("speech_start", "first_partial", "stable_partial", "speech_end", "capture", "stt",
          "infer_start", "first_token", "action_ready", "executed")

CSV_COLUMNS = ["task_id", "stage", "seq", "ts", "rel_ms"]


@dataclass(frozen=True)
class StageRecord:
    task_id: str
    stage: str
    ts: float


class StageTimer:
    """Thread-safe log of (task_id, stage, timestamp). A stage may be marked more than once."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter, stages: tuple[str, ...] = STAGES) -> None:
        self._clock = clock
        self._stages = frozenset(stages)
        self._records: list[StageRecord] = []
        self._lock = threading.Lock()

    def mark(self, task_id: str, stage: str, ts: float | None = None) -> StageRecord:
        if stage not in self._stages:
            raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(self._stages)}")
        record = StageRecord(task_id, stage, self._clock() if ts is None else ts)
        with self._lock:
            self._records.append(record)
        return record

    def records(self) -> list[StageRecord]:
        with self._lock:
            return list(self._records)

    def all(self, task_id: str, stage: str) -> list[StageRecord]:
        return [r for r in self.records() if r.task_id == task_id and r.stage == stage]

    def first(self, task_id: str, stage: str) -> StageRecord | None:
        matches = self.all(task_id, stage)
        return min(matches, key=lambda r: r.ts) if matches else None

    def elapsed_ms(self, task_id: str, start: str, end: str) -> float | None:
        """Milliseconds from the first ``start`` mark to the first ``end`` mark, or None if either is missing."""
        a, b = self.first(task_id, start), self.first(task_id, end)
        return None if a is None or b is None else (b.ts - a.ts) * 1000.0

    def to_csv(self, path: str | Path) -> Path:
        """One row per mark; ``seq`` numbers repeats of a stage, ``rel_ms`` is relative to the task's first mark."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        records = self.records()
        task_start: dict[str, float] = {}
        for r in records:
            task_start[r.task_id] = min(r.ts, task_start.get(r.task_id, r.ts))
        seq: Counter[tuple[str, str]] = Counter()
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for r in records:
                key = (r.task_id, r.stage)
                writer.writerow([r.task_id, r.stage, seq[key], f"{r.ts:.6f}", f"{(r.ts - task_start[r.task_id]) * 1000.0:.3f}"])
                seq[key] += 1
        return path
