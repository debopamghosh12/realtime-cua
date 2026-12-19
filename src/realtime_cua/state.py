"""Shared state for the concurrent loops.

All objects here are asyncio objects: call their methods from the event loop
thread only. Code running in another thread hands values over with
``loop.call_soon_threadsafe``.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Generic, Protocol, TypeVar

Clock = Callable[[], float]


class _Notifier:
    """Wakes every current waiter on ``notify()``; later waiters wait for the next one."""

    def __init__(self) -> None:
        self._event = asyncio.Event()

    def notify(self) -> None:
        self._event.set()
        self._event = asyncio.Event()

    async def wait(self) -> None:
        await self._event.wait()


async def _wait_until(notifier: _Notifier, ready: Callable[[], Any], timeout: float | None) -> Any:
    """Return ``ready()`` once it is truthy, or None after ``timeout`` seconds."""
    try:
        async with asyncio.timeout(timeout):
            while True:
                value = ready()
                if value:
                    return value
                await notifier.wait()
    except TimeoutError:
        return None


# ---------- latest frame ----------

@dataclass(frozen=True)
class Frame:
    frame_id: int
    ts: float
    data: Any


class LatestFrame:
    """Single-slot buffer: a new frame overwrites the old one, nothing is ever queued."""

    def __init__(self, clock: Clock = time.perf_counter) -> None:
        self._clock = clock
        self._frame: Frame | None = None
        self._next_id = 1
        self._notifier = _Notifier()

    @property
    def latest(self) -> Frame | None:
        return self._frame

    def publish(self, data: Any, ts: float | None = None) -> Frame:
        frame = Frame(self._next_id, self._clock() if ts is None else ts, data)
        self._next_id += 1
        self._frame = frame
        self._notifier.notify()
        return frame

    async def wait_new(self, after_id: int, timeout: float | None = None) -> Frame | None:
        """Newest frame with ``frame_id > after_id``; None on timeout."""

        def newer() -> Frame | None:
            f = self._frame
            return f if f is not None and f.frame_id > after_id else None

        return await _wait_until(self._notifier, newer, timeout)


# ---------- intent ----------

@dataclass(frozen=True)
class Intent:
    version: int  # identity of the instruction: a bump means "drop work for the old one"
    text: str
    ts: float
    task_id: str | None = None
    revision: int = 0  # text refinements (partial transcripts) within one version
    final: bool = False  # True once the transcript for this instruction is final
    stable: bool = False  # text unlikely to change any more (stable partial, or final)
    done: bool = False  # the agent finished this instruction: never extend or re-run it


class IntentState:
    """Current instruction.

    ``set``/``clear`` start a new intent and bump the version. ``revise`` refines the
    text of the current intent (a growing partial transcript) without a bump.
    """

    def __init__(self, clock: Clock = time.perf_counter) -> None:
        self._clock = clock
        self._intent = Intent(0, "", clock())
        self._notifier = _Notifier()

    @property
    def current(self) -> Intent:
        return self._intent

    def set(self, text: str, ts: float | None = None, task_id: str | None = None, final: bool = False) -> Intent:
        self._intent = Intent(self._intent.version + 1, text, self._clock() if ts is None else ts, task_id, 0,
                              final, stable=final)
        self._notifier.notify()
        return self._intent

    def revise(self, text: str, ts: float | None = None, final: bool = False) -> Intent:
        """New text for the current intent; it stays stable only if the text did not change."""
        i = self._intent
        stable = final or (i.stable and text == i.text)
        self._intent = Intent(i.version, text, self._clock() if ts is None else ts, i.task_id, i.revision + 1,
                              final, stable, i.done)
        self._notifier.notify()
        return self._intent

    def mark_stable(self, version: int) -> Intent | None:
        """Flag the current intent's text as stable, so work can start before the final transcript.

        Returns None (and changes nothing) if ``version`` is no longer current.
        """
        i = self._intent
        if i.version != version:
            return None
        self._intent = Intent(i.version, i.text, i.ts, i.task_id, i.revision + 1, i.final, True, i.done)
        self._notifier.notify()
        return self._intent

    def complete(self, version: int) -> Intent | None:
        """Mark the current instruction done (the model called ``done``); None if ``version`` is stale."""
        i = self._intent
        if i.version != version:
            return None
        self._intent = Intent(i.version, i.text, i.ts, i.task_id, i.revision + 1, i.final, i.stable, True)
        self._notifier.notify()
        return self._intent

    def clear(self) -> Intent:
        return self.set("")

    async def wait_changed(self, since_version: int, timeout: float | None = None) -> Intent | None:
        """Current intent once its version is past ``since_version``; None on timeout."""

        def changed() -> Intent | None:
            i = self._intent
            return i if i.version > since_version else None

        return await _wait_until(self._notifier, changed, timeout)

    async def wait_update(self, since_version: int, since_revision: int, timeout: float | None = None) -> Intent | None:
        """Current intent once it is newer than (version, revision), revisions included; None on timeout."""

        def updated() -> Intent | None:
            i = self._intent
            return i if (i.version, i.revision) > (since_version, since_revision) else None

        return await _wait_until(self._notifier, updated, timeout)


# ---------- action queue ----------

class Tagged(Protocol):
    frame_id: int
    intent_version: int


T = TypeVar("T", bound=Tagged)


class QueueClosed(Exception):
    """Raised by ``ActionQueue.get`` once the queue is closed (e.g. by the kill switch)."""


class ActionQueue(Generic[T]):
    """FIFO of actions tagged with the frame and intent they were planned against.

    ``killed`` (e.g. ``lambda: kill_switch.killed``) is checked on every put/get, so
    no action comes out after Esc even before the loop has run the kill callbacks.
    """

    def __init__(self, killed: Callable[[], bool] | None = None) -> None:
        self._items: deque[T] = deque()
        self._killed = killed or (lambda: False)
        self._closed = False
        self._notifier = _Notifier()

    def __len__(self) -> int:
        return len(self._items)

    @property
    def closed(self) -> bool:
        if not self._closed and self._killed():
            self.close()
        return self._closed

    def put(self, item: T) -> bool:
        """Append ``item``; returns False (and drops it) if the queue is closed."""
        if not (hasattr(item, "frame_id") and hasattr(item, "intent_version")):
            raise TypeError("actions must have frame_id and intent_version")
        if self.closed:
            return False
        self._items.append(item)
        self._notifier.notify()
        return True

    async def get(self) -> T:
        while True:
            if self.closed:
                raise QueueClosed()
            if self._items:
                return self._items.popleft()
            await self._notifier.wait()

    def drop_older_than(self, intent_version: int) -> list[T]:
        """Remove and return queued actions whose ``intent_version`` is below the given one."""
        dropped = [a for a in self._items if a.intent_version < intent_version]
        self._items = deque(a for a in self._items if a.intent_version >= intent_version)
        return dropped

    def clear(self) -> list[T]:
        dropped = list(self._items)
        self._items.clear()
        return dropped

    def close(self) -> list[T]:
        """Drop everything, refuse new actions and wake waiting getters with ``QueueClosed``."""
        self._closed = True
        dropped = self.clear()
        self._notifier.notify()
        return dropped
