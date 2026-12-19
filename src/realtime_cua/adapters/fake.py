"""Scripted adapter for tests and dry runs without a model."""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from realtime_cua.actions import ActionError, parse_action
from realtime_cua.adapters.base import FirstChunk, StreamItem, Usage

Step = tuple[str, dict] | float | BaseException


class FakeAdapter:
    """One script entry per request.

    An entry is either an exception (raised at once) or a list of steps: a
    ``(name, args)`` tuple is yielded as an action, a float sleeps that many seconds,
    an exception is raised mid-stream. Every request ends with ``Usage(100, 20)``.
    ``calls`` records each request's turn text. Past the end of the script, requests
    return no actions.
    """

    def __init__(self, script: list[list[Step] | BaseException]) -> None:
        self.script = list(script)
        self.calls: list[str] = []

    async def stream_actions(self, jpeg: bytes, turn_text: str, frame_id: int, intent_version: int,
                             screen_wh: tuple[int, int]) -> AsyncIterator[StreamItem]:
        index = len(self.calls)
        self.calls.append(turn_text)
        entry = self.script[index] if index < len(self.script) else []
        if isinstance(entry, BaseException):
            raise entry
        yield FirstChunk(time.perf_counter())
        for step in entry:
            if isinstance(step, BaseException):
                raise step
            if isinstance(step, (int, float)):
                await asyncio.sleep(step)
                continue
            name, args = step
            try:
                yield parse_action(name, args, frame_id, intent_version, screen_wh=screen_wh)
            except ActionError:
                continue
        yield Usage(100, 20, 0)
