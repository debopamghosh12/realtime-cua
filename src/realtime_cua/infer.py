"""Infer loop: turn the current instruction plus the latest screenshot into queued actions.

The model is only called when something changed:

* the instruction became stable (stable partial) or final, or its text changed;
* or, while an instruction is active and the model did not say ``done``, after the
  queued actions have drained and the screen changed (or ``settle_timeout_s`` passed).

Each function call is pushed to the ``ActionQueue`` the moment it is complete, tagged
with the frame it was planned on and the instruction's version. A new instruction
version cancels the in-flight stream at once and drops queued actions of older
versions. When the model calls ``done`` the instruction is marked complete in
``IntentState`` and never sent again; the next request carries only the pending
instruction, the actions already performed for it, and a short list of finished ones.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from realtime_cua.actions import PLAN, Action, BlindGuard, describe
from realtime_cua.adapters.base import AdapterError, FirstChunk, ModelAdapter, RateLimited, Usage
from realtime_cua.prompts import build_turn_text
from realtime_cua.state import ActionQueue, Frame, Intent, IntentState, LatestFrame
from realtime_cua.stt import normalize
from realtime_cua.timing import StageTimer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferConfig:
    max_actions_per_task: int = 30
    max_rounds: int = 8  # model calls per instruction
    settle_timeout_s: float = 1.5  # after the queue drains, wait this long for a screen change
    retries: int = 3  # retryable failures per round before giving up
    backoff_s: float = 1.0  # first retry delay, doubled each time
    backoff_max_s: float = 16.0
    poll_s: float = 0.02  # how often to check that the queued actions have been carried out
    drain_timeout_s: float = 30.0  # give up waiting for the executor after this long
    jpeg_quality: int = 70
    completed_len: int = 3


@dataclass(frozen=True)
class InferEvent:
    kind: str  # start | first_token | action | deferred | usage | complete | cancelled | dropped | retry | error | gave_up | round_end
    version: int
    ts: float
    task_id: str | None = None
    round: int = 0
    frame_id: int | None = None
    action: Action | None = None
    usage: Usage | None = None
    count: int = 0
    delay_s: float = 0.0
    message: str = ""


def encode_frame(data: Any, quality: int = 70) -> tuple[bytes, tuple[int, int]]:
    """Frame data -> (JPEG of the model-sized image, full screen size in pixels).

    Accepts an ``ObservedFrame`` (sends ``model_image()``, the downscaled copy) or an
    RGB array (sent as is).
    """
    from PIL import Image
    if hasattr(data, "model_image"):
        full = data.image
        image = data.model_image()
    else:
        full = image = np.asarray(data)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image[..., :3])).save(buf, "JPEG", quality=quality)
    return buf.getvalue(), (full.shape[1], full.shape[0])


def _ready(intent: Intent) -> bool:
    return bool(intent.text.strip()) and (intent.stable or intent.final) and not intent.done


class InferLoop:
    def __init__(self, intents: IntentState, frames: LatestFrame, queue: ActionQueue, adapter: ModelAdapter,
                 timer: StageTimer, config: InferConfig = InferConfig(), killed: Callable[[], bool] | None = None,
                 on_event: Callable[[InferEvent], None] | None = None,
                 encode: Callable[[Any], tuple[bytes, tuple[int, int]]] | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.intents, self.frames, self.queue, self.adapter, self.timer = intents, frames, queue, adapter, timer
        self.config = config
        self._killed = killed or (lambda: False)
        self._on_event = on_event or (lambda e: None)
        self._encode = encode or (lambda data: encode_frame(data, config.jpeg_quality))
        self._clock = clock
        self.status = "idle"  # idle | thinking | waiting | error
        self.history: list[str] = []  # actions executed for the current instruction
        self.completed: list[str] = []  # finished instructions, oldest first
        self.tokens = Usage()
        self._work: asyncio.Task | None = None
        self._work_key: tuple[int, str] | None = None
        self._version = 0
        self._unfinished = 0  # actions of this version pushed but not yet executed or skipped

    # ----- called by the executor -----

    def executed(self, action: Action) -> None:
        """Record an action that was actually performed (it goes into the next request's history)."""
        if action.intent_version != self._version:
            return
        self._unfinished = max(0, self._unfinished - 1)
        if action.name != "done":
            self.history.append(describe(action))

    def skipped(self, action: Action) -> None:
        """The executor dropped an action without performing it (stale, invalid target, dry run)."""
        if action.intent_version == self._version:
            self._unfinished = max(0, self._unfinished - 1)

    # ----- main loop -----

    async def run(self) -> None:
        seen = (-1, -1)
        try:
            while not self._killed():
                intent = self.intents.current
                if (intent.version, intent.revision) != seen:
                    seen = (intent.version, intent.revision)
                    self._on_intent(intent)
                waits = {asyncio.ensure_future(self.intents.wait_update(*seen, timeout=0.1))}
                if self._work is not None and not self._work.done():
                    waits.add(self._work)
                done, pending = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    if t is not self._work:
                        t.cancel()
        finally:
            await self._stop_work("stopped")

    def _on_intent(self, intent: Intent) -> None:
        key = (intent.version, normalize(intent.text))
        if intent.version != self._version:
            self._cancel_work(intent, f"new instruction v{intent.version}")
            dropped = self.queue.drop_older_than(intent.version)
            if dropped:
                self._emit("dropped", self._version, count=len(dropped))
            self._version = intent.version
            self.history = []
            self._unfinished = 0
        elif self._work_key is not None and key != self._work_key and not intent.done:
            # same instruction, different words (a corrected transcript): its plan is stale
            self._cancel_work(intent, "instruction text changed")
            dropped = self.queue.drop_older_than(intent.version + 1)
            self._unfinished = max(0, self._unfinished - len(dropped))
            if dropped:
                self._emit("dropped", intent.version, count=len(dropped))
        if _ready(intent) and key != self._work_key:
            self._work_key = key
            self._work = asyncio.create_task(self._task(intent), name=f"infer-v{intent.version}")

    def _cancel_work(self, intent: Intent, reason: str) -> None:
        if self._work is not None and not self._work.done():
            self._work.cancel()
            self._emit("cancelled", self._version, message=reason)
        self._work, self._work_key = None, None
        self.status = "idle"

    async def _stop_work(self, reason: str) -> None:
        if self._work is not None and not self._work.done():
            self._work.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._work

    # ----- one instruction -----

    async def _task(self, intent: Intent) -> None:
        cfg = self.config
        task_id = intent.task_id or f"intent-{intent.version}"
        pushed = 0
        try:
            for round_no in range(1, cfg.max_rounds + 1):
                frame = await self._frame()
                outcome, n = await self._round(intent, task_id, round_no, frame, cfg.max_actions_per_task - pushed)
                pushed += n
                # the stream is closed and its usage counted, whatever the outcome
                self._emit("round_end", intent.version, task_id=task_id, round=round_no, frame_id=frame.frame_id,
                           count=n, message=outcome)
                if outcome in ("done", "failed"):
                    return
                if pushed >= cfg.max_actions_per_task:
                    self._give_up(intent, f"reached {cfg.max_actions_per_task} actions")
                    return
                self.status = "waiting"
                await self._settle(frame)
            self._give_up(intent, f"no done after {cfg.max_rounds} model calls")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # never let one instruction take the loop down
            log.exception("infer failed for %r", intent.text)
            self.status = "error"
            self._emit("error", intent.version, task_id=task_id, message=f"{type(exc).__name__}: {exc}")

    async def _frame(self) -> Frame:
        frame = self.frames.latest
        while frame is None:
            frame = await self.frames.wait_new(0, timeout=1.0)
        return frame

    async def _settle(self, sent: Frame) -> None:
        """Wait until the queued actions were carried out, then for the screen to change (or a timeout)."""
        deadline = self._clock() + self.config.drain_timeout_s
        while (self._unfinished > 0 or len(self.queue) > 0) and self._clock() < deadline:
            await asyncio.sleep(self.config.poll_s)
        await self.frames.wait_new(sent.frame_id, timeout=self.config.settle_timeout_s)

    async def _round(self, intent: Intent, task_id: str, round_no: int, frame: Frame,
                     budget: int) -> tuple[str, int]:
        """One model call (with retries). Returns ("done" | "more" | "failed", actions pushed)."""
        cfg = self.config
        jpeg, screen = self._encode(frame.data)
        attempt = 0
        while True:
            turn = build_turn_text(intent.text, self.history, self.completed[-cfg.completed_len:])
            self.status = "thinking"
            self.timer.mark(task_id, "infer_start")
            self._emit("start", intent.version, task_id=task_id, round=round_no, frame_id=frame.frame_id)
            pushed, finished, capped = 0, False, False
            guard = BlindGuard()  # pointer steps after a screen change wait for a fresh frame
            try:
                async for item in self.adapter.stream_actions(jpeg, turn, frame.frame_id, intent.version, screen):
                    if isinstance(item, FirstChunk):
                        self.timer.mark(task_id, "first_token")
                        self._emit("first_token", intent.version, task_id=task_id, round=round_no)
                    elif isinstance(item, Usage):
                        self.tokens = self.tokens + item
                        self._emit("usage", intent.version, task_id=task_id, round=round_no, usage=item)
                    elif isinstance(item, Action):
                        # a plan is expanded here: each step is queued at once, like a single call
                        for step in item.args["steps"] if item.name == PLAN else (item,):
                            if finished or not guard.allow(step):
                                continue  # after done only usage is read; deferred steps are counted
                            if pushed >= budget:
                                capped = True  # action limit: stop reading this stream
                                break
                            if not self.queue.put(step):
                                return "failed", pushed  # queue closed (kill switch)
                            pushed += 1
                            self._unfinished += 1
                            self.timer.mark(task_id, "action_ready")
                            self._emit("action", intent.version, task_id=task_id, round=round_no,
                                       frame_id=frame.frame_id, action=step)
                            if step.name == "done":
                                self._complete(intent, task_id)  # at once; the rest is just usage
                                finished = True
                        if capped:
                            break
            except AdapterError as exc:
                self._report_deferred(guard, intent, task_id, round_no, frame)
                if finished:
                    return "done", pushed
                if pushed:  # some actions are already queued: never send them twice
                    log.warning("stream failed after %d actions (%s); continuing next round", pushed, exc)
                    return "more", pushed
                attempt += 1
                if not exc.retryable or attempt > cfg.retries:
                    self.status = "error"
                    self._emit("error", intent.version, task_id=task_id, round=round_no, message=str(exc))
                    log.error("giving up on %r: %s", intent.text, exc)
                    return "failed", 0
                delay = min(cfg.backoff_max_s, cfg.backoff_s * 2 ** (attempt - 1))
                if isinstance(exc, RateLimited) and exc.retry_after:
                    delay = max(delay, exc.retry_after)
                self.status = "waiting"
                self._emit("retry", intent.version, task_id=task_id, round=round_no, delay_s=delay, message=str(exc))
                log.warning("model call failed (%s); retry %d/%d in %.1f s", exc, attempt, cfg.retries, delay)
                await asyncio.sleep(delay)
                continue
            self._report_deferred(guard, intent, task_id, round_no, frame)
            return ("done" if finished else "more"), pushed

    def _report_deferred(self, guard: BlindGuard, intent: Intent, task_id: str, round_no: int,
                         frame: Frame) -> None:
        if not guard.deferred:
            return
        steps = ", ".join(describe(a) for a in guard.deferred)
        log.info("deferred to fresh frame: %d steps planned on frame %d after a screen change (%s)",
                 len(guard.deferred), frame.frame_id, steps)
        self._emit("deferred", intent.version, task_id=task_id, round=round_no, frame_id=frame.frame_id,
                   count=len(guard.deferred), message=steps)

    def _complete(self, intent: Intent, task_id: str) -> None:
        self.intents.complete(intent.version)
        self.completed.append(intent.text.strip())
        self.status = "idle"
        self._emit("complete", intent.version, task_id=task_id)

    def _give_up(self, intent: Intent, why: str) -> None:
        log.warning("stopped working on %r: %s", intent.text, why)
        self.status = "idle"
        self._emit("gave_up", intent.version, message=why)

    def _emit(self, kind: str, version: int, **fields) -> None:
        self._on_event(InferEvent(kind, version, self._clock(), **fields))
