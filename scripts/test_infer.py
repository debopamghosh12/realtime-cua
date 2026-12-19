"""Dry run of the infer loop: one screenshot, typed instructions, streamed actions printed, nothing executed.

For each instruction it prints every action the moment it is streamed (with the time
since the request and the screen pixel it maps to), the time to the first token and to
the first action, and the tokens used. Each instruction gets one model call on the same
screenshot, since nothing is executed. Press Esc to stop.

    python scripts/test_infer.py                                  # three sample instructions
    python scripts/test_infer.py "open the Start menu" "open Notepad"
    python scripts/test_infer.py --model gemini-3.5-flash-lite "open Settings"
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import sys
import time

import numpy as np

from realtime_cua.actions import describe
from realtime_cua.adapters.base import Usage
from realtime_cua.infer import InferConfig, InferEvent, InferLoop, encode_frame
from realtime_cua.state import ActionQueue, IntentState, LatestFrame
from realtime_cua.timing import StageTimer

SAMPLES = ["open the Start menu", "open Notepad and type hello", "open Settings"]


def say(line: str) -> None:
    print(line, flush=True)


def take_screenshot(model_width: int):
    from realtime_cua.observe import ObservedFrame, open_capture
    backend = open_capture()
    image = None
    for _ in range(100):  # dxcam returns None until the screen has a frame for it
        image = backend.grab()
        if image is not None:
            break
        time.sleep(0.02)
    if image is None:
        raise RuntimeError("could not capture the screen")
    return ObservedFrame(image=image, small=np.zeros((1, 1), np.uint8), model_width=model_width)


class Report:
    """Prints infer events for one instruction, with times relative to its request."""

    def __init__(self, out=say, clock=time.perf_counter) -> None:
        self.out, self.clock = out, clock
        self.t0: float | None = None
        self.first_token_ms: float | None = None
        self.first_action_ms: float | None = None
        self.actions = 0
        self.usage = Usage()
        self.finished = asyncio.Event()

    def ms(self, ts: float) -> float:
        return (ts - self.t0) * 1000 if self.t0 is not None else 0.0

    def __call__(self, e: InferEvent) -> None:
        if e.kind == "start":
            self.t0 = e.ts
            self.out(f"  [{0:6.0f} ms] request sent (frame {e.frame_id})")
        elif e.kind == "first_token":
            self.first_token_ms = self.ms(e.ts)
            self.out(f"  [{self.first_token_ms:6.0f} ms] first token")
        elif e.kind == "action":
            self.actions += 1
            if self.first_action_ms is None:
                self.first_action_ms = self.ms(e.ts)
            a = e.action
            where = f"  -> screen pixel {a.pixel}" if a.point is not None else ""
            self.out(f"  [{self.ms(e.ts):6.0f} ms] ACTION {describe(a)}{where}   (v{a.intent_version}, frame {a.frame_id})")
        elif e.kind == "usage":
            self.usage = self.usage + e.usage
        elif e.kind == "retry":
            self.out(f"  [{self.ms(e.ts):6.0f} ms] retry in {e.delay_s:.1f} s: {e.message}")
        elif e.kind in ("error", "gave_up"):
            self.out(f"  [{self.ms(e.ts):6.0f} ms] {e.kind.upper()}: {e.message}")
            self.finished.set()
        elif e.kind == "complete":
            self.out(f"  [{self.ms(e.ts):6.0f} ms] model called done: instruction complete")
        elif e.kind == "round_end":
            self.finished.set()

    def summary(self) -> str:
        first = f"{self.first_action_ms:.0f} ms" if self.first_action_ms is not None else "no action"
        token = f"{self.first_token_ms:.0f} ms" if self.first_token_ms is not None else "-"
        u = self.usage
        return (f"  time to first token {token}, to first action {first}; {self.actions} actions; "
                f"tokens: {u.input_tokens} in, {u.output_tokens} out, {u.thought_tokens} thinking, "
                f"{u.cached_tokens} cached")


async def run_instruction(text: str, frame_data, adapter, n: int = 1, out=say, killed=None,
                          timeout_s: float = 120.0) -> Report:
    """Run one instruction through a fresh infer loop (one model call); print actions, execute nothing."""
    intents, frames, timer = IntentState(), LatestFrame(), StageTimer()
    queue = ActionQueue(killed=killed)
    report = Report(out)
    loop = InferLoop(intents, frames, queue, adapter, timer, InferConfig(max_rounds=1),
                     killed=killed, on_event=report, encode=encode_frame)

    async def dry_run_executor():
        while True:
            action = await queue.get()
            loop.skipped(action)  # dry run: never performed

    frames.publish(frame_data)
    tasks = [asyncio.create_task(loop.run()), asyncio.create_task(dry_run_executor())]
    out(f'\n#{n} "{text}"')
    intents.set(text, task_id=f"cmd-{n}", final=True)
    try:
        async with asyncio.timeout(timeout_s):
            done_event = asyncio.ensure_future(report.finished.wait())
            await asyncio.wait({done_event, tasks[0]}, return_when=asyncio.FIRST_COMPLETED)
            done_event.cancel()
    except TimeoutError:
        out(f"  no result within {timeout_s:.0f} s")
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    out(report.summary())
    return report


async def main(args: argparse.Namespace) -> int:
    from realtime_cua.adapters.gemini import GeminiAdapter, GeminiSettings
    from realtime_cua.safety import KillSwitch

    settings = GeminiSettings.from_env()
    overrides = {k: v for k, v in (("model", args.model), ("thinking_level", args.thinking),
                                   ("first_chunk_timeout_s", args.first_chunk_timeout)) if v}
    if overrides:
        settings = dataclasses.replace(settings, **overrides, timeout_s=max(settings.timeout_s,
                                                                             overrides.get("first_chunk_timeout_s", 0) + 30))
    ks = KillSwitch()
    ks.arm(spare={asyncio.current_task()})
    try:
        frame = take_screenshot(args.width)
        jpeg, screen = encode_frame(frame)
        adapter = GeminiAdapter(settings)
        thinking = await adapter.resolve_thinking()
        say(f"Screenshot {screen[0]}x{screen[1]}, sent as {frame.model_image().shape[1]}x"
            f"{frame.model_image().shape[0]} JPEG ({len(jpeg) // 1024} KB). Model {settings.model}, "
            f"thinking {thinking}. Dry run: nothing is executed. Esc stops.")
        reports = []
        for n, text in enumerate(args.instructions or SAMPLES, start=1):
            if ks.killed:
                break
            reports.append(await run_instruction(text, frame, adapter, n, killed=lambda: ks.killed,
                                                 timeout_s=args.timeout))
    finally:
        ks.disarm()
    firsts = [r.first_action_ms for r in reports if r.first_action_ms is not None]
    total = sum((r.usage for r in reports), Usage())
    if firsts:
        say(f"\nFirst action: {min(firsts):.0f}-{max(firsts):.0f} ms over {len(firsts)} instructions; "
            f"tokens in total: {total.input_tokens} in, {total.output_tokens} out, {total.thought_tokens} thinking.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instructions", nargs="*", help=f"instructions (default: {SAMPLES})")
    parser.add_argument("--model", help="override GEMINI_MODEL (default gemini-3.8-flash)")
    parser.add_argument("--thinking", choices=["lowest", "off", "minimal", "low", "medium", "high"],
                        help="override GEMINI_THINKING_LEVEL (default lowest)")
    parser.add_argument("--width", type=int, default=1280, help="screenshot width sent to the model")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds to wait per instruction")
    parser.add_argument("--first-chunk-timeout", type=float,
                        help="seconds to wait for the model's first chunk before retrying (default 30)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        sys.exit(asyncio.run(main(parse_args())))
    except KeyboardInterrupt:
        sys.exit(0)
