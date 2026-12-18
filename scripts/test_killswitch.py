"""Manual check for the global Esc kill switch.

Runs a counter loop and a fake action worker. Focus another window (Notepad,
Chrome, ...) and press Esc: both loops must stop at once and the queued fake
actions must be dropped.

    python scripts/test_killswitch.py [--backend auto|pynput|keyboard] [--timeout 120]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass

from realtime_cua.safety import KeyboardEscListener, KillSwitch, PynputEscListener
from realtime_cua.state import ActionQueue

BACKENDS = {
    "auto": None,
    "pynput": [PynputEscListener],
    "keyboard": [KeyboardEscListener],
}


@dataclass(frozen=True)
class FakeAction:
    n: int
    frame_id: int = 1
    intent_version: int = 1


async def counter() -> None:
    i = 0
    while True:
        print(f"counter {i}", flush=True)
        i += 1
        await asyncio.sleep(0.25)


async def worker(queue: ActionQueue) -> None:
    while True:
        action = await queue.get()
        print(f"  executing fake action {action.n} ({len(queue)} still queued)", flush=True)
        await asyncio.sleep(1.0)


async def main(backend: str, timeout: float) -> int:
    ks = KillSwitch(listeners=BACKENDS[backend])
    name = ks.arm(spare={asyncio.current_task()})
    queue: ActionQueue = ActionQueue(killed=lambda: ks.killed)
    killed_at: list[float] = []
    dropped: list[FakeAction] = []
    ks.on_kill(lambda: (killed_at.append(time.perf_counter()), dropped.extend(queue.close())))
    for n in range(100):
        queue.put(FakeAction(n))

    print(f"Esc hook backend: {name}")
    print(f"Focus Notepad or Chrome and press Esc (gives up after {timeout:.0f} s).\n", flush=True)
    tasks = [asyncio.create_task(counter()), asyncio.create_task(worker(queue))]
    try:
        _, pending = await asyncio.wait(tasks, timeout=timeout)
    finally:
        ks.disarm()

    if not ks.killed:
        for t in pending:
            t.cancel()
        print("\nFAIL: Esc was not detected before the timeout.")
        return 1
    stopped_ms = (time.perf_counter() - killed_at[0]) * 1000.0
    print(f"\nKILLED via {name}: all loops cancelled {stopped_ms:.1f} ms after Esc; "
          f"{len(dropped)} queued actions dropped.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.backend, args.timeout)))
