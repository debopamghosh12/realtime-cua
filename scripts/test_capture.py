"""Measure the observe loop on the real screen.

Runs the capture loop for a few seconds and prints the achieved FPS, how many
frames were captured, how many were skipped as unchanged and the average capture
time. Move a window around during the run so some frames count as changed, or
pass --demo-window to have a small window move across the screen by itself.

    python scripts/test_capture.py [--seconds 10] [--fps 30] [--backend auto|dxcam|mss] [--demo-window]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import subprocess
import sys

from realtime_cua.observe import DxcamBackend, MssBackend, ObserveConfig, ObserveLoop, open_capture
from realtime_cua.state import LatestFrame

BACKENDS = {"auto": None, "dxcam": [DxcamBackend], "mss": [MssBackend]}

DEMO_WINDOW = """
import sys, tkinter as tk
seconds = float(sys.argv[1])
root = tk.Tk(); root.title("capture demo"); root.attributes("-topmost", True)
tk.Label(root, text="moving demo window", font=("Segoe UI", 16), bg="#e33", fg="white").pack(fill="both", expand=True)
state = {"x": 0, "dx": 12}
def step():
    sw = root.winfo_screenwidth()
    state["x"] += state["dx"]
    if state["x"] < 0 or state["x"] > sw - 320: state["dx"] = -state["dx"]
    root.geometry(f"320x200+{state['x']}+300")
    root.after(30, step)
root.after(0, step); root.after(int(seconds * 1000), root.destroy); root.mainloop()
"""


async def main(seconds: float, fps: float, backend: str, demo_window: bool) -> int:
    slot = LatestFrame()
    factories = BACKENDS[backend]
    loop = ObserveLoop(slot, lambda: open_capture(factories), ObserveConfig(target_fps=fps))
    demo = None
    if demo_window:
        demo = subprocess.Popen([sys.executable, "-c", DEMO_WINDOW, str(seconds)])
    print(f"Capturing for {seconds:.0f} s at a target of {fps:.0f} FPS. Move a window around now...", flush=True)
    try:
        stats = await loop.run(duration=seconds)
    finally:
        if demo is not None:
            demo.wait(timeout=5)

    frame = slot.latest
    resolution = "n/a" if frame is None else "x".join(map(str, frame.data.image.shape[1::-1]))
    print()
    print(f"backend                     {loop.backend_name} ({resolution})")
    print(f"achieved FPS                {stats.achieved_fps:.1f}  (grab attempts per second)")
    print(f"frames captured             {stats.captured}")
    print(f"skipped as unchanged        {stats.skipped_unchanged}")
    print(f"published (changed)         {stats.published}")
    print(f"no new frame from backend   {stats.no_new_frame}  (the OS reported no screen update)")
    print(f"grab errors                 {stats.errors}")
    print(f"avg capture time            {stats.avg_capture_ms:.2f} ms  (grab only, per attempt)")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--demo-window", action="store_true", help="open a window that moves by itself during the run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(asyncio.run(main(args.seconds, args.fps, args.backend, args.demo_window)))
