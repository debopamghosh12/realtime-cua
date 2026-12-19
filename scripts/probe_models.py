"""Compare Gemini Flash models for latency and first-action correctness on one screenshot.

Lists the Flash and Flash-Lite models this key can use, then sends each model the same
three instructions several times with the same screenshot, straight to the adapter
(nothing is executed). Reports median and p90 time to first action, errors
(429/503/timeouts) and whether the first actions are the expected ones:

    open the Start menu           -> hotkey(win)
    open Notepad and type hello   -> hotkey(win) or hotkey(win+r), then type_text("notepad")
    open Settings                 -> hotkey(win+i)

"full plan" also needs the rest of the sequence in the same response (enter and "hello"
for Notepad). Configurations:

    before   prompt v1, thinking "low", 1280x720
    after    prompt v2, lowest thinking the model accepts, 1280x720
    sizes    prompt v2, lowest thinking, 960x540 and 768x432
    noplan   prompt v2, thinking minimal, 960x540, single actions only
    plan     prompt v3, thinking minimal, 960x540, with plan(steps=[...])

A plan is judged on its steps.

Rows go to results/model_probe.csv (appended), a table is printed per configuration.

    python scripts/probe_models.py                          # before, after and sizes, 5 reps
    python scripts/probe_models.py --configs after --reps 3 --models gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import io
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from realtime_cua.actions import Action, describe
from realtime_cua.adapters.base import AdapterError, FirstChunk, RateLimited
from realtime_cua.prompts import PROMPTS, build_turn_text

INSTRUCTIONS = ("open the Start menu", "open Notepad and type hello", "open Settings")
SIZES = {"1280": (1280, 720), "960": (960, 540), "768": (768, 432)}
CONFIGS = {  # name -> list of (label, prompt, thinking, width, use_plan)
    "before": [("before", "v1", "low", 1280, False)],
    "after": [("after", "v2", "lowest", 1280, False)],
    "sizes": [("after", "v2", "lowest", 960, False), ("after", "v2", "lowest", 768, False)],
    "noplan": [("noplan", "v2", "minimal", 960, False)],
    "plan": [("plan", "v3", "minimal", 960, True)],
}
ABANDON_AFTER = 3  # consecutive failures before a model is skipped for the rest of a configuration
EXCLUDE = ("image", "omni", "live", "tts", "audio", "embedding", "thinking-exp", "native")
FIELDS = ["label", "prompt", "model", "width", "height", "thinking", "instruction", "rep", "status",
          "first_action_ms", "first_token_ms", "correct", "full_plan", "n_actions", "actions", "error"]


# ---------- which models ----------

def pick_models(listed) -> list[str]:
    """Flash and Flash-Lite text models that can generate content (image, audio, live variants left out)."""
    names = set()
    for m in listed:
        name = m.name.removeprefix("models/")
        actions = getattr(m, "supported_actions", None) or []
        if "flash" in name and "generateContent" in actions and not any(x in name for x in EXCLUDE):
            names.add(name)
    return sorted(names)


# ---------- judging ----------

def _steps(actions: list[Action]) -> list[Action]:
    return [a for a in actions if a.name != "wait"]


def _is_hotkey(a: Action | None, *keys: str) -> bool:
    return a is not None and a.name == "hotkey" and [k.lower() for k in a.args["keys"]] == list(keys)


def _types(a: Action | None, word: str) -> bool:
    return a is not None and a.name == "type_text" and word in a.args["text"].lower()


def first_actions_correct(instruction: str, actions: list[Action]) -> bool:
    s = _steps(actions) + [None, None]
    if instruction == INSTRUCTIONS[0]:
        return _is_hotkey(s[0], "win")
    if instruction == INSTRUCTIONS[1]:  # Start menu search or the Run dialog
        return (_is_hotkey(s[0], "win") or _is_hotkey(s[0], "win", "r")) and _types(s[1], "notepad")
    if instruction == INSTRUCTIONS[2]:
        return _is_hotkey(s[0], "win", "i")
    raise ValueError(instruction)


def full_plan(instruction: str, actions: list[Action]) -> bool:
    if not first_actions_correct(instruction, actions):
        return False
    if instruction == INSTRUCTIONS[1]:
        rest = _steps(actions)[2:]
        enter = next((i for i, a in enumerate(rest) if _is_hotkey(a, "enter")), None)
        return enter is not None and any(_types(a, "hello") for a in rest[enter + 1:])
    return True


def classify(exc: BaseException) -> str:
    if isinstance(exc, RateLimited):
        return "429"
    if isinstance(exc, AdapterError):
        if exc.timeout:
            return "timeout"
        if exc.code is not None:
            return str(exc.code)
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    return "error"


# ---------- statistics ----------

def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def p90(values: list[float]) -> float | None:
    """Nearest-rank 90th percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)]


# ---------- running ----------

def encode_at(image: np.ndarray, width: int, quality: int = 70) -> bytes:
    """JPEG of the screenshot resized to ``width`` (aspect ratio kept)."""
    from PIL import Image
    h, w = image.shape[:2]
    pil = Image.fromarray(np.ascontiguousarray(image[..., :3])).resize((width, round(h * width / w)), Image.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


async def one_call(adapter, jpeg: bytes, screen_wh: tuple[int, int], instruction: str,
                   timeout_s: float) -> tuple[list[Action], float | None, float | None, list[str]]:
    """One request. Returns (actions with plans expanded, ms to first token, ms to first action, calls)."""
    actions: list[Action] = []
    calls: list[str] = []
    t0 = time.perf_counter()
    first_token = first_action = None
    async with asyncio.timeout(timeout_s):
        async for item in adapter.stream_actions(jpeg, build_turn_text(instruction, []), 1, 1, screen_wh):
            now = (time.perf_counter() - t0) * 1000
            if isinstance(item, FirstChunk) and first_token is None:
                first_token = now
            elif isinstance(item, Action):
                if first_action is None:
                    first_action = now
                if item.name == "plan":
                    actions.extend(item.args["steps"])
                    calls.append("plan[" + "; ".join(describe(a) for a in item.args["steps"]) + "]")
                else:
                    actions.append(item)
                    calls.append(describe(item))
    return actions, first_token, first_action, calls


async def run_model(model: str, adapter, jpeg: bytes, screen_wh: tuple[int, int], reps: int, label: str,
                    prompt: str, width: int, height: int, thinking: str, timeout_s: float = 60.0,
                    out=None, min_interval_s: float = 0.0) -> list[dict]:
    """Every instruction ``reps`` times on one model; a model failing 3 times in a row is skipped.

    Calls start at least ``min_interval_s`` apart (free-tier keys allow ~15 requests a
    minute per model); the spacing is not part of the measured times.
    """
    rows, failures_in_a_row = [], 0
    last_start: float | None = None
    for rep in range(1, reps + 1):
        for instruction in INSTRUCTIONS:
            row = dict(label=label, prompt=prompt, model=model, width=width, height=height, thinking=thinking,
                       instruction=instruction, rep=rep, status="ok", first_action_ms=None, first_token_ms=None,
                       correct=False, full_plan=False, n_actions=0, actions="", error="")
            if failures_in_a_row >= ABANDON_AFTER:
                row.update(status="skipped", error=f"{ABANDON_AFTER} failures in a row")
                rows.append(row)
                continue
            if last_start is not None:
                await asyncio.sleep(max(0.0, last_start + min_interval_s - time.perf_counter()))
            last_start = time.perf_counter()
            try:
                actions, first_token, first_action, calls = await one_call(adapter, jpeg, screen_wh, instruction,
                                                                           timeout_s)
            except Exception as exc:  # recorded, never fatal
                failures_in_a_row += 1
                row.update(status=classify(exc), error=str(exc)[:200])
            else:
                failures_in_a_row = 0
                row.update(first_token_ms=first_token, first_action_ms=first_action,
                           correct=first_actions_correct(instruction, actions),
                           full_plan=full_plan(instruction, actions), n_actions=len(actions),
                           actions="; ".join(calls))
            rows.append(row)
            if out:
                ms = f"{row['first_action_ms']:.0f} ms" if row["first_action_ms"] is not None else row["status"]
                out(f"  {model:<28} {width}  #{rep} {instruction:<28} {ms:>9}  "
                    f"{'ok ' if row['correct'] else 'BAD'}  {row['actions'] or row['error'][:60]}")
    return rows


# ---------- reporting ----------

def summarize(rows: list[dict]) -> list[dict]:
    keys = ("label", "prompt", "model", "width", "height", "thinking")
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        times = [r["first_action_ms"] for r in rs if r["status"] == "ok" and r["first_action_ms"] is not None]
        errors = Counter(r["status"] for r in rs if r["status"] != "ok")
        out.append(dict(zip(keys, key), runs=len(rs), ok=sum(r["status"] == "ok" for r in rs),
                        median_ms=median(times), p90_ms=p90(times),
                        errors=" ".join(f"{k}:{v}" for k, v in sorted(errors.items())) or "-",
                        correct=f"{sum(bool(r['correct']) for r in rs)}/{len(rs)}",
                        full_plan=f"{sum(bool(r['full_plan']) for r in rs)}/{len(rs)}"))
    return out


def format_table(summaries: list[dict]) -> str:
    def ms(v):
        return f"{v:,.0f}" if v is not None else "-"
    head = f"{'model':<28} {'size':>8} {'thinking':>8} {'median':>8} {'p90':>8} {'ok':>5} {'errors':<22} {'correct':>7} {'full':>5}"
    lines = [head, "-" * len(head)]
    for s in sorted(summaries, key=lambda s: (s["median_ms"] is None, s["median_ms"] or 0)):
        lines.append(f"{s['model']:<28} {s['width']}x{s['height']:<4} {s['thinking']:>8} {ms(s['median_ms']):>8} "
                     f"{ms(s['p90_ms']):>8} {s['ok']:>2}/{s['runs']:<2} {s['errors']:<22} {s['correct']:>7} "
                     f"{s['full_plan']:>5}")
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path, append: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not (append and path.exists())
    with path.open("w" if new else "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.1f}" if isinstance(r.get(k), float) else r.get(k)) for k in FIELDS})
    return path


# ---------- main ----------

def say(line: str) -> None:
    print(line, flush=True)


async def main(args: argparse.Namespace) -> int:
    from realtime_cua.adapters.gemini import GeminiAdapter, GeminiSettings

    base = GeminiSettings.from_env()
    if args.screenshot:
        from PIL import Image
        image = np.asarray(Image.open(args.screenshot).convert("RGB"))
    else:
        sys.path.insert(0, str(Path(__file__).parent))
        from test_infer import take_screenshot
        image = take_screenshot(1280).image
    screen_wh = (image.shape[1], image.shape[0])
    client = GeminiAdapter(dataclasses.replace(base, thinking_level="low")).client  # one client for every adapter
    # list with the client that stays alive: the pager fetches later pages lazily
    models = args.models or pick_models(list(client.models.list()))
    say(f"Models: {', '.join(models)}")
    say(f"Screen {screen_wh[0]}x{screen_wh[1]}; {args.reps} reps x {len(INSTRUCTIONS)} instructions per model "
        f"and configuration; per-call limit {args.timeout:.0f} s. Nothing is executed.")
    out = Path(args.out)
    first_write = not args.append
    limit = asyncio.Semaphore(args.parallel)
    tables = []
    for config in args.configs:
        for label, prompt, thinking, width, use_plan in CONFIGS[config]:
            w, h = SIZES[str(width)]
            jpeg = encode_at(image, w)
            say(f"\n=== {label}: prompt {prompt}, thinking {thinking}, {w}x{h} ({len(jpeg) // 1024} KB), "
                f"plan() {'on' if use_plan else 'off'} ===")

            async def probe(model: str) -> list[dict]:
                async with limit:
                    settings = dataclasses.replace(base, model=model, system_prompt=PROMPTS[prompt], use_plan=use_plan,
                                                   thinking_level=thinking, first_chunk_timeout_s=args.timeout,
                                                   timeout_s=args.timeout + 10)
                    adapter = GeminiAdapter(settings, client=client)
                    used = await adapter.resolve_thinking()
                    if used != thinking:
                        await asyncio.sleep(args.min_interval)  # the thinking check was a request too
                    return await run_model(model, adapter, jpeg, screen_wh, args.reps, label, prompt, w, h, used,
                                           timeout_s=args.timeout, out=say, min_interval_s=args.min_interval)

            results = await asyncio.gather(*(probe(m) for m in models))
            rows = [r for rs in results for r in rs]
            write_csv(rows, out, append=not first_write)
            first_write = False
            table = f"{label}: prompt {prompt}, {w}x{h}\n" + format_table(summarize(rows))
            tables.append(table)
            say("\n" + table)
    say("\n\n" + "\n\n".join(tables))
    say(f"\nRows written to {out}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", help="models to probe (default: every Flash/Flash-Lite model listed)")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=["noplan", "plan"])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds per call before it counts as a timeout")
    parser.add_argument("--parallel", type=int, default=4, help="models probed at the same time")
    parser.add_argument("--min-interval", type=float, default=6.0,
                        help="seconds between calls to one model (free tier: 15 requests/minute; default 6)")
    parser.add_argument("--screenshot", help="use this image instead of capturing the screen")
    parser.add_argument("--out", default="results/model_probe.csv")
    parser.add_argument("--append", action="store_true", help="append to the CSV instead of starting it fresh")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(parse_args())))
    except KeyboardInterrupt:
        sys.exit(1)
