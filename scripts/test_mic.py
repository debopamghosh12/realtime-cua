"""Try the listen loop: speak and watch partial and final transcripts.

Prints every partial and final transcript with a timestamp, the intent version
(and revision) it produced, and for finals the delay from the end of speech to
the final transcript. Press Esc (or Ctrl+C) to stop.

    python scripts/test_mic.py                    # default microphone
    python scripts/test_mic.py --list-devices
    python scripts/test_mic.py --device "Microphone Array" --model small.en
    python scripts/test_mic.py --wav command.wav  # replay a 16-bit WAV in real time
    python scripts/test_mic.py --text "open notepad"   # text injection, no mic
    python scripts/test_mic.py --silence-ms 400 --stable-ms 300 --vocab "Notepad, Paint"
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

from realtime_cua.appnames import DEFAULT_THRESHOLD, AppNameCorrector
from realtime_cua.audio import ArraySource, MicSource, list_input_devices, load_wav, resolve_device
from realtime_cua.listen import ListenConfig, ListenLoop, TranscriptEvent
from realtime_cua.safety import KillSwitch
from realtime_cua.state import IntentState
from realtime_cua.stt import DEFAULT_VOCABULARY, HINT_MODES, WhisperTranscriber
from realtime_cua.timing import StageTimer

T0 = time.perf_counter()


def stamp(ts: float) -> str:
    return f"[{ts - T0:7.3f}s]"


def instruction(e: TranscriptEvent) -> str:
    """Show the instruction when it is more than this transcript (an extended or corrected command)."""
    return f"  -> instruction: {e.intent_text!r}" if e.intent_text and e.intent_text != e.text else ""


def say(line: str) -> None:
    print(line, flush=True)


class EventPrinter:
    """Formats listen events; remembers each utterance's stable time to show its lead over the final."""

    def __init__(self, silence_end_ms: int, stats=None) -> None:
        self.silence_end_ms = silence_end_ms
        self.stats = stats  # TranscriptionStats of the real model, if any
        self._stable_at: dict[str | None, float] = {}

    def format(self, e: TranscriptEvent) -> str | None:
        line = self._format(e)
        if line is not None and e.raw_text and e.raw_text != e.text:
            line += f"\n           corrected {e.raw_text!r} -> {e.text!r}"
        return line

    def _format(self, e: TranscriptEvent) -> str | None:
        version = f"v{e.version}.{e.revision}"
        if e.kind == "speech_start":
            return f"{stamp(e.ts)} speech started ({e.task_id})"
        if e.kind == "speech_end":
            return f"{stamp(e.ts)} speech ended"
        if e.kind == "discarded":
            return f"{stamp(e.ts)} (noise ignored)"
        if e.kind == "partial":
            return f"{stamp(e.ts)}   partial {version:<6} {e.decision:<6} {e.text!r}{instruction(e)}"
        if e.kind == "stable":
            self._stable_at[e.task_id] = e.ts
            after = (e.ts - e.speech_ts) * 1000 if e.speech_ts is not None else 0.0
            return (f"{stamp(e.ts)}   STABLE  {version:<6}        {e.intent_text!r}  "
                    f"({after:.0f} ms after speech stopped; inference may start now)")
        if e.kind in ("final", "injected"):
            line = f"{stamp(e.ts)} FINAL   {version:<6} {e.decision:<6} {e.text!r}{instruction(e)}"
            if e.delay_ms is not None:
                stt_ms = max(0.0, e.delay_ms - self.silence_end_ms)
                line += (f"\n           end of speech -> final: {e.delay_ms:.0f} ms "
                         f"({self.silence_end_ms} ms silence to detect the end + {stt_ms:.0f} ms more for the transcript)")
                stable = self._stable_at.pop(e.task_id, None)
                line += (f"\n           stable came {(e.ts - stable) * 1000:.0f} ms before this final"
                         if stable is not None else "\n           no stable partial before this final")
                if self.stats is not None and self.stats.last is not None:
                    audio_s, taken = self.stats.last
                    line += f"\n           last whisper call: {taken * 1000:.0f} ms for {audio_s:.2f} s of audio"
            return line
        return None


def summary(model: str, stats) -> str:
    if not stats.calls:
        return f"{model}: no transcriptions."
    return (f"{model}: {stats.calls} calls, {stats.audio_s:.1f} s of audio, "
            f"{stats.ms_per_call:.0f} ms per call, {stats.ms_per_audio_s:.0f} ms per second of audio")


def vocabulary(args: argparse.Namespace) -> tuple[str, ...]:
    if args.vocab is None:
        return DEFAULT_VOCABULARY
    return tuple(w.strip() for w in args.vocab.split(",") if w.strip())


async def run_session(args: argparse.Namespace, stt, source, out=say, killed=None, clock=time.perf_counter
                      ) -> IntentState:
    """Run one listen session and print its events; ``stt``/``source`` may be fakes."""
    config = ListenConfig(silence_end_ms=args.silence_ms, stable_ms=args.stable_ms, merge_ms=args.merge_ms)
    intents, timer = IntentState(), StageTimer()
    printer = EventPrinter(config.silence_end_ms, getattr(stt, "stats", None))

    def on_event(e: TranscriptEvent) -> None:
        line = printer.format(e)
        if line:
            out(line)

    if args.text:
        ListenLoop(intents, timer, on_event=on_event, clock=clock).inject(args.text)
        return intents
    loop = ListenLoop(intents, timer, stt, source, config, killed=killed or (lambda: False), on_event=on_event,
                      clock=clock, corrector=AppNameCorrector(threshold=args.app_threshold))
    try:
        await asyncio.wait_for(loop.run(), timeout=args.seconds)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    return intents


async def main(args: argparse.Namespace) -> int:
    if args.text:
        await run_session(args, None, None)
        return 0
    config = ListenConfig()
    ks = KillSwitch()
    ks.arm(spare={asyncio.current_task()})
    say(f"Loading faster-whisper {args.model} (CPU, int8, vocabulary hint: {args.hint}) and warming up...")
    t = time.perf_counter()
    stt = WhisperTranscriber(args.model, vocabulary=vocabulary(args), hint=args.hint)  # warms up
    say(f"Model ready in {time.perf_counter() - t:.1f} s.")

    if args.wav:
        audio = load_wav(args.wav, config.sample_rate)
        source = ArraySource(audio, config.sample_rate, config.block_ms, start_ts=time.perf_counter(),
                             pace_s=config.block_ms / 1000)
        print(f"Replaying {args.wav} ({len(audio) / config.sample_rate:.1f} s) in real time.\n", flush=True)
    else:
        device = resolve_device(args.device)
        source = MicSource(device=device, sample_rate=config.sample_rate, block_ms=config.block_ms)
        name = next((d.name for d in list_input_devices() if d.index == device or device is None and d.is_default),
                    "default input")
        print(f"Listening on: {name}. Speak now; press Esc to stop.\n", flush=True)

    try:
        intents = await run_session(args, stt, source, killed=lambda: ks.killed)
    finally:
        ks.disarm()
    say(f"\nStopped. Last intent: v{intents.current.version} {intents.current.text!r}")
    say("Transcription time, " + summary(args.model, stt.stats))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = ListenConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    parser.add_argument("--device", help="input device index or part of its name (default: system default)")
    parser.add_argument("--model", default="tiny.en", choices=["tiny.en", "base.en", "small.en"],
                        help="whisper model size (default: tiny.en)")
    parser.add_argument("--app-threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="0-100 similarity needed to correct a misheard app name (default: %(default)s; "
                             "101 turns correction off)")
    parser.add_argument("--merge-ms", type=int, default=defaults.merge_ms,
                        help="an utterance starting this soon after the last one may continue it (ms)")
    parser.add_argument("--silence-ms", type=int, default=defaults.silence_end_ms,
                        help="silence that ends an utterance (ms)")
    parser.add_argument("--stable-ms", type=int, default=defaults.stable_ms,
                        help="partial unchanged this long counts as stable (ms)")
    parser.add_argument("--hint", default="prompt", choices=HINT_MODES,
                        help="how the vocabulary is passed to whisper (default: prompt)")
    parser.add_argument("--vocab", help="comma-separated words to expect (default: common apps and actions)")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this long")
    parser.add_argument("--wav", help="replay a 16-bit PCM WAV file instead of the mic")
    parser.add_argument("--text", help="inject this command as text (no mic, no model)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if args.list_devices:
        for d in list_input_devices():
            print(f"{'*' if d.is_default else ' '} {d.index:>3}  {d.name}  [{d.hostapi}, {d.channels} ch, "
                  f"{d.default_samplerate:.0f} Hz]")
        sys.exit(0)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        sys.exit(asyncio.run(main(args)))
    except KeyboardInterrupt:
        sys.exit(0)
