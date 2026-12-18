"""Try the listen loop: speak and watch partial and final transcripts.

Prints every partial and final transcript with a timestamp, the intent version
(and revision) it produced, and for finals the delay from the end of speech to
the final transcript. Press Esc (or Ctrl+C) to stop.

    python scripts/test_mic.py                    # default microphone
    python scripts/test_mic.py --list-devices
    python scripts/test_mic.py --device "Microphone Array" --model small.en
    python scripts/test_mic.py --wav command.wav  # replay a 16-bit WAV in real time
    python scripts/test_mic.py --text "open notepad"   # text injection, no mic
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

from realtime_cua.audio import ArraySource, MicSource, list_input_devices, load_wav, resolve_device
from realtime_cua.listen import ListenConfig, ListenLoop, TranscriptEvent
from realtime_cua.safety import KillSwitch
from realtime_cua.state import IntentState
from realtime_cua.stt import WhisperTranscriber
from realtime_cua.timing import StageTimer

T0 = time.perf_counter()


def stamp(ts: float) -> str:
    return f"[{ts - T0:7.3f}s]"


def instruction(e: TranscriptEvent) -> str:
    """Show the instruction when it is more than this transcript (an extended or corrected command)."""
    return f"  -> instruction: {e.intent_text!r}" if e.intent_text and e.intent_text != e.text else ""


def print_event(e: TranscriptEvent, silence_end_ms: int) -> None:
    version = f"v{e.version}.{e.revision}"
    if e.kind == "speech_start":
        print(f"{stamp(e.ts)} speech started ({e.task_id})", flush=True)
    elif e.kind == "speech_end":
        print(f"{stamp(e.ts)} speech ended", flush=True)
    elif e.kind == "discarded":
        print(f"{stamp(e.ts)} (noise ignored)", flush=True)
    elif e.kind == "partial":
        print(f"{stamp(e.ts)}   partial {version:<6} {e.decision:<6} {e.text!r}{instruction(e)}", flush=True)
    elif e.kind in ("final", "injected"):
        line = f"{stamp(e.ts)} FINAL   {version:<6} {e.decision:<6} {e.text!r}{instruction(e)}"
        if e.delay_ms is not None:
            stt_ms = max(0.0, e.delay_ms - silence_end_ms)
            line += (f"\n           end of speech -> final: {e.delay_ms:.0f} ms "
                     f"({silence_end_ms} ms silence to detect the end + {stt_ms:.0f} ms transcription)")
        print(line, flush=True)


async def main(args: argparse.Namespace) -> int:
    config = ListenConfig(silence_end_ms=args.silence_ms)
    intents, timer = IntentState(), StageTimer()

    def on_event(e: TranscriptEvent) -> None:
        print_event(e, config.silence_end_ms)

    if args.text:
        ListenLoop(intents, timer, on_event=on_event).inject(args.text)
        return 0

    ks = KillSwitch()
    ks.arm(spare={asyncio.current_task()})
    print(f"Loading faster-whisper {args.model} (CPU, int8)...", flush=True)
    t = time.perf_counter()
    stt = WhisperTranscriber(args.model)
    stt.warmup()
    print(f"Model ready in {time.perf_counter() - t:.1f} s.", flush=True)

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

    loop = ListenLoop(intents, timer, stt, source, config, killed=lambda: ks.killed, on_event=on_event)
    try:
        await asyncio.wait_for(loop.run(), timeout=args.seconds)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    finally:
        ks.disarm()
    print(f"\nStopped. Last intent: v{intents.current.version} {intents.current.text!r}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    parser.add_argument("--device", help="input device index or part of its name (default: system default)")
    parser.add_argument("--model", default="base.en", choices=["base.en", "small.en", "tiny.en"])
    parser.add_argument("--silence-ms", type=int, default=600, help="silence that ends an utterance")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this long")
    parser.add_argument("--wav", help="replay a 16-bit PCM WAV file instead of the mic")
    parser.add_argument("--text", help="inject this command as text (no mic, no model)")
    args = parser.parse_args()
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
