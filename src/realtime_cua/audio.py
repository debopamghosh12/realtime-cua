"""Audio input: microphone (sounddevice), in-memory arrays and WAV files.

Every source yields ``(block, ts)``: a mono float32 block at the target sample
rate, and the ``time.perf_counter()`` time at which its last sample was captured.
"""

from __future__ import annotations

import asyncio
import logging
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Callable, Protocol

import numpy as np

log = logging.getLogger(__name__)

Block = tuple[np.ndarray, float]


class AudioSource(Protocol):
    def blocks(self) -> AsyncIterator[Block]: ...


# ---------- devices ----------

@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    hostapi: str
    channels: int
    default_samplerate: float
    is_default: bool


def _sd(sd_module=None):
    if sd_module is None:
        import sounddevice as sd_module
    return sd_module


def list_input_devices(sd_module=None) -> list[InputDevice]:
    sd = _sd(sd_module)
    try:  # sounddevice returns an (input, output) pair object
        default_in = sd.default.device[0]
    except (TypeError, IndexError):
        default_in = sd.default.device
    apis = sd.query_hostapis()
    return [
        InputDevice(i, d["name"], apis[d["hostapi"]]["name"], d["max_input_channels"],
                    d["default_samplerate"], i == default_in)
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]


def resolve_device(spec: str | int | None, sd_module=None) -> int | None:
    """None/"" -> default device; an index; or a case-insensitive part of the device name."""
    if spec is None or spec == "":
        return None
    devices = list_input_devices(sd_module)
    if isinstance(spec, int) or str(spec).strip().isdigit():
        index = int(spec)
        if any(d.index == index for d in devices):
            return index
        raise ValueError(f"device {index} is not an input device; inputs: " + _describe(devices))
    for d in devices:
        if str(spec).lower() in d.name.lower():
            return d.index
    raise ValueError(f"no input device matches {spec!r}; inputs: " + _describe(devices))


def _describe(devices: list[InputDevice]) -> str:
    return "; ".join(f"{d.index}: {d.name} ({d.hostapi})" for d in devices)


# ---------- conversion ----------

def resample_linear(x: np.ndarray, src_rate: float, dst_rate: float) -> np.ndarray:
    """Linear-interpolation resampling; good enough for speech recognition."""
    if src_rate == dst_rate:
        return x
    n_out = int(round(len(x) * dst_rate / src_rate))
    if n_out == 0:
        return np.zeros(0, np.float32)
    positions = np.arange(n_out) * (src_rate / dst_rate)
    return np.interp(positions, np.arange(len(x)), x).astype(np.float32)


def load_wav(path: str | Path, target_rate: int = 16000) -> np.ndarray:
    """16-bit PCM WAV -> mono float32 in [-1, 1] at ``target_rate``."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV files are supported")
        rate, channels = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = pcm.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0
    return resample_linear(audio, rate, target_rate)


# ---------- sources ----------

class ArraySource:
    """Replays an array in blocks with synthetic timestamps (tests, WAV replays).

    ``pace_s`` is the wall-clock time per block (use the block length for real time). Block k
    is handed out at k+1 paces after the start, measured against the clock rather than by
    sleeping a fixed amount per block: on Windows each sleep overshoots, and fixed sleeps fell
    about 10% behind real time, so replays reported end-of-speech delays that grew all session.
    ``now`` is the timestamp of the last block handed out.
    """

    def __init__(self, audio: np.ndarray, sample_rate: int = 16000, block_ms: int = 30,
                 start_ts: float = 0.0, pace_s: float = 0.0) -> None:
        self._audio = audio.astype(np.float32, copy=False)
        self._rate = sample_rate
        self._block = int(sample_rate * block_ms / 1000)
        self._pace = pace_s
        self.now = start_ts

    async def blocks(self) -> AsyncIterator[Block]:
        t0 = time.perf_counter()
        for k, start in enumerate(range(0, len(self._audio), self._block)):
            block = self._audio[start:start + self._block]
            # also yields to the event loop when pace is 0
            await asyncio.sleep(max(0.0, t0 + (k + 1) * self._pace - time.perf_counter()))
            self.now += len(block) / self._rate
            yield block, self.now


class MicSource:
    """Default (or chosen) input device, mono, resampled to ``sample_rate`` if the device can't do it."""

    def __init__(self, device: int | None = None, sample_rate: int = 16000, block_ms: int = 30,
                 sd_module=None, clock: Callable[[], float] = time.perf_counter) -> None:
        self._sd = _sd(sd_module)
        self.device = device
        self.sample_rate = sample_rate
        self.block_ms = block_ms
        self._clock = clock
        self.device_rate: float | None = None
        self.overflows = 0

    def _open(self, rate: float, callback):
        return self._sd.InputStream(samplerate=rate, channels=1, dtype="float32", device=self.device,
                                    blocksize=int(rate * self.block_ms / 1000), callback=callback)

    async def blocks(self) -> AsyncIterator[Block]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Block] = asyncio.Queue()
        rate_holder: list[float] = []

        def callback(indata, frames, time_info, status) -> None:  # runs on the audio thread
            if status:
                self.overflows += 1
            mono = np.array(indata[:, 0], dtype=np.float32)
            if rate_holder and rate_holder[0] != self.sample_rate:
                mono = resample_linear(mono, rate_holder[0], self.sample_rate)
            loop.call_soon_threadsafe(queue.put_nowait, (mono, self._clock()))

        try:
            rate_holder.append(self.sample_rate)
            stream = self._open(self.sample_rate, callback)
        except Exception as exc:
            rate = self._device_default_rate()
            log.info("input device can't record at %d Hz (%s); recording at %d Hz and resampling",
                     self.sample_rate, exc, rate)
            rate_holder[:] = [rate]
            stream = self._open(rate, callback)
        self.device_rate = rate_holder[0]
        stream.start()
        try:
            while True:
                yield await queue.get()
        finally:
            stream.stop()
            stream.close()

    def _device_default_rate(self) -> float:
        for d in list_input_devices(self._sd):
            if self.device is None and d.is_default or d.index == self.device:
                return d.default_samplerate
        return 48000.0
