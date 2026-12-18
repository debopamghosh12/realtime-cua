import asyncio
import wave

import numpy as np
import pytest

from realtime_cua.audio import ArraySource, MicSource, list_input_devices, load_wav, resample_linear, resolve_device

RATE = 16000


def tone(seconds, freq=440.0, rate=RATE, amp=0.3):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ---------- devices ----------

class FakeSd:
    """Minimal stand-in for the sounddevice module."""

    class PortAudioError(Exception):
        pass

    def __init__(self, fail_rates=()):
        self.fail_rates = set(fail_rates)
        self.default = type("D", (), {"device": [1, 3]})()
        self.opened = []

    def query_devices(self):
        return [
            {"name": "Microsoft Sound Mapper - Input", "hostapi": 0, "max_input_channels": 2, "default_samplerate": 44100.0},
            {"name": "Microphone Array (Intel)", "hostapi": 0, "max_input_channels": 2, "default_samplerate": 48000.0},
            {"name": "Speakers (Realtek)", "hostapi": 0, "max_input_channels": 0, "default_samplerate": 48000.0},
            {"name": "Headset Mic (USB)", "hostapi": 1, "max_input_channels": 1, "default_samplerate": 48000.0},
        ]

    def query_hostapis(self, index=None):
        apis = [{"name": "MME"}, {"name": "Windows WASAPI"}]
        return apis if index is None else apis[index]

    def InputStream(self, **kwargs):
        if kwargs["samplerate"] in self.fail_rates:
            raise self.PortAudioError("Invalid sample rate")
        stream = FakeStream(kwargs)
        self.opened.append(stream)
        return stream


class FakeStream:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.started = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        pass

    def close(self):
        self.closed = True

    def feed(self, mono):
        self.kwargs["callback"](mono.reshape(-1, 1), len(mono), None, None)


def test_list_input_devices_only_inputs_with_default_flag():
    devices = list_input_devices(FakeSd())
    assert [d.index for d in devices] == [0, 1, 3]
    assert [d.is_default for d in devices] == [False, True, False]
    assert devices[2].hostapi == "Windows WASAPI" and devices[2].channels == 1


@pytest.mark.parametrize("spec,expected", [(None, None), ("", None), ("3", 3), (1, 1), ("headset", 3), ("INTEL", 1)])
def test_resolve_device(spec, expected):
    assert resolve_device(spec, FakeSd()) == expected


def test_resolve_device_unknown_raises_with_choices():
    with pytest.raises(ValueError, match="Headset Mic"):
        resolve_device("bluetooth", FakeSd())


def test_resolve_device_rejects_output_only_index():
    with pytest.raises(ValueError):
        resolve_device("2", FakeSd())


# ---------- resampling and wav ----------

def test_resample_length_and_frequency():
    out = resample_linear(tone(1.0, 440, rate=48000), 48000, RATE)
    assert len(out) == RATE and out.dtype == np.float32
    spectrum = np.abs(np.fft.rfft(out))
    assert abs(np.argmax(spectrum) * RATE / len(out) - 440) < 2


def test_resample_same_rate_is_identity():
    x = tone(0.1)
    assert resample_linear(x, RATE, RATE) is x


def test_load_wav_converts_to_mono_float(tmp_path):
    path = tmp_path / "a.wav"
    stereo = (np.stack([tone(0.5, rate=8000), tone(0.5, rate=8000)], axis=1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(stereo.tobytes())
    audio = load_wav(path, target_rate=RATE)
    assert audio.dtype == np.float32 and audio.ndim == 1 and len(audio) == RATE // 2
    assert 0.25 < np.abs(audio).max() <= 1.0


# ---------- sources ----------

async def test_array_source_blocks_and_timestamps():
    src = ArraySource(np.zeros(RATE // 10, np.float32), RATE, block_ms=30, start_ts=5.0)
    blocks = [b async for b in src.blocks()]
    assert [len(b) for b, _ in blocks] == [480, 480, 480, 160]
    assert blocks[0][1] == pytest.approx(5.03) and blocks[1][1] == pytest.approx(5.06)


async def test_mic_source_opens_16k_mono_default_device_and_yields_blocks():
    sd = FakeSd()
    src = MicSource(device=None, sample_rate=RATE, block_ms=30, sd_module=sd, clock=lambda: 1.0)
    gen = src.blocks()
    first = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.01)
    stream = sd.opened[0]
    assert stream.kwargs["samplerate"] == RATE and stream.kwargs["channels"] == 1
    assert stream.kwargs["device"] is None and stream.started
    stream.feed(np.ones(480, np.float32))
    block, ts = await asyncio.wait_for(first, 0.5)
    assert len(block) == 480 and ts == 1.0
    await gen.aclose()
    assert stream.closed


async def test_mic_source_falls_back_to_device_rate_and_resamples():
    sd = FakeSd(fail_rates={RATE})
    src = MicSource(device=1, sample_rate=RATE, block_ms=30, sd_module=sd)
    gen = src.blocks()
    first = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.01)
    stream = sd.opened[0]
    assert stream.kwargs["samplerate"] == 48000
    stream.feed(tone(0.03, rate=48000))
    block, _ = await asyncio.wait_for(first, 0.5)
    assert len(block) == 480  # 30 ms at 16 kHz
    await gen.aclose()


def test_default_device_detected_when_sounddevice_returns_a_pair_object():
    class Pair:  # sounddevice's default.device is an _InputOutputPair, not a list or tuple
        def __getitem__(self, i):
            return (3, 2)[i]

    sd = FakeSd()
    sd.default.device = Pair()
    assert [d.index for d in list_input_devices(sd) if d.is_default] == [3]


async def test_paced_array_source_keeps_real_time_over_a_long_replay():
    import time
    audio = np.zeros(int(RATE * 1.5), np.float32)
    start = time.perf_counter()
    src = ArraySource(audio, RATE, block_ms=30, start_ts=start, pace_s=0.03)
    last = None
    async for _block, ts in src.blocks():
        last = ts
    # a replayed block is handed out no earlier than, and close to, the moment it would arrive from a mic
    assert abs(time.perf_counter() - last) < 0.03
    assert last == pytest.approx(start + 1.5, abs=1e-6)
