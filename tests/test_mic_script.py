"""Runs the scripts/test_mic.py session logic with a mocked microphone and model."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from realtime_cua.audio import ArraySource

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test_mic.py"
RATE = 16000


@pytest.fixture(scope="module")
def mic_script():
    spec = importlib.util.spec_from_file_location("test_mic_script_module", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def voice(seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(seconds):
    return (np.random.default_rng(0).standard_normal(int(seconds * RATE)) * 0.0005).astype(np.float32)


class SameText:
    def transcribe(self, audio):
        return "Open Notepad."


def test_defaults_are_the_low_latency_settings(mic_script):
    args = mic_script.parse_args([])
    assert (args.silence_ms, args.stable_ms, args.hint) == (300, 250, "prompt")


async def test_session_prints_stable_partial_final_and_delay(mic_script):
    args = mic_script.parse_args([])
    audio = np.concatenate([quiet(0.5), voice(1.5), quiet(1.0)])
    lines = []
    src = ArraySource(audio, RATE, 30, pace_s=0.005)  # blocks arrive over time, as from a mic
    intents = await mic_script.run_session(args, SameText(), src, out=lines.append, clock=lambda: src.now)
    text = "\n".join(lines)
    assert "partial" in text and "STABLE" in text and "FINAL" in text
    assert "end of speech -> final" in text and "300 ms silence" in text
    assert intents.current.text == "Open Notepad." and intents.current.final


async def test_session_with_text_injection_needs_no_model(mic_script):
    args = mic_script.parse_args(["--text", "open notepad"])
    lines = []
    await mic_script.run_session(args, None, None, out=lines.append)
    assert any("FINAL" in line and "open notepad" in line for line in lines)


def test_vocabulary_option_is_split_into_words(mic_script):
    args = mic_script.parse_args(["--vocab", "Blender, Paint ,GIMP"])
    assert mic_script.vocabulary(args) == ("Blender", "Paint", "GIMP")
