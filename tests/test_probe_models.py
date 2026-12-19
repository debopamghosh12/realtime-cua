"""Tests for scripts/probe_models.py with a scripted model (no network)."""

import csv
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from realtime_cua.actions import parse_action
from realtime_cua.adapters.base import AdapterError, RateLimited
from realtime_cua.adapters.fake import FakeAdapter

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_models.py"


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("probe_models_module", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def acts(*calls):
    return [parse_action(name, args, 1, 1) for name, args in calls]


def model(name, actions=("generateContent",)):
    return SimpleNamespace(name=f"models/{name}", supported_actions=list(actions))


def test_picks_flash_and_flash_lite_text_models_only(probe):
    listed = [model("gemini-3.8-flash"), model("gemini-3.5-flash-lite"), model("gemini-2.5-flash"),
              model("gemini-3.1-flash-image"), model("gemini-3.1-flash-lite-image"), model("gemini-omni-1.2-flash"),
              model("gemini-3.5-pro"), model("gemini-embedding-1"), model("gemini-3.6-flash", ["countTokens"])]
    assert probe.pick_models(listed) == ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_the_three_instructions(probe):
    assert probe.INSTRUCTIONS == ("open the Start menu", "open Notepad and type hello", "open Settings")


@pytest.mark.parametrize("instruction,actions,first_ok,full", [
    ("open the Start menu", acts(("hotkey", {"keys": ["win"]})), True, True),
    ("open the Start menu", acts(("wait", {"ms": 100}), ("hotkey", {"keys": ["Win"]})), True, True),
    ("open the Start menu", acts(("click", {"x": 10, "y": 990})), False, False),
    ("open Notepad and type hello", acts(("hotkey", {"keys": ["win"]}), ("wait", {"ms": 500}),
                                         ("type_text", {"text": "Notepad"})), True, False),
    ("open Notepad and type hello", acts(("hotkey", {"keys": ["win"]}), ("type_text", {"text": "notepad"}),
                                         ("hotkey", {"keys": ["enter"]}), ("wait", {"ms": 1000}),
                                         ("type_text", {"text": "hello"}), ("done", {})), True, True),
    ("open Notepad and type hello", acts(("hotkey", {"keys": ["win"]})), False, False),
    ("open Settings", acts(("hotkey", {"keys": ["win", "i"]}), ("done", {})), True, True),
    ("open Settings", acts(("hotkey", {"keys": ["ctrl", ","]})), False, False),
    ("open Settings", [], False, False),
])
def test_judges_first_actions_and_whole_plan(probe, instruction, actions, first_ok, full):
    assert probe.first_actions_correct(instruction, actions) is first_ok
    assert probe.full_plan(instruction, actions) is full


@pytest.mark.parametrize("exc,kind", [
    (RateLimited("429 RESOURCE_EXHAUSTED"), "429"),
    (AdapterError("Gemini API 503 UNAVAILABLE: busy", retryable=True, code=503), "503"),
    (AdapterError("Gemini API 500 INTERNAL", retryable=True, code=500), "500"),
    (AdapterError("no response within 20 s (timed out)", retryable=True, timeout=True), "timeout"),
    (AdapterError("Gemini transport error: ConnectError", retryable=True), "error"),
])
def test_classifies_errors(probe, exc, kind):
    assert probe.classify(exc) == kind


def test_percentiles(probe):
    assert probe.median([3, 1, 2]) == 2 and probe.median([]) is None
    assert probe.p90(list(range(1, 11))) == 9 and probe.p90([5]) == 5


@pytest.mark.parametrize("width,height", [(1280, 720), (960, 540), (768, 432)])
def test_screenshot_is_resized_keeping_the_aspect_ratio(probe, width, height):
    jpeg = probe.encode_at(np.zeros((1080, 1920, 3), np.uint8), width)
    assert Image.open(io.BytesIO(jpeg)).size == (width, height)


async def test_runs_each_instruction_n_times_and_records_rows(probe):
    script = [[0.01, ("hotkey", {"keys": ["win"]}), ("done", {})],
              [("hotkey", {"keys": ["win"]}), ("type_text", {"text": "notepad"})],
              [("hotkey", {"keys": ["ctrl", ","]})]] * 2
    rows = await probe.run_model("m", FakeAdapter(script), b"jpeg", (1920, 1080), reps=2,
                                 label="after", prompt="v2", width=1280, height=720, thinking="off")
    assert len(rows) == 6
    first = rows[0]
    assert (first["model"], first["instruction"], first["rep"], first["status"]) == ("m", "open the Start menu", 1, "ok")
    assert first["first_action_ms"] >= 10 and first["correct"] and first["full_plan"]
    assert first["actions"] == "hotkey(win); done(\"\")" and first["thinking"] == "off"
    settings = [r for r in rows if r["instruction"] == "open Settings"]
    assert not any(r["correct"] for r in settings)


async def test_errors_are_recorded_and_a_model_is_abandoned_after_three_failures_in_a_row(probe):
    fail = AdapterError("x (timed out)", retryable=True, timeout=True)
    rows = await probe.run_model("slow", FakeAdapter([fail] * 20), b"j", (1920, 1080), reps=5,
                                 label="before", prompt="v1", width=1280, height=720, thinking="low")
    assert len(rows) == 15
    assert [r["status"] for r in rows[:3]] == ["timeout"] * 3
    assert all(r["status"] == "skipped" for r in rows[3:])


def test_summary_and_table(probe):
    rows = [dict(label="after", prompt="v2", model="m", width=1280, height=720, thinking="off", instruction=i,
                 rep=1, status=s, first_action_ms=t, correct=c, full_plan=f, n_actions=n, actions="")
            for i, s, t, c, f, n in [("a", "ok", 100.0, True, True, 3), ("b", "ok", 300.0, False, False, 1),
                                     ("c", "503", None, False, False, 0), ("d", "timeout", None, False, False, 0)]]
    (s,) = probe.summarize(rows)
    assert (s["model"], s["runs"], s["ok"], s["median_ms"], s["p90_ms"]) == ("m", 4, 2, 200.0, 300.0)
    assert (s["errors"], s["correct"], s["full_plan"]) == ("503:1 timeout:1", "1/4", "1/4")
    table = probe.format_table([s])
    assert "median" in table and "p90" in table and "m" in table and "1/4" in table


def test_rows_are_written_to_csv(probe, tmp_path):
    rows = [dict(label="after", prompt="v2", model="m", width=1280, height=720, thinking="off",
                 instruction="open Settings", rep=1, status="ok", first_action_ms=812.3, first_token_ms=800.0,
                 correct=True, full_plan=True, n_actions=2, actions="hotkey(win+i)", error="")]
    path = probe.write_csv(rows, tmp_path / "model_probe.csv")
    back = list(csv.DictReader(path.open(encoding="utf-8")))
    assert back[0]["model"] == "m" and back[0]["first_action_ms"] == "812.3" and back[0]["correct"] == "True"
    probe.write_csv(rows, path, append=True)
    assert len(list(csv.DictReader(path.open(encoding="utf-8")))) == 2
