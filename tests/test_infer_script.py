"""Runs scripts/test_infer.py's dry-run logic with a scripted model and a synthetic screen."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from realtime_cua.adapters.base import AdapterError
from realtime_cua.adapters.fake import FakeAdapter
from realtime_cua.observe import ObservedFrame

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test_infer.py"


@pytest.fixture(scope="module")
def infer_script():
    spec = importlib.util.spec_from_file_location("test_infer_script_module", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def screen():
    return ObservedFrame(image=np.zeros((1080, 1920, 3), np.uint8), small=np.zeros((1, 1), np.uint8), model_width=1280)


async def test_prints_each_action_with_time_pixel_and_summary(infer_script):
    adapter = FakeAdapter([[0.02, ("click", {"x": 20, "y": 980}), ("done", {"reason": "opened"})]])
    lines = []
    report = await infer_script.run_instruction("open the Start menu", screen(), adapter, out=lines.append)
    text = "\n".join(lines)
    assert '#1 "open the Start menu"' in text and "first token" in text
    assert "ACTION click(20,980)  -> screen pixel (38, 1057)" in text
    assert 'ACTION done("opened")' in text and "instruction complete" in text
    assert "time to first token" in text and "to first action" in text and "tokens: 100 in, 20 out" in text
    assert report.actions == 2 and report.first_action_ms >= report.first_token_ms


async def test_one_model_call_per_instruction_even_without_done(infer_script):
    adapter = FakeAdapter([[("hotkey", {"keys": ["win"]})], [("done", {})]])
    report = await infer_script.run_instruction("open the Start menu", screen(), adapter, out=lambda s: None)
    assert len(adapter.calls) == 1 and report.actions == 1


async def test_errors_are_printed_not_raised(infer_script):
    adapter = FakeAdapter([AdapterError("400 INVALID_ARGUMENT", retryable=False)])
    lines = []
    report = await infer_script.run_instruction("x", screen(), adapter, out=lines.append)
    assert any("ERROR: 400 INVALID_ARGUMENT" in line for line in lines) and report.actions == 0


def test_defaults_to_three_sample_instructions(infer_script):
    assert len(infer_script.SAMPLES) == 3 and infer_script.parse_args([]).instructions == []


async def test_until_done_keeps_asking_with_pretend_execution_and_counts_requests(infer_script):
    adapter = FakeAdapter([[("hotkey", {"keys": ["win"]})], [0.01, ("type_text", {"text": "notepad"})],
                           [("done", {"reason": "ok"})]])
    lines = []
    report = await infer_script.run_instruction("open notepad", screen(), adapter, out=lines.append,
                                                until_done=True, settle_s=0.01)
    assert report.requests == 3 and report.completed
    assert "hotkey(win)" in adapter.calls[1] and 'type_text("notepad")' in adapter.calls[2]  # history grows
    assert report.total_ms >= report.model_ms > 0
    text = "\n".join(lines)
    assert "finished in 3 requests" in text and "total" in text


async def test_until_done_reports_when_the_model_never_finishes(infer_script):
    adapter = FakeAdapter([[("wait", {"ms": 1})]] * 10)
    report = await infer_script.run_instruction("x", screen(), adapter, out=lambda s: None, until_done=True,
                                                settle_s=0.0, max_rounds=3)
    assert report.requests == 3 and not report.completed


def test_defaults_to_960_wide_screenshots(infer_script):
    assert infer_script.parse_args([]).width == 960


async def test_until_done_time_to_first_token_is_the_first_requests(infer_script):
    report = infer_script.Report(out=lambda s: None, until_done=True)
    from realtime_cua.infer import InferEvent
    for kind, ts in [("start", 0.0), ("first_token", 0.1), ("round_end", 0.2), ("start", 0.5),
                     ("first_token", 1.5)]:
        report(InferEvent(kind, 1, ts))
    assert round(report.first_token_ms) == 100
