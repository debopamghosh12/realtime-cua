import asyncio
import logging

import numpy as np
import pytest

from realtime_cua.adapters.base import AdapterError, RateLimited
from realtime_cua.adapters.fake import FakeAdapter
from realtime_cua.infer import InferConfig, InferLoop, encode_frame
from realtime_cua.state import ActionQueue, IntentState, LatestFrame
from realtime_cua.timing import StageTimer

FAST = InferConfig(settle_timeout_s=0.1, backoff_s=0.01, poll_s=0.005)


class Rig:
    """Infer loop with fake model, frames and an executor that drains the queue."""

    def __init__(self, script, config=FAST, execute=True, killed=None):
        self.intents, self.frames, self.timer = IntentState(), LatestFrame(), StageTimer()
        self.queue = ActionQueue()
        self.adapter = FakeAdapter(script)
        self.events, self.got = [], []
        self.loop = InferLoop(self.intents, self.frames, self.queue, self.adapter, self.timer, config,
                              killed=killed, on_event=self.events.append, encode=lambda data: (b"jpeg", (1000, 1000)))
        self.frames.publish("frame-1")
        self.execute = execute
        self.tasks = []

    async def __aenter__(self):
        self.tasks.append(asyncio.create_task(self.loop.run()))
        if self.execute:
            self.tasks.append(asyncio.create_task(self._executor()))
        return self

    async def __aexit__(self, *exc):
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _executor(self):
        while True:
            a = await self.queue.get()
            self.got.append(a)
            await asyncio.sleep(0.005)
            self.loop.executed(a)

    def say(self, text, final=True, task_id=None):
        return self.intents.set(text, task_id=task_id, final=final)

    def kinds(self):
        return [e.kind for e in self.events]


async def until(cond, timeout=1.0):
    async with asyncio.timeout(timeout):
        while not cond():
            await asyncio.sleep(0.005)


# ---------- triggering ----------

async def test_actions_are_queued_before_the_stream_finishes():
    async with Rig([[("click", {"x": 1, "y": 1}), 0.5, ("done", {})]], execute=False) as r:
        r.say("open notepad")
        a = await asyncio.wait_for(r.queue.get(), 0.2)  # long before the 0.5 s pause ends
        assert a.name == "click" and a.intent_version == 1 and a.frame_id == 1


async def test_only_stable_or_final_intents_trigger_inference():
    async with Rig([[("done", {})]]) as r:
        r.say("open", final=False)
        r.intents.revise("open note", final=False)
        await asyncio.sleep(0.05)
        assert r.adapter.calls == []
        r.intents.mark_stable(1)
        await until(lambda: len(r.adapter.calls) == 1)


async def test_final_after_stable_with_same_text_does_not_infer_again():
    async with Rig([[("click", {"x": 1, "y": 1}), 0.3, ("done", {})], [("done", {})]]) as r:
        r.say("open notepad", final=False)
        r.intents.mark_stable(1)
        await until(lambda: len(r.adapter.calls) == 1)
        r.intents.revise("open notepad", final=True)
        await asyncio.sleep(0.1)
        assert len(r.adapter.calls) == 1 and "cancelled" not in r.kinds()


async def test_no_inference_without_an_instruction_even_when_the_screen_changes():
    async with Rig([[("done", {})]]) as r:
        for i in range(5):
            r.frames.publish(f"frame-{i + 2}")
            await asyncio.sleep(0.01)
        assert r.adapter.calls == []


# ---------- cancellation on a new intent ----------

async def test_new_intent_version_cancels_the_stream_and_drops_queued_actions():
    script = [[("click", {"x": 1, "y": 1}), 5.0, ("click", {"x": 2, "y": 2})], [("done", {})]]
    async with Rig(script, execute=False) as r:
        r.say("open notepad")
        await until(lambda: len(r.queue) == 1)
        r.say("open calculator")
        await until(lambda: len(r.adapter.calls) == 2)
        assert "Pending instruction: open calculator" in r.adapter.calls[1]
        assert "cancelled" in r.kinds()
        dropped = next(e for e in r.events if e.kind == "dropped")
        assert dropped.count == 1 and dropped.version == 1
        assert all(a.intent_version == 2 for a in r.queue._items)


async def test_new_partial_cancels_immediately_even_before_it_is_stable():
    async with Rig([[0.5, ("click", {"x": 1, "y": 1})], [("done", {})]], execute=False) as r:
        r.say("open notepad")
        await until(lambda: len(r.adapter.calls) == 1)
        r.say("no", final=False)  # new version, not stable yet
        await until(lambda: "cancelled" in r.kinds(), timeout=0.1)
        assert len(r.adapter.calls) == 1 and len(r.queue) == 0


async def test_text_correction_within_a_version_restarts_when_stable_again():
    async with Rig([[0.5, ("click", {"x": 1, "y": 1})], [("done", {})]], execute=False) as r:
        r.say("open note", final=False)
        r.intents.mark_stable(1)
        await until(lambda: len(r.adapter.calls) == 1)
        r.intents.revise("open notepad", final=True)
        await until(lambda: len(r.adapter.calls) == 2)
        assert "open notepad" in r.adapter.calls[1]


# ---------- done, history, follow-up rounds ----------

async def test_done_completes_the_instruction_and_stops_triggering():
    async with Rig([[("click", {"x": 1, "y": 1}), ("done", {"reason": "ok"})], [("done", {})]]) as r:
        r.say("open notepad")
        await until(lambda: "complete" in r.kinds())
        assert r.intents.current.done and r.loop.completed == ["open notepad"]
        r.frames.publish("frame-2")
        await asyncio.sleep(0.15)
        assert len(r.adapter.calls) == 1


async def test_next_instruction_gets_only_itself_plus_short_context():
    async with Rig([[("hotkey", {"keys": ["win"]}), ("done", {})], [("done", {})]]) as r:
        r.say("open notepad")
        await until(lambda: "complete" in r.kinds())
        r.say("type hello")
        await until(lambda: len(r.adapter.calls) == 2)
        turn = r.adapter.calls[1]
        assert "Pending instruction: type hello" in turn
        assert "Pending instruction: open notepad" not in turn and "open notepad" in turn  # as done context
        assert "Actions already performed for this instruction: none" in turn


async def test_without_done_it_reinfers_after_a_screen_change_with_history():
    async with Rig([[("hotkey", {"keys": ["win"]})], [("type_text", {"text": "notepad"}), ("done", {})]]) as r:
        r.say("open notepad")
        await until(lambda: len(r.got) == 1)
        r.frames.publish("frame-2")  # the Start menu opened
        await until(lambda: len(r.adapter.calls) == 2)
        assert "hotkey(win)" in r.adapter.calls[1]
        await until(lambda: "complete" in r.kinds() and len(r.got) == 3)
        assert r.got[1].name == "type_text" and r.got[1].frame_id == 2  # planned on the new screenshot


async def test_reinfers_after_settle_timeout_even_without_a_screen_change():
    async with Rig([[("wait", {"ms": 10})], [("done", {})]]) as r:
        r.say("open notepad")
        await until(lambda: len(r.adapter.calls) == 2, timeout=1.0)


async def test_rounds_are_capped():
    cfg = InferConfig(settle_timeout_s=0.01, backoff_s=0.01, poll_s=0.005, max_rounds=3)
    async with Rig([[("wait", {"ms": 1})]] * 10, config=cfg) as r:
        r.say("do something forever")
        await until(lambda: "gave_up" in r.kinds())
        assert len(r.adapter.calls) == 3


async def test_actions_per_instruction_are_capped():
    cfg = InferConfig(settle_timeout_s=0.01, poll_s=0.005, max_actions_per_task=4)
    async with Rig([[("type_text", {"text": str(i)}) for i in range(10)]], config=cfg, execute=False) as r:
        r.say("type everything")
        await until(lambda: "gave_up" in r.kinds())
        assert len(r.queue) == 4


# ---------- errors ----------

async def test_rate_limit_backs_off_then_succeeds():
    cfg = InferConfig(settle_timeout_s=0.1, backoff_s=0.05, poll_s=0.005)
    async with Rig([RateLimited("429", retry_after=0.0), [("done", {})]], config=cfg) as r:
        r.say("open notepad")
        await until(lambda: "complete" in r.kinds())
        retry = next(e for e in r.events if e.kind == "retry")
        assert retry.delay_s == pytest.approx(0.05)
        assert len(r.adapter.calls) == 2


async def test_backoff_grows_and_honours_retry_after():
    cfg = InferConfig(backoff_s=0.01, backoff_max_s=1.0, retries=3, poll_s=0.005)
    script = [RateLimited("429", retry_after=0.0), RateLimited("429", retry_after=0.0),
              RateLimited("429", retry_after=0.08), [("done", {})]]
    async with Rig(script, config=cfg) as r:
        r.say("x")
        await until(lambda: "complete" in r.kinds())
        assert [e.delay_s for e in r.events if e.kind == "retry"] == pytest.approx([0.01, 0.02, 0.08])


async def test_gives_up_after_retries_without_crashing():
    cfg = InferConfig(backoff_s=0.01, retries=2, poll_s=0.005)
    async with Rig([AdapterError("503", retryable=True)] * 3 + [[("done", {})]], config=cfg) as r:
        r.say("open notepad")
        await until(lambda: "error" in r.kinds())
        assert r.loop.status == "error" and len(r.adapter.calls) == 3
        r.say("open calculator")  # the loop is still alive for the next instruction
        await until(lambda: "complete" in r.kinds())


async def test_non_retryable_error_fails_at_once():
    async with Rig([AdapterError("400", retryable=False), [("done", {})]]) as r:
        r.say("open notepad")
        await until(lambda: "error" in r.kinds())
        await asyncio.sleep(0.05)
        assert len(r.adapter.calls) == 1


async def test_unexpected_exception_does_not_kill_the_loop(caplog):
    async with Rig([RuntimeError("boom"), [("done", {})]]) as r:
        with caplog.at_level(logging.ERROR, logger="realtime_cua.infer"):
            r.say("a")
            await until(lambda: "error" in r.kinds())
        r.say("b")
        await until(lambda: "complete" in r.kinds())


async def test_error_after_some_actions_does_not_resend_them():
    script = [[("click", {"x": 1, "y": 1}), AdapterError("503", retryable=True)], [("done", {})]]
    async with Rig(script) as r:
        r.say("open notepad")
        await until(lambda: "complete" in r.kinds())
        assert "click(1,1)" in r.adapter.calls[1]  # next round knows it was done
        assert [a.name for a in r.got] == ["click", "done"]


# ---------- stage timing and tokens ----------

async def test_stage_timings_and_tokens_are_recorded():
    async with Rig([[0.02, ("click", {"x": 1, "y": 1}), ("done", {})]]) as r:
        r.say("open notepad", task_id="utt-0001")
        await until(lambda: "complete" in r.kinds())
        start = r.timer.first("utt-0001", "infer_start").ts
        first = r.timer.first("utt-0001", "first_token").ts
        ready = r.timer.first("utt-0001", "action_ready").ts
        assert start <= first <= ready
        usage = next(e for e in r.events if e.kind == "usage")
        assert usage.usage.input_tokens == 100 and r.loop.tokens.input_tokens == 100


async def test_kill_stops_the_loop():
    flag = {"k": False}
    async with Rig([[5.0, ("done", {})]], killed=lambda: flag["k"]) as r:
        r.say("open notepad")
        await until(lambda: len(r.adapter.calls) == 1)
        flag["k"] = True
        await until(lambda: r.tasks[0].done(), timeout=0.2)


# ---------- frame encoding ----------

def test_encode_frame_sends_the_downscaled_image_and_reports_full_screen_size():
    from realtime_cua.observe import ObservedFrame
    full = np.zeros((1080, 1920, 3), np.uint8)
    frame = ObservedFrame(image=full, small=np.zeros((90, 160), np.uint8), model_width=1280)
    jpeg, screen = encode_frame(frame)
    from PIL import Image
    import io
    assert screen == (1920, 1080) and Image.open(io.BytesIO(jpeg)).size == (1280, 720)


async def test_every_round_ends_with_round_end_after_its_usage_even_when_done():
    async with Rig([[("click", {"x": 1, "y": 1}), ("done", {})]]) as r:
        r.say("open notepad")
        await until(lambda: "round_end" in r.kinds())
        k = r.kinds()
        assert k.index("complete") < k.index("usage") < k.index("round_end")


# ---------- plan(steps) ----------

def plan(*steps):
    return ("plan", {"steps": [dict(action=name, **args) for name, args in steps]})


NOTEPAD = plan(("hotkey", {"keys": ["win"]}), ("wait", {"ms": 500}), ("type_text", {"text": "notepad"}),
               ("hotkey", {"keys": ["enter"]}), ("wait", {"ms": 1000}), ("type_text", {"text": "hello"}),
               ("done", {"reason": "typed"}))


async def test_a_plan_is_expanded_into_queued_actions_and_can_finish_in_one_request():
    async with Rig([[NOTEPAD]]) as r:
        r.say("open notepad and type hello")
        await until(lambda: "complete" in r.kinds() and len(r.got) == 7)
        assert [a.name for a in r.got] == ["hotkey", "wait", "type_text", "hotkey", "wait", "type_text", "done"]
        assert all((a.frame_id, a.intent_version) == (1, 1) for a in r.got)
        assert len(r.adapter.calls) == 1 and r.intents.current.done
        assert [e.action.name for e in r.events if e.kind == "action"][0] == "hotkey"  # steps, not the plan


async def test_plan_steps_are_queued_the_moment_the_plan_arrives():
    async with Rig([[NOTEPAD, 5.0]], execute=False) as r:
        r.say("open notepad and type hello")
        await until(lambda: len(r.queue) == 7)  # before the stream ends


async def test_a_click_after_a_screen_change_is_deferred_to_a_fresh_frame(caplog):
    caplog.set_level(logging.INFO, logger="realtime_cua.infer")
    script = [[plan(("hotkey", {"keys": ["win", "e"]}), ("wait", {"ms": 800}), ("click", {"x": 100, "y": 200}),
                    ("type_text", {"text": "docs"}), ("done", {}))],
              [("click", {"x": 120, "y": 210}), ("done", {})]]
    async with Rig(script) as r:
        r.say("open documents in explorer")
        await asyncio.sleep(0.03)
        r.frames.publish("frame-2")  # the screen changed after win+e
        await until(lambda: "complete" in r.kinds() and len(r.got) == 4)
        assert [a.name for a in r.got] == ["hotkey", "wait", "click", "done"]
        assert r.got[2].args == {"x": 120, "y": 210} and r.got[2].frame_id == 2
        deferred = next(e for e in r.events if e.kind == "deferred")
        assert deferred.count == 3 and "click(100,200)" in deferred.message
        assert len(r.adapter.calls) == 2
    assert "deferred to fresh frame" in caplog.text


async def test_the_rule_also_covers_separate_calls_in_one_response():
    script = [[("hotkey", {"keys": ["win"]}), ("click", {"x": 5, "y": 5}), ("done", {})], [("done", {})]]
    async with Rig(script) as r:
        r.say("open start and click")
        await until(lambda: "complete" in r.kinds() and len(r.got) == 2)
        assert [a.name for a in r.got] == ["hotkey", "done"]
        assert len(r.adapter.calls) == 2  # the click was asked for again on a fresh frame


async def test_a_plan_respects_the_action_cap():
    cfg = InferConfig(settle_timeout_s=0.01, poll_s=0.005, max_actions_per_task=3)
    async with Rig([[NOTEPAD]], config=cfg, execute=False) as r:
        r.say("open notepad and type hello")
        await until(lambda: "gave_up" in r.kinds())
        assert len(r.queue) == 3 and not r.intents.current.done
