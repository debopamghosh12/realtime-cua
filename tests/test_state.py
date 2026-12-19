import asyncio
import threading
from dataclasses import dataclass

import pytest

from realtime_cua.state import ActionQueue, IntentState, LatestFrame, QueueClosed


# ---------- LatestFrame ----------

def test_latest_frame_starts_empty():
    assert LatestFrame().latest is None


def test_publish_assigns_increasing_ids_and_timestamps():
    slot = LatestFrame(clock=iter([10.0, 11.0]).__next__)
    a = slot.publish("img-a")
    b = slot.publish("img-b")
    assert (a.frame_id, a.ts, a.data) == (1, 10.0, "img-a")
    assert (b.frame_id, b.ts) == (2, 11.0)


def test_slot_overwrites_and_keeps_only_newest():
    slot = LatestFrame()
    for i in range(5):
        slot.publish(i)
    assert slot.latest.data == 4 and slot.latest.frame_id == 5


def test_publish_accepts_explicit_timestamp():
    assert LatestFrame().publish("x", ts=42.5).ts == 42.5


async def test_wait_new_returns_immediately_if_newer_exists():
    slot = LatestFrame()
    slot.publish("a")
    frame = await asyncio.wait_for(slot.wait_new(after_id=0), 0.1)
    assert frame.frame_id == 1


async def test_wait_new_wakes_on_publish():
    slot = LatestFrame()
    slot.publish("a")
    waiter = asyncio.create_task(slot.wait_new(after_id=1))
    await asyncio.sleep(0.01)
    assert not waiter.done()
    slot.publish("b")
    frame = await asyncio.wait_for(waiter, 0.1)
    assert frame.data == "b"


async def test_wait_new_skips_to_newest_after_burst():
    slot = LatestFrame()
    waiter = asyncio.create_task(slot.wait_new(after_id=0))
    for i in range(3):
        slot.publish(i)  # no await between: waiter must see only the newest
    frame = await asyncio.wait_for(waiter, 0.1)
    assert frame.frame_id == 3


async def test_wait_new_times_out_with_none():
    slot = LatestFrame()
    assert await slot.wait_new(after_id=0, timeout=0.02) is None


# ---------- IntentState ----------

def test_intent_starts_empty_at_version_zero():
    s = IntentState()
    assert (s.current.version, s.current.text) == (0, "")


def test_every_set_bumps_version_even_same_text():
    s = IntentState()
    assert s.set("open notepad").version == 1
    assert s.set("open notepad").version == 2
    assert s.current.text == "open notepad"


def test_clear_bumps_version_and_empties_text():
    s = IntentState()
    s.set("x")
    cleared = s.clear()
    assert (cleared.version, cleared.text) == (2, "")


def test_set_records_timestamp():
    s = IntentState(clock=lambda: 7.0)
    assert s.set("x").ts == 7.0
    assert s.set("y", ts=9.0).ts == 9.0


async def test_wait_changed_wakes_with_new_intent():
    s = IntentState()
    waiter = asyncio.create_task(s.wait_changed(since_version=0))
    await asyncio.sleep(0.01)
    assert not waiter.done()
    s.set("click submit")
    intent = await asyncio.wait_for(waiter, 0.1)
    assert (intent.version, intent.text) == (1, "click submit")


async def test_wait_changed_returns_immediately_if_already_newer():
    s = IntentState()
    s.set("a")
    intent = await asyncio.wait_for(s.wait_changed(since_version=0), 0.1)
    assert intent.version == 1


async def test_wait_changed_times_out_with_none():
    assert await IntentState().wait_changed(since_version=0, timeout=0.02) is None


# ---------- ActionQueue ----------

@dataclass(frozen=True)
class Act:
    name: str
    frame_id: int
    intent_version: int


async def test_queue_is_fifo():
    q = ActionQueue()
    q.put(Act("a", 1, 1))
    q.put(Act("b", 1, 1))
    assert [(await q.get()).name, (await q.get()).name] == ["a", "b"]


async def test_get_waits_for_put():
    q = ActionQueue()
    getter = asyncio.create_task(q.get())
    await asyncio.sleep(0.01)
    assert not getter.done()
    q.put(Act("a", 1, 1))
    assert (await asyncio.wait_for(getter, 0.1)).name == "a"


def test_put_requires_tags():
    q = ActionQueue()
    with pytest.raises(TypeError):
        q.put(object())


async def test_drop_older_than_removes_only_older_versions():
    q = ActionQueue()
    for name, v in [("old1", 1), ("new", 2), ("old2", 1), ("newer", 3)]:
        q.put(Act(name, 5, v))
    dropped = q.drop_older_than(2)
    assert [a.name for a in dropped] == ["old1", "old2"]
    assert len(q) == 2
    assert [(await q.get()).name, (await q.get()).name] == ["new", "newer"]


def test_clear_returns_everything():
    q = ActionQueue()
    q.put(Act("a", 1, 1))
    q.put(Act("b", 1, 1))
    assert [a.name for a in q.clear()] == ["a", "b"] and len(q) == 0


async def test_close_drops_pending_and_wakes_getters():
    q = ActionQueue()
    getter = asyncio.create_task(q.get())
    await asyncio.sleep(0.01)
    q.close()
    with pytest.raises(QueueClosed):
        await asyncio.wait_for(getter, 0.1)


async def test_put_after_close_is_ignored_and_get_raises():
    q = ActionQueue()
    q.put(Act("a", 1, 1))
    q.close()
    assert q.put(Act("b", 1, 1)) is False
    assert len(q) == 0
    with pytest.raises(QueueClosed):
        await q.get()


async def test_get_refuses_queued_actions_once_kill_flag_is_set():
    # The kill flag is set on the hook thread before the loop runs close().
    flag = threading.Event()
    q = ActionQueue(killed=flag.is_set)
    q.put(Act("a", 1, 1))
    flag.set()
    with pytest.raises(QueueClosed):
        await q.get()
    assert q.put(Act("b", 1, 1)) is False


# ---------- IntentState revisions (partial transcripts) ----------

def test_revise_updates_text_but_keeps_version():
    s = IntentState()
    s.set("open", task_id="utt-1")
    r = s.revise("open notepad")
    assert (r.version, r.revision, r.text, r.task_id, r.final) == (1, 1, "open notepad", "utt-1", False)


def test_set_resets_revision_and_records_task_and_final():
    s = IntentState()
    s.set("a")
    s.revise("ab")
    i = s.set("c", task_id="t9", final=True)
    assert (i.version, i.revision, i.task_id, i.final) == (2, 0, "t9", True)


def test_revise_can_mark_final():
    s = IntentState()
    s.set("open notepad")
    assert s.revise("open notepad.", final=True).final is True


async def test_wait_changed_ignores_revisions():
    s = IntentState()
    s.set("open")
    waiter = asyncio.create_task(s.wait_changed(since_version=1))
    await asyncio.sleep(0.01)
    s.revise("open notepad")
    await asyncio.sleep(0.01)
    assert not waiter.done()
    s.set("open calculator")
    assert (await asyncio.wait_for(waiter, 0.1)).text == "open calculator"


async def test_wait_update_wakes_on_revision():
    s = IntentState()
    s.set("open")
    waiter = asyncio.create_task(s.wait_update(since_version=1, since_revision=0))
    await asyncio.sleep(0.01)
    s.revise("open notepad")
    i = await asyncio.wait_for(waiter, 0.1)
    assert (i.version, i.revision) == (1, 1)


async def test_wait_update_times_out_with_none():
    s = IntentState()
    s.set("x")
    assert await s.wait_update(since_version=1, since_revision=0, timeout=0.02) is None


# ---------- stable partials ----------

def test_mark_stable_keeps_text_and_version_and_wakes_update_waiters():
    s = IntentState()
    s.set("open notepad", task_id="u1")
    i = s.mark_stable(version=1)
    assert (i.version, i.revision, i.text, i.stable, i.final) == (1, 1, "open notepad", True, False)


def test_mark_stable_ignores_an_older_version():
    s = IntentState()
    s.set("a")
    s.set("b")
    assert s.mark_stable(version=1) is None and not s.current.stable


def test_revise_with_new_text_clears_stable():
    s = IntentState()
    s.set("open")
    s.mark_stable(version=1)
    assert s.revise("open notepad").stable is False


def test_final_intents_are_stable():
    s = IntentState()
    assert s.set("stop", final=True).stable
    s.set("open")
    assert s.revise("open notepad", final=True).stable


async def test_wait_update_wakes_on_stable():
    s = IntentState()
    s.set("open notepad")
    waiter = asyncio.create_task(s.wait_update(since_version=1, since_revision=0))
    await asyncio.sleep(0.01)
    s.mark_stable(version=1)
    assert (await asyncio.wait_for(waiter, 0.1)).stable


# ---------- completed instructions ----------

def test_complete_marks_the_current_instruction_done_and_wakes_waiters():
    s = IntentState()
    s.set("open notepad", final=True)
    i = s.complete(version=1)
    assert i.done and i.text == "open notepad" and i.version == 1 and i.revision == 1


def test_complete_ignores_an_older_version():
    s = IntentState()
    s.set("a")
    s.set("b")
    assert s.complete(version=1) is None and not s.current.done


def test_a_new_instruction_is_not_done():
    s = IntentState()
    s.set("a")
    s.complete(1)
    assert not s.set("b").done
