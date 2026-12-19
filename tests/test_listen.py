import asyncio
import threading
import time

import numpy as np
import pytest

from realtime_cua.audio import ArraySource
from realtime_cua.listen import IntentTracker, ListenConfig, ListenLoop
from realtime_cua.safety import KillSwitch
from realtime_cua.state import IntentState
from realtime_cua.stt import normalize
from realtime_cua.timing import StageTimer

RATE = 16000


# ---------- intent tracker (pure decision logic) ----------

@pytest.fixture
def tracker():
    intents = IntentState(clock=lambda: 0.0)
    t = IntentTracker(intents)
    t.begin_utterance("utt-1", start_ts=0.0)
    return t, intents


def feed(t, *texts, final_text=None):
    decisions = [t.update(x, ts=0.0, final=False) for x in texts]
    if final_text is not None:
        decisions.append(t.update(final_text, ts=0.0, final=True))
    return decisions


def test_first_partial_bumps_with_task_id(tracker):
    t, intents = tracker
    assert feed(t, "Open") == ["bump"]
    assert (intents.current.version, intents.current.text, intents.current.task_id) == (1, "Open", "utt-1")


def test_growing_partials_only_revise(tracker):
    t, intents = tracker
    assert feed(t, "open", "open notepad", "open notepad and type hello") == ["bump", "revise", "revise"]
    assert intents.current.version == 1 and intents.current.text == "open notepad and type hello"


@pytest.mark.parametrize("before,after", [("open calc", "open calculator"),
                                          ("open note pad", "open notepad"),
                                          ("Open Notepad", "open notepad."),
                                          ("click the submit butt", "click the submit button"),
                                          ("open node path", "open notepad")])
def test_asr_wobble_revises(tracker, before, after):
    t, _ = tracker
    assert feed(t, before, after) == ["bump", "revise"]


def test_correction_bumps_once_content_follows_marker(tracker):
    t, intents = tracker
    decisions = feed(t, "open notepad", "open notepad no", "open notepad no calculator",
                     final_text="Open Notepad... no, Calculator.")
    assert decisions == ["bump", "revise", "bump", "revise"]
    assert intents.current.version == 2 and intents.current.final


@pytest.mark.parametrize("marker", ["actually", "wait", "i mean", "sorry", "scratch that", "instead"])
def test_other_correction_markers(tracker, marker):
    t, _ = tracker
    assert feed(t, "open chrome", f"open chrome {marker} firefox")[-1] == "bump"


def test_replaced_content_word_bumps(tracker):
    t, _ = tracker
    assert feed(t, "click the submit button", "click the cancel button") == ["bump", "bump"]


def test_final_matching_partial_revises_and_marks_final(tracker):
    t, intents = tracker
    assert feed(t, "open notepad", final_text="Open Notepad.") == ["bump", "revise"]
    assert intents.current.version == 1 and intents.current.final and intents.current.text == "Open Notepad."


def test_final_without_partials_bumps(tracker):
    t, intents = tracker
    assert feed(t, final_text="Stop.") == ["bump"]
    assert intents.current.final


def test_noise_partials_are_ignored(tracker):
    t, intents = tracker
    assert feed(t, "Thank you.", "[BLANK_AUDIO]") == ["none", "none"]
    assert intents.current.version == 0


def test_new_utterance_with_same_words_is_a_new_intent(tracker):
    t, intents = tracker
    feed(t, final_text="scroll down")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=5.0)
    assert feed(t, final_text="scroll down") == ["bump"]
    assert intents.current.version == 2 and intents.current.task_id == "utt-2"


def test_continuation_after_short_pause_extends_previous_instruction(tracker):
    t, intents = tracker
    feed(t, final_text="Open Notepad")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=1.8)
    assert feed(t, "and type hello") == ["bump"]
    assert intents.current.text == "Open Notepad and type hello" and intents.current.version == 2


def test_continuation_word_after_long_pause_is_standalone(tracker):
    t, intents = tracker
    feed(t, final_text="Open Notepad")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=10.0)
    feed(t, "and type hello")
    assert intents.current.text == "and type hello"


# ---------- listen loop ----------

def voice(seconds, amp=0.1):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(seconds):
    return (np.random.default_rng(0).standard_normal(int(seconds * RATE)) * 0.0005).astype(np.float32)


class FakeTranscriber:
    """Returns text by audio length: [(min_seconds, text), ...]."""

    def __init__(self, table, delay=0.0):
        self.table = sorted(table)
        self.delay = delay
        self.lengths = []
        self.started = threading.Event()

    def transcribe(self, audio):
        self.started.set()
        self.lengths.append(len(audio) / RATE)
        if self.delay:
            time.sleep(self.delay)
        text = ""
        for min_s, t in self.table:
            if len(audio) / RATE >= min_s:
                text = t
        return text


CONFIG = ListenConfig(silence_end_ms=600, min_speech_ms=200, preroll_ms=300, partial_interval_ms=300, tail_ms=200)


def make_loop(audio, transcriber, config=CONFIG, threaded=False, killed=lambda: False, events=None):
    src = ArraySource(audio, RATE, block_ms=config.block_ms)
    intents, timer = IntentState(), StageTimer()
    events = [] if events is None else events
    loop = ListenLoop(intents, timer, transcriber, src, config, killed=killed, on_event=events.append,
                      clock=lambda: src.now, threaded=threaded)
    return loop, intents, timer, events


async def test_utterance_produces_partials_then_final_and_one_intent():
    stt = FakeTranscriber([(0.0, "open"), (0.9, "Open Notepad.")])
    loop, intents, timer, events = make_loop(np.concatenate([quiet(0.5), voice(1.2), quiet(1.0)]), stt)
    await loop.run()
    kinds = [e.kind for e in events]
    assert kinds[0] == "speech_start" and kinds[-2:] == ["speech_end", "final"]
    assert kinds.count("partial") >= 2
    assert (intents.current.version, intents.current.text, intents.current.final) == (1, "Open Notepad.", True)


async def test_stt_stages_are_recorded_in_order():
    stt = FakeTranscriber([(0.0, "open"), (1.65, "Open Notepad.")])
    loop, intents, timer, _ = make_loop(np.concatenate([quiet(0.5), voice(1.2), quiet(1.0)]), stt)
    await loop.run()
    task = intents.current.task_id
    marks = [timer.first(task, s).ts for s in ("speech_start", "first_partial", "speech_end", "stt")]
    assert marks == sorted(marks)
    assert timer.first(task, "speech_start").ts == pytest.approx(0.5, abs=0.04)
    assert timer.first(task, "speech_end").ts == pytest.approx(1.7, abs=0.04)


async def test_final_delay_is_measured_from_end_of_speech():
    stt = FakeTranscriber([(0.0, "open notepad")])
    loop, _, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.0), quiet(1.0)]), stt)
    await loop.run()
    final = next(e for e in events if e.kind == "final")
    assert final.delay_ms == pytest.approx(600, abs=40)  # the silence needed to decide speech ended


async def test_silence_never_reaches_stt():
    stt = FakeTranscriber([(0.0, "hallucination")])
    loop, intents, _, events = make_loop(quiet(3.0), stt)
    await loop.run()
    assert stt.lengths == [] and events == [] and intents.current.version == 0


async def test_short_click_is_discarded_without_stt():
    stt = FakeTranscriber([(0.0, "x")])
    loop, intents, _, events = make_loop(np.concatenate([quiet(0.5), voice(0.06), quiet(1.0)]), stt)
    await loop.run()
    assert stt.lengths == [] and intents.current.version == 0
    assert [e.kind for e in events] == ["discarded"]


async def test_final_audio_excludes_trailing_silence():
    stt = FakeTranscriber([(0.0, "open notepad")])
    no_partials = ListenConfig(partial_interval_ms=60_000)
    loop, _, _, _ = make_loop(np.concatenate([quiet(1.0), voice(1.0), quiet(2.0)]), stt, config=no_partials)
    await loop.run()
    assert 0.3 + 1.0 <= stt.lengths[-1] <= 0.3 + 1.0 + 0.2 + 0.04  # preroll + speech + at most the tail


async def test_partials_never_include_trailing_silence():
    stt = FakeTranscriber([(0.0, "open notepad")])
    loop, _, _, _ = make_loop(np.concatenate([quiet(1.0), voice(1.0), quiet(2.0)]), stt)
    await loop.run()
    assert stt.lengths and max(stt.lengths) <= 0.3 + 1.0 + 0.2 + 0.04  # never more silence than the tail


async def test_spoken_correction_bumps_intent_version():
    stt = FakeTranscriber([(0.0, "open notepad"), (1.3, "open notepad no"), (1.6, "open notepad no calculator"),
                           (2.0, "Open Notepad... no, Calculator.")])
    loop, intents, _, events = make_loop(np.concatenate([quiet(0.5), voice(2.0), quiet(1.0)]), stt)
    await loop.run()
    assert intents.current.version == 2 and intents.current.text == "Open Notepad... no, Calculator."
    assert [e.decision for e in events if e.kind in ("partial", "final")].count("bump") == 2


async def test_two_utterances_get_two_tasks_and_versions():
    stt = FakeTranscriber([(0.0, "scroll down")])
    audio = np.concatenate([quiet(0.5), voice(0.8), quiet(3.0), voice(0.8), quiet(1.0)])
    loop, intents, _, events = make_loop(audio, stt)
    await loop.run()
    finals = [e for e in events if e.kind == "final"]
    assert len(finals) == 2 and finals[0].task_id != finals[1].task_id
    assert intents.current.version == 2


async def test_max_utterance_forces_final():
    stt = FakeTranscriber([(0.0, "blah")])
    config = ListenConfig(max_utterance_s=2.0)
    loop, _, _, events = make_loop(np.concatenate([quiet(0.5), voice(5.0), quiet(1.0)]), stt, config=config)
    await loop.run()
    assert [e.kind for e in events].count("final") >= 2
    assert max(stt.lengths) <= 2.0 + 0.3 + 0.1


async def test_source_ending_mid_speech_flushes_final():
    stt = FakeTranscriber([(0.0, "open notepad")])
    loop, intents, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.0)]), stt)
    await loop.run()
    assert events[-1].kind == "final" and intents.current.final


async def test_threaded_partials_do_not_block_audio_and_final_wins():
    stt = FakeTranscriber([(0.0, "open"), (1.45, "Open Notepad.")], delay=0.05)  # 1.45 s = all of the speech
    loop, intents, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.2), quiet(1.0)]), stt, threaded=True)
    await loop.run()
    assert intents.current.text == "Open Notepad." and intents.current.final
    assert events[-1].kind == "final"


# ---------- text injection ----------

def test_inject_sets_final_intent_and_timings_without_mic():
    intents, timer = IntentState(), StageTimer()
    events = []
    loop = ListenLoop(intents, timer, on_event=events.append, clock=lambda: 42.0)
    intent = loop.inject("click submit", task_id="bench-01")
    assert (intent.version, intent.text, intent.final, intent.task_id) == (1, "click submit", True, "bench-01")
    assert all(timer.first("bench-01", s).ts == 42.0 for s in ("speech_start", "speech_end", "stt"))
    assert events[-1].kind == "injected"


def test_inject_same_command_twice_bumps_twice():
    loop = ListenLoop(IntentState(), StageTimer())
    loop.inject("scroll down")
    assert loop.inject("scroll down").version == 2


def test_inject_assigns_task_ids_when_not_given():
    loop = ListenLoop(IntentState(), StageTimer())
    a, b = loop.inject("a"), loop.inject("b")
    assert a.task_id and b.task_id and a.task_id != b.task_id


# ---------- stopping ----------

async def test_kill_flag_stops_before_next_block():
    killed = {"v": False}
    stt = FakeTranscriber([(0.0, "x")])
    events = []
    loop, intents, _, _ = make_loop(np.concatenate([quiet(0.5), voice(3.0), quiet(1.0)]), stt,
                                    killed=lambda: killed["v"], events=events)

    def on_event(e):
        events.append(e)
        killed["v"] = True  # kill right after speech starts

    loop._on_event = on_event
    await loop.run()
    assert [e.kind for e in events] == ["speech_start"]


async def test_run_without_source_waits_until_killed():
    killed = {"v": False}
    loop = ListenLoop(IntentState(), StageTimer(), killed=lambda: killed["v"])
    task = asyncio.create_task(loop.run())
    await asyncio.sleep(0.05)
    assert not task.done()
    killed["v"] = True
    await asyncio.wait_for(task, 0.5)


async def test_kill_switch_cancels_during_slow_transcription_instantly():
    stt = FakeTranscriber([(0.0, "x")], delay=2.0)
    listener = type("L", (), {"name": "fake", "reports_injected": True,
                              "start": lambda self, cb: setattr(self, "cb", cb), "stop": lambda self: None})()
    ks = KillSwitch(listeners=[lambda: listener])
    ks.arm(spare={asyncio.current_task()})
    audio = np.concatenate([quiet(0.5), voice(0.6), quiet(1.0)])
    events = []
    loop, _, _, _ = make_loop(audio, stt, threaded=True, killed=lambda: ks.killed, events=events)
    task = asyncio.create_task(loop.run())
    while not stt.started.is_set():
        await asyncio.sleep(0.005)
    start = time.perf_counter()
    threading.Thread(target=listener.cb).start()
    await asyncio.wait([task], timeout=0.5)
    # either the kill flag ends the loop between blocks or the cancellation lands mid-await
    assert task.done() and time.perf_counter() - start < 0.1
    assert not any(e.kind == "final" for e in events)


# ---------- review of the real-model replay ----------

def test_correction_after_a_pause_extends_the_previous_instruction(tracker):
    t, intents = tracker
    feed(t, final_text="Open notepad")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=1.6)
    assert feed(t, final_text="No, calculator") == ["bump"]
    assert intents.current.text == "Open notepad No, calculator" and intents.current.task_id == "utt-2"


def test_late_final_of_older_utterance_never_overwrites_newer_intent():
    intents = IntentState(clock=lambda: 0.0)
    t = IntentTracker(intents)
    t.begin_utterance("utt-1", start_ts=0.0)
    t.update("open notepad", 0.0, final=False, task_id="utt-1")
    t.end_utterance(end_ts=1.0, task_id="utt-1")
    t.begin_utterance("utt-2", start_ts=5.0)
    t.update("scroll down", 0.0, final=False, task_id="utt-2")
    assert t.update("Open Notepad.", 0.0, final=True, task_id="utt-1") == "stale"
    assert intents.current.text == "scroll down"


def test_late_final_still_applies_while_next_utterance_has_no_intent():
    intents = IntentState(clock=lambda: 0.0)
    t = IntentTracker(intents)
    t.begin_utterance("utt-1", start_ts=0.0)
    t.update("open note", 0.0, final=False, task_id="utt-1")
    t.end_utterance(end_ts=1.0, task_id="utt-1")
    t.begin_utterance("utt-2", start_ts=1.5)  # speech started, nothing transcribed yet
    assert t.update("Open Notepad.", 0.0, final=True, task_id="utt-1") == "revise"
    assert t.update("and type hello", 0.0, final=False, task_id="utt-2") == "bump"
    assert intents.current.text == "Open Notepad. and type hello"


async def test_slow_final_does_not_stall_audio_intake():
    stt = FakeTranscriber([(0.0, "scroll down")], delay=0.3)
    audio = np.concatenate([quiet(0.5), voice(0.6), quiet(0.8), voice(0.6), quiet(1.0)])
    loop, _, _, events = make_loop(audio, stt, threaded=True)
    await loop.run()
    order = [(e.kind, e.task_id) for e in events if e.kind in ("speech_start", "final")]
    assert order.index(("speech_start", "utt-0002")) < order.index(("final", "utt-0001"))
    assert [e.kind for e in events].count("final") == 2  # run() waits for pending finals before returning


async def test_final_reuses_last_partial_when_it_covered_all_speech():
    stt = FakeTranscriber([(0.0, "open notepad")])
    every_block = ListenConfig(partial_interval_ms=30)
    loop, _, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.0), quiet(1.0)]), stt, config=every_block)
    await loop.run()
    final = next(e for e in events if e.kind == "final")
    partial_calls = sum(1 for e in events if e.kind == "partial")
    assert len(stt.lengths) == partial_calls  # no extra transcription for the final
    assert final.text == "open notepad" and final.delay_ms == pytest.approx(300, abs=40)  # default silence


async def test_final_transcribes_when_speech_continued_after_the_last_partial():
    stt = FakeTranscriber([(0.0, "open notepad")])
    loop, _, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.0), quiet(1.0)]), stt,
                                   config=ListenConfig(partial_interval_ms=60_000))
    await loop.run()
    assert len(stt.lengths) == 1 and events[-1].kind == "final"


async def test_threaded_final_waits_for_the_covering_partial_instead_of_retranscribing():
    stt = FakeTranscriber([(0.0, "open notepad")], delay=0.05)
    src = ArraySource(np.concatenate([quiet(0.5), voice(0.6), quiet(1.0)]), RATE, block_ms=30, pace_s=0.03)
    intents, timer, events = IntentState(), StageTimer(), []
    loop = ListenLoop(intents, timer, stt, src, ListenConfig(partial_interval_ms=30), on_event=events.append,
                      clock=lambda: src.now, threaded=True)
    await loop.run()
    finals = [e for e in events if e.kind == "final"]
    assert len(finals) == 1 and finals[0].text == "open notepad"
    assert max(stt.lengths) <= 0.3 + 0.6 + 0.04  # the final never re-ran on audio with the tail


async def test_events_carry_the_intent_text_after_a_correction_across_a_pause():
    stt = FakeTranscriber([(0.0, "open notepad")])
    audio = np.concatenate([quiet(0.5), voice(0.8), quiet(0.9), voice(0.8), quiet(1.0)])
    second = FakeTranscriber([(0.0, "no, calculator")])
    loop, intents, _, events = make_loop(audio, stt)
    calls = {"n": 0}

    def transcribe(a):  # first utterance -> "open notepad", second -> "no, calculator"
        utterance = 1 if not any(e.kind == "speech_start" and e.task_id == "utt-0002" for e in events) else 2
        return (stt if utterance == 1 else second).transcribe(a)

    loop._stt = type("T", (), {"transcribe": staticmethod(transcribe)})()
    await loop.run()
    final = [e for e in events if e.kind == "final"][-1]
    assert final.text == "no, calculator"
    assert final.intent_text == "open notepad no, calculator" == intents.current.text


@pytest.mark.parametrize("before,after", [("turn on wifi", "turn off wifi"), ("scroll up", "scroll down")])
def test_short_opposite_words_still_bump(tracker, before, after):
    t, _ = tracker
    assert feed(t, before, after) == ["bump", "bump"]


# ---------- latency: shorter end-of-speech silence and stable partials ----------

def test_latency_defaults():
    c = ListenConfig()
    assert (c.silence_end_ms, c.stable_ms) == (300, 250)


async def test_default_silence_ends_speech_after_300_ms():
    stt = FakeTranscriber([(0.0, "open notepad")])
    loop, _, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.0), quiet(1.0)]), stt,
                                   config=ListenConfig(partial_interval_ms=60_000))
    await loop.run()
    final = next(e for e in events if e.kind == "final")
    assert final.delay_ms == pytest.approx(300, abs=40)


async def test_repeated_partial_text_is_marked_stable_before_the_final():
    stt = FakeTranscriber([(0.0, "open notepad")])  # every partial says the same
    loop, intents, timer, events = make_loop(np.concatenate([quiet(0.5), voice(1.5), quiet(1.0)]), stt)
    seen_stable_before_end = []
    loop._on_event = lambda e: (events.append(e), seen_stable_before_end.append(intents.current.stable)
                                if e.kind == "speech_end" else None)
    await loop.run()
    kinds = [e.kind for e in events]
    assert "stable" in kinds and kinds.index("stable") < kinds.index("speech_end")
    assert seen_stable_before_end == [True]
    task = intents.current.task_id
    assert timer.first(task, "first_partial").ts < timer.first(task, "stable_partial").ts < timer.first(task, "stt").ts


async def test_changing_partials_are_not_stable():
    calls = {"n": 0}

    class Growing:
        def transcribe(self, audio):
            calls["n"] += 1
            return " ".join(["word"] + [f"w{i}" for i in range(calls["n"])])

    config = ListenConfig(silence_end_ms=600, stable_ms=250, partial_interval_ms=300)
    src = ArraySource(np.concatenate([quiet(0.5), voice(1.5)]), RATE, 30)  # source ends while still speaking
    intents, timer, events = IntentState(), StageTimer(), []
    loop = ListenLoop(intents, timer, Growing(), src, config, on_event=events.append, clock=lambda: src.now,
                      threaded=False)
    await loop.run()
    assert "stable" not in [e.kind for e in events if e.kind != "final"]


async def test_pause_after_a_covering_partial_marks_stable_before_end_of_speech():
    stt = FakeTranscriber([(0.0, "open notepad")])
    config = ListenConfig(silence_end_ms=600, stable_ms=250, partial_interval_ms=30)
    loop, intents, timer, events = make_loop(np.concatenate([quiet(0.5), voice(0.4), quiet(1.0)]), stt,
                                             config=config)
    await loop.run()
    task = intents.current.task_id
    stable = timer.first(task, "stable_partial").ts
    end = timer.first(task, "speech_end").ts
    assert stable - end == pytest.approx(0.25, abs=0.04)  # 250 ms of silence, not the full 600 ms


async def test_stable_ms_is_configurable():
    stt = FakeTranscriber([(0.0, "open notepad")])
    config = ListenConfig(silence_end_ms=600, stable_ms=10_000, partial_interval_ms=300)
    loop, _, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.5), quiet(1.0)]), stt, config=config)
    await loop.run()
    assert "stable" not in [e.kind for e in events]


# ---------- only the current utterance is transcribed ----------

async def test_second_utterance_audio_excludes_the_first():
    stt = FakeTranscriber([(0.0, "scroll down")])
    audio = np.concatenate([quiet(0.5), voice(1.5), quiet(3.0), voice(0.5), quiet(1.0)])
    loop, _, _, events = make_loop(audio, stt)
    n_before = {"n": None}
    loop._on_event = lambda e: (events.append(e),
                                n_before.update(n=len(stt.lengths)) if e.kind == "speech_start" and e.task_id == "utt-0002" else None)
    await loop.run()
    second = stt.lengths[n_before["n"]:]
    assert second and max(second) <= 0.3 + 0.5 + 0.2 + 0.04


# ---------- short pauses inside one command ----------

def test_short_gap_joins_the_next_utterance_to_the_previous(tracker):
    t, intents = tracker
    feed(t, final_text="Click the")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=1.4)  # 400 ms pause: still the same sentence
    assert feed(t, "submit button") == ["bump"]
    assert intents.current.text == "Click the submit button"


def test_longer_gap_without_a_continuation_word_is_a_new_command(tracker):
    t, intents = tracker
    feed(t, final_text="Scroll down")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=2.0)
    feed(t, "scroll down")
    assert intents.current.text == "scroll down"


# ---------- transcribe at the pause, while waiting to confirm the end ----------

async def test_transcription_starts_as_soon_as_speech_pauses():
    audio = np.concatenate([quiet(0.5), voice(1.0), quiet(1.0)])
    src = ArraySource(audio, RATE, 30)
    calls = []

    class Recording:
        def transcribe(self, a):
            calls.append((src.now, len(a) / RATE))
            return "open notepad"

    intents, timer, events = IntentState(), StageTimer(), []
    loop = ListenLoop(intents, timer, Recording(), src, ListenConfig(partial_interval_ms=60_000),
                      on_event=events.append, clock=lambda: src.now, threaded=False)
    await loop.run()
    end = timer.first(intents.current.task_id, "speech_end").ts
    assert len(calls) == 1  # the pause transcription became the final
    assert calls[0][0] - end <= 0.09 + 0.031  # started after a 90 ms pause, not after the full 300 ms
    final = next(e for e in events if e.kind == "final")
    assert final.text == "open notepad" and final.delay_ms == pytest.approx(300, abs=40)


async def test_pause_transcription_runs_even_while_an_older_partial_is_in_flight():
    audio = np.concatenate([quiet(0.5), voice(0.6), quiet(1.0)])
    src = ArraySource(audio, RATE, 30, pace_s=0.03)
    n = {"calls": 0, "second_at": None}

    class SlowFirst:
        def transcribe(self, a):
            n["calls"] += 1
            if n["calls"] == 2:
                n["second_at"] = src.now
            if n["calls"] == 1:
                time.sleep(0.6)  # mid-speech partial, finishes after the pause transcription
                return "open"
            return "open notepad"

    intents, timer, events = IntentState(), StageTimer(), []
    loop = ListenLoop(intents, timer, SlowFirst(), src, ListenConfig(partial_interval_ms=300),
                      on_event=events.append, clock=lambda: src.now, threaded=True)
    await loop.run()
    partials = [e.text for e in events if e.kind == "partial"]
    assert partials[-1] == "open notepad" and "open" not in partials[partials.index("open notepad"):]
    final = next(e for e in events if e.kind == "final")
    assert final.text == "open notepad" and intents.current.text == "open notepad"
    assert n["calls"] == 2  # no third transcription for the final
    end = timer.first(intents.current.task_id, "speech_end").ts
    assert n["second_at"] - end <= 0.1  # started at the pause, not after the slow partial or the 300 ms


def test_pause_default():
    assert ListenConfig().pause_ms == 90


async def test_short_gaps_between_words_do_not_start_transcriptions():
    stt = FakeTranscriber([(0.0, "open notepad")])
    audio = np.concatenate([quiet(0.5), voice(0.3), quiet(0.06), voice(0.3), quiet(0.06), voice(0.3), quiet(1.0)])
    loop, _, _, events = make_loop(audio, stt, config=ListenConfig(partial_interval_ms=60_000))
    await loop.run()
    assert len(stt.lengths) == 1 and events[-1].kind == "final"


async def test_never_more_than_two_transcriptions_outstanding():
    class Slow:
        def transcribe(self, a):
            time.sleep(0.6)
            return "scroll down"

    state = {"now": 0, "max": 0}

    class Counting(ListenLoop):
        async def _transcribe(self, audio):  # submitted -> finished, including time queued
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
            try:
                return await super()._transcribe(audio)
            finally:
                state["now"] -= 1

    chunks = [quiet(0.5)] + [x for _ in range(8) for x in (voice(0.2), quiet(0.12))] + [quiet(1.0)]
    src = ArraySource(np.concatenate(chunks), RATE, 30, pace_s=0.03)
    loop = Counting(IntentState(), StageTimer(), Slow(), src, ListenConfig(partial_interval_ms=100),
                    clock=lambda: src.now, threaded=True)
    await loop.run()
    assert state["max"] <= 2  # nothing queues behind the two workers


@pytest.mark.parametrize("text", ["Open Notepad. No.", "open chrome and", "click submit, then", "open notepad, actually"])
async def test_unfinished_command_is_never_stable(text):
    stt = FakeTranscriber([(0.0, text)])
    loop, intents, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.5), quiet(1.0)]), stt,
                                         config=ListenConfig(silence_end_ms=700))
    await loop.run()
    assert "stable" not in [e.kind for e in events]
    assert events[-1].kind == "final" and intents.current.stable  # the final itself is still stable


# ---------- cost per utterance stays flat across a session ----------

class RealtimeSource:
    """Hands out blocks at real-time pace with real timestamps, like the microphone."""

    def __init__(self, audio, block_ms=30):
        self.audio, self.n = audio, int(RATE * block_ms / 1000)

    async def blocks(self):
        t0 = time.perf_counter()
        for i in range(0, len(self.audio) - self.n + 1, self.n):
            await asyncio.sleep(max(0.0, t0 + (i + self.n) / RATE - time.perf_counter()))
            yield self.audio[i:i + self.n], time.perf_counter()


async def test_transcription_cost_depends_only_on_each_utterance():
    lengths = []

    class CostByLength:  # 40 ms + 40 ms per second of audio, in a worker thread
        def transcribe(self, a):
            lengths.append(len(a) / RATE)
            time.sleep(0.04 + 0.04 * len(a) / RATE)
            return "open notepad"

    utterance_s = 0.6
    audio = np.concatenate([quiet(0.3)] + [x for _ in range(5) for x in (voice(utterance_s), quiet(0.9))])
    events = []
    loop = ListenLoop(IntentState(), StageTimer(), CostByLength(), RealtimeSource(audio), ListenConfig(),
                      on_event=events.append)
    await loop.run()
    delays = [e.delay_ms for e in events if e.kind == "final"]
    assert len(delays) == 5
    assert max(delays) - min(delays) < 60  # the fifth command is no slower than the first
    longest = 0.3 + utterance_s + 0.2 + 0.04  # preroll + speech + tail: never earlier utterances
    assert max(lengths) <= longest


async def test_transcription_runs_in_a_worker_thread_and_never_stalls_the_event_loop():
    import threading
    threads, gaps = [], []

    class Slow:
        def transcribe(self, a):
            threads.append(threading.current_thread())
            time.sleep(0.3)
            return "open notepad"

    async def ticker():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    tick = asyncio.create_task(ticker())
    audio = np.concatenate([quiet(0.3), voice(0.8), quiet(1.0)])
    await ListenLoop(IntentState(), StageTimer(), Slow(), RealtimeSource(audio), ListenConfig()).run()
    tick.cancel()
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert max(gaps) < 0.1  # 300 ms transcriptions never blocked the loop (screen capture shares it)


# ---------- merging utterances ----------

def test_merge_window_default_and_config():
    assert ListenConfig().merge_ms == 700
    intents = IntentState(clock=lambda: 0.0)
    t = IntentTracker(intents, merge_s=0.2)
    t.begin_utterance("utt-1", 0.0)
    t.update("Click the", ts=0.0, final=True)
    t.end_utterance(1.0)
    t.begin_utterance("utt-2", 1.4)  # 400 ms: inside the default window, outside this one
    t.update("submit button", ts=0.0, final=True)
    assert intents.current.text == "submit button"


@pytest.mark.parametrize("repeat", [["Open Notepad."], ["Open.", "Open Notepad."], ["open notepad"]])
def test_repeating_the_same_command_inside_the_window_never_duplicates_it(tracker, repeat):
    t, intents = tracker
    feed(t, final_text="Open Notepad.")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=1.3)
    feed(t, *repeat[:-1], final_text=repeat[-1])
    assert normalize(intents.current.text) == "open notepad"
    t.end_utterance(end_ts=2.0)
    t.begin_utterance("utt-3", start_ts=2.3)  # and a third time
    feed(t, "Open.", final_text="Open Notepad.")
    assert normalize(intents.current.text) == "open notepad"


def test_repeat_inside_the_window_is_still_a_new_instruction(tracker):
    t, intents = tracker
    feed(t, final_text="Scroll down")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=1.3)
    feed(t, final_text="Scroll down")
    assert intents.current.version == 2 and intents.current.task_id == "utt-2"


def test_real_continuation_inside_the_window_still_merges(tracker):
    t, intents = tracker
    feed(t, final_text="Open Notepad")
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=1.3)
    feed(t, "and type", final_text="and type hello")
    assert intents.current.text == "Open Notepad and type hello"


# ---------- stable partial timing ----------

async def test_stable_event_carries_the_time_speech_stopped():
    stt = FakeTranscriber([(0.0, "open notepad")])
    config = ListenConfig(silence_end_ms=600, stable_ms=250, partial_interval_ms=30)
    loop, intents, timer, events = make_loop(np.concatenate([quiet(0.5), voice(0.4), quiet(1.0)]), stt,
                                             config=config)
    await loop.run()
    stable = next(e for e in events if e.kind == "stable")
    end = timer.first(intents.current.task_id, "speech_end").ts
    assert stable.speech_ts == pytest.approx(end)
    assert stable.ts - stable.speech_ts == pytest.approx(0.25, abs=0.04)


# ---------- app-name correction ----------

async def test_transcripts_are_corrected_and_keep_the_raw_text():
    stt = FakeTranscriber([(0.0, "Open look bad.")])
    loop, intents, _, events = make_loop(np.concatenate([quiet(0.5), voice(1.0), quiet(1.0)]), stt)
    await loop.run()
    final = next(e for e in events if e.kind == "final")
    assert (final.raw_text, final.text) == ("Open look bad.", "Open Notepad.")
    assert intents.current.text == "Open Notepad."
    partial = next(e for e in events if e.kind == "partial")
    assert partial.text == "Open Notepad." and partial.raw_text == "Open look bad."


async def test_correction_can_be_switched_off():
    stt = FakeTranscriber([(0.0, "Open look bad.")])
    src = ArraySource(np.concatenate([quiet(0.5), voice(1.0), quiet(1.0)]), RATE, 30)
    intents, events = IntentState(), []
    loop = ListenLoop(intents, StageTimer(), stt, src, ListenConfig(), on_event=events.append,
                      clock=lambda: src.now, threaded=False, corrector=None)
    await loop.run()
    assert intents.current.text == "Open look bad."


def test_injected_text_is_never_corrected():
    intents = IntentState()
    ListenLoop(intents, StageTimer()).inject("Open look bad.")
    assert intents.current.text == "Open look bad."


def test_a_completed_instruction_is_never_merged_into(tracker):
    t, intents = tracker
    feed(t, final_text="Open Notepad")
    intents.complete(intents.current.version)  # the agent finished it
    t.end_utterance(end_ts=1.0)
    t.begin_utterance("utt-2", start_ts=1.3)  # inside the merge window
    feed(t, final_text="and type hello")
    assert intents.current.text == "and type hello" and not intents.current.done
