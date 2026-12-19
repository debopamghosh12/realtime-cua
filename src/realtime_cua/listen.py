"""Listen loop: microphone -> VAD -> streaming speech-to-text -> IntentState.

While someone speaks, the growing utterance is re-transcribed every
``partial_interval_ms`` (partial transcripts). When they stop for
``silence_end_ms`` the utterance is transcribed once more (final transcript).

``IntentTracker`` decides what each transcript does to ``IntentState``:
- the first transcript of an utterance starts a new intent (version bump);
- growing or slightly re-worded partials only revise its text;
- a correction ("open Notepad... no, Calculator") or replaced content bumps again.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Callable

import numpy as np

from realtime_cua.appnames import AppNameCorrector
from realtime_cua.audio import AudioSource
from realtime_cua.state import Intent, IntentState
from realtime_cua.stt import Transcriber, is_noise_transcript, normalize
from realtime_cua.timing import StageTimer
from realtime_cua.vad import EnergyVAD

log = logging.getLogger(__name__)

CORRECTION_MARKERS = tuple(m.split() for m in (
    "no", "nope", "actually", "wait", "i mean", "sorry", "scratch that", "instead", "not that", "rather",
))
CONTINUATION_WORDS = frozenset({"and", "then", "also", "plus"})


# ---------- intent decisions ----------

def _same_word(a: str, b: str) -> bool:
    return a == b or SequenceMatcher(None, a, b).ratio() >= 0.8


def _unfinished(text: str) -> bool:
    """True if the command ends with a word that announces more ("and", "then", "no", "i mean")."""
    words = normalize(text).split()
    if not words:
        return True
    if words[-1] in CONTINUATION_WORDS:
        return True
    return any(words[-len(m):] == m for m in CORRECTION_MARKERS)


def _correction_after(words: list[str], seen: int) -> bool:
    """A correction marker followed by at least one word, where that word is new since ``seen`` words."""
    for i in range(len(words)):
        for marker in CORRECTION_MARKERS:
            end = i + len(marker)
            if words[i:end] == marker and seen <= end < len(words):
                return True
    return False


@dataclass
class _UtteranceIntent:
    start_ts: float
    prev_task: str | None  # the utterance just before, if this one started soon enough to extend it
    joined: bool = False  # started inside the merge window: may be the rest of the same sentence
    has_intent: bool = False
    base: str | None = None  # the earlier instruction this utterance extends, if any
    prefix: str = ""
    last_norm: str = ""
    seen_words: int = 0  # word count at the last bump


def _is_repeat(text: str, base: str) -> bool:
    """True if ``text`` says (the start of) ``base`` again: "Open." or "Open Notepad" after "Open Notepad"."""
    new, old = normalize(text), normalize(base)
    return bool(new) and (old + " ").startswith(new + " ")


class IntentTracker:
    """Turns transcripts into IntentState bumps and revisions, one utterance at a time.

    Transcripts may arrive late (a final is computed in the background while the
    next utterance has already started), so state is kept per utterance and a late
    transcript never overwrites an intent that a newer utterance already set.

    Merging utterances into one instruction. The end of speech is a short silence
    (300 ms), so one spoken sentence can arrive as several utterances: "Open Chrome,"
    [pause] "and search for weather". An utterance extends the previous instruction,
    as "<previous text> <new text>", only when all of these hold:

    * the previous instruction came from the utterance just before this one (nothing
      newer replaced it) and the agent has not finished it (``Intent.done``), and
    * either this utterance started within ``merge_s`` (default 0.7 s) of the end of
      the previous one, or it starts with a continuation or correction word ("and",
      "then", "no", "actually", ...) and started within ``continuation_window_s``
      (2 s) of it: "Open Notepad." [1 s] "No, Calculator." is one corrected command, and
    * it does not just repeat the previous instruction. "Open Notepad" said again,
      or its start ("Open."), is a new instruction with that text, never
      "Open Notepad. Open Notepad.". This is checked on every partial, because
      "Open." can grow into a repeat or into something new.

    Anything else, including every utterance after the windows, is a new instruction.
    """

    def __init__(self, intents: IntentState, continuation_window_s: float = 2.0, merge_s: float = 0.7,
                 keep: int = 8) -> None:
        self._intents = intents
        self._window = continuation_window_s
        self._merge = merge_s
        self._keep = keep
        self._utts: dict[str, _UtteranceIntent] = {}
        self._latest: str | None = None
        self._last_end: tuple[str, float] | None = None

    def begin_utterance(self, task_id: str, start_ts: float) -> None:
        prev = self._last_end
        gap = None if prev is None else start_ts - prev[1]
        follows = gap is not None and gap <= self._window
        joined = gap is not None and gap <= self._merge
        self._utts[task_id] = _UtteranceIntent(start_ts, prev[0] if follows else None, joined)
        self._latest = task_id
        while len(self._utts) > self._keep:
            self._utts.pop(next(iter(self._utts)))

    def end_utterance(self, end_ts: float, task_id: str | None = None) -> None:
        tid = task_id or self._latest
        if tid is not None:
            self._last_end = (tid, end_ts)

    def reset(self) -> None:
        """Forget the previous utterance (e.g. after a text injection)."""
        self._last_end = None

    def update(self, text: str, ts: float, final: bool, task_id: str | None = None) -> str:
        """Apply a transcript; returns "bump", "revise", "none" (noise) or "stale" (superseded)."""
        tid = task_id or self._latest
        u = self._utts.get(tid) if tid else None
        if u is None or is_noise_transcript(text):
            return "none"
        current = self._intents.current
        if u.has_intent and current.task_id != tid:
            return "stale"
        if not u.has_intent and self._is_newer(current.task_id, u):
            return "stale"
        if not u.has_intent:
            words = normalize(text).split()
            starter = words[0] in CONTINUATION_WORDS or any(words[:len(m)] == m for m in CORRECTION_MARKERS)
            if ((starter or u.joined) and u.prev_task is not None and current.task_id == u.prev_task
                    and not current.done):  # a finished instruction is never extended
                u.base = current.text.strip()
            u.prefix = self._prefix_for(u, text)
            return self._bump(tid, u, u.prefix + text.strip(), ts, final)
        u.prefix = self._prefix_for(u, text)
        full = u.prefix + text.strip()
        if full == current.text and not final:
            return "none"  # nothing new (and keeps a stable mark in place)
        if self._meaningful_change(u, normalize(full)):
            return self._bump(tid, u, full, ts, final)
        self._intents.revise(full, ts, final=final)
        u.last_norm = normalize(full)
        return "revise"

    @staticmethod
    def _prefix_for(u: _UtteranceIntent, text: str) -> str:
        if u.base is None or _is_repeat(text, u.base):
            return ""
        return u.base + " "

    def _is_newer(self, other_task: str | None, u: _UtteranceIntent) -> bool:
        other = self._utts.get(other_task) if other_task else None
        return other is not None and other is not u and other.start_ts > u.start_ts

    def _bump(self, tid: str, u: _UtteranceIntent, full: str, ts: float, final: bool) -> str:
        self._intents.set(full, ts, tid, final=final)
        u.has_intent = True
        u.last_norm = normalize(full)
        u.seen_words = len(u.last_norm.split())
        return "bump"

    @staticmethod
    def _meaningful_change(u: _UtteranceIntent, new: str) -> bool:
        old = u.last_norm
        if old == new or old.replace(" ", "") == new.replace(" ", ""):
            return False
        ow, nw = old.split(), new.split()
        if _correction_after(nw, u.seen_words):
            return True
        k = 0
        while k < min(len(ow), len(nw)) and _same_word(ow[k], nw[k]):
            k += 1
        if k == len(ow):  # pure extension
            return False
        substituted_mid = len(ow) - k == 2 and len(nw) > k + 1 and _same_word(ow[k + 1], nw[k + 1])
        if len(ow) - k <= 2 and k < len(nw) and not substituted_mid:
            # only the last word or two changed: the ASR re-hearing what was being said
            # ("open calc" -> "open calculator", "open node path" -> "open notepad")
            old_tail = "".join(ow[k:])
            new_tail = "".join(nw[k:])[:len(old_tail)]
            if new_tail.startswith(old_tail) or SequenceMatcher(None, old_tail, new_tail).ratio() >= 0.6:
                return False
        return True


# ---------- loop ----------

@dataclass(frozen=True)
class ListenConfig:
    sample_rate: int = 16000
    block_ms: int = 30
    silence_end_ms: int = 300  # silence that ends an utterance
    min_speech_ms: int = 200  # shorter voiced bursts (clicks, bumps) are discarded
    preroll_ms: int = 300  # audio kept from before speech starts, so the first syllable isn't cut
    partial_interval_ms: int = 300
    tail_ms: int = 200  # audio kept after the last voiced block for the final transcript
    max_utterance_s: float = 15.0
    continuation_window_s: float = 2.0  # "...and type hello" after a pause this short extends the last command
    merge_ms: int = 700  # an utterance starting this soon after the last one may continue it (see IntentTracker)
    pause_ms: int = 90  # silence this long starts transcribing everything said so far
    stable_ms: int = 250  # partial text unchanged this long (or this much silence after it) = stable


_DEFAULT = object()  # "use the default" marker, so None can mean "off"


@dataclass(frozen=True)
class TranscriptEvent:
    kind: str  # speech_start | partial | speech_end | final | discarded | injected
    text: str
    ts: float
    task_id: str | None
    version: int
    revision: int
    decision: str | None = None  # bump | revise | none | stale
    delay_ms: float | None = None  # final only: end of speech -> final transcript
    intent_text: str = ""  # the instruction after this event (may include an earlier utterance)
    speech_ts: float | None = None  # stable only: when the last speech was heard
    raw_text: str = ""  # partial/final: the transcript before app-name correction


@dataclass
class _Utterance:
    task_id: str
    start_ts: float
    blocks: list[np.ndarray] = field(default_factory=list)
    n_samples: int = 0
    voiced_ms: float = 0.0
    silence_ms: float = 0.0
    last_voiced_ts: float = 0.0
    last_voiced_end: int = 0
    confirmed: bool = False
    ended: bool = False
    had_partial: bool = False
    next_partial_at: float = 0.0
    last_partial_end: int = 0  # voiced samples covered by the last partial
    partial_text: tuple[int, str] | None = None  # (samples covered, text) of the last finished partial
    applied_cover: int = -1  # samples covered by the latest partial applied to the intent
    stable_norm: str = ""  # normalized text of the latest partial, and when it first appeared
    stable_since: float = 0.0
    stable_marked: bool = False
    partial_task: asyncio.Task | None = None

    def add(self, block: np.ndarray) -> None:
        self.blocks.append(block)
        self.n_samples += len(block)

    def audio(self, end: int | None = None) -> np.ndarray:
        audio = np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32)
        return audio if end is None else audio[:end]


class ListenLoop:
    def __init__(
        self,
        intents: IntentState,
        timer: StageTimer,
        transcriber: Transcriber | None = None,
        source: AudioSource | None = None,
        config: ListenConfig = ListenConfig(),
        killed: Callable[[], bool] = lambda: False,
        on_event: Callable[[TranscriptEvent], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        threaded: bool = True,
        vad: EnergyVAD | None = None,
        corrector: AppNameCorrector | None = _DEFAULT,
    ) -> None:
        self._intents = intents
        self._timer = timer
        self._stt = transcriber
        self._source = source
        self.config = config
        self._killed = killed
        self._on_event = on_event or (lambda e: None)
        self._clock = clock
        self._threaded = threaded
        # Fixes misheard app names in transcripts (not in injected text); None turns it off.
        self._corrector = AppNameCorrector() if corrector is _DEFAULT else corrector
        self._vad = vad or EnergyVAD(block_ms=config.block_ms)
        self._tracker = IntentTracker(intents, config.continuation_window_s, config.merge_ms / 1000.0)
        self._ids = itertools.count(1)
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, config.preroll_ms // config.block_ms))
        self._u: _Utterance | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._outstanding = 0  # transcriptions submitted and not finished (at most 2: one per worker)
        self._last_final: asyncio.Task | None = None  # finals run in the background, applied in order

    # ----- text injection (benchmark, no mic) -----

    def inject(self, text: str, task_id: str | None = None, ts: float | None = None) -> Intent:
        """Feed an exact command as if it had just been spoken and transcribed."""
        ts = self._clock() if ts is None else ts
        task_id = task_id or self._new_task_id()
        for stage in ("speech_start", "speech_end", "stt"):
            self._timer.mark(task_id, stage, ts=ts)
        self._tracker.reset()
        intent = self._intents.set(text, ts, task_id, final=True)
        self._emit("injected", text, ts, task_id, decision="bump")
        return intent

    # ----- microphone -----

    async def run(self) -> None:
        """Consume the audio source until it ends, the kill flag is set or the task is cancelled."""
        if self._source is None:
            while not self._killed():
                await asyncio.sleep(0.02)
            return
        if self._stt is None:
            raise ValueError("a transcriber is required when listening to audio")
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stt") if self._threaded else None
        try:
            async with contextlib.aclosing(self._source.blocks()) as blocks:
                async for block, ts in blocks:
                    if self._killed():
                        break
                    await self._feed(block, ts)
                    if self._killed():
                        break
                else:
                    if self._u is not None:
                        await self._end(self._u)
                    if self._last_final is not None:
                        await self._last_final
        finally:
            if self._last_final is not None and not self._last_final.done():
                self._last_final.cancel()
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)

    async def _feed(self, block: np.ndarray, ts: float) -> None:
        cfg = self.config
        dur_ms = len(block) / cfg.sample_rate * 1000.0
        speech = self._vad.is_speech(block)
        u = self._u
        if u is None:
            if not speech:
                self._preroll.append(block)
                return
            u = self._u = _Utterance(self._new_task_id(), start_ts=ts - dur_ms / 1000.0)
            for b in self._preroll:
                u.add(b)
            self._preroll.clear()
            u.next_partial_at = u.start_ts + cfg.partial_interval_ms / 1000.0
        u.add(block)
        if speech:
            u.voiced_ms += dur_ms
            u.silence_ms = 0.0
            u.last_voiced_ts, u.last_voiced_end = ts, u.n_samples
        else:
            u.silence_ms += dur_ms
            covered = u.partial_text is not None and u.partial_text[0] == u.last_voiced_end
            if (u.confirmed and not u.stable_marked and covered and u.silence_ms >= cfg.stable_ms
                    and not is_noise_transcript(u.partial_text[1])):
                self._mark_stable(u, self._clock(), u.partial_text[1])  # the speaker paused after it
        if not u.confirmed and u.voiced_ms >= cfg.min_speech_ms:
            u.confirmed = True
            self._tracker.begin_utterance(u.task_id, u.start_ts)
            self._timer.mark(u.task_id, "speech_start", ts=u.start_ts)
            self._emit("speech_start", "", u.start_ts, u.task_id)
        if u.silence_ms >= cfg.silence_end_ms or ts - u.start_ts >= cfg.max_utterance_s:
            await self._end(u)
            return
        if not u.confirmed or u.last_voiced_end <= u.last_partial_end:
            return  # only new voiced audio is worth a transcription, never the silence after it
        idle = u.partial_task is None or u.partial_task.done()
        # A pause may be the end: transcribe everything said so far right away, while the
        # silence is being confirmed, so that result can become the stable partial and the final.
        paused = u.silence_ms >= cfg.pause_ms  # may overlap one partial that is still running
        due = ts >= u.next_partial_at and idle
        if self._outstanding < 2 and (paused or due):
            u.next_partial_at = ts + cfg.partial_interval_ms / 1000.0
            u.last_partial_end = u.last_voiced_end
            tail = int(cfg.tail_ms * cfg.sample_rate / 1000) if paused else 0
            audio = u.audio(end=min(u.n_samples, u.last_voiced_end + tail))
            if self._threaded:
                u.partial_task = asyncio.create_task(self._partial(u, audio, u.last_partial_end))
            else:
                await self._partial(u, audio, u.last_partial_end)

    async def _transcribe(self, audio: np.ndarray) -> str:
        if self._executor is None:
            return self._stt.transcribe(audio)
        self._outstanding += 1
        try:
            return await asyncio.get_running_loop().run_in_executor(self._executor, self._stt.transcribe, audio)
        finally:
            self._outstanding -= 1

    async def _partial(self, u: _Utterance, audio: np.ndarray, covers: int) -> str:
        text = await self._transcribe(audio)
        if covers < u.applied_cover:
            return text  # an older partial finished after a newer one: drop it
        u.applied_cover = covers
        u.partial_text = (covers, text)
        if u.ended or not text or is_noise_transcript(text):
            return text
        now = self._clock()
        if not u.had_partial:
            u.had_partial = True
            self._timer.mark(u.task_id, "first_partial", ts=now)
        raw, text = text, self._correct(text)
        decision = self._tracker.update(text, now, final=False, task_id=u.task_id)
        self._emit("partial", text, now, u.task_id, decision=decision, raw_text=raw)
        norm = normalize(text)
        if norm != u.stable_norm:
            u.stable_norm, u.stable_since, u.stable_marked = norm, now, False
        elif not u.stable_marked and now - u.stable_since >= self.config.stable_ms / 1000.0:
            self._mark_stable(u, now, text)  # the same words held while more audio came in
        return text

    def _mark_stable(self, u: _Utterance, now: float, text: str) -> None:
        current = self._intents.current
        if _unfinished(current.text):
            return  # "... no", "... and": the speaker is mid-correction or mid-sentence
        if current.task_id != u.task_id or self._intents.mark_stable(current.version) is None:
            return  # a newer utterance owns the intent
        u.stable_marked = True
        self._timer.mark(u.task_id, "stable_partial", ts=now)
        self._emit("stable", text, now, u.task_id, speech_ts=u.last_voiced_ts)

    async def _end(self, u: _Utterance) -> None:
        u.ended = True
        self._u = None
        self._preroll.clear()
        if not u.confirmed:
            self._emit("discarded", "", u.last_voiced_ts, None)
            return
        self._timer.mark(u.task_id, "speech_end", ts=u.last_voiced_ts)
        self._tracker.end_utterance(u.last_voiced_ts, task_id=u.task_id)
        self._emit("speech_end", "", u.last_voiced_ts, u.task_id)
        if u.last_partial_end == u.last_voiced_end and u.last_partial_end > 0:
            # the last partial already heard every voiced sample: its text is the final
            source: asyncio.Task | str | np.ndarray = (
                u.partial_text[1] if u.partial_text and u.partial_text[0] == u.last_voiced_end else u.partial_task)
        else:
            tail = int(self.config.tail_ms * self.config.sample_rate / 1000)
            source = u.audio(end=u.last_voiced_end + tail)
        if self._threaded:  # keep reading audio while the final is transcribed
            self._last_final = asyncio.create_task(self._final(u, source, self._last_final))
        else:
            await self._final(u, source, None)

    async def _final(self, u: _Utterance, source, previous: asyncio.Task | None) -> None:
        if isinstance(source, str):
            text = source
        elif isinstance(source, asyncio.Task):
            text = await source
        else:
            text = await self._transcribe(source)
        if previous is not None:
            await previous  # apply finals in the order the utterances ended
        now = self._clock()
        self._timer.mark(u.task_id, "stt", ts=now)
        raw, text = text, self._correct(text)
        decision = self._tracker.update(text, now, final=True, task_id=u.task_id)
        self._emit("final", text, now, u.task_id, decision=decision, delay_ms=(now - u.last_voiced_ts) * 1000.0,
                   raw_text=raw)

    # ----- helpers -----

    def _correct(self, text: str) -> str:
        return self._corrector.correct(text).text if self._corrector is not None else text

    def _new_task_id(self) -> str:
        return f"utt-{next(self._ids):04d}"

    def _emit(self, kind: str, text: str, ts: float, task_id: str | None, **extra) -> None:
        i = self._intents.current
        self._on_event(TranscriptEvent(kind, text, ts, task_id, i.version, i.revision, intent_text=i.text, **extra))
