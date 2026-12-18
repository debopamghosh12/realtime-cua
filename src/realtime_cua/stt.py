"""Speech-to-text: faster-whisper on CPU, plus transcript normalization."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

# Whisper tends to "hear" these in noise or breath; a transcript that is only one of them is dropped.
NOISE_TRANSCRIPTS = frozenset({
    "", "you", "thank you", "thanks", "thank you for watching", "thanks for watching", "bye", "bye bye",
    "uh", "um", "hmm", "mm", "ah", "oh",
})

# Words the recognizer should expect: app names and the actions the agent performs.
DEFAULT_VOCABULARY = (
    "Notepad", "Calculator", "Chrome", "Settings", "File Explorer",
    "click", "double click", "type", "scroll", "open", "close", "button", "tab",
)
HINT_MODES = ("prompt", "hotwords", "none")

_BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_NON_WORD = re.compile(r"[^\w\s']+")


def normalize(text: str) -> str:
    """Lowercase, drop [tags]/(sounds) and punctuation, collapse whitespace."""
    text = _BRACKETED.sub(" ", text.lower())
    return " ".join(_NON_WORD.sub(" ", text).split())


def is_noise_transcript(text: str) -> bool:
    words = normalize(text).split()
    if len(words) >= 3 and len(set(words)) == 1:  # "click, click, click": a hint word hallucinated on noise
        return True
    return " ".join(words) in NOISE_TRANSCRIPTS


@dataclass
class TranscriptionStats:
    """Whisper calls since start-up (warm-up excluded)."""
    calls: int = 0
    audio_s: float = 0.0  # seconds of audio transcribed
    busy_s: float = 0.0  # seconds spent transcribing
    last: tuple[float, float] | None = None  # (audio seconds, seconds taken) of the latest call

    @property
    def ms_per_audio_s(self) -> float:
        return 1000.0 * self.busy_s / self.audio_s if self.audio_s else 0.0

    @property
    def ms_per_call(self) -> float:
        return 1000.0 * self.busy_s / self.calls if self.calls else 0.0


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> str:
        """16 kHz mono float32 -> text."""


class WhisperTranscriber:
    def __init__(self, model: str = "tiny.en", device: str = "cpu", compute_type: str = "int8",
                 num_workers: int = 2, model_factory: Callable | None = None,
                 vocabulary: tuple[str, ...] = DEFAULT_VOCABULARY, hint: str = "prompt", warmup: bool = True,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        """``hint``: "prompt" passes the vocabulary as initial_prompt (default), "hotwords" as
        faster-whisper hotwords, "none" disables it. hotwords made tiny.en hallucinate the hint
        words on background noise in testing; the prompt did not."""
        if hint not in HINT_MODES:
            raise ValueError(f"hint must be one of {HINT_MODES}")
        if model_factory is None:
            from faster_whisper import WhisperModel as model_factory
        # num_workers=2 lets a final transcription run while a partial is still in flight.
        self._model = model_factory(model, device=device, compute_type=compute_type, num_workers=num_workers)
        self.model_name = model
        words = ", ".join(vocabulary)
        self._hint_kwargs: dict[str, str] = {}
        if hint == "prompt" and vocabulary:
            self._hint_kwargs["initial_prompt"] = f"Voice commands for a Windows PC: {words}."
        elif hint == "hotwords" and vocabulary:
            self._hint_kwargs["hotwords"] = words
        self._clock = clock
        self._lock = threading.Lock()  # calls come from two worker threads
        if warmup:
            self.warmup()
        self.stats = TranscriptionStats()

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        start = self._clock()
        segments, _info = self._model.transcribe(
            audio, language="en", beam_size=1, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True, **self._hint_kwargs,
        )
        text = "".join(seg.text for seg in segments).strip()  # segments decode lazily: time includes them
        taken, audio_s = self._clock() - start, len(audio) / 16000
        stats = getattr(self, "stats", None)  # not counted during warm-up
        if stats is not None:
            with self._lock:
                stats.calls += 1
                stats.audio_s += audio_s
                stats.busy_s += taken
                stats.last = (audio_s, taken)
        return text

    def warmup(self) -> None:
        """Run once on silence so the first real utterance doesn't pay the start-up cost."""
        self.transcribe(np.zeros(16000, dtype=np.float32))
