"""Speech-to-text: faster-whisper on CPU, plus transcript normalization."""

from __future__ import annotations

import re
from typing import Callable, Protocol

import numpy as np

# Whisper tends to "hear" these in noise or breath; a transcript that is only one of them is dropped.
NOISE_TRANSCRIPTS = frozenset({
    "", "you", "thank you", "thanks", "thank you for watching", "thanks for watching", "bye", "bye bye",
    "uh", "um", "hmm", "mm", "ah", "oh",
})

_BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_NON_WORD = re.compile(r"[^\w\s']+")


def normalize(text: str) -> str:
    """Lowercase, drop [tags]/(sounds) and punctuation, collapse whitespace."""
    text = _BRACKETED.sub(" ", text.lower())
    return " ".join(_NON_WORD.sub(" ", text).split())


def is_noise_transcript(text: str) -> bool:
    return normalize(text) in NOISE_TRANSCRIPTS


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> str:
        """16 kHz mono float32 -> text."""


class WhisperTranscriber:
    def __init__(self, model: str = "base.en", device: str = "cpu", compute_type: str = "int8",
                 num_workers: int = 2, model_factory: Callable | None = None) -> None:
        if model_factory is None:
            from faster_whisper import WhisperModel as model_factory
        # num_workers=2 lets a final transcription run while a partial is still in flight.
        self._model = model_factory(model, device=device, compute_type=compute_type, num_workers=num_workers)
        self.model_name = model

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        segments, _info = self._model.transcribe(
            audio, language="en", beam_size=1, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True,
        )
        return "".join(seg.text for seg in segments).strip()

    def warmup(self) -> None:
        """Run once on silence so the first real utterance doesn't pay the start-up cost."""
        self.transcribe(np.zeros(16000, dtype=np.float32))
