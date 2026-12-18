"""Energy-based voice activity detection with an adaptive noise floor."""

from __future__ import annotations

import numpy as np


class EnergyVAD:
    """A block is speech when its RMS exceeds both ``min_rms`` and ``ratio`` x the noise floor.

    The floor starts at no more than ``initial_floor`` (so speech at the very start is
    still detected), learns only from non-speech blocks, and re-baselines when "speech"
    runs continuously for ``max_speech_run_s`` (a fan or hum that just switched on).
    """

    def __init__(self, block_ms: int = 30, min_rms: float = 0.006, ratio: float = 3.0,
                 initial_floor: float = 0.01, alpha: float = 0.05, max_speech_run_s: float = 10.0) -> None:
        self.min_rms = min_rms
        self.ratio = ratio
        self.initial_floor = initial_floor
        self.alpha = alpha
        self.max_run_blocks = max(1, int(max_speech_run_s * 1000 / block_ms))
        self.floor: float | None = None
        self._run = 0

    def is_speech(self, block: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64)))) if len(block) else 0.0
        if self.floor is None:
            self.floor = min(rms, self.initial_floor)
        speech = rms > max(self.min_rms, self.ratio * self.floor)
        if speech:
            self._run += 1
            if self._run >= self.max_run_blocks:  # too long to be one utterance: it's background
                self.floor, self._run = rms, 0
        else:
            self._run = 0
            self.floor += self.alpha * (rms - self.floor)
        return speech
