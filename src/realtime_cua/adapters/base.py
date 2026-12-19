"""What every model adapter yields and raises."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol

from realtime_cua.actions import Action


@dataclass(frozen=True)
class FirstChunk:
    """The first piece of the response arrived (the "first token" stage)."""
    ts: float


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.thought_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
                     self.thought_tokens + other.thought_tokens, self.cached_tokens + other.cached_tokens)


class AdapterError(Exception):
    """The request failed. ``retryable``: worth trying again (timeouts, 5xx, rate limits)."""

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class RateLimited(AdapterError):
    """HTTP 429. ``retry_after``: seconds the server asked us to wait, if it said."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message, retryable=True)
        self.retry_after = retry_after


StreamItem = FirstChunk | Action | Usage


class ModelAdapter(Protocol):
    def stream_actions(self, jpeg: bytes, turn_text: str, frame_id: int, intent_version: int,
                       screen_wh: tuple[int, int]) -> AsyncIterator[StreamItem]:
        """Yield ``FirstChunk`` once, then each valid ``Action`` the moment it is complete,
        then one ``Usage``. Invalid function calls are logged and skipped, never raised.
        Raises ``AdapterError`` on API or transport failure; cancelling closes the stream."""
