"""Gemini adapter: one persistent google-genai client, streamed function calls.

Uses ``client.aio.models.generate_content_stream``. Measured against gemini-3.8-flash
(2026-12-19): each function call arrives complete in its own chunk, about 50 ms apart,
so every call is turned into an ``Action`` and yielded the moment its chunk arrives.
Streaming of partial call arguments (``stream_function_call_arguments``) is documented
as not supported on the Gemini API, so there is nothing to reassemble.

The system prompt and tool list are fixed and built once. Implicit caching applies to
a shared prefix only above the model's minimum (4,096 tokens for Flash); this request
is about 1,400 tokens, so nothing is cached today and ``Usage.cached_tokens`` shows it
if that ever changes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

from realtime_cua.actions import ActionError, declarations, parse_action
from realtime_cua.adapters.base import AdapterError, FirstChunk, RateLimited, StreamItem, Usage
from realtime_cua.prompts import PROMPTS, SYSTEM_PROMPT

log = logging.getLogger(__name__)

# "lowest": the lowest setting the model accepts, found once per model by trying
# LOWEST_ORDER in turn ("off" = thinking_budget 0; gemini-3.8-flash rejects both "off"
# and "minimal" and ends up on "low").
THINKING_LEVELS = ("lowest", "off", "minimal", "low", "medium", "high")
LOWEST_ORDER = ("off", "minimal", "low")
_LOWEST: dict[str, str] = {}  # model -> lowest accepted setting, shared by every adapter in the process


def thinking_config(setting: str):
    from google.genai import types
    if setting == "off":
        return types.ThinkingConfig(thinking_budget=0)
    return types.ThinkingConfig(thinking_level=setting)


@dataclass(frozen=True)
class GeminiSettings:
    api_key: str
    # chosen from the model probe (scripts/probe_models.py, 2026-12-19): ~1 s to first action
    model: str = "gemini-3.5-flash-lite"
    thinking_level: str = "minimal"  # the lowest gemini-3.5-flash-lite accepts; see THINKING_LEVELS
    temperature: float = 0.1
    system_prompt: str = SYSTEM_PROMPT
    use_plan: bool = True  # offer plan(steps=[...]); the system prompt must describe it
    timeout_s: float = 60.0  # whole HTTP request
    first_chunk_timeout_s: float = 30.0  # nothing back at all after this long: give up and retry

    def __post_init__(self) -> None:
        if self.thinking_level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {THINKING_LEVELS}, got {self.thinking_level!r}")

    @classmethod
    def from_env(cls, dotenv: bool = True) -> "GeminiSettings":
        """GEMINI_API_KEY (required), GEMINI_MODEL, GEMINI_THINKING_LEVEL, from the environment or .env."""
        if dotenv:
            from dotenv import find_dotenv, load_dotenv
            load_dotenv(find_dotenv(usecwd=True))
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key or key == "your-gemini-api-key-here":
            raise ValueError("GEMINI_API_KEY is not set (put it in .env)")
        use_plan = os.environ.get("GEMINI_USE_PLAN", "1").strip().lower() not in ("0", "false", "no", "off")
        return cls(api_key=key, model=os.environ.get("GEMINI_MODEL", cls.model),
                   thinking_level=os.environ.get("GEMINI_THINKING_LEVEL", cls.thinking_level),
                   use_plan=use_plan, system_prompt=SYSTEM_PROMPT if use_plan else PROMPTS["v2"])


def _make_client(settings: GeminiSettings, factory: Callable[..., Any] | None):
    from google.genai import types
    if factory is None:
        from google import genai
        factory = genai.Client
    # One attempt per call: the infer loop owns retries and backoff, so a cancel or an
    # Esc is never stuck behind the SDK's own retry sleeps.
    options = types.HttpOptions(timeout=int(settings.timeout_s * 1000),
                                retry_options=types.HttpRetryOptions(attempts=1))
    return factory(api_key=settings.api_key, http_options=options)


def _config(settings: GeminiSettings, thinking: str):
    from google.genai import types
    tools = [types.Tool(function_declarations=[
        types.FunctionDeclaration(name=d["name"], description=d["description"],
                                  parameters_json_schema=d["parameters"])
        for d in declarations(settings.use_plan)])]
    return types.GenerateContentConfig(
        system_instruction=settings.system_prompt,
        temperature=settings.temperature,
        tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        # ANY: the reply is always function calls (wait or done when there is nothing to do).
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
        thinking_config=thinking_config(thinking),
    )


def _retry_after(details: Any) -> float | None:
    """Seconds from a google.rpc.RetryInfo detail ("retryDelay": "12s"), if the error has one."""
    try:
        for d in details.get("error", {}).get("details", []) or []:
            delay = d.get("retryDelay")
            if delay:
                m = re.fullmatch(r"([\d.]+)s", str(delay))
                if m:
                    return float(m.group(1))
    except AttributeError:
        pass
    return None


def _wrap(exc: BaseException) -> AdapterError:
    from google.genai import errors
    if isinstance(exc, errors.APIError):
        code = exc.code or 0
        message = f"Gemini API {code} {exc.status or ''}: {exc.message or ''}".strip()
        if code == 429:
            return RateLimited(message, retry_after=_retry_after(exc.details))
        return AdapterError(message, retryable=code >= 500 or code == 408, code=code)
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return AdapterError(f"Gemini request timed out ({exc})", retryable=True, timeout=True)
    return AdapterError(f"Gemini transport error: {type(exc).__name__}: {exc}", retryable=True)


def _is_transport_error(exc: BaseException) -> bool:
    try:
        import httpx
        if isinstance(exc, httpx.HTTPError):
            return True
    except ImportError:  # pragma: no cover
        pass
    return isinstance(exc, (OSError, ConnectionError, TimeoutError, asyncio.TimeoutError))


class GeminiAdapter:
    def __init__(self, settings: GeminiSettings, client: Any = None,
                 client_factory: Callable[..., Any] | None = None) -> None:
        self.settings = settings
        self.client = client if client is not None else _make_client(settings, client_factory)
        self._config = None  # built once the thinking setting is known, then reused by every request
        if settings.thinking_level != "lowest":
            self._config = _config(settings, settings.thinking_level)
        self.invalid = 0  # malformed function calls skipped so far

    async def resolve_thinking(self) -> str:
        """The thinking setting requests use: fixed by the settings, or the lowest the model accepts."""
        from google.genai import errors, types
        if self.settings.thinking_level != "lowest":
            return self.settings.thinking_level
        model = self.settings.model
        if model in _LOWEST:
            return _LOWEST[model]
        for setting in LOWEST_ORDER:
            try:
                async with asyncio.timeout(self.settings.first_chunk_timeout_s):
                    await self.client.aio.models.generate_content(
                        model=model, contents="Reply OK.",
                        config=types.GenerateContentConfig(thinking_config=thinking_config(setting),
                                                           max_output_tokens=16))
            except errors.ClientError as exc:
                if exc.code == 400:
                    log.info("%s does not accept thinking %r", model, setting)
                    continue
                log.warning("could not probe thinking for %s (%s); using 'low' for now", model, exc)
                return "low"
            except Exception as exc:  # busy, timed out, offline: decide next time
                log.warning("could not probe thinking for %s (%s: %s); using 'low' for now",
                            model, type(exc).__name__, exc)
                return "low"
            _LOWEST[model] = setting
            log.info("%s: lowest thinking setting is %r", model, setting)
            return setting
        _LOWEST[model] = "low"
        return "low"

    async def stream_actions(self, jpeg: bytes, turn_text: str, frame_id: int, intent_version: int,
                             screen_wh: tuple[int, int]) -> AsyncIterator[StreamItem]:
        from google.genai import errors, types
        config = self._config
        if config is None:
            thinking = await self.resolve_thinking()
            config = _config(self.settings, thinking)
            if self.settings.model in _LOWEST:
                self._config = config  # definitive: keep it
        contents = [types.Content(role="user", parts=[
            types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
            types.Part.from_text(text=turn_text),
        ])]
        start = time.perf_counter()
        first_at: float | None = None
        usage, actions, stream = Usage(), 0, None
        try:
            try:
                async with asyncio.timeout(self.settings.first_chunk_timeout_s):
                    stream = await self.client.aio.models.generate_content_stream(
                        model=self.settings.model, contents=contents, config=config)
                    iterator = stream.__aiter__()
                    chunk = await iterator.__anext__()
            except StopAsyncIteration:
                chunk = None
            except (asyncio.TimeoutError, TimeoutError):
                raise AdapterError(f"no response within {self.settings.first_chunk_timeout_s:.0f} s "
                                   "(timed out)", retryable=True, timeout=True) from None
            first_at = time.perf_counter()
            yield FirstChunk(first_at)
            while chunk is not None:
                usage = self._usage(chunk, usage)
                for item in self._actions(chunk, frame_id, intent_version, screen_wh):
                    actions += 1
                    yield item
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    chunk = None
        except AdapterError:
            raise
        except errors.APIError as exc:
            raise _wrap(exc) from exc
        except Exception as exc:
            if _is_transport_error(exc):
                raise _wrap(exc) from exc
            raise
        finally:
            if stream is not None and hasattr(stream, "aclose"):
                await stream.aclose()
        log.info("gemini %s: tokens in=%d out=%d thought=%d cached=%d; first chunk %.0f ms, total %.0f ms, "
                 "%d actions", self.settings.model, usage.input_tokens, usage.output_tokens, usage.thought_tokens,
                 usage.cached_tokens, (first_at - start) * 1000, (time.perf_counter() - start) * 1000, actions)
        yield usage

    def _actions(self, chunk, frame_id: int, intent_version: int, screen_wh: tuple[int, int]):
        candidates = chunk.candidates or []
        if not candidates or candidates[0].content is None:
            return
        for part in candidates[0].content.parts or []:
            call = part.function_call
            if call is None:
                if part.text:
                    log.debug("gemini text (ignored): %s", part.text[:200])
                continue
            try:
                yield parse_action(call.name or "", call.args, frame_id, intent_version, call.id, screen_wh)
            except ActionError as exc:
                self.invalid += 1
                log.warning("invalid function call %s(%s) skipped: %s", call.name, call.args, exc)

    @staticmethod
    def _usage(chunk, previous: Usage) -> Usage:
        u = chunk.usage_metadata
        if u is None:
            return previous  # counts are cumulative: the latest chunk that has them wins
        return Usage(u.prompt_token_count or 0, u.candidates_token_count or 0, u.thoughts_token_count or 0,
                     u.cached_content_token_count or 0)
