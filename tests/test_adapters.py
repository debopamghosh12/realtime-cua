import dataclasses
import asyncio
import json
import logging
from pathlib import Path

import pytest
from google.genai import errors, types

from realtime_cua.actions import Action
from realtime_cua.adapters.base import AdapterError, FirstChunk, RateLimited, Usage
from realtime_cua.adapters.fake import FakeAdapter
from realtime_cua.prompts import PROMPTS
from realtime_cua.adapters.gemini import GeminiAdapter, GeminiSettings

FIXTURES = Path(__file__).parent / "fixtures"


def recorded_chunks():
    data = json.loads((FIXTURES / "gemini_stream_multi_call.json").read_text(encoding="utf-8"))
    return [types.GenerateContentResponse.model_validate(item["chunk"]) for item in data]


def chunk(*parts, usage=None):
    d = {"candidates": [{"content": {"role": "model", "parts": list(parts)}}]}
    if usage:
        d["usage_metadata"] = usage
    return types.GenerateContentResponse.model_validate(d)


def call(name, args, id_=None):
    return {"function_call": {"name": name, "args": args, **({"id": id_} if id_ else {})}}


class FakeModels:
    def __init__(self, chunks=(), error=None, delays=None):
        self.chunks, self.error, self.delays = list(chunks), error, delays or {}
        self.requests = []
        self.closed = False

    async def generate_content_stream(self, *, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        if self.error is not None and not self.chunks:
            raise self.error
        return self._stream()

    async def _stream(self):
        try:
            for i, c in enumerate(self.chunks):
                await asyncio.sleep(self.delays.get(i, 0))
                yield c
            if self.error is not None:
                raise self.error
        finally:
            self.closed = True


class FakeClient:
    def __init__(self, models):
        self.aio = type("Aio", (), {"models": models})()


# model pinned so the request tests do not depend on the default; plan off = the seven actions
SETTINGS = GeminiSettings(api_key="test-key", model="gemini-3.8-flash", thinking_level="low", use_plan=False)
LOWEST = GeminiSettings(api_key="k", model="gemini-3.8-flash", thinking_level="lowest")  # probes thinking


def adapter_with(models, settings=SETTINGS):
    return GeminiAdapter(settings, client=FakeClient(models))


async def collect(adapter, frame_id=5, version=2, screen=(1920, 1080)):
    return [x async for x in adapter.stream_actions(b"jpeg", "Pending instruction: x", frame_id, version, screen)]


# ---------- fake adapter ----------

async def test_fake_adapter_yields_first_chunk_actions_then_usage():
    fake = FakeAdapter([[("click", {"x": 1, "y": 2}), 0.01, ("done", {"reason": "ok"})]])
    out = [x async for x in fake.stream_actions(b"", "t", 7, 3, (1000, 1000))]
    assert [type(x).__name__ for x in out] == ["FirstChunk", "Action", "Action", "Usage"]
    assert out[1].frame_id == 7 and out[1].intent_version == 3 and fake.calls == ["t"]


async def test_fake_adapter_can_raise():
    fake = FakeAdapter([RateLimited("slow down", retry_after=0.0)])
    with pytest.raises(RateLimited):
        [x async for x in fake.stream_actions(b"", "t", 1, 1, (100, 100))]


# ---------- settings and request ----------

def test_settings_defaults_and_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    s = GeminiSettings.from_env(dotenv=False)
    assert (s.api_key, s.model, s.thinking_level) == ("k", "gemini-3.5-flash-lite", "minimal")
    d = GeminiSettings(api_key="k")
    assert (d.model, d.thinking_level, d.temperature, d.use_plan) == ("gemini-3.5-flash-lite", "minimal", 0.1, True)
    assert d.system_prompt == PROMPTS["v3"]


def test_env_can_turn_plan_off_and_pick_thinking(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_USE_PLAN", "0")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "lowest")
    s = GeminiSettings.from_env(dotenv=False)
    assert (s.use_plan, s.thinking_level) == (False, "lowest")


def test_settings_accept_every_thinking_setting_a_model_might_take():
    for level in ("lowest", "off", "minimal", "low", "medium", "high"):
        assert GeminiSettings(api_key="k", thinking_level=level).thinking_level == level


def test_settings_need_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        GeminiSettings.from_env(dotenv=False)


async def test_request_has_fixed_system_prompt_tools_low_temperature_and_image():
    models = FakeModels(recorded_chunks())
    await collect(adapter_with(models))
    (req,) = models.requests
    cfg = req["config"]
    assert req["model"] == "gemini-3.8-flash"
    assert cfg.temperature == 0.1 and cfg.thinking_config.thinking_level.value.lower() == "low"
    assert "only by calling functions" in cfg.system_instruction.lower()
    names = [f.name for f in cfg.tools[0].function_declarations]
    assert names == ["click", "double_click", "type_text", "hotkey", "scroll", "wait", "done"]
    assert cfg.automatic_function_calling.disable is True
    parts = req["contents"][0].parts
    assert parts[0].inline_data.mime_type == "image/jpeg" and parts[0].inline_data.data == b"jpeg"
    assert parts[1].text == "Pending instruction: x"


def test_one_persistent_client_with_sdk_retries_off():
    made = []

    class Client:
        def __init__(self, **kw):
            made.append(kw)
            self.aio = None

    a = GeminiAdapter(GeminiSettings(api_key="k", timeout_s=12), client_factory=Client)
    assert a.client is a.client and len(made) == 1
    opts = made[0]["http_options"]
    assert opts.timeout == 12_000 and opts.retry_options.attempts == 1


async def test_same_config_object_is_reused_across_requests():
    models = FakeModels(recorded_chunks())
    a = adapter_with(models)
    await collect(a)
    models.chunks = recorded_chunks()
    await collect(a)
    assert models.requests[0]["config"] is models.requests[1]["config"]


# ---------- streaming ----------

async def test_recorded_stream_yields_each_call_tagged_then_usage():
    out = await collect(adapter_with(FakeModels(recorded_chunks())))
    assert isinstance(out[0], FirstChunk)
    actions = [x for x in out if isinstance(x, Action)]
    assert [a.name for a in actions] == ["hotkey", "type_text", "hotkey"]
    assert actions[1].args == {"text": "notepad"} and actions[2].args == {"keys": ["enter"]}
    assert all(a.frame_id == 5 and a.intent_version == 2 for a in actions)
    usage = out[-1]
    assert isinstance(usage, Usage) and usage.input_tokens == 1359 and usage.output_tokens == 46
    assert usage.thought_tokens == 828


async def test_each_call_is_yielded_as_soon_as_its_chunk_arrives():
    models = FakeModels([chunk(call("click", {"x": 10, "y": 20})), chunk(call("done", {"reason": "ok"}))],
                        delays={1: 0.5})
    agen = adapter_with(models).stream_actions(b"j", "t", 1, 1, (1000, 1000))
    first = await asyncio.wait_for(agen.__anext__(), 0.2)
    action = await asyncio.wait_for(agen.__anext__(), 0.2)  # long before the 0.5 s second chunk
    assert isinstance(first, FirstChunk) and action.name == "click" and action.pixel == (10, 20)
    await agen.aclose()


async def test_malformed_calls_are_skipped_and_logged(caplog):
    models = FakeModels([chunk(call("click", {"x": 5000, "y": 1}), call("teleport", {}),
                               call("type_text", {"text": "hi"}), {"text": "thinking out loud"},
                               call("hotkey", {"keys": ["esc"]}))])
    a = adapter_with(models)
    with caplog.at_level(logging.WARNING, logger="realtime_cua.adapters.gemini"):
        out = await collect(a)
    assert [x.name for x in out if isinstance(x, Action)] == ["type_text"]
    assert a.invalid == 3 and len([r for r in caplog.records if "invalid function call" in r.getMessage()]) == 3


async def test_function_call_without_args_uses_defaults():
    out = await collect(adapter_with(FakeModels([chunk({"function_call": {"name": "done"}})])))
    assert [x.args for x in out if isinstance(x, Action)] == [{"reason": ""}]


async def test_usage_is_logged_per_request(caplog):
    with caplog.at_level(logging.INFO, logger="realtime_cua.adapters.gemini"):
        await collect(adapter_with(FakeModels(recorded_chunks())))
    assert any("tokens" in r.getMessage() and "1359" in r.getMessage() for r in caplog.records)


async def test_cancelling_closes_the_stream():
    models = FakeModels([chunk(call("click", {"x": 1, "y": 1})), chunk(call("done", {}))], delays={1: 5.0})
    agen = adapter_with(models).stream_actions(b"j", "t", 1, 1, (1000, 1000))

    async def consume():
        async for _ in agen:
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert models.closed


# ---------- errors ----------

def api_error(cls, code, status):
    return cls(code, {"error": {"code": code, "message": "m", "status": status}})


async def test_429_becomes_rate_limited():
    models = FakeModels(error=api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED"))
    with pytest.raises(RateLimited) as e:
        await collect(adapter_with(models))
    assert e.value.retryable


@pytest.mark.parametrize("code,status", [(500, "INTERNAL"), (503, "UNAVAILABLE")])
async def test_server_errors_are_retryable(code, status):
    with pytest.raises(AdapterError) as e:
        await collect(adapter_with(FakeModels(error=api_error(errors.ServerError, code, status))))
    assert e.value.retryable and not isinstance(e.value, RateLimited)


async def test_bad_request_is_not_retryable():
    with pytest.raises(AdapterError) as e:
        await collect(adapter_with(FakeModels(error=api_error(errors.ClientError, 400, "INVALID_ARGUMENT"))))
    assert not e.value.retryable


async def test_error_mid_stream_after_actions_is_raised_after_them():
    models = FakeModels([chunk(call("click", {"x": 1, "y": 1}))], error=api_error(errors.ServerError, 503, "UNAVAILABLE"))
    out = []
    with pytest.raises(AdapterError):
        async for x in adapter_with(models).stream_actions(b"j", "t", 1, 1, (1000, 1000)):
            out.append(x)
    assert [x.name for x in out if isinstance(x, Action)] == ["click"]


async def test_first_chunk_timeout():
    models = FakeModels([chunk(call("click", {"x": 1, "y": 1}))], delays={0: 1.0})
    with pytest.raises(AdapterError) as e:
        await collect(adapter_with(models, GeminiSettings(api_key="k", first_chunk_timeout_s=0.05)))
    assert e.value.retryable and "timed out" in str(e.value)


async def test_network_error_is_retryable():
    with pytest.raises(AdapterError) as e:
        await collect(adapter_with(FakeModels(error=ConnectionError("reset"))))
    assert e.value.retryable


# ---------- thinking: lowest setting each model accepts ----------

from realtime_cua.adapters import gemini as gemini_module  # noqa: E402


class ProbeModels(FakeModels):
    """generate_content accepts only some thinking settings, like the real models."""

    def __init__(self, accepts, chunks=()):
        super().__init__(chunks)
        self.accepts, self.probes = accepts, []

    async def generate_content(self, *, model, contents, config):
        tc = config.thinking_config
        setting = "off" if tc.thinking_budget == 0 else tc.thinking_level.value.lower()
        self.probes.append((model, setting))
        if setting not in self.accepts:
            raise api_error(errors.ClientError, 400, "INVALID_ARGUMENT")
        return types.GenerateContentResponse.model_validate({"candidates": []})


@pytest.fixture(autouse=True)
def fresh_thinking_cache():
    gemini_module._LOWEST.clear()
    yield
    gemini_module._LOWEST.clear()


def test_thinking_config_for_each_setting():
    assert gemini_module.thinking_config("off").thinking_budget == 0
    assert gemini_module.thinking_config("minimal").thinking_level.value.lower() == "minimal"
    assert gemini_module.thinking_config("low").thinking_level.value.lower() == "low"
    with pytest.raises(ValueError):
        GeminiSettings(api_key="k", thinking_level="none")


def test_default_thinking_is_minimal():
    assert GeminiSettings(api_key="k").thinking_level == "minimal"


@pytest.mark.parametrize("accepts,expected", [({"off", "minimal", "low"}, "off"),
                                              ({"minimal", "low"}, "minimal"), ({"low", "high"}, "low")])
async def test_lowest_thinking_is_found_by_trying_off_then_minimal_then_low(accepts, expected):
    models = ProbeModels(accepts, recorded_chunks())
    a = adapter_with(models, LOWEST)
    assert await a.resolve_thinking() == expected
    await collect(a)
    cfg = models.requests[0]["config"]
    assert (cfg.thinking_config.thinking_budget == 0) if expected == "off" else \
        cfg.thinking_config.thinking_level.value.lower() == expected


async def test_lowest_thinking_is_probed_once_per_model():
    models = ProbeModels({"low"}, recorded_chunks())
    a, b = adapter_with(models, LOWEST), adapter_with(models, LOWEST)
    await a.resolve_thinking()
    await b.resolve_thinking()
    assert models.probes == [("gemini-3.8-flash", "off"), ("gemini-3.8-flash", "minimal"), ("gemini-3.8-flash", "low")]


async def test_fixed_thinking_setting_is_never_probed():
    models = ProbeModels({"off"}, recorded_chunks())
    a = adapter_with(models, GeminiSettings(api_key="k", thinking_level="medium"))
    assert await a.resolve_thinking() == "medium" and models.probes == []


async def test_probe_failure_that_is_not_a_rejection_falls_back_to_low_without_caching():
    class Busy(ProbeModels):
        async def generate_content(self, **kw):
            self.probes.append("x")
            raise api_error(errors.ServerError, 503, "UNAVAILABLE")

    models = Busy(set())
    a = adapter_with(models, LOWEST)
    assert await a.resolve_thinking() == "low"
    assert "gemini-3.8-flash" not in gemini_module._LOWEST  # tried again next time


async def test_stream_resolves_thinking_before_the_first_request():
    models = ProbeModels({"minimal", "low"}, recorded_chunks())
    await collect(adapter_with(models, LOWEST))
    assert models.probes[-1] == ("gemini-3.8-flash", "minimal")
    assert models.requests[0]["config"].thinking_config.thinking_level.value.lower() == "minimal"


async def test_system_prompt_is_a_setting():
    models = FakeModels(recorded_chunks())
    await collect(adapter_with(models, GeminiSettings(api_key="k", thinking_level="low", system_prompt="P")))
    assert models.requests[0]["config"].system_instruction == "P"


# ---------- plan(steps) ----------

async def test_plan_tool_is_sent_when_enabled():
    models = FakeModels(recorded_chunks())
    await collect(adapter_with(models, dataclasses.replace(SETTINGS, use_plan=True)))
    names = [f.name for f in models.requests[0]["config"].tools[0].function_declarations]
    assert names[-1] == "plan" and len(names) == 8


async def test_a_streamed_plan_call_becomes_one_plan_action_with_validated_steps():
    steps = [{"action": "hotkey", "keys": ["win", "i"]}, {"action": "done", "reason": "ok"}]
    out = await collect(adapter_with(FakeModels([chunk(call("plan", {"steps": steps}))]),
                                     dataclasses.replace(SETTINGS, use_plan=True)))
    (plan,) = [x for x in out if isinstance(x, Action)]
    assert plan.name == "plan" and [s.name for s in plan.args["steps"]] == ["hotkey", "done"]


async def test_an_invalid_plan_is_skipped_like_any_malformed_call():
    a = adapter_with(FakeModels([chunk(call("plan", {"steps": [{"action": "fly"}]}))]),
                     dataclasses.replace(SETTINGS, use_plan=True))
    out = await collect(a)
    assert not [x for x in out if isinstance(x, Action)] and a.invalid == 1
