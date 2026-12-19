# realtime-cua Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Windows voice-controlled computer-use agent that acts in under 1 s from the end of speech, plus a benchmark showing it beats a sequential screenshot→respond→act agent that uses the same Gemini Flash model.

**Architecture:** Four asyncio loops (observe, listen, infer, execute) share one `SharedState`: a single-slot latest frame with an increasing `frame_id`, an `Intent` with an increasing `version`, and a thread-safe kill flag. A `ModelAdapter` protocol hides Gemini. The realtime agent, the baseline agent and the benchmark all use the same adapter, the same action schema and the same validator. Hardware (dxcam, mic, pyautogui, keyboard hook) sits behind small protocols so every loop can be unit-tested with fakes.

**Tech Stack:** Python 3.11+, asyncio, google-genai 3.11.x (Interactions API, `gemini-3.8-flash`), dxcam, numpy, Pillow, sounddevice, faster-whisper, pyautogui, keyboard, Tkinter (stdlib), pandas, matplotlib, pytest and pytest-asyncio.

**Spec:** `docs/SPEC.md`

## Findings from the official docs (looked up 2026-12-18)

The Gemini docs at ai.google.dev now redirect to aistudio.google.com/docs/*. Pricing was checked on the same date.

| Item | Value | Source |
|---|---|---|
| Flash model | `gemini-3.8-flash` (latest stable Flash). It supports function calling and image input but not the Live API. | docs/models, docs/models/gemini-3.8-flash |
| Thinking | `thinking_level` set in `generation_config`. For `gemini-3.8-flash` the allowed values are `low`, `medium`, `high`, and the default is `medium`. `minimal` returns an error. | docs/thinking |
| SDK | `google-genai` 3.11.1 (PyPI). From major version 3 the default API version is `v1`. The SDK presents `client.interactions.create()` as the standard API and `client.models.generate_content()` as legacy. | pypi.org/project/google-genai |
| Interactions streaming | Events have `event_type`. `"step.start"` carries a function-call step's name and id. Arguments arrive as `"step.delta"` partial deltas that must be added up. | docs/function-calling, docs/text-generation |
| Interactions usage | `interaction.usage.total_input_tokens`, `.total_output_tokens`, `.total_thought_tokens`, `.total_tokens` | docs/tokens |
| Legacy streaming (fallback) | `async for chunk in await client.aio.models.generate_content_stream(model=..., contents=..., config=...)`. Functions are declared with `types.FunctionDeclaration(name=, description=, parameters_json_schema={...})` and `types.Tool(function_declarations=[...])`. Images go in as `types.Part.from_bytes(data=..., mime_type=...)`. Settings: `automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)`, `tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode='ANY'))`. | googleapis.github.io/python-genai |
| Flash price | Per 1M tokens: $0.75 input (text, image or video) and $3.75 output (thinking tokens included) through 2026-12-31. From 2027-01-01: $1.50 input and $7.50 output. | docs/pricing, model page |
| Live model | `gemini-live-1` is the recommended production Live model. Connect with `client.aio.live.connect(model=..., config=...)` and `http_options={"api_version": "v1beta"}`. | aistudio docs/live-api |
| Live I/O | Audio: `send_realtime_input(audio=types.Blob(data=..., mime_type="audio/pcm;rate=16000"))`, 16-bit little-endian PCM. Video: `send_realtime_input(video=types.Blob(data=jpeg, mime_type="image/jpeg"))` at ≤ 1 FPS. Text: `send_realtime_input(text=...)`. Receiving: `response.tool_call.function_calls` and `response.server_content.input_transcription.text`. Tool replies: `session.send_tool_response(function_responses=[types.FunctionResponse(id=, name=, response=)])`. Function calling is NON_BLOCKING by default. Config keys: `"response_modalities": ["AUDIO"]` and `"input_audio_transcription": {}`. | docs/live-api/tools, capabilities |
| Live price | `gemini-live-1` per 1M tokens: input $0.75 for text, $3.00 for audio, $1.00 for image or video; output $4.50 for text, $12.00 for audio. | docs/pricing |

**Not confirmed by the docs. Task 8 and Task 19 must measure these before code relies on them:**
- the exact Interactions event schema for streamed function calls: which event closes a step, the `delta` field names, and how images and tools are passed;
- whether the Interactions API has an async streaming call;
- the Live session limit with audio plus video (a summary said about 2 min; this was not seen in the verbatim text);
- whether `gemini-live-1` accepts `response_modalities=["TEXT"]`.

**Adapter decision:** build `GeminiAdapter` on the Interactions API with streaming. If Task 8 shows that async Interactions streaming does not return function-call steps, fall back to `client.aio.models.generate_content_stream`, which is documented verbatim. The assembler interface stays the same, so only `adapters/gemini.py` changes.

## Global Constraints

- Windows only, primary monitor only. macOS, Linux and multi-monitor are non-goals.
- Python `>=3.11`. Pin `google-genai>=3.11,<4` in `requirements.txt` (it currently says `>=1.0`).
- Flash model id `gemini-3.8-flash` and thinking level `low`. Both are configurable through `.env` as `GEMINI_MODEL` and `GEMINI_THINKING_LEVEL`. Never use `minimal`.
- Live model id `gemini-live-1` (`GEMINI_LIVE_MODEL`).
- The API key is read from `GEMINI_API_KEY` in `.env`. Never log it or commit it.
- Esc kills everything instantly: no further input events and the in-flight model call is cancelled.
- Maximum actions per task: `max_actions_per_task = 30`. The spec gives no number; 30 is this plan's default.
- No action may target a point outside the primary screen or inside the overlay bar.
- Actions are function calls named exactly `click`, `double_click`, `type_text`, `hotkey`, `scroll`, `wait`, `done`.
- Model coordinates are normalized integers 0–1000 on both axes and are mapped to screen pixels in one place (`actions.to_pixels`).
- The realtime agent and the baseline use the same `ModelAdapter` instance type, prompt builder, action schema and validator.
- `pyautogui.PAUSE = 0`. `pyautogui.FAILSAFE = True` stays on as a second kill.
- The process is DPI-aware (per-monitor v2) before dxcam or pyautogui is touched.
- Hardware and network tests are marked `@pytest.mark.hardware` or `@pytest.mark.network` and are skipped by default. Plain `pytest` must pass offline with no devices.
- Benchmark outputs go to `results/<timestamp>/`, which is git-ignored.

## Review Focus

1. **Display scaling is not 100%** (125% or 150% is common on laptops). dxcam returns physical pixels and a DPI-unaware pyautogui uses logical pixels, so clicks would miss. Expected behaviour: the process is DPI-aware and the agent refuses to start with a clear error if capture size ≠ `pyautogui.size()`. Test: Task 4 `test_check_capture_matches_input_raises_on_mismatch`.
2. **The overlay bar redraws on every partial transcript.** Without masking, each redraw counts as a "significant screen change" and starts a new paid inference. Expected behaviour: the overlay rectangle is masked out of the diff. Test: Task 3 `test_masked_region_change_is_ignored`.
3. **The model calls `hotkey(["esc"])`.** The injected Esc would trip the agent's own kill switch. Expected behaviour: the validator rejects any hotkey containing `esc`, and a real Esc during a long `type_text` stops typing within one chunk. Tests: Task 11 `test_rejects_esc_hotkey`, Task 12 `test_type_text_stops_on_kill`.
4. **A Gemini error mid-stream** (429, 5xx or network drop). Expected behaviour: the agent does not crash. Already-executed actions stay, status becomes `"error"`, one retry happens after 1 s, then it gives up. Test: Task 10 `test_stream_error_retries_once_then_sets_error`.
5. **`dxcam.grab()` returns `None`** when nothing changed, and keeps doing so on the secure desktop or lock screen. Expected behaviour: the observe loop keeps the last frame and never publishes `None` or crashes. Test: Task 4 `test_none_grab_is_skipped`.

## As-built notes (read before later tasks)

Tasks 1–2 were built to a revised brief. Later tasks must use these names instead of the ones in the original Task 1/2 text:

- `state.py`: `LatestFrame` (`publish(data, ts=None) -> Frame`, `latest`, `async wait_new(after_id, timeout=None)`), `Frame(frame_id, ts, data)`. It is strictly single-slot, with no ring. Task 11's region check must get the source frame some other way, for example by carrying it on the action.
- `state.py`: `IntentState` (`set(text, ts=None) -> Intent`, `clear()`, `current`, `async wait_changed(since_version, timeout=None)`), `Intent(version, text, ts)`. Every `set` bumps the version.
- `state.py`: `ActionQueue(killed=None)` (pass `lambda: kill_switch.killed` so nothing leaves the queue after Esc) (`put -> bool`, `async get`, `drop_older_than(version) -> list`, `clear()`, `close()`) and `QueueClosed`. Items need `.frame_id` and `.intent_version`. This replaces Task 10's `ActionQueue`.
- `timing.py`: `StageTimer` (`mark(task_id, stage, ts=None)`, `first`, `all`, `elapsed_ms`, `to_csv`). It replaces the `Timeline` in `metrics.py`. Stages: `speech_end, capture, stt, infer_start, first_token, action_ready, executed`. Tasks 10–17 map onto them as follows: `FIRST_CHUNK`→`first_token`, `ACTION_PARSED`→`action_ready`, `ACTION_EXECUTED`→`executed`, `INTENT_COMMITTED`→`stt`. Task 16 adds the remaining events (`response_complete`, `dropped`, `task_done`) to `STAGES`.
- `safety.py`: `KillSwitch` (`arm(loop=None, *, spare=()) -> backend`, `trigger()`, `killed`, `raise_if_killed()`, `on_kill(cb)`, `async wait()`, `disarm()`) and `Killed`. The hook is pynput first, with the `keyboard` package as fallback. A kill cancels every task on the loop except the spared ones. This replaces `killswitch.py`. Only a human Esc kills: pynput drops injected keys, and with the `keyboard` backend Esc is ignored inside `kill_switch.sending_keys()` and for 50 ms after it. Task 12's driver must wrap every pyautogui call in `with kill_switch.sending_keys():`. Calling `arm()` again replaces the hook. Triggering before `arm()` is safe: `wait()` returns, and `arm()` then processes the kill.
- `pynput>=1.7` was added to `requirements.txt`.
- `observe.py` (Tasks 3–4 as built):
  - `ObserveConfig(target_fps=30, diff_size=(160, 90), pixel_delta=12, min_changed_fraction=0.001, model_width=1280, mask=())`.
  - `ObserveLoop(slot, open_backend=open_capture, config, killed, clock)` with `async run(duration=None) -> ObserveStats`.
  - Frames go into `LatestFrame` as `Frame(data=ObservedFrame(image, small, model_width, captured_at))`, and `ObservedFrame.model_image()` returns the resized image for the model.
  - `open_capture()` tries dxcam, then mss, and calls `ensure_dpi_aware()` first.
  - Change detection compares against the last *published* frame.
  - The dxcam camera is never released: dxcam 0.3.0 releases its duplicator twice and the process crashes.
  - `check_capture_matches_input` moves to Task 12, where pyautogui is introduced.
  - Measured on 1920×1080: dxcam reaches 30 FPS with grabs of about 2–4 ms; mss reaches 14 FPS at about 53 ms per grab.
- Listen (Task 5 as built), split across `audio.py`, `vad.py`, `stt.py` and `listen.py`:
  - **Audio:** `MicSource(device, 16000, 30 ms)` records at 16 kHz, or at the device's own rate with resampling. `list_input_devices()` and `resolve_device(index | name part)` pick the mic.
  - **VAD:** `EnergyVAD` uses an adaptive noise floor.
  - **STT:** `WhisperTranscriber("tiny.en", cpu, int8, vocabulary=DEFAULT_VOCABULARY, hint="prompt")` warms up on construction and decodes with beam_size=1 and condition_on_previous_text=False. The vocabulary (app names and action words) goes in as `initial_prompt`; `hint="hotwords"` exists but made tiny.en hallucinate "click, click, click" on noise, so a transcript of one word repeated 3+ times counts as noise.
  - **Loop:** `ListenLoop(intents, timer, transcriber, source, ListenConfig, killed, on_event)`. `run()` reads the mic, and `inject(text, task_id)` is text injection for the benchmark.
  - **IntentState:** now has `revise()`, which updates the text without a version bump, and `Intent` gained `task_id`, `revision` and `final`. `wait_update(version, revision)` wakes on revisions as well.
  - **IntentTracker:** the first transcript of an utterance bumps the version. Growing partials and ASR wobble only revise. A correction ("... no, Calculator"), even after a pause, or replaced content bumps again. A late final from an older utterance never overwrites a newer intent.
  - **Stages:** `speech_start`, `first_partial`, `stable_partial`, `speech_end`, `stt` (the final transcript).
  - **Timing defaults:** the end of speech is 300 ms of silence (`silence_end_ms`). After a 90 ms pause (`pause_ms`) everything said so far is transcribed at once, and that result becomes the final if the silence holds. At most two transcriptions are outstanding.
  - **App names:** `AppNameCorrector` (`appnames.py`, rapidfuzz) fixes the 1–2 words after open/close/launch/switch to/go to when they sound like Notepad, Calculator, Chrome, Settings or File Explorer ("Open look bad." → "Open Notepad."). The score is 40% spelling plus 60% sound key, with a default threshold of 60 and a keep list for real targets ("new tab", "calendar", "notes", ...). Events carry `raw_text`, and every correction is logged. Injected text is never corrected.
  - **Merging:** an utterance extends the previous instruction only if it starts within `merge_ms` (700) of it, or within 2 s with a continuation or correction word, and it doesn't just repeat it. A repeat ("Open Notepad" again, or its start "Open.") is a new instruction with the same text. The full rule is in the `IntentTracker` docstring.
  - **Threads:** transcription runs on a two-thread executor, never on the event loop, so screen capture keeps running while whisper is busy. `WhisperTranscriber.stats` (`TranscriptionStats`) reports calls, audio seconds and busy time, warm-up excluded.
  - **Replays:** `ArraySource(pace_s=...)` paces against the clock. Fixed sleeps fell about 10% behind real time on Windows, which made end-of-speech delays grow during a `--wav` replay.
  - **Stable partial:** `Intent.stable` is set via `IntentState.mark_stable(version)` when the same partial text repeats for `stable_ms` (250) or holds through 250 ms of silence, and never for text ending in "and", "then", "no" or another correction word. The infer loop can start on `stable` (wake with `wait_update`) instead of waiting for `final`.
  - **Measured end of speech → final** (synthetic speech, this CPU): about 0.6–1.2 s with `tiny.en` and 0.9–1.5 s with `base.en`. One whisper call costs about 300 ms (tiny.en) or 650 ms (base.en) whatever the length, because whisper pads input to 30 s, and two at once take about 1.6× as long. With a 300 ms end-of-speech the stable partial arrives about when the final does; it gains 0.2–0.5 s with a longer `silence_end_ms`.

- Model adapter and infer loop (Tasks 6–10 as built, branch `feat/infer-loop`):
  - **Actions** (`actions.py`): `click(x, y)`, `double_click(x, y)`, `type_text(text ≤ 500)`, `hotkey(keys: 1–4)`, `scroll(direction: up|down|left|right, amount 1–20, default 3)`, `wait(ms 0–5000)` and `done(reason)`. These follow the user's brief, not the plan's `scroll(clicks)`, `wait(seconds)` and `done(summary)`. `parse_action(..., screen_wh)` validates the call and rejects Esc in any hotkey. Coordinates use a 0–1000 grid relative to the screenshot, and `Action.pixel` holds the screen pixel computed by `to_pixels`.
  - **Adapter** (`adapters/`): `ModelAdapter.stream_actions(jpeg, turn_text, frame_id, intent_version, screen_wh)` yields `FirstChunk`, then each `Action`, then `Usage`. It raises `AdapterError(retryable)` or `RateLimited(retry_after)`. `FakeAdapter(script)` is the scripted test double.
  - **Gemini:** `GeminiAdapter(GeminiSettings)` uses one client with SDK retries off (`HttpRetryOptions(attempts=1)`) and a config built once (system prompt, tools, `mode=ANY`, temperature 0.1, `thinking_level="low"`). It streams through `client.aio.models.generate_content_stream`, and each function call arrives complete in its own chunk, about 50 ms apart. The Interactions API isn't used, because the docs don't confirm async streaming of function calls there. Implicit caching needs 4,096 input tokens and a request is about 1,940, so nothing is cached.
  - **Infer loop** (`infer.py`): `InferLoop(intents, frames, queue, adapter, timer, InferConfig)` runs on stable or final intents. A version bump cancels the stream and drops older queued actions. If the model doesn't call `done`, the loop waits for the executor to report each action through `executed(a)` or `skipped(a)`, then for a new frame or `settle_timeout_s`, and asks again with the history. It stops after 8 rounds or 30 actions. `done` calls `IntentState.complete(version)`, and the listen tracker never extends a completed instruction. Retries use backoff of 1, 2 and 4 s (at least the server's `retryDelay`), then status `error`. Stages: `infer_start`, `first_token`, `action_ready`.
  - **Measured on 2026-12-19:** `gemini-3.8-flash` took 27–132 s to the first chunk (the service returned 503 "high demand", and a text-only "Say OK." took 9 s). `gemini-3.5-flash-lite` took 0.8–2.6 s but planned one step per request.
- Model probe and prompt v2 (branch `feat/infer-loop`):
  - **Prompt** (`prompts.py`): `SYSTEM_PROMPT` is now `PROMPT_V2`, which asks for the full predictable sequence in one response and has a Windows shortcut sheet (win, win+i, win+e, win+r, win + app name + enter, alt+f4) and two short examples. `PROMPT_V1` stays in `PROMPTS` for comparison. `GeminiSettings.system_prompt` picks the prompt.
  - **Thinking:** `GeminiSettings.thinking_level` defaults to `"lowest"`. `GeminiAdapter.resolve_thinking()` tries `off` (`thinking_budget=0`), then `minimal`, then `low` with one small request, and caches the first one the model accepts per process. A probe that fails for another reason (503, timeout) uses `low` without caching. A fixed level (`off|minimal|low|medium|high`) skips the probe.
  - **`AdapterError`** now carries `code` (HTTP status) and `timeout`.
  - **`scripts/probe_models.py`** writes `results/model_probe.csv` (git-ignored). It runs configurations `before` (v1, low, 1280), `after` (v2, lowest, 1280) and `sizes` (v2, lowest, 960 and 768).
- Defaults and plan() (from the probe, branch `feat/infer-loop`):
  - **Defaults:** model `gemini-3.5-flash-lite`, thinking `minimal`, model screenshot 960 wide (`ObserveConfig.model_width`, `scripts/test_infer.py --width`). Overrides: `GEMINI_MODEL`, `GEMINI_THINKING_LEVEL` and `GEMINI_USE_PLAN` (see `.env.example`).
  - **`plan(steps=[{action, ...args}])`** (`actions.PLAN_DECLARATION`, sent when `use_plan`). `parse_action` returns `Action("plan", {"steps": (Action, ...)})`, with every step validated and no nested plans. The infer loop expands it and queues each step at once. Prompt v3 (`SYSTEM_PROMPT`) describes it; v2 is used when `use_plan` is off.
  - **Blind-step rule** (`actions.BlindGuard`, per response, covering plan steps and separate calls alike): hotkey, type_text and wait may run blind. The first click, double_click or scroll after a step that may change the screen (anything but wait and done) is deferred, together with every later step of that response. The loop logs "deferred to fresh frame" and emits a `deferred` event, and the next request plans those steps on a new frame.
  - **Probe:** Notepad also accepts `win+r`, then type "notepad". Configurations `noplan` and `plan` at 960. `--min-interval` (default 6 s) spaces calls to one model, because the free tier allows about 15 requests per minute per model.

---

## File Structure

```
src/realtime_cua/
  config.py          Settings dataclass + load_settings() from env
  state.py           Frame, Intent, SharedState (frame slot + ring, intent, kill, UI fields)
  metrics.py         Timeline of timestamped events + event-name constants
  killswitch.py      Global Esc hook -> SharedState.request_kill()
  observe.py         downscale/frame_changed/region_changed, encode_jpeg, DPI helpers, observe loop
  listen.py          Segmenter (energy VAD), Transcriber wrapper, MicSource/WavSource, listen loop
  actions.py         Action dataclass, FUNCTION_DECLARATIONS (JSON schema), parse_action, to_pixels
  prompts.py         SYSTEM_PROMPT, build_turn_text(intent, history, screen)
  adapters/base.py   ModelAdapter protocol, Usage, AdapterError
  adapters/fake.py   FakeAdapter (scripted streams, for tests + offline bench dry runs)
  adapters/events.py StreamAssembler: SDK events -> Action/Usage as soon as each call completes
  adapters/gemini.py GeminiAdapter (google-genai Interactions streaming)
  infer.py           infer loop (trigger, cancel on intent change, push actions)
  execute.py         Validator, Verdict, execute loop
  drivers.py         InputDriver protocol, PyAutoGuiDriver, FakeDriver
  orchestrator.py    run_realtime(): TaskGroup of loops + killswitch + overlay
  baseline.py        SequentialAgent
  overlay.py         Tk always-on-top status bar (own thread)
  live_agent.py      LiveAgent (Gemini Live API mode)
  __main__.py        CLI: python -m realtime_cua {realtime,baseline,live,bench,report}
  bench/testbed.py   Tk test application that writes its state to JSON
  bench/tasks.json   12 scripted tasks
  bench/tasks.py     BenchTask, load_tasks, check_success
  bench/runner.py    run_benchmark() -> runs.csv, events.csv
  bench/report.py    build_report() -> charts + report.md
scripts/probe_gemini.py        records raw stream events to tests/fixtures/
scripts/probe_live.py          checks Live session behaviour
scripts/record_task_audio.py   records bench/audio/<task_id>.wav from the mic
tests/...                      one test file per module (named in each task)
```

---

### Task 1: Config, shared state, timeline

**Files:**
- Create: `src/realtime_cua/config.py`, `src/realtime_cua/state.py`, `src/realtime_cua/metrics.py`
- Modify: `requirements.txt` (`google-genai>=3.11,<4`), `pyproject.toml` (add pytest markers `hardware`, `network` and `addopts = "-m 'not hardware and not network'"`), `.env.example` (add `GEMINI_MODEL=gemini-3.8-flash`, `GEMINI_THINKING_LEVEL=low`, `GEMINI_LIVE_MODEL=gemini-live-1`)
- Test: `tests/test_state.py`, `tests/test_config.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Settings`, with defaults: `model="gemini-3.8-flash"`, `thinking_level="low"`, `live_model="gemini-live-1"`, `api_key: str | None`, `max_actions_per_task=30`, `task_timeout_s=120.0`, `capture_fps=30`, `diff_size=(160, 90)`, `diff_pixel_threshold=12`, `diff_fraction_threshold=0.002`, `region_half_size_px=48`, `region_mean_threshold=8.0`, `jpeg_max_width=1280`, `jpeg_quality=70`, `settle_timeout_s=1.0`, `stt_model="base.en"`, `stt_compute_type="int8"`, `sample_rate=16000`, `block_ms=30`, `silence_end_ms=600`, `partial_interval_ms=300`, `history_len=10`
  - `load_settings(env: Mapping[str, str] | None = None) -> Settings` reads `.env` through python-dotenv when `env` is None. It raises `ValueError` if `thinking_level` is not one of `low`, `medium`, `high`.
  - `@dataclass(frozen=True) Frame(frame_id: int, ts: float, image: np.ndarray, small: np.ndarray)`. `image` is H×W×3 uint8 RGB and `small` is gray uint8 at `diff_size`.
  - `@dataclass(frozen=True) Intent(version: int, text: str, speech_end_ts: float | None, task_id: str | None)`
  - `SharedState(timeline: Timeline, ring_size: int = 16)` with:
    - `publish_frame(image, small, ts) -> Frame`
    - `latest_frame() -> Frame | None`
    - `get_frame(frame_id) -> Frame | None`
    - `async wait_frame_after(frame_id: int, timeout: float) -> Frame | None`
    - `set_intent(text, speech_end_ts=None, task_id=None) -> Intent`
    - `clear_intent() -> Intent`, which bumps the version and sets text to `""`
    - property `intent: Intent`
    - `async wait_intent_change(version: int) -> Intent`
    - `request_kill()`, which is thread-safe
    - property `killed: bool`
    - `async wait_killed()`
    - `bind_loop(loop)`
    - UI fields `status: str` (one of `idle`, `listening`, `thinking`, `acting`, `killed`, `limit`, `error`), `transcript: str`, `last_action: str`
    - `actions_this_task: int`
  - `Timeline`: `mark(name: str, task_id: str | None = None, ts: float | None = None, **data) -> Event` (default `ts` is `time.perf_counter()`), `events() -> list[Event]`, `first(name, task_id) -> Event | None`
  - `@dataclass Event(name, ts, task_id, data)`
  - Event-name constants in `metrics.py`: `SPEECH_END`, `INTENT_COMMITTED`, `INFER_START`, `FIRST_CHUNK`, `ACTION_PARSED`, `RESPONSE_COMPLETE`, `ACTION_EXECUTED`, `ACTION_DROPPED`, `TASK_DONE`, `USAGE`

- [ ] **Step 1: Write the failing tests**

```python
def test_frame_ids_increase_and_slot_holds_latest():
    s = SharedState(Timeline())
    a = s.publish_frame(img(), small(), 1.0); b = s.publish_frame(img(), small(), 2.0)
    assert (a.frame_id, b.frame_id) == (1, 2) and s.latest_frame() is b

def test_ring_evicts_old_frames():
    s = SharedState(Timeline(), ring_size=2)
    for i in range(3): s.publish_frame(img(), small(), i)
    assert s.get_frame(1) is None and s.get_frame(3) is not None

def test_set_and_clear_intent_bump_version():
    s = SharedState(Timeline())
    assert s.set_intent("open notepad").version == 1
    assert s.clear_intent().version == 2 and s.intent.text == ""

async def test_wait_intent_change_wakes(): ...      # set_intent from another task wakes waiter with v+1
async def test_wait_frame_after_times_out(): ...    # returns None after timeout when no newer frame

async def test_request_kill_from_thread_wakes_waiter():
    s = SharedState(Timeline()); s.bind_loop(asyncio.get_running_loop())
    threading.Thread(target=s.request_kill).start()
    await asyncio.wait_for(s.wait_killed(), 1.0); assert s.killed

def test_load_settings_defaults_and_rejects_minimal():
    assert load_settings({}).model == "gemini-3.8-flash"
    with pytest.raises(ValueError): load_settings({"GEMINI_THINKING_LEVEL": "minimal"})

def test_timeline_first(): ...  # first(name, task_id) returns earliest matching event
```

- [ ] **Step 2: Run** `pytest tests/test_state.py tests/test_config.py tests/test_metrics.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** the three modules. Use `asyncio.Condition` or per-waiter `asyncio.Event` for the waits. `request_kill` sets a `threading.Event` and calls `loop.call_soon_threadsafe` to set the async kill event.
- [ ] **Step 4: Run** `pytest -v`. Expected: all PASS, including `test_smoke.py`.
- [ ] **Step 5: Commit** with message `"Add settings, shared state and timeline"`.

---

### Task 2: Kill switch

**Files:**
- Create: `src/realtime_cua/killswitch.py`
- Test: `tests/test_killswitch.py`

**Interfaces:**
- Consumes: `SharedState.request_kill()`
- Produces: `class KillSwitch(state: SharedState, hook: Callable[[str, Callable[[], None]], Any] = keyboard.add_hotkey, unhook: Callable[[Any], None] = keyboard.remove_hotkey)` with `start()`, `stop()`, and context manager support. `start()` registers `"esc"`, and the callback calls `state.request_kill()` and sets `state.status = "killed"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_esc_callback_kills_state():
    registered = {}
    ks = KillSwitch(state, hook=lambda key, cb: registered.setdefault(key, cb) or 1, unhook=lambda h: None)
    ks.start(); registered["esc"]()
    assert state.killed and state.status == "killed"

def test_stop_unhooks(): ...  # unhook called with handle returned by hook
```

- [ ] **Step 2: Run** `pytest tests/test_killswitch.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `KillSwitch`. Import `keyboard` lazily inside the default arguments so the tests do not need a hook.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add Esc kill switch"`.

---

### Task 3: Observe, part 1: frame diff and region change

**Files:**
- Create: `src/realtime_cua/observe.py` (pure functions only in this task)
- Test: `tests/test_observe_diff.py`

**Interfaces:**
- Produces:
  - `Rect = tuple[int, int, int, int]` in full-res pixels `(left, top, right, bottom)`
  - `downscale(image: np.ndarray, size: tuple[int, int], mask: list[Rect] = ()) -> np.ndarray`: gray uint8 of shape `(size[1], size[0])`. Masked rectangles are filled with 0 before scaling.
  - `frame_changed(prev_small, cur_small, pixel_threshold: int, fraction_threshold: float) -> bool`: True if the fraction of pixels with `|diff| > pixel_threshold` exceeds `fraction_threshold`. It returns True when `prev_small` is None.
  - `region_changed(prev: np.ndarray, cur: np.ndarray, center: tuple[int, int], half_size: int, mean_threshold: float) -> bool`: compares full-res crops clipped to the image, using the mean absolute difference in gray.

- [ ] **Step 1: Write the failing tests**

```python
def test_identical_frames_unchanged(): assert not frame_changed(a, a.copy(), 12, 0.002)
def test_small_noise_unchanged(): ...       # +/-5 noise everywhere -> False
def test_window_opening_changed(): ...      # 20% of pixels +100 -> True
def test_none_prev_counts_as_changed(): assert frame_changed(None, a, 12, 0.002)

def test_masked_region_change_is_ignored():
    prev, cur = blank(1920, 1080), blank(1920, 1080); cur[0:32, 660:1260] = 255   # overlay bar redraw
    m = [(660, 0, 1260, 32)]
    assert not frame_changed(downscale(prev, (160, 90), m), downscale(cur, (160, 90), m), 12, 0.002)

def test_region_changed_only_near_center(): ...   # change at (100,100): True for center (110,110), False for (1500,900)
def test_region_clipped_at_screen_edge(): ...     # center (0,0) does not raise
```

- [ ] **Step 2: Run** `pytest tests/test_observe_diff.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with numpy. Downscale with `PIL.Image.resize(..., Image.BILINEAR)` on the gray image.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add frame diff and region change detection"`.

---

### Task 4: Observe, part 2: capture loop, JPEG, DPI

**Files:**
- Modify: `src/realtime_cua/observe.py`
- Test: `tests/test_observe_loop.py`, `tests/test_observe_hw.py` (`@pytest.mark.hardware`)

**Interfaces:**
- Consumes: `SharedState.publish_frame`, `downscale`, `frame_changed`, `Settings`
- Produces:
  - `ensure_dpi_aware() -> None` calls `ctypes.windll.shcore.SetProcessDpiAwareness(2)`. If that fails it falls back to `user32.SetProcessDPIAware()`, and on any other OS it does nothing.
  - `check_capture_matches_input(capture_wh: tuple[int, int], input_wh: tuple[int, int]) -> None` raises `RuntimeError` naming both sizes and display scaling.
  - `class Grabber(Protocol): def grab(self) -> np.ndarray | None`
  - `DxcamGrabber()` wraps `dxcam.create(output_color="RGB")`.
  - `encode_jpeg(image, max_width: int, quality: int) -> bytes`
  - `async observe_loop(state, grabber, settings, mask: list[Rect] = ()) -> None` grabs at `capture_fps` through `asyncio.to_thread`, publishes only changed frames, and exits when `state.killed`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_none_grab_is_skipped():
    g = FakeGrabber([None, img_a, None, None, img_a, img_b])
    await run_until_exhausted(observe_loop(state, g, settings))
    assert state.latest_frame().frame_id == 2      # a, b published; Nones and unchanged a skipped

async def test_loop_exits_on_kill(): ...           # request_kill -> loop returns within 0.2 s

def test_check_capture_matches_input_raises_on_mismatch():
    with pytest.raises(RuntimeError, match="scaling"): check_capture_matches_input((2880, 1800), (1920, 1200))

def test_encode_jpeg_downsizes(): ...              # 2560-wide in -> decoded width 1280, starts with b"\xff\xd8"

@pytest.mark.hardware
def test_dxcam_matches_pyautogui(): ...            # ensure_dpi_aware(); grab shape == pyautogui.size()
```

- [ ] **Step 2: Run** `pytest tests/test_observe_loop.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `FakeGrabber` lives in `tests/fakes.py` (create it) and raises `StopAsyncIteration`, or sets kill, once it runs out, so the loop ends.
- [ ] **Step 4: Run** `pytest -v`, then `pytest -m hardware tests/test_observe_hw.py -v` on the dev machine. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add capture loop, JPEG encoding and DPI checks"`.

---

### Task 5: Listen

**Files:**
- Create: `src/realtime_cua/listen.py`
- Test: `tests/test_listen.py`, `tests/test_listen_hw.py` (`@pytest.mark.hardware`)

**Interfaces:**
- Consumes: `SharedState.set_intent`, `state.transcript`, `state.status`, `Timeline.mark(SPEECH_END | INTENT_COMMITTED)`, `Settings`
- Produces:
  - `class Segmenter(sample_rate, block_ms, silence_end_ms)` with `feed(block: np.ndarray[float32]) -> Literal["silence", "speech", "end"]`. A block counts as speech when its RMS > `max(0.01, 3 × noise_floor)`. The noise floor is an EMA of RMS over silent blocks. It returns `"end"` once, on the first block after `silence_end_ms` of silence that follows speech.
  - `class Transcriber(Protocol): def transcribe(self, audio: np.ndarray) -> str`
  - `WhisperTranscriber(model, compute_type)` wraps `faster_whisper.WhisperModel(...).transcribe(audio, beam_size=1, language="en", vad_filter=False)` and joins the segment texts.
  - `class AudioSource(Protocol): async def blocks(self) -> AsyncIterator[np.ndarray]`. Implemented by `MicSource(sample_rate, block_ms)` (a sounddevice `InputStream` callback feeding an asyncio.Queue through `call_soon_threadsafe`) and `WavSource(path, block_ms, realtime: bool = True)`.
  - `async listen_loop(state, source, transcriber, settings, task_id: str | None = None) -> None`: while speech is in progress, every `partial_interval_ms` it re-transcribes the buffer in `to_thread` and sets `state.transcript`. On `"end"` it marks `SPEECH_END` with the ts of the last speech block, transcribes the final text, marks `INTENT_COMMITTED`, and calls `state.set_intent(text, speech_end_ts, task_id)` if the text is not empty after `.strip()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_segmenter_ends_after_silence():
    seg = Segmenter(16000, 30, 600)
    states = [seg.feed(b) for b in silence(10) + tone(20) + silence(25)]
    assert states.count("end") == 1 and states.index("end") == 10 + 20 + 20   # 600/30 = 20 blocks

def test_segmenter_ignores_steady_noise(): ...   # low noise floor at 0.02 never yields "speech"

async def test_listen_commits_intent_with_speech_end_ts():
    await listen_loop(state, FakeSource(silence(5) + tone(20) + silence(25)), FakeTranscriber("click submit"), settings)
    assert state.intent.text == "click submit" and state.intent.speech_end_ts is not None
    assert timeline.first(SPEECH_END, None).ts <= timeline.first(INTENT_COMMITTED, None).ts

async def test_empty_transcript_does_not_create_intent(): ...   # transcriber returns "  " -> version stays 0
async def test_partials_update_transcript(): ...                # transcript set before intent is committed

@pytest.mark.hardware
def test_whisper_transcribes_sample_wav(): ...   # tests/fixtures/hello.wav (record it yourself) -> contains "hello"
```

- [ ] **Step 2: Run** `pytest tests/test_listen.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Put `FakeSource` and `FakeTranscriber` in `tests/fakes.py`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add streaming STT listen loop"`.

---

### Task 6: Action schema, parsing, coordinate mapping

**Files:**
- Create: `src/realtime_cua/actions.py`
- Test: `tests/test_actions.py`

**Interfaces:**
- Produces:
  - `ACTION_NAMES = ("click", "double_click", "type_text", "hotkey", "scroll", "wait", "done")`
  - `FUNCTION_DECLARATIONS: list[dict]`, where each item is `{"name", "description", "parameters": <JSON schema>}`:
    - `click` and `double_click`: `x`, `y`, both integer 0–1000, required.
    - `type_text`: `text`, a string of at most 500 characters.
    - `hotkey`: `keys`, an array of 1–4 strings.
    - `scroll`: `clicks`, an integer from −20 to 20 (positive scrolls up), plus optional `x` and `y`.
    - `wait`: `seconds`, a number from 0.1 to 5.0.
    - `done`: `summary`, a string.
  - `@dataclass(frozen=True) Action(name: str, args: dict, frame_id: int, intent_version: int, call_id: str | None = None)`, with `point` returning `(x, y) | None` in normalized units.
  - `class ActionError(ValueError)`
  - `parse_action(name: str, args: dict, frame_id: int, intent_version: int, call_id=None) -> Action` raises `ActionError` for unknown names, missing or extra args, wrong types or out-of-range values. It coerces integral floats such as `512.0` to int, because models often emit them.
  - `to_pixels(x: int, y: int, screen_wh: tuple[int, int]) -> tuple[int, int]` returns `(round(x / 1000 * (W - 1)), round(y / 1000 * (H - 1)))`.
  - `describe(action) -> str` gives a short form for the UI and history, for example `click(512,300)` or `type_text("hello")`.

- [ ] **Step 1: Write the failing tests**

```python
def test_declarations_cover_exact_names():
    assert [d["name"] for d in FUNCTION_DECLARATIONS] == list(ACTION_NAMES)

def test_parse_click_coerces_integral_float():
    assert parse_action("click", {"x": 500.0, "y": 10}, 3, 1).args == {"x": 500, "y": 10}

@pytest.mark.parametrize("name,args", [("click", {"x": 1001, "y": 0}), ("click", {"x": 5}), ("rm_rf", {}),
    ("type_text", {"text": "a" * 501}), ("hotkey", {"keys": []}), ("wait", {"seconds": 9}), ("scroll", {"clicks": 21})])
def test_parse_rejects_invalid(name, args):
    with pytest.raises(ActionError): parse_action(name, args, 1, 1)

def test_to_pixels_corners():
    assert to_pixels(0, 0, (1920, 1080)) == (0, 0) and to_pixels(1000, 1000, (1920, 1080)) == (1919, 1079)
```

- [ ] **Step 2: Run** `pytest tests/test_actions.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Hand-written checks are enough; do not add a jsonschema dependency.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add action schema and parsing"`.

---

### Task 7: Adapter protocol, prompt builder, FakeAdapter

**Files:**
- Create: `src/realtime_cua/adapters/__init__.py`, `adapters/base.py`, `adapters/fake.py`, `src/realtime_cua/prompts.py`
- Test: `tests/test_prompts.py`, `tests/test_fake_adapter.py`

**Interfaces:**
- Consumes: `Action`, `parse_action`, `FUNCTION_DECLARATIONS`
- Produces:
  - `@dataclass(frozen=True) Usage(input_tokens: int, output_tokens: int, thought_tokens: int)`
  - `class AdapterError(Exception)`
  - `class ModelAdapter(Protocol): def stream_actions(self, jpeg: bytes, turn_text: str, frame_id: int, intent_version: int) -> AsyncIterator[Action | Usage]`. It yields each `Action` as soon as it is complete and yields exactly one `Usage` last. It raises `AdapterError` for API or transport failures. Invalid calls are skipped and logged, not raised.
  - `FakeAdapter(script: list[list[tuple[str, dict] | float]])`: one inner list per call. A tuple is yielded as a parsed `Action`; a float means `await asyncio.sleep(x)`. It ends with `Usage(100, 20, 0)`. `calls: list[str]` records each `turn_text`.
  - `SYSTEM_PROMPT: str`. It must state:
    - you control a Windows PC by calling functions only;
    - coordinates are integers 0–1000 relative to the screenshot width and height;
    - emit every action you are confident of, in order, in one response, without waiting to see the result;
    - call `done` when the request is fully satisfied;
    - never press Esc;
    - if unsure, call `wait`.
  - `build_turn_text(intent_text: str, history: list[str]) -> str` gives `"User request: …"` plus `"Actions already performed (oldest first): …"` (or `"none"`).

- [ ] **Step 1: Write the failing tests**

```python
def test_turn_text_includes_intent_and_history():
    t = build_turn_text("open notepad", ["hotkey(win)", 'type_text("notepad")'])
    assert "open notepad" in t and 'type_text("notepad")' in t

async def test_fake_adapter_yields_actions_then_usage():
    out = [x async for x in FakeAdapter([[("click", {"x": 1, "y": 2}), 0.01, ("done", {"summary": "ok"})]])
           .stream_actions(b"", "t", 7, 3)]
    assert [type(x).__name__ for x in out] == ["Action", "Action", "Usage"] and out[0].frame_id == 7
```

- [ ] **Step 2: Run** `pytest tests/test_prompts.py tests/test_fake_adapter.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add model adapter protocol, prompts and fake adapter"`.

---

### Task 8: Gemini API probe and recorded stream fixtures (network)

This task pins down the unconfirmed Interactions event schema before the adapter parses it.

**Files:**
- Create: `scripts/probe_gemini.py`, `tests/fixtures/gemini_stream_multi_call.json`, `tests/fixtures/gemini_stream_text_only.json`, `docs/notes/gemini-interactions.md`

**Interfaces:**
- Consumes: `Settings`, `SYSTEM_PROMPT`, `FUNCTION_DECLARATIONS`, `encode_jpeg`
- Produces:
  - fixture files containing the exact list of streamed events, each serialized with `event.model_dump(mode="json")`, from `gemini-3.8-flash` with `thinking_level="low"`;
  - a short notes file that records: the async streaming call used; how the image, system prompt and tools are passed; which event type opens and which closes a function-call step; the field that carries the argument deltas (string JSON or dict); where usage arrives; and the time from request to first event.

- [ ] **Step 1:** Write `scripts/probe_gemini.py`. It loads settings, builds a client with `genai.Client(api_key=settings.api_key)`, and sends a 1280-wide screenshot JPEG from a test PNG (`tests/fixtures/desktop.png`; capture one with Win+PrtScn) with the turn text `build_turn_text("click the Start button, then type notepad", [])` and the tools. It tries `client.aio.interactions.create(..., stream=True)` first and falls back to the legacy `client.aio.models.generate_content_stream` with the config listed in the docs table. Each event is dumped with a `perf_counter` delta.
- [ ] **Step 2: Run** `python scripts/probe_gemini.py --out tests/fixtures/gemini_stream_multi_call.json`. Expected: at least 2 function-call steps (`click`, `type_text`) appear in the dump. Run it again with the request "what's on the screen?" and `--out ...text_only.json`.
- [ ] **Step 3:** Write `docs/notes/gemini-interactions.md` with the answers above and the measured time to first event. If Interactions async streaming did not produce function-call steps, record `ADAPTER_API = "generate_content_stream"` here; Task 9 follows it.
- [ ] **Step 4: Verify** that neither fixture contains the API key: `grep -c "$GEMINI_API_KEY" tests/fixtures/gemini_stream_*.json` should print `0`.
- [ ] **Step 5: Commit** with message `"Record Gemini streaming fixtures and API notes"`.

---

### Task 9: GeminiAdapter: stream assembler and SDK call

**Files:**
- Create: `src/realtime_cua/adapters/events.py`, `src/realtime_cua/adapters/gemini.py`
- Test: `tests/test_stream_assembler.py`, `tests/test_gemini_live_call.py` (`@pytest.mark.network`)

**Interfaces:**
- Consumes: the fixtures and notes from Task 8, `parse_action`, `Usage`, `AdapterError`, `ModelAdapter`
- Produces:
  - `StreamAssembler(frame_id: int, intent_version: int)` with `feed(event: dict) -> list[Action | Usage]` and `finish() -> list[Action | Usage]`. It emits an `Action` the moment a function-call step closes (its close event, the next step's start, or `finish`), never earlier. Arguments are concatenated and `json.loads`ed if they arrive as a string. A call that fails `parse_action` is dropped with `logging.warning` and counted in `assembler.invalid`. It emits `Usage` from the usage fields named in the notes (`total_input_tokens`, `total_output_tokens`, `total_thought_tokens` on the Interactions path).
  - `GeminiAdapter(settings: Settings, client: genai.Client | None = None)` implements `ModelAdapter.stream_actions`. It turns each SDK event into a dict (`model_dump(mode="json")`), feeds the assembler, and yields the results. SDK exceptions are wrapped in `AdapterError`. `asyncio.CancelledError` propagates and closes the stream (`aclose()` in `finally`). It sets `thinking_level=settings.thinking_level`.

- [ ] **Step 1: Write the failing tests** (offline, using the fixtures)

```python
def test_multi_call_fixture_yields_actions_in_order_then_usage():
    out = feed_all(StreamAssembler(5, 2), load("gemini_stream_multi_call.json"))
    names = [a.name for a in out if isinstance(a, Action)]
    assert names[:2] == ["click", "type_text"] and isinstance(out[-1], Usage)
    assert all(a.frame_id == 5 and a.intent_version == 2 for a in out if isinstance(a, Action))

def test_first_action_emitted_before_stream_end():
    events = load("gemini_stream_multi_call.json"); asm = StreamAssembler(1, 1)
    first_idx = next(i for i, e in enumerate(events) if any(isinstance(x, Action) for x in asm.feed(e)))
    assert first_idx < len(events) - 1

def test_text_only_fixture_yields_only_usage(): ...
def test_invalid_call_is_dropped_not_raised(): ...   # synthetic events for click with x=5000 -> no Action, invalid == 1
def test_args_split_across_deltas(): ...             # synthetic: '{"x": 1' + '2, "y": 3}' -> click(12, 3)

@pytest.mark.network
async def test_real_stream_first_action_under_budget(): ...   # desktop.png, "click Start" -> first Action < 2.0 s, Usage.input_tokens > 0
```

- [ ] **Step 2: Run** `pytest tests/test_stream_assembler.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both modules, following `docs/notes/gemini-interactions.md` for the event field names.
- [ ] **Step 4: Run** `pytest -v`, then `pytest -m network tests/test_gemini_live_call.py -v` with a key set. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add streaming Gemini adapter"`.

---

### Task 10: Infer loop

**Files:**
- Create: `src/realtime_cua/infer.py`
- Test: `tests/test_infer.py`

**Interfaces:**
- Consumes: `SharedState`, `ModelAdapter`, `build_turn_text`, `encode_jpeg`, `frame_changed`, `Timeline` (`INFER_START`, `FIRST_CHUNK`, `ACTION_PARSED`, `RESPONSE_COMPLETE`, `USAGE`, `ACTION_DROPPED`)
- Produces:
  - `class ActionQueue`, a wrapper around `asyncio.Queue[Action]`, with `put`, `get`, `drop_stale(current_version) -> int` (removes and returns the count of queued actions from older versions), `join_or_idle()`, and `task_done()`
  - `history: list[str]` held on `InferLoop`
  - `class InferLoop(state, adapter, queue, settings)`, with `async run() -> None` and `executed(action)` (a callback the executor calls to append to history). The trigger rules:
    1. Wait until an intent with non-empty text exists.
    2. When `intent.version` changes, cancel the in-flight stream task, call `queue.drop_stale` (each dropped action is marked `ACTION_DROPPED` with `reason="intent_changed"`), clear history, and start a stream on the latest frame.
    3. When a stream ends without `done`, wait until the queue is drained, then wait for `state.wait_frame_after(last_frame_id, settle_timeout_s)`. Start the next stream when that frame is a significant change, or when the timeout passes.
    4. When `done` has been executed, set `status="idle"`, mark `TASK_DONE`, and stop triggering for this version.
    5. A screen change with no active intent never calls the model.
    6. On `AdapterError`: retry once after 1 s, then set `status="error"` and `clear_intent()`.
  - It sets `status="thinking"` while streaming and marks `FIRST_CHUNK` on the first item the adapter yields.

- [ ] **Step 1: Write the failing tests** (FakeAdapter, frames published by the test)

```python
async def test_actions_pushed_before_stream_finishes():
    adapter = FakeAdapter([[("click", {"x": 1, "y": 1}), 0.5, ("done", {"summary": ""})]])
    ...; state.set_intent("x")
    a = await asyncio.wait_for(queue.get(), 0.2)          # arrives long before the 0.5 s sleep ends
    assert a.name == "click"

async def test_new_intent_cancels_inflight_and_drops_queued():
    adapter = FakeAdapter([[("click", {"x": 1, "y": 1}), 5.0, ("click", {"x": 2, "y": 2})], [("done", {"summary": ""})]])
    ...; state.set_intent("a"); await asyncio.sleep(0.05); state.set_intent("b"); await asyncio.sleep(0.05)
    assert len(adapter.calls) == 2 and "b" in adapter.calls[1]
    assert timeline.first(ACTION_DROPPED, None).data["reason"] == "intent_changed"

async def test_no_inference_without_intent(): ...      # publish 5 changed frames, adapter.calls == []
async def test_reinfers_after_settle_when_not_done(): ...   # first script lacks done -> second call happens after a new frame
async def test_done_stops_triggering(): ...
async def test_stream_error_retries_once_then_sets_error(): ...   # adapter raising AdapterError twice -> 2 calls, status == "error"
```

- [ ] **Step 2: Run** `pytest tests/test_infer.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Run the stream as a child `asyncio.Task` so it can be cancelled. The main loop waits on `asyncio.wait({intent_change, stream_task}, return_when=FIRST_COMPLETED)`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add event-triggered infer loop with cancellation"`.

---

### Task 11: Execute, part 1: validator

**Files:**
- Create: `src/realtime_cua/execute.py` (`Validator` only)
- Test: `tests/test_validator.py`

**Interfaces:**
- Consumes: `Action`, `to_pixels`, `region_changed`, `SharedState.get_frame`/`latest_frame`/`intent`, `Rect`
- Produces:
  - `@dataclass(frozen=True) Verdict(ok: bool, reason: str = "", stale: bool = False)`
  - `Validator(screen_wh, forbidden: list[Rect], settings, check_staleness: bool = True)` with `check(action, state) -> Verdict`. Checks run in this order:
    1. Is the action name one of `ACTION_NAMES`?
    2. Is the point (after `to_pixels`) inside the screen and outside every forbidden rect? Otherwise: `"outside_screen"` or `"forbidden_region"`.
    3. Does a hotkey contain `esc`? Then `"esc_blocked"`. Is it a blocked combo (`{"win","l"}` or `{"ctrl","alt","delete"}`)? Then `"blocked_combo"`. Is every key in `pyautogui.KEYBOARD_KEYS`? Otherwise `"unknown_key"`.
    4. Is `state.actions_this_task >= max_actions_per_task`? Then `"action_limit"`.
    5. Staleness, only when `check_staleness` is on: if `action.intent_version != state.intent.version` → stale `"intent_changed"`. If the action has a point and `action.frame_id != latest.frame_id`: if the source frame has gone from the ring → stale `"frame_evicted"`; if `region_changed(source.image, latest.image, px, half_size, mean_threshold)` → stale `"region_changed"`.
  - Non-positional actions skip the region check.

- [ ] **Step 1: Write the failing tests**

```python
def test_rejects_esc_hotkey(): assert v.check(act("hotkey", keys=["esc"]), st).reason == "esc_blocked"
def test_rejects_point_in_overlay(): ...          # forbidden [(660,0,1260,32)], click normalized to (960,10) px -> "forbidden_region"
def test_rejects_after_action_limit(): ...
def test_stale_intent(): ...                       # action v1, state v2 -> stale True, "intent_changed"
def test_target_region_changed_is_stale(): ...     # frame 1 vs frame 2 differ at target -> "region_changed"
def test_unrelated_region_change_still_ok(): ...   # differ far from target -> ok
def test_type_text_ignores_frame_mismatch(): ...
def test_baseline_mode_skips_staleness(): ...      # check_staleness=False + changed region -> ok
```

- [ ] **Step 2: Run** `pytest tests/test_validator.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add action validator with staleness checks"`.

---

### Task 12: Execute, part 2: drivers and execute loop

**Files:**
- Create: `src/realtime_cua/drivers.py`
- Modify: `src/realtime_cua/execute.py`
- Test: `tests/test_execute.py`, `tests/test_drivers_hw.py` (`@pytest.mark.hardware`)

**Interfaces:**
- Consumes: `ActionQueue`, `Validator`, `InferLoop.executed`, `to_pixels`, `describe`, `Timeline` (`ACTION_EXECUTED`, `ACTION_DROPPED`)
- Produces:
  - `class InputDriver(Protocol)`, with methods:
    - `click(x_px, y_px)`
    - `double_click(x_px, y_px)`
    - `type_text(text, should_stop: Callable[[], bool])`
    - `hotkey(keys: list[str])`
    - `scroll(clicks, x_px=None, y_px=None)`
  - `PyAutoGuiDriver()` sets `pyautogui.PAUSE = 0` and `FAILSAFE = True` in `__init__`. `type_text` writes in chunks of 20 characters with `pyautogui.write(chunk, interval=0)` and checks `should_stop()` before each chunk.
  - `FakeDriver` records calls as `[("click", 959, 539), ...]`.
  - `async execute_loop(state, queue, validator, driver, screen_wh, on_executed: Callable[[Action], None]) -> None`:
    - For each action it checks `state.killed` first and returns if it is set.
    - On `Verdict` not ok it marks `ACTION_DROPPED(reason, stale)`.
    - Otherwise it runs the driver call in `asyncio.to_thread`, increments `actions_this_task`, sets `last_action = describe(action)` and `status="acting"`, marks `ACTION_EXECUTED`, then calls `on_executed`.
    - `wait` is `asyncio.sleep(seconds)` with no driver call.
    - `done` makes no driver call, but still calls `on_executed`.
    - When the verdict is `"action_limit"` it sets `status="limit"` and calls `state.clear_intent()`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_executes_valid_click_in_pixels(): ...   # click(500,500) on (1920,1080) -> FakeDriver ("click", 960, 540)
async def test_stale_action_not_executed_and_counted(): ...
async def test_killed_state_executes_nothing(): ...
async def test_limit_reached_clears_intent(): ...

def test_type_text_stops_on_kill():
    calls = []; d = PyAutoGuiDriver.__new__(PyAutoGuiDriver); d._write = lambda s: calls.append(s)
    stops = iter([False, True]); d.type_text("x" * 100, lambda: next(stops))
    assert calls == ["x" * 20]

@pytest.mark.hardware
def test_pyautogui_moves_cursor(): ...   # click at a corner-safe point, pyautogui.position() matches
```

- [ ] **Step 2: Run** `pytest tests/test_execute.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `PyAutoGuiDriver` goes through a `_write` attribute (default `pyautogui.write`) so the test can swap it out.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add input drivers and execute loop"`.

---

### Task 13: Orchestrator and CLI (realtime mode)

**Files:**
- Create: `src/realtime_cua/orchestrator.py`, `src/realtime_cua/__main__.py`
- Test: `tests/test_orchestrator.py`

**Interfaces:**
- Consumes: everything from Tasks 1–12
- Produces:
  - `async run_realtime(settings, adapter, driver, grabber, source, transcriber, *, overlay_rect: Rect | None = None, state: SharedState | None = None, stop_when_idle: bool = False) -> SharedState`:
    - it calls `ensure_dpi_aware()` and `check_capture_matches_input`, binds the loop, and starts `KillSwitch`;
    - it runs observe, listen, infer and execute in an `asyncio.TaskGroup`, plus a watcher task;
    - the watcher cancels the group when `state.killed`, and also when `stop_when_idle` is set and a task has reached `TASK_DONE`, `limit` or `error`;
    - it always stops the kill switch in `finally`.
    - `source` may be `None`; in that case no listen loop runs, and the benchmark injects intents.
  - CLI: `python -m realtime_cua realtime [--no-overlay]`. Subcommands added by later tasks: `baseline --intent TEXT`, `live`, `bench`, `report DIR`.

- [ ] **Step 1: Write the failing tests** (all fakes)

```python
async def test_end_to_end_with_fakes():
    st = await asyncio.wait_for(run_realtime(settings, FakeAdapter([[("click", {"x": 500, "y": 500}), ("done", {"summary": ""})]]),
        drv, FakeGrabber.static(img), FakeSource(speech("go")), FakeTranscriber("go"), stop_when_idle=True), 5)
    assert drv.calls[0][0] == "click" and st.timeline.first(TASK_DONE, None)

async def test_kill_stops_all_loops_quickly(): ...   # request_kill after 0.1 s -> run_realtime returns < 0.5 s, no further driver calls
```

- [ ] **Step 2: Run** `pytest tests/test_orchestrator.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Allow `ensure_dpi_aware` and `check_capture_matches_input` to be injected so the tests can skip them.
- [ ] **Step 4: Manual check.** Run `python -m realtime_cua realtime`, say "open the start menu", and confirm the Start menu opens. Press Esc during a long command and confirm everything stops.
- [ ] **Step 5: Commit** with message `"Add realtime orchestrator and CLI"`.

---

### Task 14: Baseline sequential agent

**Files:**
- Create: `src/realtime_cua/baseline.py`
- Modify: `src/realtime_cua/__main__.py` (add the `baseline` subcommand)
- Test: `tests/test_baseline.py`

**Interfaces:**
- Consumes: `ModelAdapter`, `Validator(check_staleness=False)`, `InputDriver`, `Grabber`, `encode_jpeg`, `build_turn_text`, `SharedState`, `Timeline`
- Produces: `SequentialAgent(settings, adapter, driver, grabber, validator, state)` with `async run_task(intent_text: str, task_id: str, speech_end_ts: float) -> None`. It loops: grab → mark `INFER_START` → collect the **entire** stream into a list (mark `FIRST_CHUNK` and `RESPONSE_COMPLETE`) → only then execute every action in order through the same driver and validator rules (marking `ACTION_EXECUTED` and `ACTION_DROPPED`) → stop on `done`, the action limit, kill, or `task_timeout_s`. The marks use the same event names as the realtime path, so the benchmark compares them directly.

- [ ] **Step 1: Write the failing tests**

```python
async def test_baseline_waits_for_full_response_before_acting():
    adapter = FakeAdapter([[("click", {"x": 1, "y": 1}), 0.3, ("done", {"summary": ""})]])
    await agent.run_task("x", "t1", time.perf_counter())
    tl = state.timeline
    assert tl.first(ACTION_EXECUTED, "t1").ts >= tl.first(RESPONSE_COMPLETE, "t1").ts

async def test_baseline_loops_until_done(): ...      # two scripted turns, second has done -> 2 adapter calls
async def test_baseline_respects_kill_and_limit(): ...
```

- [ ] **Step 2: Run** `pytest tests/test_baseline.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with message `"Add sequential baseline agent"`.

---

### Task 15: Benchmark testbed and task set

**Files:**
- Create: `src/realtime_cua/bench/__init__.py`, `bench/testbed.py`, `bench/tasks.json`, `bench/tasks.py`, `scripts/record_task_audio.py`
- Test: `tests/test_bench_tasks.py`

**Interfaces:**
- Produces:
  - `python -m realtime_cua.bench.testbed --scenario ID --state PATH --seed N` opens a Tk window at (100, 100) sized 900×700, shows the widgets for that scenario, and writes the full widget state to `PATH` as JSON after every change, for example `{"clicked": [...], "fields": {...}, "checked": {...}, "selected": ...}`.
  - `@dataclass BenchTask(id, utterance, scenario, expect: dict, timeout_s: float = 60)`
  - `load_tasks(path=None) -> list[BenchTask]`
  - `check_success(task, state_json: dict) -> bool`: a recursive subset match of `expect`. A special key `{"file": path, "contains": s}` checks a file instead.
  - The 12 tasks in `tasks.json`, each with its id, utterance and success condition:
    1. `click_submit`: "click the submit button" → `clicked ⊇ ["Submit"]`
    2. `type_name`: "type Ada Lovelace in the name field" → `fields.name == "Ada Lovelace"`
    3. `form_two_fields`: "set email to a@b.co and city to Paris then submit"
    4. `check_agree`: "tick the I agree box"
    5. `radio_large`: "choose the large size"
    6. `double_click_item`: "open Banana from the list" (needs a double-click)
    7. `scroll_item_40`: "scroll down to item 40 and select it"
    8. `replace_text`: "replace the text in the note with done" (select all, then type)
    9. `tab_settings`: "go to the settings tab and enable dark mode"
    10. `delayed_button`: "click continue when it appears" (the button appears after 2 s)
    11. `color_tile`: "click the red tile" (6 tiles shuffled by the seed)
    12. `moving_target`: "click Go" (the button moves once, 0.5 s after the window is shown, to a seeded position; this demonstrates stale-action dropping)
  - `scripts/record_task_audio.py` prompts with each utterance and saves `bench/audio/<id>.wav` at 16 kHz mono through sounddevice.

- [ ] **Step 1: Write the failing tests**

```python
def test_twelve_tasks_with_unique_ids(): ts = load_tasks(); assert len(ts) == 12 and len({t.id for t in ts}) == 12
def test_check_success_subset(): assert check_success(task(expect={"fields": {"name": "A"}}), {"fields": {"name": "A", "x": 1}})
def test_check_success_fails_on_mismatch(): ...
def test_every_scenario_exists_in_testbed(): ...   # each task.scenario in testbed.SCENARIOS
```

- [ ] **Step 2: Run** `pytest tests/test_bench_tasks.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Keep scenario construction in a `SCENARIOS: dict[str, Callable[[tk.Frame, Recorder, random.Random], None]]`.
- [ ] **Step 4: Manual check.** Run each scenario by hand, click it to success, and confirm that `check_success` returns True on the state file it wrote.
- [ ] **Step 5: Commit** with message `"Add benchmark testbed and 12 scripted tasks"`.

---

### Task 16: Benchmark runner

**Files:**
- Create: `src/realtime_cua/bench/runner.py`
- Modify: `src/realtime_cua/metrics.py` (add `stage_durations`), `src/realtime_cua/__main__.py` (add the `bench` subcommand)
- Test: `tests/test_bench_runner.py`, `tests/test_stages.py`

**Interfaces:**
- Consumes: `run_realtime(..., stop_when_idle=True)`, `SequentialAgent.run_task`, `load_tasks`, `check_success`, `Timeline`, `Usage`, `WavSource`
- Produces:
  - `stage_durations(events: list[Event], task_id: str) -> dict[str, float | None]` in milliseconds:
    - `stt = INTENT_COMMITTED − SPEECH_END`
    - `trigger = INFER_START − INTENT_COMMITTED`, where `INTENT_COMMITTED` falls back to `SPEECH_END` when text is injected
    - `ttfc = FIRST_CHUNK − INFER_START`
    - `first_action_parse = first ACTION_PARSED − FIRST_CHUNK`
    - `wait_full_response = RESPONSE_COMPLETE − FIRST_CHUNK` (baseline only)
    - `first_exec = first ACTION_EXECUTED − first ACTION_PARSED`
    - `speech_to_first_action = first ACTION_EXECUTED − SPEECH_END` (the headline metric)
    - `task_total = TASK_DONE − SPEECH_END`
    - A missing event gives None.
  - `PRICING = [(date(2026, 1, 1), 0.75, 3.75), (date(2027, 1, 1), 1.50, 7.50)]`, in USD per 1M tokens for input and output (thinking counts as output).
  - `cost_usd(usage: Usage, on: date) -> float`
  - `async run_benchmark(agents: list[str], repeats: int = 3, out_dir: Path, adapter_factory, task_ids: list[str] | None = None, use_audio: bool = True) -> Path`:
    - for each task × agent × repeat: start the testbed subprocess with seed = repeat, wait for its first state write, then run the agent;
    - if `bench/audio/<id>.wav` exists and `use_audio` is on, the realtime agent uses `WavSource`; otherwise both agents get `set_intent(utterance, speech_end_ts=now)`. The baseline always starts at the same `speech_end_ts` moment as the realtime agent, so `stt` is reported separately and does not bias the comparison;
    - it enforces `timeout_s`, reads the state file for `check_success`, and kills the testbed;
    - it writes `runs.csv` with the columns `task_id, agent, repeat, success, speech_to_first_action_ms, task_total_ms, actions_executed, stale_dropped, invalid_dropped, model_calls, input_tokens, output_tokens, thought_tokens, cost_usd, error` plus one column per stage, and `events.csv` with the raw timeline.
  - CLI: `python -m realtime_cua bench --agents realtime,baseline --repeats 3 [--tasks id,...] [--no-audio]`

- [ ] **Step 1: Write the failing tests**

```python
def test_stage_durations_from_synthetic_timeline(): ...   # hand-built events -> speech_to_first_action == 420.0, wait_full_response None
def test_cost_switches_on_2027(): 
    u = Usage(1_000_000, 1_000_000, 0)
    assert cost_usd(u, date(2026, 12, 31)) == 4.50 and cost_usd(u, date(2027, 1, 1)) == 9.00
async def test_runner_writes_csv_with_fake_adapter_and_testbed_stub(tmp_path): ...
    # testbed launcher and driver injected as fakes that write a success state; both agents -> runs.csv has 2 rows, success True
```

- [ ] **Step 2: Run** `pytest tests/test_bench_runner.py tests/test_stages.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Let the testbed launcher be injected (default: `subprocess.Popen([sys.executable, "-m", "realtime_cua.bench.testbed", ...])`).
- [ ] **Step 4: Real run.** `python -m realtime_cua bench --repeats 1 --tasks click_submit,type_name` produces `results/<ts>/runs.csv` with 4 rows.
- [ ] **Step 5: Commit** with message `"Add benchmark runner with stage timings and cost"`.

---

### Task 17: Benchmark report

**Files:**
- Create: `src/realtime_cua/bench/report.py`
- Modify: `src/realtime_cua/__main__.py` (add the `report` subcommand)
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `runs.csv` from Task 16
- Produces: `build_report(run_dir: Path) -> Path`. It writes these files into `run_dir`:
  - `latency.png`: a box plot of `speech_to_first_action_ms` per agent, with a dashed line at 1000 ms;
  - `stages.png`: stacked bars of the median for each stage per agent;
  - `success.png`: success rate per agent;
  - `cost.png`: mean tokens and cost per task per agent;
  - `report.md`: a summary table per agent (median and p90 `speech_to_first_action_ms`, % of runs under 1 s, success %, total stale drops, mean model calls, mean tokens, mean cost), a per-task table, the charts embedded with relative links, and the model id, thinking level and price date used.

- [ ] **Step 1: Write the failing tests**

```python
def test_report_from_sample_csv(tmp_path):
    write_sample_runs(tmp_path)                  # 2 agents × 2 tasks × 2 repeats, known values
    md = build_report(tmp_path).read_text()
    assert "| realtime |" in md and "under 1 s" in md
    assert all((tmp_path / f).exists() for f in ["latency.png", "stages.png", "success.png", "cost.png"])

def test_median_and_p90_values(): ...            # known inputs -> exact medians in table
```

- [ ] **Step 2: Run** `pytest tests/test_report.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with pandas and matplotlib (`matplotlib.use("Agg")`).
- [ ] **Step 4: Run** `python -m realtime_cua report results/<ts>` on the Task 16 run and open `report.md`.
- [ ] **Step 5: Commit** with message `"Add benchmark report with charts"`.

---

### Task 18: Overlay UI

**Files:**
- Create: `src/realtime_cua/overlay.py`
- Modify: `src/realtime_cua/orchestrator.py` (start the overlay, pass its rect as the observe mask and as a validator forbidden region)
- Test: `tests/test_overlay.py`

**Interfaces:**
- Consumes: `state.status`, `state.transcript`, `state.last_action`
- Produces:
  - `overlay_rect(screen_wh, width=600, height=32) -> Rect`, centred at the top: `((W-600)//2, 0, (W+600)//2, 32)`
  - `format_bar(status, transcript, last_action, max_chars=80) -> str`, for example `"● thinking | open notepad | last: click(512,300)"`, with the transcript cut down to `…` plus its last characters
  - `class Overlay(state, rect)` with `start()`, which runs Tk in a daemon thread (`overrideredirect(True)`, `attributes("-topmost", True)`, `attributes("-alpha", 0.85)`, a status dot coloured by status, and a poll of `state` every 100 ms through `after`), and `stop()`, which is thread-safe through `after(0, root.destroy)`

- [ ] **Step 1: Write the failing tests**

```python
def test_overlay_rect_top_center(): assert overlay_rect((1920, 1080)) == (660, 0, 1260, 32)
def test_format_bar_truncates_long_transcript(): ...   # 200-char transcript -> len <= 80 + fixed parts, starts with "…"
def test_format_bar_shows_killed(): ...
```

- [ ] **Step 2: Run** `pytest tests/test_overlay.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement**, then wire it into `run_realtime` (skipped with `--no-overlay` and during the benchmark by default).
- [ ] **Step 4: Manual check.** Run `python -m realtime_cua realtime`. The bar stays on top, the transcript updates while you speak, and the timeline shows no extra `INFER_START` while you speak with no intent active (this is Review Focus 2).
- [ ] **Step 5: Commit** with message `"Add always-on-top status overlay"`.

---

### Task 19: Live API mode (stretch)

**Files:**
- Create: `scripts/probe_live.py`, `docs/notes/gemini-live.md`, `src/realtime_cua/live_agent.py`
- Modify: `src/realtime_cua/__main__.py` (add `live`), `src/realtime_cua/bench/runner.py` (allow agent `live`)
- Test: `tests/test_live_agent.py`, `tests/test_live_hw.py` (`@pytest.mark.network`)

**Interfaces:**
- Consumes: `Validator` (staleness keyed on intent only), `InputDriver`, `execute_loop`'s single-action path (factor `execute_one(action, state, validator, driver, screen_wh) -> Verdict` out of Task 12's loop in this task), `MicSource`, `encode_jpeg`, `SharedState`, `FUNCTION_DECLARATIONS`, `SYSTEM_PROMPT`
- Produces:
  - `docs/notes/gemini-live.md`, which records from the probe: whether `response_modalities=["TEXT"]` works on `gemini-live-1` (otherwise use `["AUDIO"]` and throw the audio away); the measured session limit with video; whether `session_resumption` is needed; and the latency from a tool call to its response.
  - `class LiveSession(Protocol)` with `send_audio(pcm: bytes)`, `send_frame(jpeg: bytes)`, `send_text(text: str)`, `receive() -> AsyncIterator[LiveEvent]`, and `send_tool_responses(list[tuple[id, name, dict]])`
  - `LiveEvent = Transcript(text) | ToolCalls(list[(id, name, args)]) | TurnComplete`
  - `GeminiLiveSession` implements it with `client.aio.live.connect(model=settings.live_model, config={"response_modalities": [...], "tools": [{"function_declarations": FUNCTION_DECLARATIONS}], "input_audio_transcription": {}, "system_instruction": SYSTEM_PROMPT})`, using `http_options={"api_version": "v1beta"}`.
  - `LiveAgent(settings, session_factory, driver, validator, state)` with `async run(source: AudioSource | None) -> None`. It streams mic PCM as int16 at 16 kHz. It sends a JPEG only when `frame_changed`, and at most 1 frame per second. On `Transcript` it updates `state.transcript`. A transcript after a turn has completed counts as a new intent: it bumps the version and marks `SPEECH_END` at the transcript time. On `ToolCalls` it parses → `execute_one` → replies `{"result": "ok"}` or `{"result": "rejected", "reason": ...}`. It reconnects when the session closes, at the limit found by the probe. On kill it closes the session.

- [ ] **Step 1:** Write and run `scripts/probe_live.py` (network). Fill in `docs/notes/gemini-live.md`. Expected: at least one `tool_call` received for "click the Start button" with a frame sent.
- [ ] **Step 2: Write the failing tests** (a fake `LiveSession`)

```python
async def test_tool_call_executes_and_replies_ok(): ...          # ToolCalls([("c1","click",{"x":500,"y":500})]) -> driver click, reply ("c1","click",{"result":"ok"})
async def test_invalid_tool_call_replies_rejected(): ...         # x=5000 -> no driver call, reply result "rejected"
async def test_frames_throttled_to_1fps(): ...                    # 10 changed frames in 1 s -> <= 2 send_frame calls
async def test_reconnects_when_session_ends(): ...                # factory called twice
async def test_kill_closes_session(): ...
```

- [ ] **Step 3: Run** `pytest tests/test_live_agent.py -v`. Expected: FAIL. **Implement**, then run again. Expected: PASS.
- [ ] **Step 4: Real run.** `python -m realtime_cua live`: say "open the start menu" and it opens. Then `python -m realtime_cua bench --agents realtime,baseline,live --repeats 1 --tasks click_submit`, where the live agent gets the utterance through `send_text`. Expected: 3 rows in `runs.csv`.
- [ ] **Step 5: Commit** with message `"Add Gemini Live API mode"`.

---

## Spec coverage check

| Spec item | Task |
|---|---|
| observe: dxcam, single slot, skip unchanged, frame_id | 3, 4 (single slot with a 16-frame ring used only for the region staleness check) |
| listen: faster-whisper partials, intent_version | 5 |
| infer: state-change trigger, streamed function calls, push each one when complete, cancel on intent change | 7, 8, 9, 10 |
| execute: valid (on screen, allowed), not stale (frame or intent, target region), pyautogui | 11, 12 |
| Safety: Esc, action cap, on-screen only | 2, 11, 12, 13 |
| Baseline with the same adapter | 14 |
| Benchmark: 10–15 tasks, latency, stages, success, stale drops, tokens and cost, CSV, charts, markdown | 15, 16, 17 |
| UI: always-on-top bar | 18 |
| Stretch: Live API | 19 |
| Non-goals respected | Global Constraints |
