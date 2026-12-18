# realtime-cua — Specification

## Goal

A voice-controlled computer-use agent for Windows that sees the screen, hears the user, and performs actions with **<1s latency**, plus a benchmark proving it beats the traditional sequential loop using the **same model** (Gemini Flash).

## Architecture

Four concurrent asyncio loops sharing state:

1. **observe**: dxcam screen capture into a single-slot "latest frame" buffer (overwrite, never queue). Unchanged frames are skipped using a downscaled diff. Each frame gets an increasing `frame_id`.
2. **listen**: mic -> streaming STT (faster-whisper, partial results). Each new intent increments `intent_version`.
3. **infer**: triggered only on state change (new intent or significant screen change). Streams Gemini output; actions are function calls (`click`, `double_click`, `type_text`, `hotkey`, `scroll`, `wait`, `done`). Each command is pushed as soon as it is complete. In-flight inference is cancelled when `intent_version` changes.
4. **execute**: runs commands only if they are valid (inside the screen, allowed) and not stale (`frame_id`/`intent_version` current, target region unchanged). Uses pyautogui.

## Safety

- Esc kills everything instantly.
- Maximum number of actions per task.
- No actions outside the screen.

## Baseline

A sequential agent (screenshot -> wait for the full response -> act -> repeat), using the same model adapter.

## Benchmark

- 10-15 scripted tasks, run with both agents.
- Metrics: speech-end-to-first-action latency, per-stage timings, success rate, stale actions dropped, tokens/cost per task.
- Output: CSV, charts and a markdown report.

## UI

A small always-on-top bar showing status, live transcript and last action.

## Stretch

A third mode using the Gemini Live API.

## Non-goals

- macOS/Linux
- Multi-monitor
- Model fine-tuning
