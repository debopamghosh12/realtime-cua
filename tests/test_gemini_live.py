"""Live smoke test against the real Gemini API. Runs only with -m network and GEMINI_API_KEY set."""

import dataclasses
import io

import numpy as np
import pytest
from PIL import Image

from realtime_cua.actions import Action
from realtime_cua.adapters.base import Usage
from realtime_cua.adapters.gemini import GeminiAdapter, GeminiSettings

pytestmark = pytest.mark.network


def synthetic_desktop() -> bytes:
    """A plain desktop with a taskbar and a Start-like button bottom-left (no real screen needed)."""
    img = np.full((720, 1280, 3), (40, 90, 160), np.uint8)
    img[680:, :] = (30, 30, 30)
    img[684:716, 8:48] = (0, 120, 215)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=80)
    return buf.getvalue()


@pytest.fixture
def settings():
    try:
        settings = GeminiSettings.from_env()
    except ValueError:
        pytest.skip("GEMINI_API_KEY not set")
    # checks that the API returns valid actions, not latency: allow a slow (overloaded) service
    return dataclasses.replace(settings, first_chunk_timeout_s=180.0, timeout_s=200.0)


async def test_real_stream_returns_a_valid_action_and_usage(settings):
    adapter = GeminiAdapter(settings)
    out = [x async for x in adapter.stream_actions(
        synthetic_desktop(), "Pending instruction: open the Start menu", 1, 1, (1280, 720))]
    actions = [x for x in out if isinstance(x, Action)]
    assert actions, "the model returned no valid action"
    assert isinstance(out[-1], Usage) and out[-1].input_tokens > 0
