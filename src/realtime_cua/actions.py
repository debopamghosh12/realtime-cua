"""Actions the model can take, as function declarations, and their validation.

Coordinates are integers on a 0-1000 grid relative to the screenshot (0,0 top-left,
1000,1000 bottom-right). That is the normalized grid Gemini uses for image positions
(boxes are [ymin, xmin, ymax, xmax] in 0-1000; the computer-use docs scale "from the
normalized 1000x1000 coordinates"). Because the screenshot is a downscaled copy of the
whole screen with the same aspect ratio, a normalized point maps straight to screen
pixels, whatever size was sent; ``to_pixels`` is the only place that conversion happens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ACTION_NAMES = ("click", "double_click", "type_text", "hotkey", "scroll", "wait", "done")
GRID = 1000
MAX_TEXT = 500
MAX_KEYS = 4
SCROLL_DIRECTIONS = ("up", "down", "left", "right")
MAX_SCROLL = 20
MAX_WAIT_MS = 5000
# Esc is the human kill switch; an injected Esc must never come from the agent.
FORBIDDEN_KEYS = frozenset({"esc", "escape"})

_POINT = {
    "type": "object",
    "properties": {
        "x": {"type": "integer", "minimum": 0, "maximum": GRID, "description": "0 = left edge, 1000 = right edge"},
        "y": {"type": "integer", "minimum": 0, "maximum": GRID, "description": "0 = top edge, 1000 = bottom edge"},
    },
    "required": ["x", "y"],
}

FUNCTION_DECLARATIONS: list[dict[str, Any]] = [
    {"name": "click", "description": "Left-click once at a point on the screenshot (0-1000 grid).",
     "parameters": _POINT},
    {"name": "double_click", "description": "Double-click at a point on the screenshot (0-1000 grid).",
     "parameters": _POINT},
    {"name": "type_text", "description": "Type text into the focused element. Does not press Enter.",
     "parameters": {"type": "object", "required": ["text"],
                    "properties": {"text": {"type": "string", "maxLength": MAX_TEXT}}}},
    {"name": "hotkey", "description": "Press keys together, e.g. [\"win\"], [\"enter\"], [\"ctrl\", \"s\"]. "
                                      "Never Esc.",
     "parameters": {"type": "object", "required": ["keys"],
                    "properties": {"keys": {"type": "array", "items": {"type": "string"},
                                            "minItems": 1, "maxItems": MAX_KEYS}}}},
    {"name": "scroll", "description": "Scroll the element under the mouse.",
     "parameters": {"type": "object", "required": ["direction"],
                    "properties": {"direction": {"type": "string", "enum": list(SCROLL_DIRECTIONS)},
                                   "amount": {"type": "integer", "minimum": 1, "maximum": MAX_SCROLL,
                                              "description": "wheel steps, default 3"}}}},
    {"name": "wait", "description": "Wait for the screen to update (use when unsure or something is loading).",
     "parameters": {"type": "object", "required": ["ms"],
                    "properties": {"ms": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT_MS}}}},
    {"name": "done", "description": "The instruction is fully carried out (after the actions above).",
     "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}},
]


class ActionError(ValueError):
    """A function call that is not a valid action."""


@dataclass(frozen=True)
class Action:
    name: str
    args: dict[str, Any]
    frame_id: int  # the screenshot it was planned against
    intent_version: int  # the instruction it belongs to
    call_id: str | None = None
    pixel: tuple[int, int] | None = field(default=None, compare=False)  # screen pixels for click actions

    @property
    def point(self) -> tuple[int, int] | None:
        if "x" in self.args and "y" in self.args:
            return self.args["x"], self.args["y"]
        return None


def to_pixels(x: int, y: int, screen_wh: tuple[int, int]) -> tuple[int, int]:
    """0-1000 grid -> screen pixels (1000 is the last pixel, never one past the edge)."""
    w, h = screen_wh
    return round(x / GRID * (w - 1)), round(y / GRID * (h - 1))


def _int(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, float):
        if not value.is_integer():
            raise ActionError(f"{name} must be an integer, got {value!r}")
        value = int(value)
    if not lo <= value <= hi:
        raise ActionError(f"{name}={value} is outside {lo}..{hi}")
    return value


def _str(name: str, value: Any, max_len: int | None = None) -> str:
    if not isinstance(value, str):
        raise ActionError(f"{name} must be a string, got {value!r}")
    if max_len is not None and len(value) > max_len:
        raise ActionError(f"{name} is longer than {max_len} characters")
    return value


def _validate(name: str, args: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "click": {"x", "y"}, "double_click": {"x", "y"}, "type_text": {"text"}, "hotkey": {"keys"},
        "scroll": {"direction", "amount"}, "wait": {"ms"}, "done": {"reason"},
    }[name]
    extra = set(args) - allowed
    if extra:
        raise ActionError(f"{name} got unexpected arguments {sorted(extra)}")
    try:
        if name in ("click", "double_click"):
            return {"x": _int("x", args["x"], 0, GRID), "y": _int("y", args["y"], 0, GRID)}
        if name == "type_text":
            return {"text": _str("text", args["text"], MAX_TEXT)}
        if name == "hotkey":
            keys = args["keys"]
            if not isinstance(keys, list) or not 1 <= len(keys) <= MAX_KEYS:
                raise ActionError(f"keys must be a list of 1-{MAX_KEYS} strings, got {keys!r}")
            keys = [_str("key", k).strip().lower() for k in keys]
            if any(not k for k in keys):
                raise ActionError("empty key name")
            if FORBIDDEN_KEYS & set(keys):
                raise ActionError("Esc is reserved for the kill switch")
            return {"keys": keys}
        if name == "scroll":
            direction = _str("direction", args["direction"]).lower()
            if direction not in SCROLL_DIRECTIONS:
                raise ActionError(f"direction must be one of {SCROLL_DIRECTIONS}, got {direction!r}")
            return {"direction": direction, "amount": _int("amount", args.get("amount", 3), 1, MAX_SCROLL)}
        if name == "wait":
            return {"ms": _int("ms", args["ms"], 0, MAX_WAIT_MS)}
        return {"reason": _str("reason", args.get("reason", ""))}
    except KeyError as missing:
        raise ActionError(f"{name} is missing argument {missing}") from None


def parse_action(name: str, args: dict[str, Any] | None, frame_id: int, intent_version: int,
                 call_id: str | None = None, screen_wh: tuple[int, int] | None = None) -> Action:
    """Validate a function call; raises ``ActionError`` for anything not exactly allowed."""
    if name not in ACTION_NAMES:
        raise ActionError(f"unknown action {name!r}")
    if args is None and name != "done":
        raise ActionError(f"{name} needs arguments")
    if args is not None and not isinstance(args, dict):
        raise ActionError(f"arguments must be an object, got {args!r}")
    clean = _validate(name, dict(args or {}))
    pixel = None
    if screen_wh is not None and "x" in clean:
        pixel = to_pixels(clean["x"], clean["y"], screen_wh)
    elif "x" in clean:
        pixel = (clean["x"], clean["y"])  # no screen size given: grid units
    return Action(name, clean, frame_id, intent_version, call_id, pixel)


def describe(action: Action) -> str:
    """Short form for history, logs and the UI: click(512,300), type_text("hi")."""
    a = action.args
    if action.name in ("click", "double_click"):
        return f"{action.name}({a['x']},{a['y']})"
    if action.name == "type_text":
        text = a["text"] if len(a["text"]) <= 40 else a["text"][:37] + "..."
        return f'type_text("{text}")'
    if action.name == "hotkey":
        return f"hotkey({'+'.join(a['keys'])})"
    if action.name == "scroll":
        return f"scroll({a['direction']},{a['amount']})"
    if action.name == "wait":
        return f"wait({a['ms']}ms)"
    return f'done("{a["reason"]}")'
