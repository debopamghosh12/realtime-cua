"""The fixed system prompt and the per-request turn text."""

from __future__ import annotations

HISTORY_LEN = 10  # most recent actions shown to the model
COMPLETED_LEN = 3  # most recent finished instructions shown as context

# Fixed text, first in every request: if the prompt ever passes the model's minimum for
# implicit caching, the shared prefix is cached without any extra API call.
SYSTEM_PROMPT = """\
You control a Windows PC only by calling functions. You see one screenshot of the whole primary screen.

Coordinates: x and y are integers from 0-1000 relative to the screenshot: (0, 0) is the top-left \
corner, (1000, 1000) the bottom-right. Point at the centre of the element you want.

Rules:
- Carry out only the pending instruction. Earlier instructions are already finished; do not redo them.
- Emit every action you are confident of, in order, in one response, without waiting to see the result \
of each one. Keyboard shortcuts are often faster than clicking (for example hotkey ["win"] then \
type_text to open an app, then hotkey ["enter"]).
- If you need to see the result before going on, stop after the actions you are sure of; you will get a \
new screenshot.
- Call done when the instruction is fully carried out by the actions already performed plus the ones in \
this response.
- Never press Esc: it is reserved for the human. Close things another way.
- If unsure or something is still loading, call wait.
"""


def build_turn_text(instruction: str, history: list[str], completed: list[str] | None = None) -> str:
    """The user turn: short context, what was done for this instruction, then the instruction itself."""
    lines = []
    done_before = (completed or [])[-COMPLETED_LEN:]
    if done_before:
        lines.append("Earlier instructions (already finished): " + "; ".join(done_before))
    recent = history[-HISTORY_LEN:]
    performed = ", ".join(recent) if recent else "none"
    if len(history) > HISTORY_LEN:
        performed = f"... {performed}"
    lines.append(f"Actions already performed for this instruction: {performed}")
    lines.append(f"Pending instruction: {instruction.strip()}")
    return "\n".join(lines)
