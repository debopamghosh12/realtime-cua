"""Fix misheard app names after speech-to-text: "Open look bad." -> "Open Notepad.".

Whisper mishears short app names as similar-sounding words ("loadpad", "load tab",
"note that"). Only the one or two words right after a launch verb (open, close,
launch, switch to, go to) are candidates, so the rest of a sentence is never touched.

A candidate is scored against each app name by spelling and by sound. The sound key
groups consonants that whisper confuses (b/p, d/t/th, k/g/c, l/n/m) and collapses
vowels, so "load tab" and "notepad" both become "nat-a-p-..." shapes. Spelling alone
can't separate "look bad" (43) from normal words like "camera" (50), while sound
plus spelling puts the real mishearings at 63-78. Some real words still sound close
("new tab" has the same sound key as "load tab"), so a keep list protects them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

log = logging.getLogger(__name__)

APP_NAMES = ("Notepad", "Calculator", "Chrome", "Settings", "File Explorer")
TRIGGERS = (("open",), ("close",), ("launch",), ("switch", "to"), ("go", "to"))
ARTICLES = frozenset({"the", "a", "an", "my"})
# Real targets of "open"/"close" that sound close to an app name: never replaced.
DEFAULT_KEEP = (
    "new tab", "tab", "tabs", "a tab", "new window", "window", "windows", "file", "files", "folder",
    "notes", "notes app", "calendar", "camera", "code", "google", "it", "this", "that", "them", "app", "apps", "menu",
)
DEFAULT_THRESHOLD = 60.0

_TOKEN = re.compile(r"[A-Za-z0-9']+")
_SOUND = str.maketrans({"b": "p", "d": "t", "g": "k", "c": "k", "q": "k", "x": "k", "l": "n", "m": "n",
                        "v": "f", "z": "s", "w": "", "h": "", "y": "a"})


def sound_key(text: str) -> str:
    s = text.lower().replace(" ", "")
    s = s.replace("th", "t").replace("ph", "f").replace("ck", "k")
    s = re.sub(r"[aeiou]+", "a", s.translate(_SOUND))
    return re.sub(r"(.)\1+", r"\1", s)


@dataclass(frozen=True)
class Change:
    heard: str  # the words that were replaced, lowercase
    name: str  # the app name put in their place
    score: float


@dataclass(frozen=True)
class Corrected:
    raw: str
    text: str
    changes: list[Change] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.text != self.raw


class AppNameCorrector:
    def __init__(self, app_names: tuple[str, ...] = APP_NAMES, threshold: float = DEFAULT_THRESHOLD,
                 keep: tuple[str, ...] = DEFAULT_KEEP) -> None:
        """``threshold``: 0-100 similarity needed to replace (higher = fewer corrections)."""
        self.app_names = app_names
        self.threshold = threshold
        self.keep = frozenset(k.lower() for k in keep)
        self._keys = {name: (name.lower().replace(" ", ""), sound_key(name)) for name in app_names}

    def score(self, heard: str, name: str) -> float:
        flat, key = self._keys[name]
        heard_key = sound_key(heard)
        if len(heard_key) < 0.6 * len(key):
            return 0.0  # far too short to be this name ("note", "load")
        return 0.4 * fuzz.ratio(heard.replace(" ", ""), flat) + 0.6 * fuzz.ratio(heard_key, key)

    def correct(self, text: str) -> Corrected:
        changes: list[Change] = []
        out, pos = text, 0
        while True:
            found = self._next_fix(out, pos)
            if found is None:
                break
            start, end, name, change = found
            out = out[:start] + name + out[end:]
            pos = start + len(name)
            if change is not None:
                changes.append(change)
        result = Corrected(text, out, changes)
        if result.changed:
            details = ", ".join(f"{c.heard} -> {c.name}, score {c.score:.0f}" for c in changes)
            log.info("corrected %r -> %r (%s)", text, out, details)
        return result

    def _next_fix(self, text: str, pos: int):
        """Find the next trigger after ``pos`` and the replacement for the words after it, if any.

        Returns (start, end, replacement, change) for the text slice to replace, or None when
        there are no more triggers. A trigger with nothing to fix returns a no-op slice.
        """
        tokens = [m for m in _TOKEN.finditer(text) if m.start() >= pos]
        words = [m.group().lower() for m in tokens]
        for i in range(len(tokens)):
            for trig in TRIGGERS:
                if tuple(words[i:i + len(trig)]) != trig:
                    continue
                trig_end = tokens[i + len(trig) - 1]
                j = i + len(trig)
                article = None
                if j < len(words) and words[j] in ARTICLES:
                    article, j = tokens[j], j + 1
                best = self._best(tokens, words, j)
                if best is None:
                    end = tokens[min(j, len(tokens) - 1)].end() if tokens else len(text)
                    return end, end, "", None  # nothing to fix here: carry on after it
                n, name, score = best
                lead = text[trig_end.end():article.end()] if article is not None else ""
                replacement = text[tokens[i].start():trig_end.end()] + (lead if lead else "") + " " + name
                return (tokens[i].start(), tokens[j + n - 1].end(), replacement,
                        Change(" ".join(words[j:j + n]), name, score))
        return None

    def _best(self, tokens, words, j: int):
        if j >= len(words):
            return None
        spans = [" ".join(words[j:j + n]) for n in (1, 2) if j + n <= len(words)]
        if len(spans) == 2 and spans[1] in self.keep:
            return None  # "new tab": a real target, and so is its first word
        allowed = [n for n, span in enumerate(spans, start=1) if span not in self.keep]  # "file" alone, not "file explore"
        for n, span in enumerate(spans, start=1):  # already the name: leave it as said
            raw = " ".join(t.group() for t in tokens[j:j + n])
            if any(raw.lower() == name.lower() for name in self.app_names):
                return None
        best = None
        for n, span in enumerate(spans, start=1):
            if n not in allowed:
                continue
            for name in self.app_names:
                s = self.score(span, name)
                if s >= self.threshold and (best is None or s > best[2] or s == best[2] and n > best[0]):
                    best = (n, name, s)
        return best
