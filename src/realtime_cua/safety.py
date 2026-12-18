"""Global Esc kill switch.

A keyboard hook (pynput first, the ``keyboard`` package as fallback) calls
``KillSwitch.trigger()`` on its own thread. ``trigger`` sets a thread-safe flag at
once, so worker threads (for example an input driver between keystrokes) can stop
via ``raise_if_killed()``, then, on the event loop thread, runs the registered
``on_kill`` callbacks and cancels every asyncio task that was not spared.

Only a human Esc kills. pynput tags synthetic key events as injected and those are
ignored. The ``keyboard`` package does not expose that flag, so with that backend
Esc is ignored while the executor is inside ``sending_keys()`` (and for
``AGENT_INPUT_GRACE_S`` after it, because that hook delivers events late).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator, Protocol, Sequence

log = logging.getLogger(__name__)


class Killed(Exception):
    """Raised by ``KillSwitch.raise_if_killed`` after Esc was pressed."""


class EscListener(Protocol):
    name: str
    reports_injected: bool  # True if the hook already drops synthetic (agent-sent) keys

    def start(self, on_esc: Callable[[], None]) -> None:
        """Install the hook; raise if it cannot be installed."""

    def stop(self) -> None: ...


def make_pynput_on_press(on_esc: Callable[[], None], esc_key: object = None) -> Callable[[object], None]:
    if esc_key is None:
        from pynput import keyboard

        esc_key = keyboard.Key.esc

    def on_press(key: object, injected: bool = False) -> None:
        if key == esc_key and not injected:
            on_esc()

    return on_press


class PynputEscListener:
    name = "pynput"
    reports_injected = True

    # pynput signals "ready" before it installs the Windows hook and swallows
    # install errors, so a failed hook shows up only as the thread exiting.
    HOOK_GRACE_S = 0.2

    def __init__(self, keyboard_module=None) -> None:
        if keyboard_module is None:
            from pynput import keyboard as keyboard_module  # ImportError -> caller falls back

        self._keyboard = keyboard_module
        self._listener = None

    def start(self, on_esc: Callable[[], None]) -> None:
        listener = self._keyboard.Listener(on_press=make_pynput_on_press(on_esc, self._keyboard.Key.esc))
        listener.start()
        listener.wait()
        listener.join(self.HOOK_GRACE_S)
        if not listener.is_alive():
            raise RuntimeError("pynput keyboard listener exited right after starting (hook not installed)")
        self._listener = listener

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


class KeyboardEscListener:
    name = "keyboard"
    reports_injected = False

    def __init__(self) -> None:
        import keyboard  # ImportError -> caller falls back

        self._keyboard = keyboard
        self._hook = None

    def start(self, on_esc: Callable[[], None]) -> None:
        self._hook = self._keyboard.on_press_key("esc", lambda _event: on_esc(), suppress=False)

    def stop(self) -> None:
        if self._hook is not None:
            self._keyboard.unhook(self._hook)
            self._hook = None


DEFAULT_LISTENERS: tuple[Callable[[], EscListener], ...] = (PynputEscListener, KeyboardEscListener)


class KillSwitch:
    AGENT_INPUT_GRACE_S = 0.05

    def __init__(
        self,
        listeners: Sequence[Callable[[], EscListener]] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._factories = DEFAULT_LISTENERS if listeners is None else tuple(listeners)
        self._clock = clock
        self._flag = threading.Event()
        self._lock = threading.Lock()
        self._fired = False
        self._processed = False
        self._callbacks: list[Callable[[], None]] = []
        self._listener: EscListener | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wait_loop: asyncio.AbstractEventLoop | None = None
        self._spare: set[asyncio.Task] = set()
        self._done = asyncio.Event()
        self._sending = 0
        self._sending_until = float("-inf")

    @property
    def killed(self) -> bool:
        return self._flag.is_set()

    @property
    def backend(self) -> str | None:
        return self._listener.name if self._listener else None

    def on_kill(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` on the loop thread when killed (e.g. ``action_queue.close``)."""
        self._callbacks.append(callback)

    # ----- agent input gate (keyboard backend only) -----

    @contextmanager
    def sending_keys(self) -> Iterator[None]:
        """Wrap every synthetic key/mouse send so the hook can tell it from a human Esc."""
        with self._lock:
            self._sending += 1
        try:
            yield
        finally:
            with self._lock:
                self._sending -= 1
                self._sending_until = self._clock() + self.AGENT_INPUT_GRACE_S

    def agent_sending_keys(self) -> bool:
        with self._lock:
            return self._sending > 0 or self._clock() < self._sending_until

    def _trigger_unless_agent_typing(self) -> None:
        if self.agent_sending_keys():
            log.info("Esc ignored: the agent is sending keys")
            return
        self.trigger()

    # ----- lifecycle -----

    def arm(self, loop: asyncio.AbstractEventLoop | None = None, *, spare: Iterable[asyncio.Task] = ()) -> str:
        """Bind to ``loop`` (default: the running loop) and install the first working Esc hook.

        Tasks in ``spare`` are not cancelled on kill. Returns the backend name.
        Calling it again replaces the installed hook. If the switch was triggered
        before arming, the kill is processed on the loop right away.
        Raises RuntimeError if no hook can be installed.
        """
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._loop = loop or asyncio.get_running_loop()
        self._spare = set(spare)
        errors = []
        for factory in self._factories:
            label = getattr(factory, "name", getattr(factory, "__name__", repr(factory)))
            try:
                listener = factory()
                label = listener.name
                gated = not getattr(listener, "reports_injected", False)
                listener.start(self._trigger_unless_agent_typing if gated else self.trigger)
            except Exception as exc:  # ImportError, OSError, hook failures
                log.warning("Esc hook backend %s unavailable: %s", label, exc)
                errors.append(f"{label}: {exc}")
                continue
            self._listener = listener
            mode = "ignored while the agent sends keys" if gated else "filtered by the injected flag"
            log.info("Esc kill switch READY: %s hook installed and alive (synthetic Esc %s)", listener.name, mode)
            if self.killed:
                self._loop.call_soon(self._kill_on_loop)
            return listener.name
        raise RuntimeError("could not install a global Esc hook: " + "; ".join(errors or ["no listeners"]))

    def disarm(self) -> None:
        self._loop = None
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def trigger(self) -> None:
        """Thread-safe. The first call kills; later calls do nothing."""
        with self._lock:
            if self._fired:
                return
            self._fired = True
        self._flag.set()
        # Never raise here: this runs on the hook thread, and an exception would
        # stop the pynput listener. Off-loop consumers still see ``killed``.
        try:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._kill_on_loop)
            elif self._wait_loop is not None:  # not armed, but someone is waiting
                self._wait_loop.call_soon_threadsafe(self._done.set)
        except RuntimeError:  # loop closed between arm() and now
            log.warning("kill switch fired after the event loop closed")

    def raise_if_killed(self) -> None:
        if self._flag.is_set():
            raise Killed()

    async def wait(self) -> None:
        """Return once the kill has been processed (immediately if killed while not armed).

        Await it directly from a spared task: a task that is not spared (including
        one created by ``asyncio.wait_for``) is cancelled by the kill itself.
        """
        if self._loop is None:
            self._wait_loop = asyncio.get_running_loop()
            if self.killed:
                return
        await self._done.wait()

    def _run_callbacks(self) -> None:
        for callback in self._callbacks:
            try:
                callback()
            except Exception:
                log.exception("kill callback failed")

    def _kill_on_loop(self) -> None:
        if self._processed:
            return
        self._processed = True
        self._run_callbacks()
        for task in asyncio.all_tasks(self._loop):
            if task not in self._spare:
                task.cancel()
        self._done.set()
