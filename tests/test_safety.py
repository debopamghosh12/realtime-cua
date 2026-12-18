import asyncio
import threading
import time
from dataclasses import dataclass

import pytest

from realtime_cua.safety import Killed, KillSwitch, PynputEscListener, make_pynput_on_press
from realtime_cua.state import ActionQueue, QueueClosed


class FakeListener:
    def __init__(self, name="fake", fail=False):
        self.name, self.fail = name, fail
        self.on_esc = None
        self.stopped = False

    def start(self, on_esc):
        if self.fail:
            raise OSError("hook not available")
        self.on_esc = on_esc

    def stop(self):
        self.stopped = True


def armed(spare=(), listener=None):
    listener = listener or FakeListener()
    ks = KillSwitch(listeners=[lambda: listener])
    ks.arm(spare=spare)
    return ks, listener


async def test_esc_from_listener_thread_cancels_running_tasks():
    ks, listener = armed(spare={asyncio.current_task()})
    tasks = [asyncio.create_task(asyncio.sleep(10)) for _ in range(3)]
    await asyncio.sleep(0)
    start = time.perf_counter()
    threading.Thread(target=listener.on_esc).start()  # hooks call back on their own thread
    async with asyncio.timeout(1.0):  # not wait_for: that would run wait() in an unspared task
        await ks.wait()
    done, _ = await asyncio.wait(tasks, timeout=0.5)
    assert len(done) == 3 and all(t.cancelled() for t in tasks)
    assert time.perf_counter() - start < 0.1
    assert ks.killed


async def test_spared_task_survives_kill():
    ks, listener = armed(spare={asyncio.current_task()})
    listener.on_esc()
    await ks.wait()
    await asyncio.sleep(0.01)  # would raise CancelledError here if not spared
    assert ks.killed


async def test_kill_closes_queue_and_drops_pending_actions():
    @dataclass
    class Act:
        frame_id: int = 1
        intent_version: int = 1

    ks, listener = armed(spare={asyncio.current_task()})
    q = ActionQueue()
    ks.on_kill(q.close)
    q.put(Act())
    q.put(Act())
    listener.on_esc()
    await ks.wait()
    assert len(q) == 0
    with pytest.raises(QueueClosed):
        await q.get()


async def test_on_kill_callbacks_run_once_on_loop_thread():
    ks, listener = armed(spare={asyncio.current_task()})
    seen = []
    ks.on_kill(lambda: seen.append(threading.get_ident()))
    t = threading.Thread(target=lambda: (listener.on_esc(), listener.on_esc()))
    t.start()
    t.join()
    await ks.wait()
    await asyncio.sleep(0.01)
    assert seen == [threading.get_ident()]


async def test_failing_callback_does_not_block_others():
    ks, listener = armed(spare={asyncio.current_task()})
    seen = []
    ks.on_kill(lambda: 1 / 0)
    ks.on_kill(lambda: seen.append("ran"))
    listener.on_esc()
    await ks.wait()
    assert seen == ["ran"]


async def test_killed_flag_visible_to_threads_immediately():
    ks, listener = armed(spare={asyncio.current_task()})
    flags = []

    def worker():
        listener.on_esc()
        flags.append(ks.killed)  # before the loop has run anything

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert flags == [True]


def test_raise_if_killed():
    ks = KillSwitch(listeners=[])
    ks.raise_if_killed()
    ks.trigger()  # works even when not armed
    with pytest.raises(Killed):
        ks.raise_if_killed()


async def test_arm_prefers_first_listener():
    first, second = FakeListener("pynput"), FakeListener("keyboard")
    ks = KillSwitch(listeners=[lambda: first, lambda: second])
    assert ks.arm() == "pynput" and ks.backend == "pynput"
    assert second.on_esc is None


async def test_arm_falls_back_when_first_listener_fails():
    ks = KillSwitch(listeners=[lambda: FakeListener("pynput", fail=True), lambda: FakeListener("keyboard")])
    assert ks.arm() == "keyboard"


async def test_arm_falls_back_when_import_fails():
    def broken():
        raise ImportError("no pynput")

    ks = KillSwitch(listeners=[broken, lambda: FakeListener("keyboard")])
    assert ks.arm() == "keyboard"


async def test_arm_raises_when_no_listener_works():
    ks = KillSwitch(listeners=[lambda: FakeListener(fail=True)])
    with pytest.raises(RuntimeError, match="Esc"):
        ks.arm()


async def test_disarm_stops_listener():
    ks, listener = armed()
    ks.disarm()
    assert listener.stopped and ks.backend is None


def test_pynput_on_press_matches_only_esc():
    keyboard = pytest.importorskip("pynput.keyboard")
    hits = []
    on_press = make_pynput_on_press(lambda: hits.append(1))
    on_press(keyboard.KeyCode.from_char("a"))
    on_press(keyboard.Key.enter)
    on_press(keyboard.Key.esc)
    assert hits == [1]


class FakePynputModule:
    """Mimics pynput on win32: ready is signalled before the hook installs, then the thread may exit."""

    class Key:
        esc = "esc"

    def __init__(self, dies_after_ready):
        self.dies_after_ready = dies_after_ready
        module = self

        class Listener:
            def __init__(self, on_press):
                self.alive = True

            def start(self):
                pass

            def wait(self):
                pass

            def join(self, timeout=None):
                if module.dies_after_ready:
                    self.alive = False

            def is_alive(self):
                return self.alive

            def stop(self):
                self.alive = False

        self.Listener = Listener


def test_pynput_start_raises_if_hook_thread_dies_after_ready():
    listener = PynputEscListener(keyboard_module=FakePynputModule(dies_after_ready=True))
    with pytest.raises(RuntimeError, match="pynput"):
        listener.start(lambda: None)


def test_pynput_start_succeeds_when_thread_stays_alive():
    PynputEscListener(keyboard_module=FakePynputModule(dies_after_ready=False)).start(lambda: None)


async def test_dead_pynput_falls_back_to_keyboard():
    ks = KillSwitch(listeners=[lambda: PynputEscListener(keyboard_module=FakePynputModule(True)),
                               lambda: FakeListener("keyboard")])
    assert ks.arm() == "keyboard"


async def test_trigger_never_raises_on_hook_thread_when_loop_closes_mid_call():
    class ClosingLoop:
        def is_closed(self):
            return False

        def call_soon_threadsafe(self, *args):
            raise RuntimeError("Event loop is closed")

    ks = KillSwitch(listeners=[])
    ks._loop = ClosingLoop()
    ks.trigger()  # must not raise: an exception here would kill the pynput listener
    assert ks.killed


# ---------- only a human Esc kills ----------

def test_pynput_injected_esc_is_ignored():
    hits = []
    on_press = make_pynput_on_press(lambda: hits.append(1), esc_key="esc")
    on_press("esc", True)  # synthetic (agent-sent) Esc
    assert hits == []
    on_press("esc", False)  # real keyboard
    assert hits == [1]


def test_pynput_listener_reports_injected_events():
    assert PynputEscListener.reports_injected is True


class GateClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


async def test_keyboard_backend_ignores_esc_while_agent_sends_keys():
    clock = GateClock()
    listener = FakeListener("keyboard")  # no injected flag -> gated
    ks = KillSwitch(listeners=[lambda: listener], clock=clock)
    ks.arm(spare={asyncio.current_task()})
    with ks.sending_keys():
        listener.on_esc()
    assert not ks.killed


async def test_keyboard_gate_stays_closed_briefly_after_sending():
    clock = GateClock()
    listener = FakeListener("keyboard")
    ks = KillSwitch(listeners=[lambda: listener], clock=clock)
    ks.arm(spare={asyncio.current_task()})
    with ks.sending_keys():
        pass
    clock.now += KillSwitch.AGENT_INPUT_GRACE_S / 2  # hook thread delivers the synthetic Esc late
    listener.on_esc()
    assert not ks.killed
    clock.now += KillSwitch.AGENT_INPUT_GRACE_S  # human Esc after the window
    listener.on_esc()
    assert ks.killed


async def test_pynput_backend_is_not_gated_while_agent_sends_keys():
    class InjectedAwareListener(FakeListener):
        reports_injected = True

    listener = InjectedAwareListener("pynput")
    ks = KillSwitch(listeners=[lambda: listener])
    ks.arm(spare={asyncio.current_task()})
    with ks.sending_keys():
        listener.on_esc()  # pynput already filtered injected keys, so this is a human
    assert ks.killed


def test_sending_keys_counts_concurrent_senders():
    clock = GateClock()
    ks = KillSwitch(listeners=[], clock=clock)
    inside, release = threading.Event(), threading.Event()

    def other_sender():
        with ks.sending_keys():
            inside.set()
            release.wait(2)

    t = threading.Thread(target=other_sender)
    t.start()
    inside.wait(2)
    with ks.sending_keys():
        pass
    clock.now += 10
    assert ks.agent_sending_keys()  # the other thread is still sending
    release.set()
    t.join()
    clock.now += 10
    assert not ks.agent_sending_keys()


# ---------- trigger before arm ----------

async def test_wait_returns_when_triggered_before_arm():
    ks = KillSwitch(listeners=[])
    ks.trigger()
    async with asyncio.timeout(0.5):
        await ks.wait()


async def test_arm_after_trigger_processes_the_kill():
    ks = KillSwitch(listeners=[lambda: FakeListener()])
    seen = []
    ks.on_kill(lambda: seen.append("ran"))
    ks.trigger()
    victim = asyncio.create_task(asyncio.sleep(10))
    ks.arm(spare={asyncio.current_task()})
    async with asyncio.timeout(0.5):
        await ks.wait()
    await asyncio.sleep(0)
    assert victim.cancelled() and seen == ["ran"]


# ---------- arm twice ----------

async def test_arm_twice_replaces_the_first_hook():
    made = []

    def factory():
        made.append(FakeListener())
        return made[-1]

    ks = KillSwitch(listeners=[factory])
    ks.arm()
    ks.arm()
    assert len(made) == 2 and made[0].stopped and not made[1].stopped


# ---------- startup health log ----------

async def test_arm_logs_ready_with_backend(caplog):
    caplog.set_level("INFO", logger="realtime_cua.safety")
    KillSwitch(listeners=[lambda: FakeListener(fail=True), lambda: FakeListener("keyboard")]).arm()
    messages = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert any(level == "WARNING" and "fake" in msg and "hook not available" in msg for level, msg in messages)
    assert any(level == "INFO" and "READY" in msg and "keyboard" in msg for level, msg in messages)


async def test_waiter_started_before_arm_wakes_on_trigger_from_thread():
    ks = KillSwitch(listeners=[])
    waiter = asyncio.create_task(ks.wait())
    await asyncio.sleep(0.01)
    threading.Thread(target=ks.trigger).start()
    async with asyncio.timeout(0.5):
        await waiter
