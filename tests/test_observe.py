import asyncio
import threading
import time

import numpy as np
import pytest

from realtime_cua.observe import (
    DxcamBackend,
    MssBackend,
    ObserveConfig,
    ObservedFrame,
    ObserveLoop,
    downscale_gray,
    frame_changed,
    open_capture,
)
from realtime_cua.safety import KillSwitch
from realtime_cua.state import LatestFrame

W, H = 320, 180
FAST = ObserveConfig(target_fps=1000, diff_size=(32, 18), model_width=160)


def img(value=0):
    return np.full((H, W, 3), value, dtype=np.uint8)


def with_box(value=0, box_value=255, x=0, y=0, w=80, h=60):
    a = img(value)
    a[y:y + h, x:x + w] = box_value
    return a


class FakeBackend:
    name = "fake"

    def __init__(self, frames, grab_delay=0.0):
        self.frames = list(frames)
        self.grab_delay = grab_delay
        self.grabs = 0
        self.closed = False
        self.threads = set()

    def grab(self):
        self.threads.add(threading.get_ident())
        self.grabs += 1
        if self.grab_delay:
            time.sleep(self.grab_delay)
        if not self.frames:
            return None
        return self.frames.pop(0)

    def close(self):
        self.closed = True


async def run_frames(frames, config=FAST, **kw):
    """Run the loop until the fake backend has handed out every frame."""
    backend = FakeBackend(frames)
    slot = LatestFrame()
    n = len(frames)
    loop = ObserveLoop(slot, lambda: backend, config, killed=lambda: backend.grabs >= n, **kw)
    stats = await asyncio.wait_for(loop.run(), 2.0)
    return slot, stats, backend


# ---------- change detection ----------

def test_downscale_gray_shape_and_dtype():
    small = downscale_gray(img(100), (32, 18))
    assert small.shape == (18, 32) and small.dtype == np.uint8 and int(small[0, 0]) == 100


def test_identical_frames_unchanged():
    a = downscale_gray(img(50), (32, 18))
    assert not frame_changed(a, a.copy(), pixel_delta=12, min_changed_fraction=0.001)


def test_low_noise_unchanged():
    rng = np.random.default_rng(0)
    noisy = np.clip(img(100).astype(int) + rng.integers(-4, 5, (H, W, 3)), 0, 255).astype(np.uint8)
    assert not frame_changed(downscale_gray(img(100), (32, 18)), downscale_gray(noisy, (32, 18)), 12, 0.001)


def test_moved_window_changed():
    a = downscale_gray(with_box(x=0), (32, 18))
    b = downscale_gray(with_box(x=120), (32, 18))
    assert frame_changed(a, b, 12, 0.001)


def test_threshold_is_configurable():
    a = downscale_gray(img(0), (32, 18))
    b = downscale_gray(with_box(w=32, h=18), (32, 18))  # ~1% of cells
    assert frame_changed(a, b, 12, 0.005)
    assert not frame_changed(a, b, 12, 0.5)


def test_none_previous_counts_as_changed():
    assert frame_changed(None, downscale_gray(img(), (32, 18)), 12, 0.001)


def test_masked_region_change_is_ignored():
    mask = [(0, 0, 160, 20)]  # e.g. the overlay bar, full-res pixels
    a = downscale_gray(img(0), (32, 18), mask)
    b = downscale_gray(with_box(w=160, h=20), (32, 18), mask)
    assert not frame_changed(a, b, 12, 0.001)


# ---------- config ----------

def test_config_defaults():
    c = ObserveConfig()
    assert (c.target_fps, c.diff_size, c.model_width) == (30, (160, 90), 1280)


@pytest.mark.parametrize("kw", [{"target_fps": 0}, {"diff_size": (0, 9)}, {"model_width": 0},
                                {"min_changed_fraction": 1.5}, {"pixel_delta": -1}])
def test_config_rejects_bad_values(kw):
    with pytest.raises(ValueError):
        ObserveConfig(**kw)


def test_model_image_keeps_aspect_and_is_cached():
    frame = ObservedFrame(image=img(10), small=downscale_gray(img(10), (32, 18)), model_width=160)
    m = frame.model_image()
    assert m.shape == (90, 160, 3) and frame.model_image() is m


def test_model_image_never_upscales():
    frame = ObservedFrame(image=img(), small=downscale_gray(img(), (32, 18)), model_width=1280)
    assert frame.model_image().shape == (H, W, 3)


# ---------- loop ----------

async def test_changed_frames_get_increasing_ids_in_slot():
    slot, stats, _ = await run_frames([img(0), img(200), img(0)])
    assert slot.latest.frame_id == 3 and stats.published == 3
    assert int(slot.latest.data.image[0, 0, 0]) == 0


async def test_unchanged_frames_are_skipped_and_counted():
    slot, stats, _ = await run_frames([img(0), img(0), img(1), img(200), img(200)])
    assert (stats.captured, stats.published, stats.skipped_unchanged) == (5, 2, 3)
    assert slot.latest.frame_id == 2


async def test_no_new_frame_from_backend_is_counted_not_published():
    slot, stats, _ = await run_frames([img(0), None, None, img(200)])
    assert (stats.grabs, stats.no_new_frame, stats.published) == (4, 2, 2)


async def test_slow_drift_is_detected_against_last_published_frame():
    frames = [img(v) for v in range(0, 100, 5)]  # +5 per frame: each step alone is below pixel_delta=12
    _, stats, _ = await run_frames(frames)
    assert stats.published >= 6


async def test_frame_timestamp_is_capture_time():
    ticks = iter(range(1000))
    slot, _, _ = await run_frames([img(0)], clock=lambda: float(next(ticks)))
    assert slot.latest.ts == slot.latest.data.captured_at


async def test_grabs_run_on_one_dedicated_thread():
    _, _, backend = await run_frames([img(v) for v in range(0, 250, 50)])
    assert len(backend.threads) == 1 and threading.get_ident() not in backend.threads


async def test_paces_to_target_fps():
    backend = FakeBackend([])
    loop = ObserveLoop(LatestFrame(), lambda: backend, ObserveConfig(target_fps=50, diff_size=(32, 18)))
    stats = await loop.run(duration=0.4)
    assert 14 <= stats.grabs <= 24  # ~20 at 50 FPS
    assert stats.achieved_fps == pytest.approx(stats.grabs / stats.elapsed_s)


async def test_avg_capture_ms_measured():
    backend = FakeBackend([], grab_delay=0.01)
    stats = await ObserveLoop(LatestFrame(), lambda: backend, FAST).run(duration=0.2)
    assert stats.avg_capture_ms >= 9.0


async def test_kill_flag_stops_before_next_grab_and_closes_backend():
    backend = FakeBackend([img(v) for v in range(0, 250, 10)])
    stats = await asyncio.wait_for(
        ObserveLoop(LatestFrame(), lambda: backend, FAST, killed=lambda: backend.grabs >= 3).run(), 1.0)
    assert stats.grabs == 3 and backend.closed


async def test_kill_switch_cancels_loop_mid_grab_instantly():
    backend = FakeBackend([img(0)] * 100, grab_delay=1.0)  # stuck in a slow grab
    listener = type("L", (), {"name": "fake", "reports_injected": True,
                              "start": lambda self, cb: setattr(self, "cb", cb), "stop": lambda self: None})()
    ks = KillSwitch(listeners=[lambda: listener])
    ks.arm(spare={asyncio.current_task()})
    task = asyncio.create_task(ObserveLoop(LatestFrame(), lambda: backend, FAST, killed=lambda: ks.killed).run())
    await asyncio.sleep(0.05)
    start = time.perf_counter()
    threading.Thread(target=listener.cb).start()
    await asyncio.wait([task], timeout=0.5)
    assert task.cancelled() and time.perf_counter() - start < 0.1


# ---------- backends ----------

def test_open_capture_prefers_dxcam():
    first, second = FakeBackend([]), FakeBackend([])
    assert open_capture([lambda: first, lambda: second]) is first


def test_open_capture_falls_back_to_mss_when_dxcam_fails():
    mss_backend = FakeBackend([])

    def broken_dxcam():
        raise RuntimeError("DXGI duplication not available")

    assert open_capture([broken_dxcam, lambda: mss_backend]) is mss_backend


def test_open_capture_raises_when_nothing_works():
    def broken():
        raise ImportError("no module")

    with pytest.raises(RuntimeError, match="screen capture"):
        open_capture([broken, broken])


class FakeDxcamModule:
    def __init__(self, camera):
        self.camera, self.kwargs = camera, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.camera


def test_dxcam_backend_uses_primary_output_and_numpy_processor():
    mod = FakeDxcamModule(camera=type("Cam", (), {"grab": lambda self: None, "release": lambda self: None})())
    DxcamBackend(dxcam_module=mod)
    assert mod.kwargs["output_color"] == "RGB" and mod.kwargs["processor_backend"] == "numpy"
    assert mod.kwargs.get("output_idx") is None  # None = primary output


def test_dxcam_backend_raises_when_create_returns_none():
    with pytest.raises(RuntimeError):
        DxcamBackend(dxcam_module=FakeDxcamModule(camera=None))


def test_dxcam_close_never_releases_and_keeps_camera_alive():
    # dxcam 0.3.0 releases the duplicator twice (explicitly, then in comtypes __del__),
    # which is a native access violation. So close() must not release, and the camera
    # must stay referenced so garbage collection never runs dxcam's own __del__ -> release.
    import gc
    import weakref

    released = []

    class Cam:
        def grab(self):
            return None

        def release(self):
            released.append(True)

    cam = Cam()
    ref = weakref.ref(cam)
    backend = DxcamBackend(dxcam_module=FakeDxcamModule(cam))
    del cam
    backend.close()
    del backend
    gc.collect()
    assert released == [] and ref() is not None


class FakeMss:
    monitors = [{"left": 0, "top": 0, "width": 3840, "height": 1080},
                {"left": 1920, "top": 0, "width": 1920, "height": 1080, "is_primary": False},
                {"left": 0, "top": 0, "width": 4, "height": 2, "is_primary": True}]

    def __init__(self):
        self.grabbed = None

    def grab(self, monitor):
        self.grabbed = monitor
        bgra = np.zeros((2, 4, 4), dtype=np.uint8)
        bgra[..., 0], bgra[..., 1], bgra[..., 2], bgra[..., 3] = 10, 20, 30, 255  # B, G, R, A
        return bgra

    def close(self):
        pass


def test_mss_backend_grabs_primary_monitor_as_rgb():
    sct = FakeMss()
    backend = MssBackend(mss_module=type("M", (), {"MSS": staticmethod(lambda: sct)})())
    frame = backend.grab()
    assert sct.grabbed["is_primary"] is True
    assert frame.shape == (2, 4, 3) and tuple(frame[0, 0]) == (30, 20, 10)


@pytest.mark.hardware
def test_real_capture_grabs_primary_screen():
    backend = open_capture()
    try:
        frame = None
        for _ in range(50):
            frame = backend.grab()
            if frame is not None:
                break
        assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3
    finally:
        backend.close()


async def test_grab_error_is_counted_and_loop_continues():
    class Flaky(FakeBackend):
        def grab(self):
            frame = super().grab()
            if self.grabs == 2:
                raise OSError("DXGI_ERROR_ACCESS_LOST")
            return frame

    backend = Flaky([img(0), img(100), img(200)])
    stats = await asyncio.wait_for(
        ObserveLoop(LatestFrame(), lambda: backend, FAST, killed=lambda: backend.grabs >= 3).run(), 1.0)
    assert (stats.errors, stats.published) == (1, 2)
