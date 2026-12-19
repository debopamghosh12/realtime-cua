"""Observe loop: capture the primary screen into the LatestFrame slot.

Each grab runs on one dedicated worker thread (capture APIs are thread-affine),
together with a downscaled grayscale copy used for change detection. A frame is
published only if it differs enough from the last *published* frame, so slow
drift still registers while an unchanged screen triggers nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import logging
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol, Sequence

import numpy as np
from PIL import Image

from realtime_cua.state import LatestFrame

log = logging.getLogger(__name__)

Rect = tuple[int, int, int, int]  # (left, top, right, bottom) in full-resolution pixels


# ---------- config ----------

@dataclass(frozen=True)
class ObserveConfig:
    target_fps: float = 30
    diff_size: tuple[int, int] = (160, 90)  # (width, height) of the grayscale change-detection copy
    pixel_delta: int = 12  # a cell counts as changed if its gray value moved by more than this
    min_changed_fraction: float = 0.001  # publish when more than this fraction of cells changed
    model_width: int = 960  # width of the image the model receives (aspect kept, never upscaled); model probe: 960x540
    mask: tuple[Rect, ...] = ()  # regions ignored by change detection (e.g. the overlay bar)

    def __post_init__(self) -> None:
        if self.target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        if min(self.diff_size) <= 0:
            raise ValueError("diff_size must be positive")
        if self.model_width <= 0:
            raise ValueError("model_width must be > 0")
        if not 0 <= self.min_changed_fraction < 1:
            raise ValueError("min_changed_fraction must be in [0, 1)")
        if self.pixel_delta < 0:
            raise ValueError("pixel_delta must be >= 0")


# ---------- change detection ----------

def downscale_gray(image: np.ndarray, size: tuple[int, int], mask: Sequence[Rect] = ()) -> np.ndarray:
    """Area-averaged grayscale copy of ``image`` at ``size`` (w, h); masked rects are zeroed."""
    small = np.asarray(Image.fromarray(image).convert("L").resize(size, Image.Resampling.BOX))
    if mask:
        small = small.copy()
        h, w = image.shape[:2]
        sw, sh = size
        for left, top, right, bottom in mask:
            x0, x1 = math.floor(left * sw / w), math.ceil(right * sw / w)
            y0, y1 = math.floor(top * sh / h), math.ceil(bottom * sh / h)
            small[max(y0, 0):y1, max(x0, 0):x1] = 0
    return small


def frame_changed(prev: np.ndarray | None, cur: np.ndarray, pixel_delta: int, min_changed_fraction: float) -> bool:
    if prev is None or prev.shape != cur.shape:
        return True
    changed = np.abs(cur.astype(np.int16) - prev.astype(np.int16)) > pixel_delta
    return float(changed.mean()) > min_changed_fraction


# ---------- frames ----------

@dataclass
class ObservedFrame:
    image: np.ndarray  # full-resolution RGB, H x W x 3 uint8
    small: np.ndarray  # grayscale change-detection copy
    model_width: int
    captured_at: float = 0.0
    _model: np.ndarray | None = field(default=None, repr=False, compare=False)

    def model_image(self) -> np.ndarray:
        """RGB image at the model's size, computed on first use."""
        if self._model is None:
            h, w = self.image.shape[:2]
            if w <= self.model_width:
                self._model = self.image
            else:
                size = (self.model_width, round(h * self.model_width / w))
                self._model = np.asarray(Image.fromarray(self.image).resize(size, Image.Resampling.BILINEAR))
        return self._model


@dataclass
class ObserveStats:
    grabs: int = 0
    no_new_frame: int = 0  # backend reported nothing new (dxcam returns None)
    captured: int = 0
    skipped_unchanged: int = 0
    published: int = 0
    errors: int = 0
    capture_time_s: float = 0.0
    elapsed_s: float = 0.0

    @property
    def achieved_fps(self) -> float:
        return self.grabs / self.elapsed_s if self.elapsed_s else 0.0

    @property
    def avg_capture_ms(self) -> float:
        return self.capture_time_s / self.grabs * 1000.0 if self.grabs else 0.0


# ---------- capture backends ----------

class CaptureBackend(Protocol):
    name: str

    def grab(self) -> np.ndarray | None:
        """Primary screen as H x W x 3 RGB uint8, or None if nothing new."""

    def close(self) -> None: ...


# dxcam 0.3.0 releases its DXGI duplicator twice (explicitly, then again in the
# comtypes __del__), which crashes the process with a native access violation.
# Cameras are therefore never released: they stay referenced here until exit,
# and dxcam.create() hands the same camera back on the next open.
_DXCAM_KEEPALIVE: list[object] = []


class DxcamBackend:
    name = "dxcam"

    def __init__(self, dxcam_module=None) -> None:
        if dxcam_module is None:
            import dxcam as dxcam_module
        # dxcam's default processor needs OpenCV; numpy has no extra dependency.
        # output_idx=None selects the primary output.
        self._cam = dxcam_module.create(output_color="RGB", processor_backend="numpy", output_idx=None)
        if self._cam is None:
            raise RuntimeError("dxcam.create() returned no camera")
        if not any(c is self._cam for c in _DXCAM_KEEPALIVE):
            _DXCAM_KEEPALIVE.append(self._cam)

    def grab(self) -> np.ndarray | None:
        return self._cam.grab()

    def close(self) -> None:
        """Deliberately does not call ``release()``; see ``_DXCAM_KEEPALIVE``."""


class MssBackend:
    name = "mss"

    def __init__(self, mss_module=None) -> None:
        if mss_module is None:
            import mss as mss_module
        factory = getattr(mss_module, "MSS", None) or mss_module.mss
        self._sct = factory()
        monitors = self._sct.monitors[1:]
        self._monitor = next((m for m in monitors if m.get("is_primary")), monitors[0])

    def grab(self) -> np.ndarray:
        bgra = np.asarray(self._sct.grab(self._monitor))
        return np.ascontiguousarray(bgra[..., 2::-1])  # BGRA -> RGB

    def close(self) -> None:
        self._sct.close()


DEFAULT_BACKENDS: tuple[Callable[[], CaptureBackend], ...] = (DxcamBackend, MssBackend)


def ensure_dpi_aware() -> None:
    """Make capture and input use physical pixels on scaled displays (Windows only)."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor aware
    except (AttributeError, OSError):
        with contextlib.suppress(AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()


def open_capture(factories: Sequence[Callable[[], CaptureBackend]] | None = None) -> CaptureBackend:
    """First backend that opens (dxcam, then mss). Raises RuntimeError if none does."""
    ensure_dpi_aware()
    errors = []
    for factory in DEFAULT_BACKENDS if factories is None else factories:
        label = getattr(factory, "name", getattr(factory, "__name__", repr(factory)))
        try:
            backend = factory()
        except Exception as exc:
            log.warning("screen capture backend %s unavailable: %s", label, exc)
            errors.append(f"{label}: {exc}")
            continue
        log.info("screen capture: %s", backend.name)
        return backend
    raise RuntimeError("no screen capture backend available: " + "; ".join(errors or ["none configured"]))


@contextlib.contextmanager
def high_res_timer() -> Iterator[None]:
    """1 ms timer resolution on Windows so asyncio.sleep can hold 30+ FPS."""
    winmm = getattr(ctypes, "windll", None) and ctypes.windll.winmm
    if winmm:
        winmm.timeBeginPeriod(1)
    try:
        yield
    finally:
        if winmm:
            winmm.timeEndPeriod(1)


# ---------- loop ----------

class ObserveLoop:
    def __init__(
        self,
        slot: LatestFrame,
        open_backend: Callable[[], CaptureBackend] = open_capture,
        config: ObserveConfig = ObserveConfig(),
        killed: Callable[[], bool] = lambda: False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._slot = slot
        self._open_backend = open_backend
        self.config = config
        self._killed = killed
        self._clock = clock
        self.stats = ObserveStats()
        self.backend_name: str | None = None

    def _grab_and_reduce(self, backend: CaptureBackend) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        t0 = time.perf_counter()
        image = backend.grab()
        grab_s = time.perf_counter() - t0
        small = None if image is None else downscale_gray(image, self.config.diff_size, self.config.mask)
        return image, small, grab_s

    async def run(self, duration: float | None = None) -> ObserveStats:
        """Capture until killed, cancelled or ``duration`` seconds have passed."""
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture")
        backend: CaptureBackend | None = None
        stats = self.stats
        interval = 1.0 / self.config.target_fps
        prev_small: np.ndarray | None = None
        try:
            backend = await loop.run_in_executor(executor, self._open_backend)
            self.backend_name = backend.name
            with high_res_timer():
                start = next_t = time.perf_counter()
                while not self._killed():
                    if duration is not None and time.perf_counter() - start >= duration:
                        break
                    next_t += interval
                    stats.grabs += 1
                    failed = False
                    try:
                        image, small, grab_s = await loop.run_in_executor(executor, self._grab_and_reduce, backend)
                    except Exception as exc:
                        stats.errors += 1
                        log.warning("screen grab failed: %s", exc)
                        failed, image, small, grab_s = True, None, None, 0.0
                    stats.capture_time_s += grab_s
                    if image is not None:
                        captured_at = self._clock()
                        stats.captured += 1
                        if frame_changed(prev_small, small, self.config.pixel_delta, self.config.min_changed_fraction):
                            frame = ObservedFrame(image, small, self.config.model_width, captured_at)
                            self._slot.publish(frame, ts=captured_at)
                            prev_small = small
                            stats.published += 1
                        else:
                            stats.skipped_unchanged += 1
                    elif not failed:
                        stats.no_new_frame += 1
                    stats.elapsed_s = time.perf_counter() - start
                    delay = next_t - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    else:
                        if -delay > interval:  # far behind: drop the backlog instead of bursting
                            next_t = time.perf_counter()
                        await asyncio.sleep(0)
                stats.elapsed_s = time.perf_counter() - start
            await loop.run_in_executor(executor, backend.close)
            backend = None
            return stats
        finally:
            if backend is not None:  # cancelled or failed: close in the background, don't wait
                executor.submit(backend.close)
            executor.shutdown(wait=False)
