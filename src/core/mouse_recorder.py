"""Mouse Profile recorder: raw-input capture, event buffer, session state machine (pure parts testable anywhere).

Design (see ``docs/MOUSE_PROFILE.md``):

* **Capture is decoupled from the UI.** On Windows a dedicated thread owns a message-only window, registers for raw mouse
  input and appends ``(perf_counter_ns, dx, dy, buttons, event_type)`` to a preallocated ``EventBuffer`` the moment each
  ``WM_INPUT`` arrives. It never touches Qt. The GUI thread only *reads* the published count (single producer, single
  consumer; the count is published after the arrays are written), so a slow repaint cannot delay a timestamp.
* Raw input has **no hardware timestamp**: ``t`` is the time the report was received. The measured rate is stored and
  shown, never assumed.
* ``RecorderSession`` is the consumer: it integrates the virtual cursor (counts x px-per-count, clamped to the canvas, no
  pointer acceleration), evaluates clicks against the ``TargetField``, ends the session on the timer / ESC / overflow and
  builds the ``Recording``.
* The cursor clip is always released through one idempotent ``GrabGuard``.
"""
from __future__ import annotations

import atexit
import logging
import struct
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .mouse_profile import (BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_X1, BTN_X2, EVENT_DOWN, EVENT_MOVE, EVENT_UP,
                            EVENT_WHEEL, Recording, build_recording)
from .mouse_targets import TargetField, theme_for

logger = logging.getLogger(__name__)

# RAWINPUT / RAWMOUSE constants
RIM_TYPEMOUSE = 0
MOUSE_MOVE_ABSOLUTE = 0x01
RI_MOUSE_WHEEL = 0x0400
_BUTTON_FLAGS = (                      # (down flag, up flag, bit)
    (0x0001, 0x0002, BTN_LEFT), (0x0004, 0x0008, BTN_RIGHT), (0x0010, 0x0020, BTN_MIDDLE),
    (0x0040, 0x0080, BTN_X1), (0x0100, 0x0200, BTN_X2),
)
EVENTS_PER_SECOND_CAP = 2000           # buffer capacity = duration x this (+ slack); an overflow stops the session
COUNTDOWN_S = 3.0


# ---------------------------------------------------------------------------------------------------------------------
# RAWINPUT parsing
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class RawMouse:
    dx: int
    dy: int
    button_flags: int
    button_data: int
    absolute: bool


def header_size() -> int:
    """sizeof(RAWINPUTHEADER): 16 on 32-bit, 24 on 64-bit (two pointers)."""
    return 16 + 2 * (struct.calcsize("P") - 4)


def parse_raw_mouse(buf: bytes, hdr: Optional[int] = None) -> Optional[RawMouse]:
    """Parse the buffer ``GetRawInputData`` fills for one ``WM_INPUT``. ``None`` if it is not a (long enough) mouse report."""
    hs = header_size() if hdr is None else int(hdr)
    if len(buf) < hs + 24:
        return None
    if struct.unpack_from("<I", buf, 0)[0] != RIM_TYPEMOUSE:
        return None
    flags = struct.unpack_from("<H", buf, hs)[0]
    bflags, bdata = struct.unpack_from("<Hh", buf, hs + 4)
    dx, dy = struct.unpack_from("<ii", buf, hs + 12)
    return RawMouse(int(dx), int(dy), int(bflags), int(bdata), bool(flags & MOUSE_MOVE_ABSOLUTE))


class ButtonTracker:
    """Turns RAWMOUSE button flags into ``(event_type, button_mask_after)`` events."""

    def __init__(self) -> None:
        self.mask = 0

    def update(self, button_flags: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for down, up, bit in _BUTTON_FLAGS:
            if button_flags & down:
                self.mask |= bit
                out.append((EVENT_DOWN, self.mask))
            if button_flags & up:
                self.mask &= ~bit
                out.append((EVENT_UP, self.mask))
        if button_flags & RI_MOUSE_WHEEL:
            out.append((EVENT_WHEEL, self.mask))
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Event buffer (single producer, single consumer)
# ---------------------------------------------------------------------------------------------------------------------

class EventBuffer:
    """Preallocated parallel arrays. The producer fills slot ``count`` then publishes ``count + 1``; it never grows."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(16, int(capacity))
        self.t_ns = np.zeros(self.capacity, np.int64)
        self.dx = np.zeros(self.capacity, np.int32)
        self.dy = np.zeros(self.capacity, np.int32)
        self.buttons = np.zeros(self.capacity, np.uint8)
        self.etype = np.zeros(self.capacity, np.uint8)
        self.count = 0
        self.overflow = False

    def append(self, t_ns: int, dx: int, dy: int, buttons: int, etype: int) -> bool:
        i = self.count
        if i >= self.capacity:
            self.overflow = True
            return False
        self.t_ns[i], self.dx[i], self.dy[i], self.buttons[i], self.etype[i] = t_ns, dx, dy, buttons, etype
        self.count = i + 1
        return True


def push_report(buf: EventBuffer, tracker: ButtonTracker, t_ns: int, rm: RawMouse) -> None:
    """One raw report -> a move event (if it moved) followed by its button / wheel events, all at ``t_ns``."""
    if rm.absolute:
        return                                            # absolute devices (tablets, remote desktop) have no deltas
    if rm.dx or rm.dy:
        buf.append(t_ns, rm.dx, rm.dy, tracker.mask, EVENT_MOVE)
    for etype, mask in tracker.update(rm.button_flags):
        buf.append(t_ns, rm.button_data if etype == EVENT_WHEEL else 0, 0, mask, etype)


# ---------------------------------------------------------------------------------------------------------------------
# Cursor grab
# ---------------------------------------------------------------------------------------------------------------------

class CursorGrab(ABC):
    @abstractmethod
    def grab(self, rect: Tuple[int, int, int, int]) -> None: ...

    @abstractmethod
    def release(self) -> None: ...


class FakeCursorGrab(CursorGrab):
    """Records calls (tests, offscreen rendering, non-Windows)."""

    def __init__(self) -> None:
        self.grabs: List[Tuple[int, int, int, int]] = []
        self.releases = 0
        self.held = False

    def grab(self, rect) -> None:
        self.grabs.append(tuple(rect))
        self.held = True

    def release(self) -> None:
        self.releases += 1
        self.held = False


class Win32CursorGrab(CursorGrab):
    """``ClipCursor`` to a screen rectangle (physical pixels). Hiding the pointer is the window's job (Qt blank cursor)."""

    def grab(self, rect) -> None:
        import ctypes
        from ctypes import wintypes
        r = wintypes.RECT(int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        if not ctypes.windll.user32.ClipCursor(ctypes.byref(r)):
            raise OSError("ClipCursor failed")

    def release(self) -> None:
        import ctypes
        ctypes.windll.user32.ClipCursor(None)


class GrabGuard:
    """Holds a ``CursorGrab`` and releases it exactly once, however the session ends (idempotent ``release``)."""

    def __init__(self, grab: CursorGrab) -> None:
        self._grab = grab
        self._held = False
        self._lock = threading.Lock()

    @property
    def held(self) -> bool:
        return self._held

    def acquire(self, rect) -> None:
        with self._lock:
            if self._held:
                return
            self._grab.grab(rect)
            self._held = True
        atexit.register(self.release)             # last line of defence if the process exits mid-session

    def release(self) -> None:
        with self._lock:
            if not self._held:
                return
            self._held = False
        try:
            self._grab.release()
        except Exception:
            logger.exception("[MouseRecorder] releasing the cursor clip failed")
        try:
            atexit.unregister(self.release)
        except Exception:                          # pragma: no cover - best-effort teardown
            pass


# ---------------------------------------------------------------------------------------------------------------------
# Input sources
# ---------------------------------------------------------------------------------------------------------------------

class FakeInputSource:
    """Feeds scripted reports into a buffer (tests, offscreen rendering)."""

    capture_mode = "raw_input"

    def __init__(self) -> None:
        self._tracker = ButtonTracker()
        self._buf: Optional[EventBuffer] = None
        self.error = ""

    def start(self, buf: EventBuffer) -> bool:
        self._buf = buf
        return True

    def stop(self) -> None:
        self._buf = None

    def feed(self, t_ns: int, dx: int = 0, dy: int = 0, button_flags: int = 0) -> None:
        if self._buf is not None:
            push_report(self._buf, self._tracker, t_ns, RawMouse(dx, dy, button_flags, 0, False))


class RawInputSource:
    """Windows raw mouse input on its own thread and message-only window. Not testable off Windows."""

    capture_mode = "raw_input"

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._hwnd = None
        self._ready = threading.Event()
        self._ok = False
        self.error = ""

    @staticmethod
    def available() -> bool:
        import sys
        return sys.platform == "win32"

    def start(self, buf: EventBuffer) -> bool:
        if not self.available():
            self.error = "Raw input needs Windows."
            return False
        self._thread = threading.Thread(target=self._run, args=(buf,), name="MouseRecorderRawInput", daemon=True)
        self._thread.start()
        if not self._ready.wait(3.0):
            self.error = self.error or "Raw input did not start in time."
            return False
        return self._ok

    def stop(self) -> None:
        import ctypes
        hwnd, th = self._hwnd, self._thread
        if hwnd:
            ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)          # WM_CLOSE
        if th is not None:
            th.join(1.0)
        self._thread, self._hwnd = None, None

    def _run(self, buf: EventBuffer) -> None:                              # pragma: no cover - Windows only
        import ctypes
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        WM_INPUT, WM_CLOSE, WM_DESTROY, RID_INPUT, RIDEV_INPUTSINK = 0x00FF, 0x0010, 0x0002, 0x10000003, 0x100

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                        ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
                        ("hIcon", wintypes.HANDLE), ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HANDLE),
                        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HANDLE)]

        class RAWINPUTDEVICE(ctypes.Structure):
            _fields_ = [("usUsagePage", wintypes.USHORT), ("usUsage", wintypes.USHORT), ("dwFlags", wintypes.DWORD),
                        ("hwndTarget", wintypes.HWND)]

        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.GetRawInputData.argtypes = [ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT),
                                           wintypes.UINT]
        user32.GetRawInputData.restype = wintypes.UINT
        user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                           wintypes.HINSTANCE, wintypes.LPVOID]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wintypes.ATOM
        user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT]
        user32.RegisterRawInputDevices.restype = wintypes.BOOL
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        hs = header_size()
        tracker = ButtonTracker()

        def wndproc(hwnd, msg, wparam, lparam):
            try:
                if msg == WM_INPUT:
                    t_ns = time.perf_counter_ns()                          # stamp first, parse after
                    size = wintypes.UINT(0)
                    if user32.GetRawInputData(lparam, RID_INPUT, None, ctypes.byref(size), hs) == 0 and size.value:
                        raw = ctypes.create_string_buffer(size.value)
                        if user32.GetRawInputData(lparam, RID_INPUT, raw, ctypes.byref(size), hs) == size.value:
                            rm = parse_raw_mouse(raw.raw, hs)
                            if rm is not None:
                                push_report(buf, tracker, t_ns, rm)
                elif msg == WM_CLOSE:
                    user32.DestroyWindow(hwnd)
                    return 0
                elif msg == WM_DESTROY:
                    user32.PostQuitMessage(0)
                    return 0
            except Exception:
                from .logging_config import log_throttled
                log_throttled(logger, "mouse_recorder.wndproc", logging.WARNING, "[MouseRecorder] raw input handler failed",
                              exc_info=True)
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        proc = WNDPROC(wndproc)                                            # keep a reference for the thread's lifetime
        cls_name = f"AxiomMouseRecorder_{id(self)}"
        hinst = kernel32.GetModuleHandleW(None)
        wc = WNDCLASSEXW(ctypes.sizeof(WNDCLASSEXW), 0, proc, 0, 0, hinst, None, None, None, None, cls_name, None)
        try:
            if not user32.RegisterClassExW(ctypes.byref(wc)):
                self.error = "Could not register the recorder window class."
                return
            hwnd = user32.CreateWindowExW(0, cls_name, "", 0, 0, 0, 0, 0, wintypes.HWND(-3), None, hinst, None)
            if not hwnd:
                self.error = "Could not create the recorder input window."
                return
            self._hwnd = hwnd
            dev = RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd)
            if not user32.RegisterRawInputDevices(ctypes.byref(dev), 1, ctypes.sizeof(dev)):
                self.error = "RegisterRawInputDevices failed."
                user32.DestroyWindow(hwnd)
                self._hwnd = None
                return
            self._ok = True
        finally:
            self._ready.set()
        if not self._ok:
            return
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        try:
            dev = RAWINPUTDEVICE(0x01, 0x02, 0x1, None)                    # RIDEV_REMOVE
            user32.RegisterRawInputDevices(ctypes.byref(dev), 1, ctypes.sizeof(dev))
            user32.UnregisterClassW(cls_name, hinst)
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------------------------------------------------

IDLE, COUNTDOWN, RECORDING, FINISHED = "idle", "countdown", "recording", "finished"


class RecorderSession:
    """The consumer side: drains the buffer, integrates the virtual cursor, runs the target loop, ends on the timer."""

    def __init__(self, *, theme: str, duration_s: float, px_per_count: float, width: int, height: int,
                 seed: Optional[int] = None, countdown_s: float = COUNTDOWN_S, capture_mode: str = "raw_input",
                 clock: Callable[[], int] = time.perf_counter_ns, wall_clock: Callable[[], int] = time.time_ns,
                 dpr: float = 1.0, monitor: str = "", capacity: Optional[int] = None,
                 exact_start: bool = False) -> None:
        self.theme = theme_for(theme)
        # exact_start: the recording begins at the countdown's end, not at the first tick after it. A remote
        # source delivers events in batches, so the first tick can be tens of ms late and would drop real movement.
        self.exact_start = bool(exact_start)
        self.extra_meta: dict = {}      # merged into the recording's meta (e.g. remote link quality)
        self.duration_us = int(max(1.0, float(duration_s)) * 1_000_000)
        self.duration_ns = self.duration_us * 1000
        self.px_per_count = float(px_per_count)
        self.width, self.height = int(width), int(height)
        self.seed = int(seed if seed is not None else (time.time_ns() & 0x7FFFFFFF))
        self.countdown_s = float(countdown_s)
        self.capture_mode = capture_mode
        self._clock, self._wall = clock, wall_clock
        self.dpr, self.monitor = float(dpr), str(monitor)
        cap = capacity or int((float(duration_s) + self.countdown_s + 2.0) * EVENTS_PER_SECOND_CAP) + 1024
        self.buffer = EventBuffer(cap)
        self.cx_arr = np.full(self.buffer.capacity, np.nan, np.float32)
        self.cy_arr = np.full(self.buffer.capacity, np.nan, np.float32)
        self.field = TargetField(self.theme, self.width, self.height, seed=self.seed)
        self.state = IDLE
        self.reason = ""
        self.cursor = (self.width / 2.0, self.height / 2.0)
        self._n = 0                      # next buffer index to consume
        self._first = -1                 # first / last consumed index inside the recording window
        self._last = -1
        self._start_ns = 0
        self._start_wall_ns = 0
        self._end_ns = 0
        self._countdown_end_ns = 0
        self._last_tick_ns = 0
        self._left_down = False
        self.live_hz = 0.0

    # -- lifecycle ----------------------------------------------------------------------------------------------

    def start(self) -> None:
        if self.state != IDLE:
            return
        now = self._clock()
        self._countdown_end_ns = now + int(self.countdown_s * 1e9)
        self.state = COUNTDOWN if self.countdown_s > 0 else IDLE
        if self.countdown_s <= 0:
            self._begin(now)

    def _begin(self, now_ns: int, start_ns: Optional[int] = None) -> None:
        self.state = RECORDING
        self._start_ns = now_ns if start_ns is None else int(start_ns)
        self._start_wall_ns = self._wall()
        # reports from the countdown are not part of the recording; with an exact start, ``_consume`` skips them by time
        self._n = self.buffer.count if start_ns is None else 0
        self._last_tick_ns = self._start_ns
        self.field.start(0, self.cursor)

    def stop(self, reason: str = "esc") -> None:
        if self.state in (FINISHED, IDLE):
            if self.state == IDLE:
                self.state, self.reason = FINISHED, reason
            return
        if self.state == RECORDING:
            self._consume()
            self._end_ns = min(self._clock(), self._start_ns + self.duration_ns)
        self.state, self.reason = FINISHED, reason

    @property
    def elapsed_us(self) -> int:
        if self.state == RECORDING:
            return max(0, (self._clock() - self._start_ns) // 1000)
        if self.state == FINISHED and self._start_ns:
            return max(0, (self._end_ns - self._start_ns) // 1000)
        return 0

    @property
    def remaining_s(self) -> float:
        if self.state == COUNTDOWN:
            return max(0.0, (self._countdown_end_ns - self._clock()) / 1e9)
        return max(0.0, (self.duration_us - self.elapsed_us) / 1e6)

    # -- consumer -----------------------------------------------------------------------------------------------

    def tick(self) -> str:
        """Advance on the UI timer: countdown -> recording, consume new events, drift targets, end on time/overflow."""
        now = self._clock()
        if self.state == COUNTDOWN and now >= self._countdown_end_ns:
            self._begin(now, self._countdown_end_ns if self.exact_start else None)
        if self.state == RECORDING:
            self._consume()
            self.field.update((now - self._last_tick_ns) / 1e9)
            self._last_tick_ns = now
            if self.buffer.overflow:
                self._end_ns = now
                self.state, self.reason = FINISHED, "overflow"
            elif now - self._start_ns >= self.duration_ns:
                self._end_ns = self._start_ns + self.duration_ns
                self.state, self.reason = FINISHED, "timer"
        return self.state

    def _consume(self) -> None:
        buf = self.buffer
        end = buf.count                              # one read of the published count
        n = self._n
        if n >= end:
            return
        w, h, scale = self.width - 1, self.height - 1, self.px_per_count
        cx, cy = self.cursor
        t_end_ns = self._start_ns + self.duration_ns
        for i in range(n, end):
            t_ns = int(buf.t_ns[i])
            if t_ns < self._start_ns:
                continue
            if t_ns > t_end_ns:
                break
            if self._first < 0:
                self._first = i
            self._last = i
            et = int(buf.etype[i])
            if et == EVENT_MOVE:
                cx = min(max(cx + float(buf.dx[i]) * scale, 0.0), float(w))
                cy = min(max(cy + float(buf.dy[i]) * scale, 0.0), float(h))
            elif et == EVENT_DOWN:
                left = bool(int(buf.buttons[i]) & BTN_LEFT)
                if left and not self._left_down:
                    self.field.click(cx, cy, (t_ns - self._start_ns) // 1000)
                self._left_down = left
            elif et == EVENT_UP:
                self._left_down = bool(int(buf.buttons[i]) & BTN_LEFT)
            self.cx_arr[i], self.cy_arr[i] = cx, cy
        self._n = end
        self.cursor = (cx, cy)
        # live rate: median gap of the most recent consecutive move events
        lo = max(0, end - 200)
        mv = buf.etype[lo:end] == EVENT_MOVE
        ts = buf.t_ns[lo:end][mv]
        if ts.shape[0] >= 8:
            d = np.diff(ts)
            d = d[(d > 0) & (d <= 20_000_000)]
            self.live_hz = float(1e9 / np.median(d)) if d.shape[0] else 0.0

    # -- result -------------------------------------------------------------------------------------------------

    @property
    def hits(self) -> int:
        return self.field.hits

    @property
    def clicks(self) -> int:
        return self.field.clicks

    def result(self) -> Recording:
        """The recording (raises ``ProfileError`` if there is not enough movement)."""
        if self._first < 0:
            from .mouse_profile import ProfileError
            raise ProfileError("Nothing was recorded.")
        sl = slice(self._first, self._last + 1)
        buf = self.buffer
        t_us = (buf.t_ns[sl] - self._start_ns) // 1000
        meta = {
            "theme": self.theme.key, "seed": self.seed, "nominal_hz": 1000, "capture_mode": self.capture_mode,
            "px_per_count": self.px_per_count, "start_unix_ns": int(self._start_wall_ns),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "stop_reason": self.reason,
            "canvas": {"w": self.width, "h": self.height, "dpr": self.dpr, "monitor": self.monitor},
        }
        meta.update(self.extra_meta)
        return build_recording(t_us, buf.dx[sl], buf.dy[sl], buf.buttons[sl], buf.etype[sl], self.cx_arr[sl],
                               self.cy_arr[sl], meta, self.field.records())
