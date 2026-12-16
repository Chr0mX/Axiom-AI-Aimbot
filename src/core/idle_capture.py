"""Keep the capture source alive while the AI loop is not running.

Capture is normally created inside the AI loop, and the loop needs a model. With no model (fresh install, a model
that failed to load, AI stopped) the UDP receiver never bound, so there was no preview, no FPS and nothing to
tell the user why. ``IdleCapture`` opens the configured UVC / NDI / UDP backend by itself in that state: the
stream is received, the live preview and its FPS/stat readouts work, and the preview carries a banner with the
reason (``config.ai_idle_reason``, drawn by ``screen_capture._draw_detection_overlay``).

It owns the source exclusively, so it must be released *before* the AI loop opens its own: ``suspend()`` (called by
``start_ai_threads``) stops it and keeps it stopped until ``resume()``; ``tick()`` (about once a second) starts or
stops it by itself. mss/dxcam capture the desktop and have no preview to feed, so they are not held.
"""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)

HELD_METHODS = ("uvc", "ndi", "udp")
GRAB_INTERVAL_S = 0.1          # enough to keep "a grab happened recently" true (decode demand) without CPU cost
REINIT_INTERVAL_S = 2.0
METHOD_CHECK_S = 0.5


def wants_idle_capture(config, suspended: bool) -> bool:
    """Pure rule: hold the source when the AI loop is not running, nobody is starting it and the method has a preview."""
    if suspended or getattr(config, 'Running', False):
        return False
    return str(getattr(config, 'screenshot_method', 'mss')).lower() in HELD_METHODS


class IdleCapture:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._suspended = 0

    @property
    def running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def tick(self, config) -> None:
        with self._lock:
            want = wants_idle_capture(config, self._suspended > 0)
            if want and not self.running:
                self._stop = threading.Event()
                self._thread = threading.Thread(target=self._run, args=(config, self._stop),
                                                name="IdleCapture", daemon=True)
                self._thread.start()
                logger.info("[IdleCapture] holding the %s source while the AI loop is not running",
                            getattr(config, 'screenshot_method', ''))
                return
            if not want and self.running:
                self._stop_locked()

    def suspend(self) -> None:
        """Release the source now (the AI loop is about to open it) and stay released until ``resume()``."""
        with self._lock:
            self._suspended += 1
            self._stop_locked()

    def resume(self) -> None:
        with self._lock:
            self._suspended = max(0, self._suspended - 1)

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        t, self._thread = self._thread, None
        self._stop.set()
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)              # the backend (socket / device) is released in the thread's finally

    def _run(self, config, stop: threading.Event) -> None:
        from .ai_loop_utils import calculate_detection_region, get_capture_dimensions
        from .screen_capture import (
            _cleanup_capture, _detect_active_capture_method, capture_frame, initialize_screen_capture,
            reinitialize_if_method_changed,
        )
        backend = None
        method = ""
        last_init = float('-inf')
        last_check = 0.0
        try:
            while not stop.is_set() and not getattr(config, 'Running', False):
                now = time.perf_counter()
                if str(getattr(config, 'screenshot_method', 'mss')).lower() not in HELD_METHODS:
                    break
                if backend is None:
                    if now - last_init < REINIT_INTERVAL_S:
                        stop.wait(0.1)
                        continue
                    last_init = now
                    try:
                        backend = initialize_screen_capture(config)
                        method = _detect_active_capture_method(backend, getattr(config, 'screenshot_method', 'mss'))
                    except Exception:
                        logger.warning("[IdleCapture] could not open the capture source; retrying", exc_info=True)
                        backend = None
                    continue
                try:
                    if now - last_check >= METHOD_CHECK_S:
                        last_check = now
                        backend, method = reinitialize_if_method_changed(config, backend, method)
                    cw, ch = get_capture_dimensions(config)
                    region = calculate_detection_region(config, cw // 2, ch // 2)
                    capture_frame(backend, region)          # keeps the reader decoding and the preview fed
                except Exception:
                    logger.warning("[IdleCapture] capture pass failed; reopening", exc_info=True)
                    _cleanup_capture(backend)
                    backend = None
                stop.wait(GRAB_INTERVAL_S)
        finally:
            _cleanup_capture(backend)
            logger.info("[IdleCapture] released the capture source")


IDLE = IdleCapture()
