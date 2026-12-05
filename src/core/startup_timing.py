"""Start-up stage timing: one log line per stage, so a slow launch can be pinned on a step.

``mark("label")`` logs the time since the previous mark and since the process imported this module.
Set ``AXIOM_STARTUP_TIMING=0`` to silence it. Cost: one ``perf_counter()`` and one log line per mark.
"""
from __future__ import annotations

import logging
import os
import threading
import time

_T0 = time.perf_counter()
_last = _T0
_enabled = os.environ.get("AXIOM_STARTUP_TIMING", "1") != "0"
_log = logging.getLogger("startup")
_listener = None
_detail_listener = None
_details: list = []          # (name, info, ms) of the curated start-up items, replayed to a late listener
_MAX_DETAILS = 64


def set_detail_listener(fn) -> None:
    """Call ``fn(name, info, ms)`` for every curated start-up item; items recorded before the listener existed
    (the splash is created after onnxruntime) are replayed first."""
    global _detail_listener
    _detail_listener = fn
    if fn is not None:
        for item in list(_details):
            try:
                fn(*item)
            except Exception:  # noqa: BLE001 - cosmetic
                pass


def detail(name: str, info: str = "", ms: float | None = None) -> None:
    """Record one short, human-readable start-up item ("CUDA libraries", "11 dirs"). Not a log mirror."""
    if len(_details) >= _MAX_DETAILS:
        del _details[0]
    item = (name, info, ms)
    _details.append(item)
    if _detail_listener is not None:
        try:
            _detail_listener(*item)
        except Exception:      # noqa: BLE001 - cosmetic
            pass


def set_listener(fn) -> None:
    """Call ``fn(label)`` on every mark (used to drive the start-up splash text)."""
    global _listener
    _listener = fn


_marked_once: set = set()
_once_lock = threading.Lock()


def mark_once(label: str) -> None:
    """``mark(label)`` the first time only (thread-safe). For events that can repeat, such as an AI restart."""
    with _once_lock:
        if label in _marked_once:
            return
        _marked_once.add(label)
    mark(label)


def now() -> float:
    """Start time for ``span()``."""
    return time.perf_counter()


def span(label: str, t0: float) -> float:
    """Log how long ``label`` took since ``t0`` (from ``now()``) without touching the mark sequence or the
    splash listener. Returns the elapsed milliseconds."""
    ms = (time.perf_counter() - t0) * 1000.0
    if _enabled:
        _log.info("[Startup] %-32s took %6.1f ms", label, ms)
    return ms


def mark(label: str) -> float:
    """Log ``label`` with the delta since the previous mark; returns total ms since import."""
    global _last
    now = time.perf_counter()
    if _enabled:
        _log.info("[Startup] %-32s +%6.0f ms  (total %6.0f ms)", label, (now - _last) * 1000.0, (now - _T0) * 1000.0)
    _last = now
    if _listener is not None:
        try:
            _listener(label)
        except Exception:      # noqa: BLE001 - cosmetic
            pass
    return (now - _T0) * 1000.0
