"""Start-up stage timing: one log line per stage, so a slow launch can be pinned on a step.

``mark("label")`` logs the time since the previous mark and since the process imported this module.
Set ``AXIOM_STARTUP_TIMING=0`` to silence it. Cost: one ``perf_counter()`` and one log line per mark.
"""
from __future__ import annotations

import logging
import os
import time

_T0 = time.perf_counter()
_last = _T0
_enabled = os.environ.get("AXIOM_STARTUP_TIMING", "1") != "0"
_log = logging.getLogger("startup")
_listener = None


def set_listener(fn) -> None:
    """Call ``fn(label)`` on every mark (used to drive the start-up splash text)."""
    global _listener
    _listener = fn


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
