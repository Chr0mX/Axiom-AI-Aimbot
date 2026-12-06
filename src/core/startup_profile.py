"""Opt-in profiling of a start-up phase: ``AXIOM_PROFILE_STARTUP=1``.

    with startup_profile.profile("window-build"):
        build_the_window()

Does nothing unless the environment variable is ``1``. When enabled it runs ``cProfile`` on the calling thread
only (the GUI thread for the window build), then writes the raw stats to ``<user>/startup_profile_<label>.prof``
and a readable top-N report to ``<user>/startup_profile_<label>.txt`` and the log.

Read the numbers as relative, not absolute: cProfile slows Python-heavy code (often 1.5-3x), and a function's
cumulative time includes any time its thread spent waiting for the GIL or for a native call. Native Qt calls are
shown as the ``{method ...}`` entries of the PyQt classes, so the share spent inside Qt is visible too.
"""
from __future__ import annotations

import contextlib
import cProfile
import io
import logging
import os
import pstats
import re

_log = logging.getLogger("startup")

TOP_CUMULATIVE = 40
TOP_TOTAL = 25


def enabled() -> bool:
    return os.environ.get("AXIOM_PROFILE_STARTUP", "0") == "1"


def _safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", label) or "phase"


def format_report(profiler: cProfile.Profile, label: str) -> str:
    """Readable report: the functions with the most cumulative time, then the most own time."""
    out = io.StringIO()
    out.write(f"=== startup profile: {label} (cProfile; read as relative, see core/startup_profile.py) ===\n\n")
    out.write(f"--- top {TOP_CUMULATIVE} by cumulative time ---\n")
    stats = pstats.Stats(profiler, stream=out)
    stats.sort_stats("cumulative").print_stats(TOP_CUMULATIVE)
    out.write(f"\n--- top {TOP_TOTAL} by own time (excluding sub-calls) ---\n")
    stats.sort_stats("tottime").print_stats(TOP_TOTAL)
    return out.getvalue()


def _output_dir() -> str:
    from .paths import user_dir
    return user_dir()


@contextlib.contextmanager
def profile(label: str):
    """Profile the ``with`` body when ``AXIOM_PROFILE_STARTUP=1``; otherwise just run it."""
    if not enabled():
        yield
        return
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        yield
    finally:
        profiler.disable()
        try:
            report = format_report(profiler, label)
            base = os.path.join(_output_dir(), f"startup_profile_{_safe_label(label)}")
            profiler.dump_stats(base + ".prof")
            with open(base + ".txt", "w", encoding="utf-8") as fh:
                fh.write(report)
            _log.info("[Startup] profile '%s' written to %s(.txt/.prof)\n%s", label, base, report)
        except Exception:                       # noqa: BLE001 - profiling must never break start-up
            _log.exception("[Startup] could not write the '%s' profile", label)
