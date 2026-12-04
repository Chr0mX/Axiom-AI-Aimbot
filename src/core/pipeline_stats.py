"""Per-stage timing of the running pipeline: a few preallocated rings, no locks, no allocation per frame.

Each stage has exactly one writer thread (UDP reader, capture worker, preprocess worker, inference loop), so
``add()`` is one integer store into a preallocated ``array('d')``. Readers (the 1 Hz publisher, the Web Control
handler, the Qt page) copy a ring and compute percentiles there -- never in a worker. Pure Python, testable anywhere.

Stages (seconds are stored; reports use milliseconds):
``udp_assembly`` first packet -> frame complete, ``jpeg_decode`` real decodes only, ``grab`` backend grab,
``preprocess`` letterbox/blob, ``queue_wait`` inference thread waiting for a tensor, ``infer`` the model run,
``postprocess`` decode of raw outputs, ``nms``, ``aim`` process_aiming, ``loop_period`` iteration to iteration,
``frame_age`` capture time -> detections ready.
"""
from __future__ import annotations

import logging
import os
import time
from array import array
from typing import Dict, List, Optional

STAGES = ("udp_assembly", "jpeg_decode", "grab", "preprocess", "queue_wait", "infer",
          "infer_run", "infer_copy", "postprocess", "nms", "aim", "gil_lag", "qt_lag", "qt_paint", "gc", "loop_period", "frame_age")
# Sub-stages / stall sources are not extra 'work' on top of their parent stage.
_NOT_WORK = ("loop_period", "frame_age", "queue_wait", "infer_run", "infer_copy", "gc",
             "gil_lag", "qt_lag", "qt_paint")
RING_SIZE = 256
STALE_AFTER_S = 3.0

now = time.perf_counter

_LOG_ENABLED = os.environ.get("AXIOM_PIPELINE_LOG", "") == "1"
_LOG_INTERVAL_S = 10.0
_log_state = [0.0]


class StageRing:
    __slots__ = ("buf", "n", "size")

    def __init__(self, size: int = RING_SIZE) -> None:
        self.size = size
        self.buf = array("d", bytes(8 * size))
        self.n = 0                      # total samples ever written (index = n % size)

    def add(self, value: float) -> None:
        self.buf[self.n % self.size] = value
        self.n += 1

    def snapshot(self) -> List[float]:
        n = self.n
        if n == 0:
            return []
        count = min(n, self.size)
        return [self.buf[i % self.size] for i in range(n - count, n)]


class StageStats:
    def __init__(self) -> None:
        self.enabled = True
        self.rings: Dict[str, StageRing] = {s: StageRing() for s in STAGES}

    def add(self, stage: str, seconds: float) -> None:
        if self.enabled:
            ring = self.rings.get(stage)
            if ring is not None:
                ring.add(seconds)

    def reset(self) -> None:
        for r in self.rings.values():
            r.n = 0

    def summarize(self) -> Dict[str, dict]:
        """``{stage: {n, mean, p50, p95, p99, max}}`` in milliseconds for stages that have samples."""
        out: Dict[str, dict] = {}
        for name, ring in self.rings.items():
            vals = ring.snapshot()
            if not vals:
                continue
            out[name] = summarize_values(vals)
        return out


def percentile(sorted_vals: List[float], q: float) -> float:
    """Linear-interpolated percentile (0..1) of an already sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize_values(values_s: List[float]) -> dict:
    v = sorted(values_s)
    ms = 1000.0
    return {"n": len(v), "mean": sum(v) / len(v) * ms, "p50": percentile(v, 0.5) * ms,
            "p95": percentile(v, 0.95) * ms, "p99": percentile(v, 0.99) * ms, "max": v[-1] * ms}


def slowest(summary: Dict[str, dict], skip=_NOT_WORK) -> Optional[str]:
    """The stage with the largest p95 among the work stages (waiting/period/age are not 'work')."""
    best, best_v = None, -1.0
    for name, s in summary.items():
        if name in skip:
            continue
        if s["p95"] > best_v:
            best, best_v = name, s["p95"]
    return best


def format_report(summary: Dict[str, dict], context: Optional[Dict[str, object]] = None) -> str:
    """Plain-text report for sharing (also what the Qt 'Copy report' button copies)."""
    lines = ["Axiom pipeline timing (ms)"]
    for k, v in (context or {}).items():
        lines.append(f"{k}: {v}")
    lines.append(f"{'stage':<14}{'n':>6}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}")
    for name in STAGES:
        s = summary.get(name)
        if s:
            lines.append(f"{name:<14}{s['n']:>6}{s['mean']:>9.2f}{s['p50']:>9.2f}{s['p95']:>9.2f}{s['p99']:>9.2f}{s['max']:>9.2f}")
    sl = slowest(summary)
    if sl:
        lines.append(f"slowest work stage (p95): {sl}")
    return "\n".join(lines)


STATS = StageStats()


def add(stage: str, seconds: float) -> None:
    STATS.add(stage, seconds)


_gc_t0 = [0.0]


def _gc_callback(phase: str, info: dict) -> None:
    # Runs on whichever thread triggers the collection (a rare, lossy multi-writer: fine for a diagnostic).
    if phase == "start":
        _gc_t0[0] = now()
    elif _gc_t0[0]:
        STATS.add("gc", now() - _gc_t0[0])
        _gc_t0[0] = 0.0


def install_gc_hook() -> None:
    """Record every garbage-collection pause as the ``gc`` stage (idempotent)."""
    import gc
    if _gc_callback not in gc.callbacks:
        gc.callbacks.append(_gc_callback)


_WATCHDOG_SLEEP_S = 0.001
_watchdog_started = [False]


def _watchdog_loop(sleep=time.sleep, clock=None, stop=None) -> None:
    """Record how late a 1 ms sleep returns (``gil_lag``): a calm process gives ~0.1 ms, a stalled one (GIL held
    by another thread, descheduled, timer tick) gives the stall length. ``stop`` is only for tests."""
    clock = clock or now
    while stop is None or not stop():
        t0 = clock()
        sleep(_WATCHDOG_SLEEP_S)
        STATS.add("gil_lag", max(0.0, (clock() - t0) - _WATCHDOG_SLEEP_S))


def start_watchdog() -> None:
    """Start the ``gil_lag`` watchdog thread once (daemon; costs ~one wake-up per millisecond)."""
    if _watchdog_started[0]:
        return
    _watchdog_started[0] = True
    import threading
    threading.Thread(target=_watchdog_loop, name="pipeline-gil-watchdog", daemon=True).start()


def switch_interval_from_env(value) -> "float | None":
    """``AXIOM_SWITCH_INTERVAL_MS`` -> seconds (0.05-20 ms), or None when unset/invalid."""
    try:
        ms = float(value)
    except (TypeError, ValueError):
        return None
    if not (0.05 <= ms <= 20.0):
        return None
    return ms / 1000.0


def publish(config, force: bool = False) -> None:
    """Write the summary to the runtime-only ``config.pipeline_stats`` (about once a second)."""
    t = now()
    if not force and t - getattr(config, "pipeline_stats_t", 0.0) < 1.0:
        return
    config.pipeline_stats = STATS.summarize()
    config.pipeline_stats_t = t
    if _LOG_ENABLED and t - _log_state[0] >= _LOG_INTERVAL_S:
        _log_state[0] = t
        _log_line(config.pipeline_stats)


def _log_line(summary: Dict[str, dict]) -> None:
    """One ``[Pipeline]`` line (p50/p95 ms per stage) when ``AXIOM_PIPELINE_LOG=1``."""
    parts = [f"{k} {v['p50']:.1f}/{v['p95']:.1f}" for k, v in summary.items() if v.get("n")]
    if parts:
        logging.getLogger("pipeline").info("[Pipeline] p50/p95 ms: " + ", ".join(parts))


def fresh(config) -> Dict[str, dict]:
    """The published summary, or ``{}`` when it is stale (> ``STALE_AFTER_S``) or absent."""
    t = getattr(config, "pipeline_stats_t", 0.0)
    if not t or now() - t > STALE_AFTER_S:
        return {}
    return getattr(config, "pipeline_stats", None) or {}
