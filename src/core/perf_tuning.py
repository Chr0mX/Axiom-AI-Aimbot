"""Process-level performance knobs that are cheap to change live (pure Python, no Qt).

``sys.setswitchinterval()`` controls how long a Python thread may hold the GIL before another waiting thread is
asked to take over (default 5 ms). The first real Pipeline Timing reports showed 10-15 ms stalls on otherwise
sub-millisecond stages in different threads, i.e. whole-process hand-over delays, so the interval is a setting
(Other page / Web Control) instead of only an experiment environment variable.
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)

# 0 = leave the interpreter default (5 ms). The others are the values worth comparing.
SWITCH_INTERVAL_CHOICES_MS = (0, 2, 1, 0.5)


def normalize_switch_interval_ms(value) -> "int | float":
    """Closest allowed choice, with integral values as ``int`` (``1`` not ``1.0``) so JSON/select round-trips match."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0
    if v != v:                                    # NaN
        return 0
    best = min(SWITCH_INTERVAL_CHOICES_MS, key=lambda c: abs(c - v))
    return int(best) if float(best).is_integer() else best


def switch_interval_seconds(ms) -> "float | None":
    """Seconds for ``sys.setswitchinterval`` or None for 'default'."""
    ms = normalize_switch_interval_ms(ms)
    return None if ms == 0 else ms / 1000.0


def effective_switch_interval(config, environ=None) -> "float | None":
    """Env ``AXIOM_SWITCH_INTERVAL_MS`` (the experiment knob) wins over the saved setting."""
    from .pipeline_stats import switch_interval_from_env
    env = (environ if environ is not None else os.environ).get("AXIOM_SWITCH_INTERVAL_MS")
    from_env = switch_interval_from_env(env)
    if from_env is not None:
        return from_env
    return switch_interval_seconds(getattr(config, "switch_interval_ms", 0))


_DEFAULT_INTERVAL = [None]


def apply_switch_interval(config, environ=None) -> "float | None":
    """Apply the effective interval now (works live). Returns the seconds applied, or None when restoring the default."""
    if _DEFAULT_INTERVAL[0] is None:
        _DEFAULT_INTERVAL[0] = sys.getswitchinterval()
    target = effective_switch_interval(config, environ)
    sys.setswitchinterval(target if target is not None else _DEFAULT_INTERVAL[0])
    logger.info("[Perf] GIL switch interval %.2f ms%s", sys.getswitchinterval() * 1000.0,
                "" if target is not None else " (default)")
    return target


# Shorter hand-over while the app starts. A profiled startup showed ~4,100 signal connects (plus setParent/setVisible)
# costing ~1.7 ms each (7.0 s) while background threads imported modules; with AXIOM_SWITCH_INTERVAL_MS=0.5 the same
# connects took 0.1 s. PyQt gives the GIL up around these calls, and getting it back waits for the other thread's
# 5 ms slice. Only used when no interval was chosen by the saved setting or the environment variable.
STARTUP_SWITCH_INTERVAL_S = 0.0005


def begin_startup_boost(config, environ=None) -> bool:
    """Use the short interval for the startup phase. Returns True if it was applied (pair it with
    ``apply_switch_interval(config)`` to restore the configured/default value)."""
    if effective_switch_interval(config, environ) is not None:
        return False                              # the user's own choice wins
    if _DEFAULT_INTERVAL[0] is None:
        _DEFAULT_INTERVAL[0] = sys.getswitchinterval()
    sys.setswitchinterval(STARTUP_SWITCH_INTERVAL_S)
    logger.info("[Perf] GIL switch interval %.2f ms during startup", STARTUP_SWITCH_INTERVAL_S * 1000.0)
    return True
