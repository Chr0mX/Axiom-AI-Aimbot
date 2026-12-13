"""Per-weapon recoil pattern compensation (pure Python).

A weapon profile (``user/weapon_profiles.json``) may carry

    "recoil": {"pattern": [[dx, dy], ...], "interval_ms": 80, "loop": false}

Each ``[dx, dy]`` step is the mouse counts to add while that step plays (positive ``dy`` = pull down);
every step lasts ``interval_ms``.  :class:`RecoilPlayer` turns the pattern into a per-frame delta from
elapsed time only, so the total applied over a burst is the same at 30, 60 or 144 inference FPS.
Nothing is shipped: a weapon without a pattern gets no compensation.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

RESET_GAP_S = 0.25          # no firing for this long -> the next burst starts at step 0
MAX_STEP_PX = 60.0          # one frame never adds more than this per axis
MAX_STEPS = 400
MIN_INTERVAL_MS = 10.0
MAX_INTERVAL_MS = 1000.0
DEFAULT_INTERVAL_MS = 80.0
MAX_STRENGTH_PCT = 20000.0    # strength % x recoil_scale (up to 200 % x 100) is passed in as one number
_MAX_DT_S = 0.5             # a longer frame gap is a stall, not time to catch up on


class RecoilSpec:
    """A validated pattern."""
    __slots__ = ('steps', 'interval_s', 'loop')

    def __init__(self, steps: List[Tuple[float, float]], interval_ms: float, loop: bool) -> None:
        self.steps = steps
        self.interval_s = interval_ms / 1000.0
        self.loop = bool(loop)

    def __eq__(self, other) -> bool:
        return (isinstance(other, RecoilSpec) and self.steps == other.steps
                and self.interval_s == other.interval_s and self.loop == other.loop)

    def __hash__(self) -> int:
        return hash((tuple(self.steps), self.interval_s, self.loop))


def _finite(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def parse_spec(data) -> Optional[RecoilSpec]:
    """Build a spec from a profile's ``recoil`` entry; anything malformed or empty -> None, never raises."""
    if not isinstance(data, dict):
        return None
    raw = data.get('pattern')
    if not isinstance(raw, (list, tuple)):
        return None
    steps: List[Tuple[float, float]] = []
    for item in raw[:MAX_STEPS]:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        dx, dy = _finite(item[0]), _finite(item[1])
        if dx is None or dy is None:
            return None
        steps.append((dx, dy))
    if not steps or all(dx == 0.0 and dy == 0.0 for dx, dy in steps):
        return None
    iv = _finite(data.get('interval_ms'))
    interval = DEFAULT_INTERVAL_MS if iv is None else min(MAX_INTERVAL_MS, max(MIN_INTERVAL_MS, iv))
    return RecoilSpec(steps, interval, data.get('loop') is True)


def _clamp(v: float) -> float:
    return max(-MAX_STEP_PX, min(MAX_STEP_PX, v))


class RecoilPlayer:
    """Frame-rate independent playback of a :class:`RecoilSpec`."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._key = None
        self._pos = 0.0               # steps played so far (fractional)
        self._last_t: Optional[float] = None
        self._last_fire_t: Optional[float] = None

    def update(self, now: float, firing: bool, weapon_key, spec: Optional[RecoilSpec],
               strength_pct: float = 100.0) -> Tuple[float, float]:
        """``(dx, dy)`` to add this frame (0, 0 when idle, no pattern or strength 0)."""
        if not isinstance(now, (int, float)) or not math.isfinite(now):
            return 0.0, 0.0
        prev_t = self._last_t
        self._last_t = now
        if spec is None or not firing:
            if spec is None or (self._last_fire_t is not None and now - self._last_fire_t > RESET_GAP_S):
                self.reset()
                self._last_t = now
            return 0.0, 0.0
        if (self._last_fire_t is None or now - self._last_fire_t > RESET_GAP_S
                or weapon_key != self._key):
            self._pos = 0.0               # a new burst, or another weapon: start from step 0
            self._key = weapon_key
            prev_t = None
        self._last_fire_t = now
        if prev_t is None:
            return 0.0, 0.0
        dt = now - prev_t
        if not (0.0 < dt <= _MAX_DT_S):
            return 0.0, 0.0
        strength = min(MAX_STRENGTH_PCT, max(0.0, _finite(strength_pct) or 0.0)) / 100.0
        n = len(spec.steps)
        a = self._pos
        b = a + dt / spec.interval_s
        if not spec.loop:
            a, b = min(a, float(n)), min(b, float(n))
        self._pos = b if spec.loop else min(b, float(n))
        dx, dy = self._integrate(spec, a, b)
        return _clamp(dx * strength), _clamp(dy * strength)

    @staticmethod
    def _integrate(spec: RecoilSpec, a: float, b: float) -> Tuple[float, float]:
        n = len(spec.steps)
        dx = dy = 0.0
        i = int(math.floor(a))
        pos = a
        guard = 0
        while pos < b - 1e-12 and guard < 10000:
            guard += 1
            end = min(b, i + 1.0)
            sx, sy = spec.steps[i % n]
            frac = end - pos
            dx += sx * frac
            dy += sy * frac
            pos = end
            i += 1
        return dx, dy


def frame_delta(config, state, now: float) -> Tuple[float, float]:
    """This frame's ``(dx, dy)`` of the active weapon's pattern (``state.recoil`` is created on first use).

    Shared by the on-target aim path and the no-target path, so both advance the same player and the
    pattern stays continuous when a target appears or disappears mid-spray. Never raises.
    """
    ctx = getattr(config, 'recoil_context', None)
    player = getattr(state, 'recoil', None)
    if player is None:
        player = state.recoil = RecoilPlayer()
    try:
        strength = float(getattr(config, 'recoil_strength', 100.0)) * float(getattr(config, 'recoil_scale', 1.0))
    except (TypeError, ValueError):
        strength = 100.0
    return player.update(
        now, bool(getattr(config, 'fire_active', False)),
        getattr(ctx, 'weapon', None), getattr(ctx, 'recoil', None), strength)


def describe_context(ctx) -> str:
    """One status line for the UI: ``"R-301 Carbine: pattern loaded (12 steps)"``, ``"Wingman: no pattern"``, ``""``."""
    weapon = getattr(ctx, 'weapon', '') if ctx is not None else ''
    if not weapon:
        return ''
    spec = getattr(ctx, 'recoil', None)
    if spec is None:
        return f"{weapon}: no pattern"
    return f"{weapon}: pattern loaded ({len(spec.steps)} steps)"
