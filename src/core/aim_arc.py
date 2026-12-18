"""Experimental "Lateral Arc" (pure Python, no Qt / win32).

Turns each PID step by a small angle that is 0 at the start of a lock, largest mid-approach and 0 again at the
target, so the path bows slightly and still ends on the target. Only the *direction* of the step changes (its length
is preserved) and the turn happens after the PID, so the PID's integral term never sees it; on the next frame the PID
sees the real error (including the sideways miss) and pulls back, which is what makes the path an arc.

Progress is distance based (``1 - distance / start_distance``), so the arc looks the same at any frame rate.
Screen y points down, so a positive angle bows to the **right** of the direction of travel.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Tuple

SIDES = ("random", "left", "right", "alternate")
MAX_ANGLE_DEG = 45.0


@dataclass
class ArcState:
    """Per-lock arc state (lives in ``LoopState.arc``)."""

    dist0: float = 0.0      # largest error distance seen this lock; 0 = not started
    side: int = 1           # +1 = bow right, -1 = bow left
    skip: bool = False      # this lock started too close for an arc
    last_side: int = -1     # survives reset() so "alternate" can flip it

    def reset(self) -> None:
        """New lock or target lost: start over (``last_side`` is kept for "alternate")."""
        self.dist0 = 0.0
        self.skip = False
        self.side = 1


def rotate(dx: float, dy: float, angle_rad: float) -> Tuple[float, float]:
    """Rotate ``(dx, dy)`` by ``angle_rad`` (a positive angle turns right on a y-down screen)."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return dx * c - dy * s, dx * s + dy * c


def arc_angle_deg(progress: float, max_angle_deg: float) -> float:
    """``max_angle * sin(pi * progress)``: 0 at both ends, the peak halfway."""
    p = min(1.0, max(0.0, progress))
    return min(MAX_ANGLE_DEG, max(0.0, max_angle_deg)) * math.sin(math.pi * p)


def _pick_side(state: ArcState, mode: str, rng) -> int:
    if mode == "left":
        return -1
    if mode == "right":
        return 1
    if mode == "alternate":
        return -state.last_side
    return 1 if rng.random() < 0.5 else -1


def apply(
    state: ArcState,
    dx: float,
    dy: float,
    dist: float,
    *,
    max_angle_deg: float,
    side_mode: str = "random",
    min_distance_px: float = 40.0,
    rng=random,
) -> Tuple[float, float]:
    """Return the PID step ``(dx, dy)`` turned for this frame.

    ``dist`` is the current distance from the crosshair to the aim point. Fails safe: a zero step, a lock that
    started closer than ``min_distance_px``, or non-finite input returns the step unchanged.
    """
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dist)) or dist <= 0.0:
        return dx, dy
    if dx == 0.0 and dy == 0.0:
        return dx, dy

    if state.dist0 <= 0.0:                          # first frame of a lock
        state.dist0 = dist
        state.skip = dist < max(0.0, float(min_distance_px))
        state.side = _pick_side(state, side_mode, rng)
        state.last_side = state.side
    else:
        state.dist0 = max(state.dist0, dist)        # the target moved away: the approach got longer
    if state.skip:
        return dx, dy

    progress = 1.0 - dist / state.dist0
    angle = arc_angle_deg(progress, max_angle_deg)
    if angle <= 0.0:
        return dx, dy
    return rotate(dx, dy, math.radians(angle) * state.side)
