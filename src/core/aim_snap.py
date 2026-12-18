"""Custom aim part: "Snap First" (pure Python, no Qt / win32).

With Aim Part = Custom and the option on, a fresh lock first aims at the **closest part of the detection box**.
Once the crosshair is inside the box the aim point glides from there to the Custom point, then stays on it.

The module only produces an *offset* that is added to the (already predicted) Custom point, so ranking, the sticky
lock and the velocity predictor / Kalman filter keep seeing the stable Custom point and never mistake the moving
aim point for target motion. The offset is stored relative to the Custom point, so it follows a moving target.

Phases: ``SNAPPING`` (offset = nearest box point - Custom point), ``GLIDING`` (the offset recorded at the handover
shrinks to zero over ``glide_ms``, frame-rate independent), ``DONE`` (offset 0 = plain Custom point).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

SNAPPING = 0
GLIDING = 1
DONE = 2

# A gap longer than this between two evaluations is a stale clock (pause, stall): it advances nothing.
_MAX_DT_S = 1.0


@dataclass
class SnapState:
    """Per-lock phase machine state (lives in ``LoopState.snap``)."""

    phase: int = SNAPPING
    progress: float = 0.0       # 0..1 raw time progress of the glide
    last_t: float = 0.0
    off_x: float = 0.0          # offset recorded at the handover, relative to the Custom point
    off_y: float = 0.0

    def reset(self) -> None:
        """Start over (a new lock, or the target was lost)."""
        self.phase = SNAPPING
        self.progress = 0.0
        self.last_t = 0.0
        self.off_x = 0.0
        self.off_y = 0.0


def _finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def nearest_point(box: Sequence[float], cx: float, cy: float) -> Tuple[float, float]:
    """The point of ``box`` (x1, y1, x2, y2) closest to ``(cx, cy)``: the crosshair clamped to the rectangle.

    Equals the crosshair itself when it is already inside the box.
    """
    x1, y1, x2, y2 = box
    lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
    lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
    return min(max(cx, lo_x), hi_x), min(max(cy, lo_y), hi_y)


def crosshair_inside(box: Sequence[float], cx: float, cy: float, inset_px: float = 0.0) -> bool:
    """Whether the crosshair is inside the box shrunk by ``inset_px`` on each side.

    The inset never inverts a small box: it is capped at half the box's shorter side, so a tiny box still has
    a (point-sized) inside around its centre.
    """
    x1, y1, x2, y2 = box
    lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
    lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
    inset = max(0.0, float(inset_px))
    inset = min(inset, 0.5 * min(hi_x - lo_x, hi_y - lo_y))
    return lo_x + inset <= cx <= hi_x - inset and lo_y + inset <= cy <= hi_y - inset


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def advance(
    state: SnapState,
    box: Sequence[float],
    cx: float,
    cy: float,
    custom_x: float,
    custom_y: float,
    now: float,
    glide_ms: float,
    inset_px: float = 0.0,
) -> Tuple[float, float]:
    """Run one frame of the phase machine and return the ``(dx, dy)`` offset to add to the Custom point.

    Fails safe: non-finite input gives ``(0, 0)`` (the plain Custom point) and leaves the state untouched.
    """
    if not _finite(cx, cy, custom_x, custom_y, now, *box):
        return 0.0, 0.0

    if state.phase == DONE:
        return 0.0, 0.0

    if state.phase == SNAPPING:
        nx, ny = nearest_point(box, cx, cy)
        off_x, off_y = nx - custom_x, ny - custom_y
        if not crosshair_inside(box, cx, cy, inset_px):
            return off_x, off_y
        # Handover: the crosshair is inside, so the nearest point is the crosshair itself.
        state.off_x, state.off_y = off_x, off_y
        state.progress = 0.0
        state.last_t = now
        if not (glide_ms > 0.0 and math.isfinite(glide_ms)):
            state.phase = DONE
            return 0.0, 0.0
        state.phase = GLIDING
        return off_x, off_y

    # GLIDING
    dt = now - state.last_t
    state.last_t = now
    if not (glide_ms > 0.0 and math.isfinite(glide_ms)):
        state.progress = 1.0                      # the glide time was set to 0 while gliding: finish now
    elif math.isfinite(dt) and 0.0 < dt <= _MAX_DT_S:
        state.progress = min(1.0, state.progress + dt / (glide_ms / 1000.0))
    if state.progress >= 1.0:
        state.phase = DONE
        return 0.0, 0.0
    keep = 1.0 - _smoothstep(state.progress)
    return state.off_x * keep, state.off_y * keep
