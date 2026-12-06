"""Velocity-based predictive aiming.

Stores the last N observed (x, y, t) positions and extrapolates forward by a
configurable time horizon.  A speed above the sanity cap is only treated as a
detection jump (history discarded) when the samples are *inconsistent*; coherent
fast motion -- a strafing target under scope magnification -- keeps its lead.

Optional refinements (all off unless asked for): least-squares velocity, a soft
velocity dead-zone and a noise-gated acceleration term from a quadratic fit.
"""

from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

HARD_MAX_PX_S = 10000.0   # nothing above this is believed, however coherent it looks
COHERENCE = 0.5           # newest-step velocity vs the earlier samples' velocity: max relative difference
ACCEL_MIN_SAMPLES = 5     # a quadratic fit needs more than the linear one (3 parameters per axis)
ACCEL_F_MIN = 4.0         # the acceleration must explain the data ~2 sigma better than a straight line
ACCEL_SIGMA2_FLOOR = 0.25 # px^2: box-jitter floor so a perfect fit doesn't make any wiggle "significant"
ACCEL_LEAD_FRACTION = 0.5 # the acceleration term may add at most this share of the velocity lead


class VelocityPredictor:
    """Lightweight constant-velocity predictor for target aim-point smoothing."""

    def __init__(
        self,
        history_len: int = 3,
        max_velocity_px_per_s: float = 1200.0,
    ) -> None:
        self._history: deque[Tuple[float, float, float]] = deque(maxlen=history_len)
        self._max_velocity = max_velocity_px_per_s
        # Opt-in refinements (both off = the original endpoint estimate).
        # lsq_fit: least-squares slope through every point in the history,
        # steadier against per-frame box jitter than oldest-vs-newest.
        # velocity_deadzone: speeds at or below this (px/s) give no lead, and
        # faster ones are reduced by it, so a still target's jitter doesn't
        # become a shaky lead and the lead ramps in without a jump.
        self.lsq_fit = False
        self.velocity_deadzone = 0.0
        # accel_comp 0..1: weight of the noise-gated acceleration term (0 = off).
        self.accel_comp = 0.0

    def reset(self) -> None:
        """Clear history (call when target is lost or aim deactivated)."""
        self._history.clear()

    def _coherent(self) -> bool:
        """Is the newest step consistent with the motion of the earlier samples?

        A real fast mover has about the same velocity before and in its latest step; a detection
        jump (a different target, a box flip) shows up as one huge step after calm ones."""
        h = self._history
        if len(h) < 3:
            return False
        x0, y0, t0 = h[0]
        xa, ya, ta = h[-2]
        xb, yb, tb = h[-1]
        d_old, d_new = ta - t0, tb - ta
        if d_old <= 0 or d_new <= 0:
            return False
        vox, voy = (xa - x0) / d_old, (ya - y0) / d_old
        vnx, vny = (xb - xa) / d_new, (yb - ya) / d_new
        s_old = (vox * vox + voy * voy) ** 0.5
        s_new = (vnx * vnx + vny * vny) ** 0.5
        diff = ((vnx - vox) ** 2 + (vny - voy) ** 2) ** 0.5
        return diff <= COHERENCE * max(s_old, s_new, 1e-9)

    def update(
        self,
        x: float,
        y: float,
        t: float,
        prediction_horizon_s: float,
        zoom_scale: float = 1.0,
    ) -> Tuple[float, float]:
        """Record the current observation and return the predicted future position.

        Args:
            x: Current target X coordinate (screen space).
            y: Current target Y coordinate (screen space).
            t: Timestamp from time.perf_counter().
            prediction_horizon_s: How far ahead to predict (seconds).
            zoom_scale: Optic magnification; the speed cap is multiplied by it (on-screen speeds
                grow with the zoom). 1.0 = the configured cap.

        Returns:
            (predicted_x, predicted_y) — falls back to (x, y) when history is
            too short or velocity exceeds the sanity cap.
        """
        self._history.append((x, y, t))

        if len(self._history) < 2:
            return x, y

        x1, y1, t1 = self._history[-1]
        if self.lsq_fit:
            est = _lsq_velocity(self._history)
            if est is None:
                return x, y
            vx, vy = est
        else:
            # Use the oldest and newest points to estimate velocity.
            x0, y0, t0 = self._history[0]
            dt = t1 - t0
            if dt <= 0:
                return x, y
            vx = (x1 - x0) / dt
            vy = (y1 - y0) / dt

        speed = (vx * vx + vy * vy) ** 0.5
        cap = min(HARD_MAX_PX_S, self._max_velocity * max(0.1, float(zoom_scale)))
        if speed > cap:
            if speed <= HARD_MAX_PX_S and self._coherent():
                pass                                   # real fast motion: keep the lead
            elif speed <= HARD_MAX_PX_S and len(self._history) < 3:
                return x, y                            # can't judge yet: keep the samples, no lead this frame
            else:
                # Velocity spike — likely a detection jump; discard history.
                self.reset()
                self._history.append((x, y, t))
                return x, y

        ax = ay = 0.0
        if self.accel_comp > 0.0 and len(self._history) >= ACCEL_MIN_SAMPLES:
            q = _quadratic_gated(self._history)
            if q is not None:
                vx, vy, ax, ay = q                      # velocity at the newest sample + acceleration
                speed = (vx * vx + vy * vy) ** 0.5

        if self.velocity_deadzone > 0.0:
            if speed <= self.velocity_deadzone:
                return x, y
            keep = (speed - self.velocity_deadzone) / speed
            vx *= keep
            vy *= keep

        h = prediction_horizon_s
        px = vx * h
        py = vy * h
        if ax or ay:
            k = min(1.0, max(0.0, self.accel_comp))
            cx, cy = 0.5 * ax * h * h * k, 0.5 * ay * h * h * k
            lead = (px * px + py * py) ** 0.5
            extra = (cx * cx + cy * cy) ** 0.5
            limit = ACCEL_LEAD_FRACTION * lead
            if extra > limit > 0.0:
                cx, cy = cx * limit / extra, cy * limit / extra
            elif limit <= 0.0:
                cx = cy = 0.0
            px += cx
            py += cy
        return x1 + px, y1 + py


def _lsq_velocity(history) -> Tuple[float, float] | None:
    """Least-squares slope (px/s) of x(t) and y(t); None if time doesn't vary."""
    n = len(history)
    mt = sum(p[2] for p in history) / n
    mx = sum(p[0] for p in history) / n
    my = sum(p[1] for p in history) / n
    stt = sum((p[2] - mt) ** 2 for p in history)
    if stt <= 0.0:
        return None
    vx = sum((p[2] - mt) * (p[0] - mx) for p in history) / stt
    vy = sum((p[2] - mt) * (p[1] - my) for p in history) / stt
    return vx, vy


def _fit_quadratic(ts, vs) -> Optional[Tuple[float, float, float, float]]:
    """Least-squares ``v(t) = c0 + c1*t + c2*t^2`` through the points (t relative to the newest sample).

    Returns ``(c0, c1, c2, rss)`` or None when the normal equations are singular."""
    n = len(ts)
    s1 = sum(ts)
    s2 = sum(t * t for t in ts)
    s3 = sum(t ** 3 for t in ts)
    s4 = sum(t ** 4 for t in ts)
    b0 = sum(vs)
    b1 = sum(t * v for t, v in zip(ts, vs))
    b2 = sum(t * t * v for t, v in zip(ts, vs))
    # [n s1 s2; s1 s2 s3; s2 s3 s4] [c0 c1 c2]^T = [b0 b1 b2]^T  (Cramer's rule)
    det = n * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2)
    if abs(det) < 1e-18:
        return None
    d0 = b0 * (s2 * s4 - s3 * s3) - s1 * (b1 * s4 - s3 * b2) + s2 * (b1 * s3 - s2 * b2)
    d1 = n * (b1 * s4 - s3 * b2) - b0 * (s1 * s4 - s3 * s2) + s2 * (s1 * b2 - b1 * s2)
    d2 = n * (s2 * b2 - b1 * s3) - s1 * (s1 * b2 - b1 * s2) + b0 * (s1 * s3 - s2 * s2)
    c0, c1, c2 = d0 / det, d1 / det, d2 / det
    rss = sum((v - (c0 + c1 * t + c2 * t * t)) ** 2 for t, v in zip(ts, vs))
    return c0, c1, c2, rss


def _fit_line_rss(ts, vs) -> float:
    n = len(ts)
    mt = sum(ts) / n
    mv = sum(vs) / n
    stt = sum((t - mt) ** 2 for t in ts)
    if stt <= 0.0:
        return float('inf')
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / stt
    return sum((v - (mv + slope * (t - mt))) ** 2 for t, v in zip(ts, vs))


def _quadratic_gated(history) -> Optional[Tuple[float, float, float, float]]:
    """``(vx, vy, ax, ay)`` at the newest sample from a quadratic fit, or None when the acceleration
    is not significant (a straight line explains the data about as well).

    Acceleration from a short window is mostly detector jitter, so it only counts when the quadratic
    fit beats the linear one by ``ACCEL_F_MIN`` (an F-like ratio against a pixel-noise floor)."""
    t_new = history[-1][2]
    ts = [p[2] - t_new for p in history]
    fx = _fit_quadratic(ts, [p[0] for p in history])
    fy = _fit_quadratic(ts, [p[1] for p in history])
    if fx is None or fy is None:
        return None
    n = len(ts)
    rss_quad = fx[3] + fy[3]
    rss_lin = _fit_line_rss(ts, [p[0] for p in history]) + _fit_line_rss(ts, [p[1] for p in history])
    if rss_lin == float('inf'):
        return None
    sigma2 = max(rss_quad / (2.0 * max(1, n - 3)), ACCEL_SIGMA2_FLOOR)
    f = ((rss_lin - rss_quad) / 2.0) / sigma2
    if f < ACCEL_F_MIN:
        return None
    return fx[1], fy[1], 2.0 * fx[2], 2.0 * fy[2]
