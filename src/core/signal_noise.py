"""Noise-aware conditioning for detector positions (pure Python, no numpy/Qt/win32).

Detector boxes jitter by a pixel or two from frame to frame, and the jitter is rarely white: it wanders
(correlated) or flips between two positions.  A fixed low-pass cannot remove that without also adding lag
to genuine motion, and anything *differentiated* from it (speed, direction) is amplified by ``1 / dt`` --
the reason a still target looked "fast" to the Dynamic FOV at high frame rates.

``NoiseGate`` is the one small primitive used wherever such a signal drives a decision (the Anchor FOV
centre, the Anchor radius input, the tracker's speed / direction / edge signals):

* a robust running estimate of the noise scale ``sigma`` (learned only while *still* and only from
  residuals the estimate can explain, so motion never inflates it);
* while **STILL**, an adaptive soft dead-zone: the output holds a reference that ignores deviations inside
  ``K_HOLD * sigma`` and follows the part beyond it with a slow time constant;
* **STILL / MOVING hysteresis**: the gate enters MOVING when the residual stays above ``K_PERSIST * sigma``
  for ``T_PERSIST`` (a persistent excursion is motion, not jitter) or exceeds ``K_BIG * sigma`` at once (a
  flick or a new target), and leaves it only when the reference has moved less than ``K_OFF * sigma`` over
  ``T_HOLD``;
* while **MOVING** the measurement passes through untouched, so genuine motion and reversals see no added
  lag or bias; on leaving MOVING the output blends back to the hold value over ``TAU_BLEND``.

By construction the output never differs from the measurement by more than about ``K_PERSIST * sigma``
for longer than ``T_PERSIST`` -- the gate can only hide deviations that are inside the noise.

Every time constant is in seconds (frame-rate independent); a stalled, negative or non-finite ``dt`` and
non-finite samples never move the state.  No allocation per update; results are read from ``x`` / ``y``.
"""
from __future__ import annotations

import math

# Tunables (multiples of the estimated noise sigma; seconds).
K_HOLD = 0.8          # still: deviations up to this many sigma do not move the output
K_PERSIST = 1.5       # still -> moving: residual above this many sigma ...
T_PERSIST = 0.20      # ... continuously for this long (s) ...
K_BIG = 5.0           # ... or above this many sigma at once (a flick / a new target)
K_OFF = 0.6           # moving -> still: the reference moved less than this many sigma ...
T_HOLD = 0.15         # ... over this long (s)
TAU_STILL = 0.20      # still: the reference follows the part beyond the dead-zone with this time constant
TAU_MOVE = 0.08       # moving: the reference follows the measurement (only used to judge when motion stopped)
TAU_BLEND = 0.04      # moving -> still: the output blends back to the hold value over this time
TAU_SIGMA = 1.0       # noise-scale estimate time constant (after a quick start)
SIGMA_GATE = 2.5      # only residuals within this many sigma are noise samples
MAX_DT_S = 1.0        # a longer gap is a stall, not motion: re-seed
_PRIOR_N = 10         # pseudo-samples behind the initial sigma (a few lucky small residuals must not collapse it)


def velocity_noise_floor(sigma: float, dt: float, tau: float, k: float = 1.5) -> float:
    """Speed (px/s) that position noise ``sigma`` alone produces in an EMA (time constant ``tau``) of per-frame
    finite-difference speeds at frame interval ``dt``: ``k`` x the rectified-noise magnitude. It grows with the
    frame rate (about 1/sqrt(dt)), which is why a fixed speed dead-zone is wrong at 144 FPS."""
    if not (sigma > 0.0 and dt > 0.0 and tau > 0.0):
        return 0.0
    alpha = 1.0 - math.exp(-dt / tau)
    per_axis = math.sqrt(2.0) * sigma / dt * math.sqrt(alpha / (2.0 - alpha))
    return k * 1.2533 * per_axis                       # E|2-D Gaussian vector| = sqrt(pi/2) * per-axis std


def _fin(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


class NoiseGate:
    """Condition a 1- or 2-component signal. ``update(zx, zy, dt)`` then read ``x``, ``y``.

    ``dims`` 1 uses only ``zx``. ``sigma_*`` / ``big_min`` are in the signal's own unit (px for positions)."""
    __slots__ = ('dims', 'sigma_init', 'sigma_min', 'sigma_max', 'big_min',
                 'initialised', 'x', 'y', 'rx', 'ry', 'sigma', 'n', 'moving', 'over_t',
                 'win_t', 'win_x', 'win_y', 'win_ss', 'win_k', 'quiet_w', 'g', 'dx', 'dy')

    def __init__(self, dims: int = 2, sigma_init: float = 1.5, sigma_min: float = 0.5,
                 sigma_max: float = 6.0, big_min: float = 4.0) -> None:
        self.dims = 2 if dims == 2 else 1
        self.sigma_init = float(sigma_init)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.big_min = float(big_min)
        self.reset()

    def reset(self) -> None:
        self.initialised = False
        self.x = self.y = 0.0          # conditioned output
        self.rx = self.ry = 0.0        # reference (the hold point)
        self.sigma = self.sigma_init
        self.n = _PRIOR_N
        self.moving = False
        self.over_t = 0.0
        self.win_t = 0.0
        self.win_x = self.win_y = 0.0
        self.win_ss = 0.0              # moving: sum of squared residuals over the current window
        self.win_k = 0
        self.quiet_w = 0               # consecutive quiet windows judged against the *measured* residual
        self.g = 0.0                   # 0 = hold value, 1 = measurement
        self.dx = self.dy = 0.0        # last residual (diagnostics)

    def _seed(self, zx: float, zy: float) -> None:
        self.rx = self.x = zx
        self.ry = self.y = zy
        self.initialised = True
        self.moving = False
        self.over_t = 0.0
        self.win_t = 0.0
        self.g = 0.0

    def _enter_moving(self) -> None:
        self.moving = True
        self.over_t = 0.0
        self.g = 1.0                   # a real move is passed through at once
        self.win_t = 0.0
        self.win_x, self.win_y = self.rx, self.ry
        self.win_ss = 0.0
        self.win_k = 0
        self.quiet_w = 0

    def update(self, zx: float, zy: float, dt: float) -> None:
        two = self.dims == 2
        if not _fin(zx) or (two and not _fin(zy)):
            return                                      # keep the last output
        if not two:
            zy = 0.0
        if not self.initialised or not (dt < MAX_DT_S):  # also catches NaN
            self._seed(zx, zy)
            return
        if not dt > 0.0:
            return
        ex, ey = zx - self.rx, zy - self.ry
        r = math.hypot(ex, ey) if two else abs(ex)
        self.dx, self.dy = ex, ey
        sig = self.sigma

        # noise scale: learned only while still, and only from residuals the estimate can explain
        if not self.moving and r <= SIGMA_GATE * sig:
            a = max(1.0 - math.exp(-dt / TAU_SIGMA), 1.0 / (self.n + 1.0))
            var = sig * sig + (r * r / (2.0 if two else 1.0) - sig * sig) * a
            sig = min(self.sigma_max, max(self.sigma_min, math.sqrt(max(var, 0.0))))
            self.sigma = sig
            if self.n < 1000:
                self.n += 1

        if not self.moving:
            if r > max(K_BIG * sig, self.big_min):
                self._enter_moving()
            elif r > K_PERSIST * sig:
                self.over_t += dt
                if self.over_t >= T_PERSIST:
                    self._enter_moving()
            else:
                self.over_t = 0.0

        if self.moving:
            k = 1.0 - math.exp(-dt / TAU_MOVE)
            self.rx += ex * k
            self.ry += ey * k
            self.win_t += dt
            self.win_ss += r * r
            self.win_k += 1
            if self.win_t >= T_HOLD:
                d = math.hypot(self.rx - self.win_x, self.ry - self.win_y) if two else abs(self.rx - self.win_x)
                # Normal exit: the reference barely moved. Escape from a latch: if it went nowhere for TWO windows in a
                # row although the residuals are large, that is noise the scale estimate had not seen yet (it only
                # learns while still), so adopt it. One quiet window is not enough: a swinging target is quiet for a
                # moment at every reversal while its residual (the lag of the reference) is still large.
                rms = math.sqrt(self.win_ss / (self.win_k * (2.0 if two else 1.0)))
                sig_eff = min(self.sigma_max, max(sig, rms))
                self.quiet_w = self.quiet_w + 1 if d <= K_OFF * sig_eff else 0
                if d <= K_OFF * sig or self.quiet_w >= 2:
                    self.moving = False
                    self.over_t = 0.0
                    self.quiet_w = 0
                    if d > K_OFF * sig:
                        self.sigma = max(self.sigma, sig_eff)
                else:
                    self.win_t = 0.0
                    self.win_x, self.win_y = self.rx, self.ry
                self.win_ss = 0.0
                self.win_k = 0
            target_g = 1.0
        else:
            # soft dead-zone: only the part of the residual beyond K_HOLD * sigma moves the reference
            dead = K_HOLD * sig
            if r > dead:
                k = (1.0 - math.exp(-dt / TAU_STILL)) * (1.0 - dead / r)
                self.rx += ex * k
                self.ry += ey * k
            target_g = 0.0

        if self.g != target_g:
            self.g += (target_g - self.g) * (1.0 - math.exp(-dt / TAU_BLEND))
            if abs(self.g - target_g) < 1e-3:
                self.g = target_g
        self.x = self.rx + self.g * (zx - self.rx)
        self.y = (self.ry + self.g * (zy - self.ry)) if two else 0.0
