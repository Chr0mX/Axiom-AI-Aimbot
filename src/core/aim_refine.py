"""Aim refinements for the Adaptive and Dynamic FOV modes (pure Python: no numpy / Qt / win32).

Five opt-in pieces that sit around the shared aim math (``ai_aiming.process_aiming``).  Every one is off by
default and reached only while the FOV mode is **Adaptive or Dynamic** (``active_params()``): Fixed, Off and
Anchor never enter this module, and with every switch off ``process_aiming`` runs exactly the code it ran
before (``LoopState.am`` stays ``None``).

1. **Aim-point stabilisation** (``refine_stabilise_mode``): ``gate`` = the shared ``NoiseGate`` soft dead-zone
   (holds a still point inside ~0.8 sigma, passes real motion through with no lag); ``one_euro`` = a One-Euro
   low-pass whose cut-off rises with speed measured in noise units.
2. **Vertical lead** (``refine_vlead_mode``): ``shrink`` = positive-part James-Stein shrinkage of the vertical
   Aim Lead by its signal-to-noise ratio (a still target's jitter gets no lead); ``kalman`` = a separate
   constant-acceleration Kalman filter on the vertical axis with an innovation-driven (NIS) process noise.
3. **Vertical band** (``refine_band_enabled``): a soft dead-zone with hysteresis on the vertical error, scaled
   by the measured vertical noise and capped by the box height; it closes while the target really moves.
4. **Target-point consistency** (``refine_point_enabled``): the posture switch as a Schmitt band + dwell + smooth
   blend toward centre mass, and a low-confidence blend to centre mass.  Both are computed from the raw box
   geometry, so with a steady, confident, upright box the point is exactly ``calculate_aim_target``'s (the
   distance-adaptive ratio is already height-invariant for ``head``; smoothing the height or slew-limiting the
   aim fraction only added jitter there and is deliberately not done).
5. **Overshoot guard** (``refine_guard_enabled``): in-flight move compensation (``e - sum of moves the frame
   cannot contain yet``), a delay-aware bound on Kp, an overshoot detector with a decaying brake and integral
   reset, derivative anti-kick + low-pass, back-calculation anti-windup, and a fast-attack collapse of the Aim
   Lead when the target stops.

``refine_diag_enabled`` publishes aim-error telemetry (RMS error, overshoot count/peak, band occupancy, ...)
as runtime-only ``config.aim_refine_stats``.

Time: ``current_time`` in the AI loop is ``time.time()`` while frame capture stamps are ``perf_counter()``;
everything that compares against a capture stamp uses ``perf_counter`` here.  Every time constant is in
seconds (frame-rate independent); a stalled, negative or non-finite ``dt`` never moves state.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Deque, Optional, Tuple

from . import fov_mode
from .signal_noise import NoiseGate

# ------------------------------------------------------------------------------------------------------------
# Constants (fixed; the user-facing knobs are the eight config fields in Params)
# ------------------------------------------------------------------------------------------------------------
SQRT2 = math.sqrt(2.0)
MAX_DT_S = 1.0                      # a longer gap is a stall: re-seed instead of integrating over it

STAB_MODES = ('off', 'gate', 'one_euro')
VLEAD_MODES = ('off', 'shrink', 'kalman')

# One-Euro (cut-off in Hz; beta in Hz per noise-sigma-per-second)
EURO_F_MIN = 1.0
EURO_BETA = 0.6
EURO_D_CUT = 1.5

# Target-point consistency
POSTURE_BAND = 0.06                 # Schmitt half-band around the configured aspect threshold (relative)
POSTURE_DWELL_S = 0.08              # the aspect must stay past the band this long before the posture flips
POSTURE_TAU_S = 0.12                # blend weight time constant
LOWCONF_THR = 0.5                   # below this (smoothed) confidence the point drifts toward centre mass ...
LOWCONF_MAX = 0.5                   # ... by at most this share

# Vertical band
BAND_K_HI = 2.0                     # half-width (x sigma_y) while holding
BAND_K_LO = 1.2                     # half-width (x sigma_y) once the error left the band (hysteresis)
BAND_MIN_PX = 0.5
BAND_MAX_BOX_FRAC = 0.06            # never wider than this share of the box height (range invariant)
BAND_TAU_S = 0.08

# Overshoot guard
MAX_AGE_S = 0.5                     # a frame older than this is not compensated
MOVE_KEEP_S = 0.5
KP_MARGIN = 0.85                    # share of the delay-stability limit the P gain may use
BRAKE_K0 = 0.5                      # output factor right after a detected overshoot ...
BRAKE_TAU_S = 0.15                  # ... relaxing back to 1 with this time constant
BRAKE_SPAN_S = 0.9
OVERSHOOT_MIN_PX = 2.0
OVERSHOOT_RUN_S = 0.25              # commands this recent count as "the move that caused the crossing"
PEAK_WINDOW_S = 0.4
D_TAU_S = 0.03                      # derivative low-pass
WINDUP_BETA = 0.5                   # back-calculation gain
STOP_TAU_S = 0.25                   # release time constant of the lead collapse
STOP_SE_K = 2.5                     # deceleration must exceed this many standard errors to count

SHRINK_K = 1.5                      # vertical-lead shrinkage: velocities under K standard errors get no lead

# Vertical Kalman (constant acceleration)
VK_Q0 = 5.0e6                       # jerk power, px^2/s^5 (tuned on synthetic traces, see docs/AIM_REFINE.md)
VK_LAMBDA_MAX = 40.0
VK_NIS_THRESHOLD = 3.84             # chi-square 95 %, 1 dof
VK_RESET_GAP_S = 0.5
VK_ACCEL_FRACTION = 0.5             # the acceleration term may add at most this share of the velocity lead


def _fin(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _smoothstep(x: float) -> float:
    x = _clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _alpha(dt: float, tau: float) -> float:
    """First-order low-pass gain for ``dt`` seconds with time constant ``tau`` (0 for a bad dt)."""
    if not (_fin(dt) and dt > 0.0) or tau <= 0.0:
        return 0.0
    return 1.0 - math.exp(-dt / tau)


# ------------------------------------------------------------------------------------------------------------
# Parameters / gating
# ------------------------------------------------------------------------------------------------------------
def _flag(config: Any, name: str) -> bool:
    return getattr(config, name, False) is True          # strict: a Mock/odd object never switches anything on


def _choice(config: Any, name: str, allowed: Tuple[str, ...], default: str) -> str:
    v = getattr(config, name, default)
    return v if isinstance(v, str) and v in allowed else default


def _num(config: Any, name: str, default: float, lo: float, hi: float) -> float:
    v = getattr(config, name, default)
    return _clamp(float(v), lo, hi) if _fin(v) else default


class Params:
    """The eight switches/knobs, read once per frame."""
    __slots__ = ('guard', 'comp', 'latency_s', 'point', 'stab', 'vlead', 'band', 'diag')

    def __init__(self, config: Any) -> None:
        self.guard = _flag(config, 'refine_guard_enabled')
        self.comp = _num(config, 'refine_guard_comp_pct', 60.0, 0.0, 100.0) / 100.0
        self.latency_s = _num(config, 'refine_guard_latency_ms', 0.0, 0.0, 200.0) / 1000.0
        self.point = _flag(config, 'refine_point_enabled')
        self.stab = _choice(config, 'refine_stabilise_mode', STAB_MODES, 'off')
        self.vlead = _choice(config, 'refine_vlead_mode', VLEAD_MODES, 'off')
        self.band = _flag(config, 'refine_band_enabled')
        self.diag = _flag(config, 'refine_diag_enabled')

    def any(self) -> bool:
        return (self.guard or self.point or self.band or self.diag
                or self.stab != 'off' or self.vlead != 'off')


def mode_allows(config: Any) -> bool:
    """True only for the Adaptive and Dynamic FOV modes."""
    return fov_mode.mode_from_config(config) in (fov_mode.ADAPTIVE, fov_mode.DYNAMIC)


def active_params(config: Any) -> Optional[Params]:
    """Params when at least one switch is on and the FOV mode is Adaptive/Dynamic, else None."""
    p = Params(config)
    if not p.any():
        return None
    return p if mode_allows(config) else None


def activate(config: Any, state: Any) -> Optional['AimRefineState']:
    """The per-lock state for this frame, or None (and the state dropped) when nothing applies."""
    p = active_params(config)
    st = getattr(state, 'am', None)
    if p is None:
        if st is not None:
            state.am = None
        return None
    if st is None:
        st = state.am = AimRefineState()
    st.p = p
    return st


# ------------------------------------------------------------------------------------------------------------
# Noise (shared by items 1, 2, 3)
# ------------------------------------------------------------------------------------------------------------
class AimNoise:
    """Per-axis detector noise of the aim point, learned only while the point is still (``NoiseGate``)."""
    __slots__ = ('gate', 'vx2', 'vy2', 'last_t')

    def __init__(self) -> None:
        self.gate = NoiseGate(dims=2, sigma_init=1.5, sigma_min=0.4, sigma_max=6.0, big_min=4.0)
        self.reset()

    def reset(self, sigma_hint: float = 0.0) -> None:
        self.gate.reset()
        if _fin(sigma_hint) and sigma_hint > 0.0:
            self.gate.sigma = _clamp(sigma_hint, self.gate.sigma_min, self.gate.sigma_max)
        s2 = self.gate.sigma * self.gate.sigma
        self.vx2 = self.vy2 = s2
        self.last_t = 0.0

    def update(self, x: float, y: float, dt: float) -> None:
        g = self.gate
        g.update(x, y, dt)
        if not g.initialised or g.moving or not (_fin(dt) and 0.0 < dt < MAX_DT_S):
            return
        r = math.hypot(g.dx, g.dy)
        if r > 2.5 * g.sigma:
            return
        a = _alpha(dt, 1.0)
        self.vx2 += a * (g.dx * g.dx - self.vx2)
        self.vy2 += a * (g.dy * g.dy - self.vy2)

    @property
    def sx(self) -> float:
        return max(0.3, math.sqrt(max(self.vx2, 0.0)))

    @property
    def sy(self) -> float:
        return max(0.3, math.sqrt(max(self.vy2, 0.0)))

    @property
    def moving(self) -> bool:
        return bool(self.gate.moving)


class OneEuro:
    """Two independent One-Euro filters (Casiez et al.), cut-off driven by speed in noise units."""
    __slots__ = ('init', 'x', 'y', 'dx', 'dy')

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.init = False
        self.x = self.y = self.dx = self.dy = 0.0

    @staticmethod
    def _a(f: float, dt: float) -> float:
        k = 2.0 * math.pi * f * dt
        return k / (1.0 + k)

    def update(self, x: float, y: float, dt: float, sx: float, sy: float) -> Tuple[float, float]:
        if not (_fin(x) and _fin(y)):
            return self.x, self.y
        if not self.init or not (_fin(dt) and 0.0 < dt < MAX_DT_S):
            self.init = True
            self.x, self.y, self.dx, self.dy = x, y, 0.0, 0.0
            return x, y
        ad = self._a(EURO_D_CUT, dt)
        vx = (x - self.x) / dt
        vy = (y - self.y) / dt
        self.dx += ad * (vx - self.dx)
        self.dy += ad * (vy - self.dy)
        fx = EURO_F_MIN + EURO_BETA * abs(self.dx) / max(sx, 0.3)
        fy = EURO_F_MIN + EURO_BETA * abs(self.dy) / max(sy, 0.3)
        ax, ay = self._a(fx, dt), self._a(fy, dt)
        self.x += ax * (x - self.x)
        self.y += ay * (y - self.y)
        return self.x, self.y


# ------------------------------------------------------------------------------------------------------------
# Item 4: target-point consistency
# ------------------------------------------------------------------------------------------------------------
class PointState:
    __slots__ = ('f', 'crouched', 'pend_since', 'w')

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.f: Optional[float] = None      # aim fraction used on the last frame: (y - y1) / box height (diagnostic)
        self.crouched = False
        self.pend_since = 0.0
        self.w = 0.0                         # posture blend weight toward centre mass


def aim_fraction(aim_part: str, ratio: float, custom_pct: float) -> float:
    """The vertical aim point as a fraction of the box height, for the normal (non-crouched) posture."""
    if aim_part in ('custom', 'center'):
        return custom_pct / 100.0
    if aim_part == 'head':
        return ratio * 0.5
    return (1.0 + ratio) * 0.5


def refine_point(st: PointState, box, aim_part: str, head_ratio: float, config: Any, conf: float,
                 now: float, dt: float, new_lock: bool) -> Optional[Tuple[float, float]]:
    """Consistent aim point for the selected box, or None when the box is unusable (caller keeps the raw point).

    Differs from ``calculate_aim_target`` only by the posture blend (with a Schmitt band and a dwell instead of a
    hard threshold) and the low-confidence blend; everything else is the same arithmetic on the raw box."""
    try:
        x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    except (TypeError, ValueError, IndexError):
        return None
    bw, bh = x2 - x1, y2 - y1
    if not (math.isfinite(bw) and math.isfinite(bh) and bw > 0.0 and bh > 0.0):
        return None

    ratio = head_ratio
    if getattr(config, 'aim_adaptive_ratio_enabled', False):
        ref_h = float(getattr(config, 'aim_adaptive_ratio_ref_h', 80.0))
        scale = ref_h / max(bh, 1.0)
        ratio = max(head_ratio * 0.4, min(head_ratio * 2.5, head_ratio * scale))
    f_normal = aim_fraction(aim_part, ratio, float(getattr(config, 'aim_custom_y_pct', 30.0)))

    # posture: Schmitt band + dwell + smooth blend toward centre mass (the raw code flips on a hard threshold)
    if getattr(config, 'aim_posture_aware_enabled', False):
        theta = float(getattr(config, 'aim_crouch_aspect_threshold', 1.2))
        aspect = bw / bh
        if new_lock or not (_fin(dt) and 0.0 < dt < MAX_DT_S):
            st.crouched = aspect >= theta                  # acquisition (or a stall): the raw rule, no history to honour
            st.w = 1.0 if st.crouched else 0.0
            st.pend_since = 0.0
        else:
            want = st.crouched
            if aspect >= theta * (1.0 + POSTURE_BAND):
                want = True
            elif aspect <= theta * (1.0 - POSTURE_BAND):
                want = False
            if want != st.crouched:
                if st.pend_since <= 0.0:
                    st.pend_since = now
                elif now - st.pend_since >= POSTURE_DWELL_S:
                    st.crouched, st.pend_since = want, 0.0
            else:
                st.pend_since = 0.0
            st.w += _alpha(dt, POSTURE_TAU_S) * ((1.0 if st.crouched else 0.0) - st.w)
    else:
        st.w = 0.0
    f = (1.0 - st.w) * f_normal + st.w * 0.5

    # low-confidence blend toward centre mass (partially occluded target)
    if _fin(conf) and conf < LOWCONF_THR:
        w_c = _clamp((LOWCONF_THR - conf) / LOWCONF_THR, 0.0, 1.0) * LOWCONF_MAX
        f = (1.0 - w_c) * f + w_c * 0.5
    st.f = f

    x_frac = _clamp(float(getattr(config, 'aim_x_offset_frac', 0.0) or 0.0), -1.0, 1.0)
    y_frac = _clamp(float(getattr(config, 'aim_y_offset_frac', 0.0) or 0.0), -1.0, 1.0)
    return x1 + bw * 0.5 + bw * x_frac, y1 + bh * f + bh * y_frac


# ------------------------------------------------------------------------------------------------------------
# Item 3: vertical band
# ------------------------------------------------------------------------------------------------------------
class VerticalBand:
    """Soft dead-zone with hysteresis on the vertical error: e' = sign(e) * max(0, |e| - delta)."""
    __slots__ = ('delta', 'engaged', 'inside', 'inside_ema')

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.delta = -1.0           # < 0 = not seeded
        self.engaged = False
        self.inside = False
        self.inside_ema = 0.0

    def apply(self, e: float, sigma_y: float, box_h: float, moving: bool, dt: float) -> float:
        if not _fin(e):
            return e
        cap = max(BAND_MIN_PX, BAND_MAX_BOX_FRAC * box_h) if _fin(box_h) and box_h > 0.0 else 1e9
        d_hi = _clamp(BAND_K_HI * sigma_y, BAND_MIN_PX, cap)
        d_lo = _clamp(BAND_K_LO * sigma_y, BAND_MIN_PX, d_hi)
        ae = abs(e)
        # Schmitt: leave the hold state above d_hi, return to it below d_lo
        if self.engaged:
            if ae < d_lo:
                self.engaged = False
        elif ae > d_hi:
            self.engaged = True
        # real motion (the aim point is no longer "still") closes the band at once
        want = 0.0 if moving else (d_lo if self.engaged else d_hi)
        if self.delta < 0.0 or not (_fin(dt) and 0.0 < dt < MAX_DT_S):
            self.delta = want
        else:
            self.delta += _alpha(dt, BAND_TAU_S) * (want - self.delta)
        out = math.copysign(max(0.0, ae - self.delta), e)
        self.inside = out == 0.0
        if _fin(dt) and dt > 0.0:
            self.inside_ema += _alpha(dt, 1.0) * ((1.0 if self.inside else 0.0) - self.inside_ema)
        return out


# ------------------------------------------------------------------------------------------------------------
# Item 2: vertical lead
# ------------------------------------------------------------------------------------------------------------
def velocity_se(history, sigma: float, lsq: bool) -> float:
    """Standard error (px/s) of the predictor's velocity estimate for position noise ``sigma`` (px)."""
    n = len(history)
    if n < 2 or not (_fin(sigma) and sigma > 0.0):
        return 0.0
    ts = [h[2] for h in history]
    if lsq:
        tm = sum(ts) / n
        ss = sum((t - tm) ** 2 for t in ts)
        return sigma / math.sqrt(ss) if ss > 0.0 else 0.0
    span = ts[-1] - ts[0]
    return SQRT2 * sigma / span if span > 0.0 else 0.0


def shrink_factor(lead: float, horizon_s: float, se: float) -> float:
    """Positive-part James-Stein factor ``max(0, 1 - se^2 / v^2)`` for a lead of ``lead`` px over ``horizon_s``."""
    if not (_fin(lead) and _fin(horizon_s) and horizon_s > 0.0 and se > 0.0):
        return 1.0
    v = abs(lead) / horizon_s
    if v <= 0.0:
        return 0.0
    return _clamp(1.0 - (se * se) / (v * v), 0.0, 1.0)


class VerticalKalman:
    """Constant-acceleration Kalman filter on one axis; process noise scaled by the normalised innovation."""
    __slots__ = ('init', 'p', 'v', 'a', 'P', 'lam', 't', 'nis')

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.init = False
        self.p = self.v = self.a = 0.0
        self.P = [[0.0] * 3 for _ in range(3)]
        self.lam = 1.0
        self.t = 0.0
        self.nis = 0.0

    def _seed(self, z: float, r: float, t: float) -> None:
        self.init = True
        self.p, self.v, self.a = z, 0.0, 0.0
        self.P = [[r, 0.0, 0.0], [0.0, 200.0 ** 2, 0.0], [0.0, 0.0, 2000.0 ** 2]]
        self.lam = 1.0
        self.t = t

    def update(self, z: float, sigma: float, t: float) -> None:
        if not (_fin(z) and _fin(t)):
            return
        r = max(0.25, sigma * sigma)
        dt = t - self.t
        if not self.init or not (0.0 < dt < VK_RESET_GAP_S):
            if self.init and dt <= 0.0:
                return                                   # same/older stamp: nothing to integrate
            self._seed(z, r, t)
            return
        d2, d3, d4, d5 = dt * dt, dt ** 3, dt ** 4, dt ** 5
        q = VK_Q0 * self.lam
        Q = ((q * d5 / 20.0, q * d4 / 8.0, q * d3 / 6.0),
             (q * d4 / 8.0, q * d3 / 3.0, q * d2 / 2.0),
             (q * d3 / 6.0, q * d2 / 2.0, q * dt))
        F = ((1.0, dt, d2 / 2.0), (0.0, 1.0, dt), (0.0, 0.0, 1.0))
        # predict
        p0 = self.p + self.v * dt + 0.5 * self.a * d2
        v0 = self.v + self.a * dt
        a0 = self.a
        P = self.P
        FP = [[sum(F[i][k] * P[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        Pp = [[sum(FP[i][k] * F[j][k] for k in range(3)) + Q[i][j] for j in range(3)] for i in range(3)]
        # update
        nu = z - p0
        S = Pp[0][0] + r
        K = [Pp[i][0] / S for i in range(3)]
        self.nis = nu * nu / S
        self.p = p0 + K[0] * nu
        self.v = v0 + K[1] * nu
        self.a = a0 + K[2] * nu
        self.P = [[Pp[i][j] - K[i] * Pp[0][j] for j in range(3)] for i in range(3)]
        if self.nis > VK_NIS_THRESHOLD:
            self.lam = min(VK_LAMBDA_MAX, self.lam * 1.6)
        else:
            self.lam = max(1.0, self.lam * 0.97)
        self.t = t

    def predict(self, horizon_s: float) -> Tuple[float, float]:
        """(filtered position, lead in px over ``horizon_s``), noise-gated: velocity and acceleration only count
        beyond their own standard error."""
        if not self.init or not (_fin(horizon_s) and horizon_s > 0.0):
            return self.p, 0.0
        pvv = max(self.P[1][1], 0.0)
        paa = max(self.P[2][2], 0.0)
        v = self.v
        if v != 0.0:
            v *= _clamp(1.0 - pvv / (v * v), 0.0, 1.0)
        a = self.a if self.a * self.a > 4.0 * paa else 0.0
        lead_v = v * horizon_s
        lead_a = 0.5 * a * horizon_s * horizon_s
        limit = VK_ACCEL_FRACTION * abs(lead_v)
        if abs(lead_a) > limit:
            lead_a = math.copysign(limit, lead_a)
        return self.p, lead_v + lead_a


# ------------------------------------------------------------------------------------------------------------
# Item 5: overshoot guard
# ------------------------------------------------------------------------------------------------------------
def kp_bound(delay_frames: float) -> float:
    """Largest P gain with margin for a loop whose feedback is ``delay_frames`` samples late: ``2 sin(pi/(4d+2))``
    is the *stability limit* of ``x[k+1] = x[k] + Kp * e[k-d]`` (it diverges above it); ``KP_MARGIN`` keeps the
    gain below that.  This is a stability guard, not an overshoot remover: ringing below the limit is removed by
    the in-flight compensation, which shrinks the delay the bound sees."""
    d = max(0.0, delay_frames) if _fin(delay_frames) else 0.0
    return KP_MARGIN * 2.0 * math.sin(math.pi / (4.0 * d + 2.0))


class StopCollapse:
    """Fast-attack / slow-release factor on the Aim Lead: collapses it when the newest step shows the target
    decelerating beyond what detector noise explains."""
    __slots__ = ('c',)

    def __init__(self) -> None:
        self.c = 1.0

    def reset(self) -> None:
        self.c = 1.0

    def factor(self, lead_x: float, lead_y: float, horizon_s: float, step_vx: float, step_vy: float,
               se_step: float, dt: float) -> float:
        if not (_fin(horizon_s) and horizon_s > 0.0):
            return 1.0
        sw = math.hypot(lead_x, lead_y) / horizon_s              # speed implied by the lead
        target = 1.0
        if sw > 0.0 and sw >= 3.0 * se_step and se_step > 0.0:
            proj = (step_vx * lead_x + step_vy * lead_y) / (sw * horizon_s)   # newest-step speed along the lead
            if proj < sw - STOP_SE_K * se_step:
                target = _clamp((proj + STOP_SE_K * se_step) / sw, 0.0, 1.0)
        if target < self.c:
            self.c = target
        else:
            self.c += _alpha(dt, STOP_TAU_S) * (target - self.c)
        return self.c


class Guard:
    """Move ring, overshoot detector, brake, derivative low-pass, anti-windup bookkeeping."""
    __slots__ = ('moves', 'brake_t0', 'prev_ex', 'prev_ey', 'prev_valid', 'tdx', 'tdy', 'events',
                 'last_peak', 'pk_until', 'pk', 'pk_axis', 'dfx', 'dfy', 'comp_x', 'comp_y', 'kp_eff')

    def __init__(self) -> None:
        self.moves: Deque[Tuple[float, float, float]] = deque(maxlen=32)
        self.events = 0
        self.last_peak = 0.0
        self.comp_x = self.comp_y = 0.0
        self.kp_eff = 0.0
        self.reset()

    def reset(self) -> None:
        """Per-lock state; the move ring is physical (the camera is still moving) and is kept."""
        self.brake_t0 = -1e9
        self.prev_ex = self.prev_ey = 0.0
        self.prev_valid = False
        self.tdx = self.tdy = 0.0
        self.pk_until = 0.0
        self.pk = 0.0
        self.pk_axis = 0
        self.dfx = self.dfy = 0.0

    # --- in-flight compensation -------------------------------------------------------------------------
    def record_move(self, t_pc: float, dx: float, dy: float) -> None:
        if dx == 0 and dy == 0:
            return
        self.moves.append((t_pc, float(dx), float(dy)))
        while self.moves and t_pc - self.moves[0][0] > MOVE_KEEP_S:
            self.moves.popleft()

    def inflight(self, cutoff_pc: float) -> Tuple[float, float]:
        """Sum of the moves sent after ``cutoff_pc``: the frame being aimed at cannot contain them yet."""
        sx = sy = 0.0
        for t, dx, dy in reversed(self.moves):
            if t <= cutoff_pc:
                break
            sx += dx
            sy += dy
        return sx, sy

    # --- brake -------------------------------------------------------------------------------------------
    def brake(self, now_pc: float) -> float:
        dt = now_pc - self.brake_t0
        if dt < 0.0 or dt > BRAKE_SPAN_S:
            return 1.0
        return 1.0 - (1.0 - BRAKE_K0) * math.exp(-dt / BRAKE_TAU_S)

    # --- overshoot detector ------------------------------------------------------------------------------
    def _recent_cmd(self, now_pc: float, axis: int, sign: float) -> float:
        s = 0.0
        for t, dx, dy in reversed(self.moves):
            if now_pc - t > OVERSHOOT_RUN_S:
                break
            s += (dx if axis == 0 else dy) * sign
        return s

    def detect(self, ex: float, ey: float, now_pc: float, sig_x: float, sig_y: float) -> bool:
        """Feed this frame's measured error. True when an error that our own moves drove through zero is seen."""
        event = False
        if self.prev_valid:
            for axis, e, pe, sig, td in ((0, ex, self.prev_ex, sig_x, self.tdx), (1, ey, self.prev_ey, sig_y, self.tdy)):
                eps = max(OVERSHOOT_MIN_PX, 2.0 * sig)
                if pe * e < 0.0 and abs(pe) > 0.0 and abs(e) >= eps:
                    de = e - pe
                    cmd = self._recent_cmd(now_pc, axis, math.copysign(1.0, pe))
                    if cmd >= 0.5 * abs(pe) and abs(td) < 0.5 * abs(de):
                        event = True
                        self.pk_until = now_pc + PEAK_WINDOW_S
                        self.pk_axis = axis
                        self.pk = abs(e)
        # track the peak after an event
        if now_pc <= self.pk_until:
            self.pk = max(self.pk, abs(ex) if self.pk_axis == 0 else abs(ey))
            self.last_peak = self.pk
        self.prev_ex, self.prev_ey, self.prev_valid = ex, ey, True
        if event:
            self.events += 1
            self.brake_t0 = now_pc
        return event


# ------------------------------------------------------------------------------------------------------------
# Diagnostics
# ------------------------------------------------------------------------------------------------------------
class Diag:
    __slots__ = ('x2', 'y2', 'n', 'pub_t')

    def __init__(self) -> None:
        self.x2 = self.y2 = 0.0
        self.n = 0
        self.pub_t = 0.0

    def update(self, ex: float, ey: float, dt: float) -> None:
        if not (_fin(ex) and _fin(ey)):
            return
        a = _alpha(dt, 1.0) if (_fin(dt) and 0.0 < dt < MAX_DT_S) else 1.0 / (self.n + 1.0)
        if self.n == 0:
            self.x2, self.y2 = ex * ex, ey * ey
        else:
            self.x2 += a * (ex * ex - self.x2)
            self.y2 += a * (ey * ey - self.y2)
        self.n += 1


STATS_MAX_AGE_S = 3.0               # telemetry older than this is not shown (it is only produced while aiming)


def fresh_stats(config: Any, now: Optional[float] = None) -> dict:
    """The published telemetry while it is recent, else ``{}`` (``aim_refine_stats_t`` is a ``perf_counter`` stamp)."""
    stats = getattr(config, 'aim_refine_stats', None)
    t0 = getattr(config, 'aim_refine_stats_t', 0.0)
    if not isinstance(stats, dict) or not stats or not _fin(t0) or t0 <= 0.0:
        return {}
    now = time.perf_counter() if now is None else now
    return stats if 0.0 <= now - t0 <= STATS_MAX_AGE_S else {}


def stats_text(stats: Any) -> str:
    """One readable line for the Qt Aim page and the Web Control Aim tab ('' when there is nothing to show)."""
    if not isinstance(stats, dict) or not stats:
        return ''

    def num(key: str, default: float = 0.0) -> float:
        v = stats.get(key, default)
        return float(v) if _fin(v) else default

    over = int(num('overshoots'))
    over_txt = f"{over}" + (f" (last {num('last_overshoot_px'):.0f} px)" if over and num('last_overshoot_px') > 0.0 else "")
    return (f"Error RMS X/Y {num('rms_x_px'):.1f} / {num('rms_y_px'):.1f} px  \u00b7  "
            f"Noise X/Y {num('noise_x_px'):.1f} / {num('noise_y_px'):.1f} px  \u00b7  "
            f"Overshoots {over_txt}  \u00b7  In dead-zone {num('band_inside_pct'):.0f} %  \u00b7  "
            f"In flight {num('inflight_comp_px'):.0f} px  \u00b7  P gain {num('kp_effective'):.2f}")


# ------------------------------------------------------------------------------------------------------------
# The per-lock state object (LoopState.am)
# ------------------------------------------------------------------------------------------------------------
class AimRefineState:
    """Everything the five items keep between frames. ``p`` is re-read each frame by ``activate()``."""

    def __init__(self) -> None:
        self.p: Params = Params(object())
        self.noise = AimNoise()
        self.euro = OneEuro()
        self.pt = PointState()
        self.band = VerticalBand()
        self.vkf = VerticalKalman()
        self.stop = StopCollapse()
        self.guard = Guard()
        self.diag = Diag()
        self.last_t = 0.0           # last process_aiming time (current_time domain)
        self.last_lead_t = 0.0
        self.frame_dt = 0.0
        self._tx = self._ty = 0.0   # previous world-frame target position (overshoot detector)
        self._tvalid = False

    # --- lifecycle ---------------------------------------------------------------------------------------
    def reset(self) -> None:
        """Target lost: drop every per-lock estimate (the move ring survives)."""
        self.noise.reset()
        self.euro.reset()
        self.pt.reset()
        self.band.reset()
        self.vkf.reset()
        self.stop.reset()
        self.guard.reset()
        self.last_t = 0.0
        self.last_lead_t = 0.0
        self.frame_dt = 0.0
        self._tvalid = False

    def on_new_lock(self, sigma_hint: float) -> None:
        self.noise.reset(sigma_hint)
        self.euro.reset()
        self.pt.reset()
        self.band.reset()
        self.vkf.reset()
        self.stop.reset()
        self.guard.reset()
        self.last_lead_t = 0.0
        self._tvalid = False

    def begin_frame(self, current_time: float) -> float:
        dt = current_time - self.last_t if self.last_t > 0.0 else 0.0
        self.last_t = current_time
        self.frame_dt = dt if (_fin(dt) and 0.0 < dt < MAX_DT_S) else 0.0
        return self.frame_dt

    # --- items 4 and 1 -----------------------------------------------------------------------------------
    def point(self, box, aim_part: str, head_ratio: float, config: Any, conf: float, current_time: float,
              new_lock: bool) -> Optional[Tuple[float, float]]:
        if not self.p.point:
            return None
        return refine_point(self.pt, box, aim_part, head_ratio, config, conf, current_time, self.frame_dt, new_lock)

    def stabilise(self, x: float, y: float) -> Tuple[float, float]:
        p = self.p
        if p.stab == 'off' and p.vlead == 'off' and not p.band and not p.guard:
            return x, y
        self.noise.update(x, y, self.frame_dt)
        if p.stab == 'gate':
            g = self.noise.gate
            return (g.x, g.y) if g.initialised else (x, y)
        if p.stab == 'one_euro':
            return self.euro.update(x, y, self.frame_dt, self.noise.sx, self.noise.sy)
        return x, y

    def observe_target(self, x: float, y: float) -> None:
        """World-frame target position per aim frame: lets the overshoot detector tell target motion from our own."""
        g = self.guard
        if self._tvalid:
            g.tdx, g.tdy = x - self._tx, y - self._ty
        else:
            g.tdx = g.tdy = 0.0
        self._tx, self._ty, self._tvalid = x, y, True

    # --- items 2 and 5.5 ---------------------------------------------------------------------------------
    def reset_lead(self) -> None:
        self.vkf.reset()
        self.stop.reset()

    def lead(self, in_x: float, in_y: float, out_x: float, out_y: float, horizon_s: float, predictor: Any,
             current_time: float, now_t: float) -> Tuple[float, float]:
        """Refine the predictor's lead (``out - in``). Returns the new predicted point."""
        p = self.p
        lx, ly = out_x - in_x, out_y - in_y
        c = 1.0
        hist = getattr(predictor, '_history', None)
        dt_l = current_time - self.last_lead_t if self.last_lead_t > 0.0 else 0.0
        self.last_lead_t = current_time
        dt_l = dt_l if (_fin(dt_l) and 0.0 < dt_l < MAX_DT_S) else 0.0
        if p.guard and hist is not None and len(hist) >= 3 and horizon_s > 0.0 and (lx or ly):
            xa, ya, ta = hist[-2]
            xb, yb, tb = hist[-1]
            dts = tb - ta
            if dts > 1e-4:
                se = SQRT2 * max(self.noise.sx, self.noise.sy) / dts
                c = self.stop.factor(lx, ly, horizon_s, (xb - xa) / dts, (yb - ya) / dts, se, dt_l)
                lx *= c
                ly *= c
        if p.vlead == 'shrink' and hist is not None and len(hist) >= 2 and horizon_s > 0.0:
            se = SHRINK_K * velocity_se(hist, self.noise.sy, bool(getattr(predictor, 'lsq_fit', False)))
            ly *= shrink_factor(ly, horizon_s, se)
        elif p.vlead == 'kalman' and horizon_s > 0.0:
            self.vkf.update(in_y, self.noise.sy, now_t)
            if self.vkf.init:
                y_f, lead_y = self.vkf.predict(horizon_s)
                return in_x + lx, y_f + lead_y * c
        return in_x + lx, in_y + ly

    # --- items 5 and 3: the PID step ---------------------------------------------------------------------
    def pid_step(self, config: Any, state: Any, pid_x: Any, pid_y: Any, ex: float, ey: float,
                 pid_now: Optional[float], box_h: float, new_lock: bool,
                 pc: Optional[float] = None) -> Tuple[float, float]:
        p = self.p
        g = self.guard
        pc = time.perf_counter() if pc is None else pc      # injectable for tests
        ex_raw, ey_raw = ex, ey
        cap_t = float(getattr(state, 'frame_capture_t', 0.0) or 0.0)
        age = pc - cap_t if cap_t > 0.0 else -1.0
        have_age = 0.0 <= age <= MAX_AGE_S
        period = _clamp(float(getattr(state, 'last_aim_dt', 0.0) or (1.0 / 60.0)), 1.0 / 240.0, 0.25)

        g.comp_x = g.comp_y = 0.0
        if p.guard and have_age and p.comp > 0.0:
            sx, sy = g.inflight(cap_t - p.latency_s)
            g.comp_x, g.comp_y = p.comp * sx, p.comp * sy
            ex -= g.comp_x
            ey -= g.comp_y

        if p.guard and g.detect(ex_raw, ey_raw, pc, self.noise.sx, self.noise.sy):
            pid_x.integral = 0.0
            pid_y.integral = 0.0

        ey_in = ey
        if p.band:
            ey_in = self.band.apply(ey, self.noise.sy, box_h, self.noise.moving, self.frame_dt)

        kx0, ky0 = pid_x.Kp, pid_y.Kp
        if p.guard and have_age:
            d_res = ((age + p.latency_s) / period) * (1.0 - p.comp)
            bound = kp_bound(d_res)
            pid_x.Kp, pid_y.Kp = min(kx0, bound), min(ky0, bound)
            g.kp_eff = min(kx0, bound)
        else:
            g.kp_eff = kx0

        iy0 = pid_y.integral
        try:
            if p.guard:
                if new_lock:
                    pid_x.previous_error, pid_y.previous_error = ex, ey_in          # derivative anti-kick
                    g.dfx = g.dfy = 0.0
                prev_x, prev_y = pid_x.previous_error, pid_y.previous_error
            dx = pid_x.update(ex, pid_now)
            dy = pid_y.update(ey_in, pid_now)
        finally:
            pid_x.Kp, pid_y.Kp = kx0, ky0

        if p.guard:
            a = _alpha(self.frame_dt, D_TAU_S) if self.frame_dt > 0.0 else 1.0
            d_rx, d_ry = ex - prev_x, ey_in - prev_y
            g.dfx += a * (d_rx - g.dfx)
            g.dfy += a * (d_ry - g.dfy)
            dx += pid_x.Kd * (g.dfx - d_rx)
            dy += pid_y.Kd * (g.dfy - d_ry)
            k = g.brake(pc)
            dx *= k
            dy *= k
        if p.band and self.band.inside:
            pid_y.integral = iy0                     # conditional integration: nothing accumulates inside the band
            state.aim_carry_y = 0.0                  # and the sub-pixel carry may not leak a move out of it
        if p.diag:
            self.diag.update(ex_raw, ey_raw, self.frame_dt)
        return dx, dy

    def after_move(self, config: Any, pid_x: Any, pid_y: Any, move_x: int, move_y: int, pre_x: int, pre_y: int,
                   pc: Optional[float] = None) -> None:
        """After the move was sent: remember it (in-flight ring) and unwind the integral for a clipped move."""
        p = self.p
        pc = time.perf_counter() if pc is None else pc
        if p.guard:
            self.guard.record_move(pc, move_x, move_y)
            for pid, pre, post in ((pid_x, pre_x, move_x), (pid_y, pre_y, move_y)):
                excess = pre - post
                if excess and pid.Ki > 1e-9:
                    pid.integral -= WINDUP_BETA * excess / pid.Ki
                    pid.integral = max(-1000.0, min(1000.0, pid.integral))
        if p.diag:
            self.publish(config, pc)

    # --- diagnostics -------------------------------------------------------------------------------------
    def publish(self, config: Any, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        d = self.diag
        if now - d.pub_t < 0.5:
            return
        d.pub_t = now
        g = self.guard
        try:
            config.aim_refine_stats = {
                'rms_x_px': round(math.sqrt(max(d.x2, 0.0)), 2),
                'rms_y_px': round(math.sqrt(max(d.y2, 0.0)), 2),
                'noise_x_px': round(self.noise.sx, 2),
                'noise_y_px': round(self.noise.sy, 2),
                'overshoots': int(g.events),
                'last_overshoot_px': round(g.last_peak, 1),
                'band_inside_pct': round(100.0 * self.band.inside_ema, 1),
                'inflight_comp_px': round(math.hypot(g.comp_x, g.comp_y), 1),
                'kp_effective': round(g.kp_eff, 3),
                'brake': round(g.brake(now), 2),
                'lead_collapse': round(self.stop.c, 2),
            }
            config.aim_refine_stats_t = now
        except AttributeError:
            pass
