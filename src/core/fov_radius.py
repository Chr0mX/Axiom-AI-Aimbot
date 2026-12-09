"""Smart Radius Control for the Adaptive / Dynamic FOV (opt-in: ``fov_smart_radius``).

Pure Python (no Qt / numpy / win32).  ``compute_effective_fov()`` (``ai_loop_utils``) calls
:func:`smart_scale` instead of the legacy ``_fov_tightness`` + ``slew`` pair while the switch is on;
off, none of this runs and the legacy code path is untouched.

Layers
------
* Two *policies* decide what radius the tracking situation justifies (``tight`` 0..1, 1 = smallest):

  - **Adaptive** is distance based: the target's distance from the crosshair as a fraction of the
    *configured* FOV half-extent, mapped through separate shrink / expand thresholds, combined with
    the smoothed confidence / stability / hit signals.  No motion terms.
  - **Dynamic** is motion based: outward radial velocity (inward motion never widens the FOV),
    tangential speed at a reduced weight, direction changes, time-to-boundary and prediction
    uncertainty.  Boundary distance only enters as a hard limit with *Dynamic Safeguards*.

* One shared :class:`RadiusStabilizer` turns the policy output into a radius: invalid-input guard,
  target-switch rebase, independent shrink / expand smoothing, hysteresis with reversal inhibit,
  confidence- and urgency-scaled rate limits, min / max / box / keep-inside bounds and a grace period
  while the lock is briefly lost.

Geometry is *physical*, not self-referential: distances are measured against the configured (full)
FOV, never against the radius being controlled, so shrinking cannot by itself push the target "toward
the edge" and ask for expansion again.  The Follow layer (``anchor_fov``) only moves the centre and
consumes the radius computed here; it never touches this state.

Everything is driven by elapsed time (``now``/``dt`` in seconds), so behaviour is the same at any
inference FPS; non-finite / negative / stale ``dt`` counts as "no time passed".
"""
from __future__ import annotations

import math
from typing import Optional

from .anchor_prediction import anchor_active
from .target_tracking import TrackState, clamp, clamp01, edge_ratio, persistence_s

MAX_DT_S = 1.0                  # a longer gap between calls is a stale clock, not elapsed time

# Hysteresis / stabiliser constants (fractions of the usable scale span unless noted).
_DB_SHRINK = 0.04               # the filtered target must be this far below the radius to start shrinking
_DB_EXPAND = 0.02               # ... or this far above it to start expanding (expansion is the safe direction)
_RELEASE = 0.25                 # a started move ends when within this fraction of its engage band
_REVERSE_HOLD_S = 0.15          # shrink <-> expand reversals closer together than this are held back
_SWITCH_BLEND_S = 0.25          # a new lock (or mode) blends its target in over this long
_EXPAND_TAU_RATIO = 0.25        # expansion smoothing is this much faster than shrink smoothing
_URGENT = 0.5                   # urgency above this overrides the reversal inhibit
_BOX_TAU_S = 0.25               # smoothing of the target box size
_BOX_MARGIN = 1.25              # the radius never gets tighter than the box extent times this
_INSIDE_MARGIN = 0.12           # ... nor than (target distance + this), in configured-FOV half-extents
_FLOOR_RISE_RATIO = 0.25        # a raised floor is reached this much faster than the normal recovery
_STALE_S = 0.5                  # no detection for this long = treat the tracker data as missing

# Dynamic policy.
_RATE_EPS = 0.05                # outward speeds below this (half-extents/s) mean "not approaching"
_RATE_MAX = 20.0                # larger rates are measurement spikes, not motion
_PROBE_H_S = 0.05               # finite-difference step for the radial rate
_TANGENT_WEIGHT = 0.25          # tangential speed counts this much toward the motion quality
_DYN_SETTLE_S = 0.5             # velocity EMAs start at 0: a young lock is uncertain until this old
_VIEW_FRESH_S = 0.25            # an Anchor Prediction view older than this is ignored
_UNC_PENALTY = 0.5              # tightness is scaled by 1 - this * uncertainty

_HOLD, _SHRINK, _EXPAND = 0, -1, 1
_PHASE_NAMES = {_HOLD: 'hold', _SHRINK: 'shrink', _EXPAND: 'expand'}


def slew(scale: float, target: float, down_s: float, up_s: float, span: float, dt: float) -> float:
    """Move ``scale`` toward ``target`` no faster than the configured times.

    ``down_s``/``up_s`` are the seconds a full ``span`` of travel takes when shrinking/growing
    (<= 0 means instant).  Rate-limiting on elapsed time keeps the FOV from jumping or oscillating
    whatever the inference FPS.
    """
    if not math.isfinite(dt) or dt < 0.0 or dt > MAX_DT_S:
        dt = 0.0
    if target < scale:
        if down_s <= 0.0:
            return target
        return max(target, scale - span / down_s * dt)
    if up_s <= 0.0:
        return target
    return min(target, scale + span / up_s * dt)


def _finite(x, default: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def smart_active(config) -> bool:
    """True while Smart Radius Control applies: switch on, FOV shrinking on, mode Adaptive/Dynamic."""
    return (bool(getattr(config, 'fov_smart_radius', False))
            and bool(getattr(config, 'fov_reduce_on_target_enabled', False))
            and str(getattr(config, 'fov_shrink_mode', 'fixed')) in ('adaptive', 'dynamic'))


class RadiusParams:
    """Settings snapshot, refilled in place each frame (no allocation)."""

    __slots__ = ('min_scale', 'max_scale', 'span', 'shrink_s', 'recovery_s', 'smooth_s',
                 'shrink_edge', 'expand_edge', 'horizon_s', 'safeguards', 'full_w', 'full_h',
                 'elliptical', 'conf_floor', 'grace_s')

    def __init__(self) -> None:
        self.min_scale = 0.5
        self.max_scale = 1.0
        self.span = 0.5
        self.shrink_s = 1.0
        self.recovery_s = 0.4
        self.smooth_s = 0.15
        self.shrink_edge = 0.25
        self.expand_edge = 0.75
        self.horizon_s = 0.35
        self.safeguards = False
        self.full_w = 200.0
        self.full_h = 200.0
        self.elliptical = False
        self.conf_floor = 0.8
        self.grace_s = 0.25

    def load(self, config) -> None:
        pct = _finite(getattr(config, 'fov_min_size_pct', 100.0), 100.0)
        self.min_scale = max(0.01, min(1.0, pct / 100.0))
        mx = _finite(getattr(config, 'fov_max_size_pct', 100.0), 100.0)
        self.max_scale = max(self.min_scale, min(1.0, mx / 100.0))
        self.span = 1.0 - self.min_scale
        self.shrink_s = max(0.0, _finite(getattr(config, 'fov_min_size_duration', 0.0), 0.0))
        self.recovery_s = max(0.0, _finite(getattr(config, 'fov_recovery_duration_ms', 0), 0.0) / 1000.0)
        self.smooth_s = max(0.0, _finite(getattr(config, 'fov_radius_smoothing_ms', 150), 150.0) / 1000.0)
        se = clamp(_finite(getattr(config, 'fov_adaptive_shrink_pct', 25), 25.0) / 100.0, 0.0, 0.95)
        ee = clamp(_finite(getattr(config, 'fov_adaptive_expand_pct', 75), 75.0) / 100.0, 0.0, 1.5)
        self.shrink_edge = se
        self.expand_edge = max(ee, se + 0.05)
        self.horizon_s = clamp(_finite(getattr(config, 'fov_dynamic_horizon_ms', 350), 350.0) / 1000.0, 0.05, 3.0)
        self.safeguards = bool(getattr(config, 'fov_dynamic_safeguards', False))
        fw = max(1.0, _finite(getattr(config, 'fov_size', 0), 1.0))
        self.full_w = fw
        self.full_h = max(1.0, _finite(getattr(config, 'fov_height', fw), fw))
        self.elliptical = bool(getattr(config, 'fov_circle_filter_enabled', False))
        floor = _finite(getattr(config, 'tracking_confidence', 0.0), 0.0) or _finite(
            getattr(config, 'min_confidence', 0.8), 0.8)
        self.conf_floor = floor
        self.grace_s = persistence_s(config)


class RadiusDiag:
    """What the controller decided last frame (mutated in place; read by status / log)."""

    __slots__ = ('t', 'mode', 'scale', 'e_cfg', 'rate', 't_boundary', 'urgency', 'conf', 'unc',
                 'phase', 'floor', 'cap')

    def __init__(self) -> None:
        self.t = 0.0
        self.mode = ''
        self.scale = 1.0
        self.e_cfg = 0.0
        self.rate = 0.0
        self.t_boundary = math.inf
        self.urgency = 0.0
        self.conf = 0.0
        self.unc = 0.0
        self.phase = 'hold'
        self.floor = 0.0
        self.cap = 1.0

    def as_dict(self) -> dict:
        tb = self.t_boundary
        return {
            'mode': self.mode, 'radius': round(self.scale, 4), 'distance': round(self.e_cfg, 4),
            'radial_velocity': round(self.rate, 4),
            't_boundary': round(tb, 3) if math.isfinite(tb) else None,
            'urgency': round(self.urgency, 3), 'confidence': round(self.conf, 3),
            'uncertainty': round(self.unc, 3), 'state': self.phase,
            'floor': round(self.floor, 4), 'cap': round(self.cap, 4)}


def diag_dict(config, now: float, max_age_s: float = 1.0) -> Optional[dict]:
    """The published diagnostics as a plain dict, or None while the controller is off / stale."""
    d = getattr(config, 'fov_diag', None)
    if d is None or not (0.0 <= now - d.t <= max_age_s):
        return None
    return d.as_dict()


class RadiusStabilizer:
    """The shared stabilisation layer's state (one per ``LoopState``)."""

    def __init__(self) -> None:
        self.params = RadiusParams()
        self.diag = RadiusDiag()
        self._probe = [0.0, 0.0, 0.0, 0.0]
        self.reset()

    def reset(self) -> None:
        """Forget everything (feature off / mode changed to something else). ``fov_scale`` lives
        on LoopState and is deliberately not touched here."""
        self.active = False
        self.key = None             # (lock_id, mode) of the controlled target
        self.filt = 1.0             # smoothed target scale
        self.phase = _HOLD
        self.dir = _HOLD            # last direction actually moved
        self.dir_t = -1e9           # when it last moved
        self.rebase_t = 0.0
        self.rebase_scale = 1.0
        self.box_w = 0.0
        self.box_h = 0.0
        self.last_t = 0.0

    def release(self) -> None:
        """The lock was given up: the next lock starts a fresh controller state."""
        self.key = None
        self.phase = _HOLD
        self.dir = _HOLD
        self.dir_t = -1e9
        self.box_w = self.box_h = 0.0
        self.last_t = 0.0


# ── geometry ─────────────────────────────────────────────────────────────────

def _distance_and_rate(rs: RadiusStabilizer, tr, crosshair, p: RadiusParams, scale: float):
    """(e_cfg, rate): the target's distance from the crosshair as a fraction of the configured
    FOV half-extent, and its outward radial rate in half-extents per second (negative = inward).
    Without a crosshair (legacy callers) the tracker's own smoothed edge ratio, converted from the
    current radius to the configured one, is used and the rate is 0 (unknown)."""
    if crosshair is None or tr.last_center is None:
        return max(0.0, _finite(tr.edge_ratio, 0.0)) * scale, 0.0
    cx, cy = tr.last_center
    X, Y = crosshair
    pr = rs._probe
    pr[0] = pr[2] = cx
    pr[1] = pr[3] = cy
    e0 = edge_ratio(pr, X, Y, p.full_w, p.full_h, p.elliptical)
    if not math.isfinite(e0):
        return 0.0, 0.0
    vx, vy = _finite(tr.vx, 0.0), _finite(tr.vy, 0.0)
    pr[0] = pr[2] = cx + vx * _PROBE_H_S
    pr[1] = pr[3] = cy + vy * _PROBE_H_S
    e1 = edge_ratio(pr, X, Y, p.full_w, p.full_h, p.elliptical)
    rate = (e1 - e0) / _PROBE_H_S if math.isfinite(e1) else 0.0
    return e0, clamp(rate, -_RATE_MAX, _RATE_MAX)


def _dist_q(e: float, p: RadiusParams) -> float:
    """1 inside the shrink zone, 0 beyond the expand threshold, linear between."""
    return clamp01((p.expand_edge - e) / (p.expand_edge - p.shrink_edge))


# ── policies ─────────────────────────────────────────────────────────────────

def _adaptive_tight(e: float, scale: float, quality: float, conf_q: float, hit: float,
                    p: RadiusParams):
    """Distance policy -> (tight, urgency, reliability)."""
    tight = min(_dist_q(e, p), clamp01((quality - 0.5) / 0.4))
    # Close to the current boundary the expansion is made faster (position only, no velocity).
    urgency = clamp01((e / max(scale, 1e-3) - 0.8) / 0.2)
    return tight, urgency, 0.25 + 0.75 * (0.5 * conf_q + 0.5 * hit)


def _dynamic_tight(rs: RadiusStabilizer, tr, state, e: float, rate: float, scale: float,
                   now: float, conf_q: float, stab_q: float, hit: float, turn_e: float,
                   p: RadiusParams, diag: RadiusDiag):
    """Motion policy -> (tight, urgency, reliability)."""
    half_ref = max(p.full_w, p.full_h) * 0.5
    speed_n = math.hypot(_finite(tr.vx, 0.0), _finite(tr.vy, 0.0)) / half_ref
    out_n = max(0.0, rate)
    tang_n = max(0.0, speed_n - abs(rate))
    eff_speed = (out_n + _TANGENT_WEIGHT * tang_n) * half_ref          # px/s; inward motion adds 0
    motion_q = clamp01(1.0 - (eff_speed / p.full_w) / 1.5)
    turn_q = clamp01(1.0 - turn_e * 2.0)
    age_w = clamp01(tr.lock_age(now) / _DYN_SETTLE_S)                  # 0 = brand new velocity estimate
    if p.safeguards:
        motion_q = 0.5 + age_w * (motion_q - 0.5)
        turn_q = 0.5 + age_w * (turn_q - 0.5)
    quality = 0.30 * motion_q + 0.25 * turn_q + 0.15 * conf_q + 0.15 * hit + 0.15 * stab_q
    tight = clamp01((quality - 0.5) / 0.4)

    # Prediction uncertainty: the Anchor Prediction view when it exists, else a proxy from the
    # tracker's own stability / direction-change signals; a young lock is uncertain by definition.
    view = state.anchor_view
    if view.valid and 0.0 <= now - view.t <= _VIEW_FRESH_S:
        unc = 1.0 - clamp01(view.confidence)
    else:
        unc = 1.0 - clamp01(0.5 * stab_q + 0.5 * turn_q)
    unc = max(unc, 1.0 - age_w)
    tight *= 1.0 - _UNC_PENALTY * unc

    # Time to boundary.  Only the existing prediction view may add (confident, outward) acceleration.
    rate_eff = rate
    if rate > _RATE_EPS and view.valid and view.confidence >= 0.5 and 0.0 <= now - view.t <= _VIEW_FRESH_S:
        rate_eff += max(0.0, _finite(view.speed_pred, 0.0) - _finite(view.speed_now, 0.0)) / half_ref
    margin = scale - e
    if rate_eff > _RATE_EPS:
        t_b = max(0.0, margin) / rate_eff
        urgency = clamp01(1.0 - t_b / (p.horizon_s * (1.0 + unc)))
    else:
        t_b = math.inf
        urgency = 0.0
    tight = min(tight, 1.0 - urgency)
    if p.safeguards:                                    # boundary proximity is a hard limit
        tight = min(tight, _dist_q(e, p))
    diag.rate = rate_eff
    diag.t_boundary = t_b
    diag.unc = unc
    return tight, urgency, 0.25 + 0.75 * (0.5 * conf_q + 0.5 * hit)


# ── stabiliser ───────────────────────────────────────────────────────────────

def _rebase(rs: RadiusStabilizer, scale: float, now: float, key) -> None:
    rs.key = key
    rs.filt = scale
    rs.rebase_t = now
    rs.rebase_scale = scale
    rs.phase = _HOLD
    rs.box_w = rs.box_h = 0.0


def _alpha(dt: float, tau: float) -> float:
    if tau <= 0.0:
        return 1.0
    if not (dt > 0.0):
        return 0.0
    return 1.0 - math.exp(-min(dt, MAX_DT_S) / tau)


def smart_scale(config, state, mode: str, now: float, dt: float, crosshair, scale: float) -> float:
    """New FOV scale for this frame (a lock is held).  ``dt`` is the already-sanitised elapsed time."""
    rs = state.fov_rs
    p = rs.params
    p.load(config)
    tr = state.tracker
    d = rs.diag
    rs.active = True
    if not math.isfinite(scale):
        scale = 1.0
    hi = p.max_scale
    lo = p.min_scale
    span_u = max(hi - lo, 1e-3)

    key = (tr.lock_id, mode)
    if rs.key != key:                       # new target or mode: no jump, blend the new target in
        _rebase(rs, scale, now, key)

    d.t = now
    d.mode = mode
    d.cap = hi

    # Missing / stale detections while the lock is held: hold the radius for the grace period
    # (the tracker's decaying signals must not flare it open), then expand toward the cap.
    seen_gap = now - tr.last_seen_t if tr.last_seen_t > 0.0 else 0.0
    missing = tr.state is TrackState.TEMPORARILY_LOST or seen_gap > _STALE_S
    e = rate = 0.0
    urgency = 0.0
    rel = 1.0
    floor = lo
    if missing and tr.last_center is not None and seen_gap <= p.grace_s:
        d.phase = 'grace'
        d.urgency = 0.0
        d.floor = floor
        d.e_cfg = d.rate = 0.0
        d.t_boundary = math.inf
        rs.filt = scale
        rs.phase = _HOLD
        d.scale = scale
        return scale
    if missing:
        tight = 0.0
        d.t_boundary = math.inf
        d.unc = 1.0
        d.rate = 0.0
    else:
        conf_q = clamp01(0.5 + (tr.conf_ema - p.conf_floor) * 5.0)
        stab_q = clamp01((tr.stab_ema - 0.3) / 0.5)
        hit = tr.hit_ema
        e, rate = _distance_and_rate(rs, tr, crosshair, p, scale)
        d.conf = tr.conf_ema
        d.e_cfg = e
        turn_e = tr.turn_ema
        if anchor_active(config):
            # Anchor Prediction's smoothed corrections (core/anchor_prediction.FovAdjuster), exactly
            # as the legacy _fov_tightness feeds them: edge nudge (units of the current radius)
            # for both modes, direction-change nudge for Dynamic.
            adj = state.anchor_fov
            adj.update(state.anchor_view, tr.edge_ratio, tr.speed_ema, tr.turn_ema, p.full_w,
                       float(getattr(config, 'anchor_fov_influence_adaptive', 0.5)),
                       float(getattr(config, 'anchor_fov_influence_dynamic', 0.5)), now)
            e = max(0.0, e + adj.edge_adj * scale)
            if mode == 'dynamic':
                turn_e += adj.turn_adj
        if mode == 'dynamic':
            tight, urgency, rel = _dynamic_tight(rs, tr, state, e, rate, scale, now,
                                                 conf_q, stab_q, hit, turn_e, p, d)
        else:
            quality = 0.4 * conf_q + 0.3 * stab_q + 0.3 * hit
            tight, urgency, rel = _adaptive_tight(e, scale, quality, conf_q, hit, p)
            d.rate = rate
            d.t_boundary = math.inf
            d.unc = 1.0 - rel
        # bounds that depend on the target
        lb = tr.last_box
        if lb is not None:
            bw, bh = abs(lb[2] - lb[0]), abs(lb[3] - lb[1])
            if rs.box_w <= 0.0 and rs.box_h <= 0.0:
                rs.box_w, rs.box_h = bw, bh
            else:
                a = _alpha(dt, _BOX_TAU_S)
                rs.box_w += (bw - rs.box_w) * a
                rs.box_h += (bh - rs.box_h) * a
            floor = max(floor, _BOX_MARGIN * max(rs.box_w / p.full_w, rs.box_h / p.full_h))
        floor = max(floor, e + _INSIDE_MARGIN)
    floor = min(floor, hi)
    d.floor = floor
    d.urgency = urgency

    # policy -> target scale, blended in after a switch
    raw = hi - (hi - lo) * clamp01(tight)
    raw = clamp(raw, floor, hi)
    blend = clamp01((now - rs.rebase_t) / _SWITCH_BLEND_S)
    raw = rs.rebase_scale + blend * (raw - rs.rebase_scale)

    # independent smoothing: shrink is lazy, expand is quick
    tau = p.smooth_s if raw < rs.filt else p.smooth_s * _EXPAND_TAU_RATIO
    rs.filt += (raw - rs.filt) * _alpha(dt, tau)

    # hysteresis phase machine with reversal inhibit
    diff = rs.filt - scale
    db_s, db_e = _DB_SHRINK * span_u, _DB_EXPAND * span_u
    ph = rs.phase
    if ph == _HOLD:
        new = _SHRINK if diff < -db_s else _EXPAND if diff > db_e else _HOLD
    elif ph == _SHRINK:
        new = _EXPAND if diff > db_e else _HOLD if diff > -db_s * _RELEASE else _SHRINK
    else:
        new = _SHRINK if diff < -db_s else _HOLD if diff < db_e * _RELEASE else _EXPAND
    if (new != _HOLD and rs.dir != _HOLD and new != rs.dir
            and now - rs.dir_t < _REVERSE_HOLD_S and urgency <= _URGENT):
        new = _HOLD                                     # an oscillating input must not flip the direction
    rs.phase = new
    if new != _HOLD:
        rs.dir = new
        rs.dir_t = now
    d.phase = _PHASE_NAMES[new]

    out = scale
    if new != _HOLD:
        shrink_s = p.shrink_s / max(0.25, rel) if p.shrink_s > 0.0 else 0.0   # poor confidence: slower
        expand_s = p.recovery_s / (1.0 + 3.0 * urgency) if p.recovery_s > 0.0 else 0.0
        out = slew(scale, rs.filt, shrink_s, expand_s, max(p.span, 1e-3), dt)
    # hard bounds (a raised floor is approached quickly, but never as a jump)
    if out > hi:
        out = hi
    if out < floor:
        rise_s = p.recovery_s * _FLOOR_RISE_RATIO if p.recovery_s > 0.0 else 0.0
        out = min(floor, slew(out, floor, 0.0, rise_s, max(p.span, 1e-3), dt))
    d.scale = out
    return out
