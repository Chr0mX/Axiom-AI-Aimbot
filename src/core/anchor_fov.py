"""Anchor FOV: a FOV whose centre follows an anchor point.

The existing FOV modes (Fixed / Adaptive / Dynamic) only ever change the FOV's
*size*; its centre is always the crosshair.  ``fov_shrink_mode == 'anchor'``
adds a fourth mode where this module controls both the FOV centre and its
radius.  It is pure Python (no numpy/Qt/win32), so it is testable anywhere.

Responsibilities are kept in separate, small pieces:

* mode selection          -- :func:`anchor_fov_active`, :func:`follow_active`
* centre (position)       -- ``core/fov_centre.py``: anchor source resolution
                             (:func:`resolve_detection_anchor`, :func:`resolve_tracker_anchor`,
                             :func:`resolve_manual_anchor`), :func:`anchor_point` and the shared
                             :class:`~core.fov_centre.FovCentreController` (input low-pass, exponential
                             follow, speed cap, lost phases -- frame-rate independent, no jumps; the
                             smoothing and speed cap are fixed values, only the follow speed is a
                             setting).  Re-exported here under their old names.
* radius                  -- independent of the position, and the only thing this module adds on top of
                             the centre controller (:class:`AnchorFovController` subclasses it).
                             ``afov_radius_mode``: ``distance`` (default) -- the radius follows the real
                             target's distance from the crosshair through a smoothstep
                             (:func:`distance_scale`), rate-limited by the shared FOV
                             shrink / recovery durations (:func:`move_towards`);
                             ``fixed`` -- the FOV Width / 2 with a fixed time constant.
                             Either way widened by ``afov_search_radius_pct`` while searching.  With the
                             follow layer the radius is the one ``compute_effective_fov()`` computed
                             (``ext_radius``) and is never recomputed here.
* visualisation           -- :func:`publish_anchor_fov` writes the controller's
                             real state to runtime-only config fields; the
                             overlays read those, never a simulation.

Everything runs inline on the inference thread: a handful of float operations
per frame, a single reused sample object, no locks, no I/O.
"""
from __future__ import annotations

import math
from typing import Optional

from .fov_centre import (  # noqa: F401  (re-exported: the centre code lives in fov_centre.py)
    LOST_DELAY_S, LOST_MODES, MAX_SPEED_PX_S, PH_FOLLOW, PH_GRACE, PH_HOLD, PH_RETURN, PH_SEARCH,
    LEAD_CAP_FRAC, PHASE_NAMES, POSITIONS, SMOOTHING, SOURCES, AnchorSample, FovCentreController, FovCentreParams,
    _finite, _MAX_DT_S, _MIN_IOU, _num, _priority_key, _SMOOTH_MAX_S, _SWITCH_ADVANTAGE, anchor_point,
    resolve_closest_anchor, resolve_detection_anchor, resolve_manual_anchor, resolve_tracker_anchor)
from .target_tracking import clamp

MIN_RADIUS_PX = 25.0         # hard floor of the FOV radius (FOV Width 50 px)
DEFAULT_RADIUS_PX = 100.0
_RADIUS_TAU_S = 0.20       # radius approaches its target with this time constant
SEARCH_RADIUS_PX = 300.0   # legacy search headroom, used only for a config that has no afov_search_radius_pct
DEFAULT_SEARCH_PCT = 150.0  # search radius as a % of the FOV's own radius (Search lost behaviour)
RADIUS_MODES = ('distance', 'fixed')
DISTANCE_DEADBAND = 0.02   # normalised crosshair distance must move this much before the radius responds
DEFAULT_SHRINK_START = 0.10
DEFAULT_EXPAND_END = 0.80
_MIN_SPAN = 0.05           # Full Expansion Distance must exceed Shrink Start by at least this


def anchor_fov_active(config) -> bool:
    """True when the Anchor FOV mode is selected (independent of the
    "Reduce FOV on Active Target" switch, which only drives the other modes)."""
    return str(getattr(config, 'fov_shrink_mode', '')) == 'anchor'


def follow_active(config) -> bool:
    """True when the follow layer is on: Adaptive/Dynamic keep computing the FOV *size*, and the
    Anchor FOV controller additionally moves the centre (``fov_follow_enabled``)."""
    if not bool(getattr(config, 'fov_follow_enabled', False)):
        return False
    from .fov_mode import ADAPTIVE, DYNAMIC, mode_from_config
    return mode_from_config(config) in (ADAPTIVE, DYNAMIC)


def fov_controller_active(config) -> bool:
    """The Anchor FOV controller owns the FOV centre: Anchor mode, or the follow layer."""
    return anchor_fov_active(config) or follow_active(config)


def fov_center(config) -> tuple:
    """(x, y) the FOV is centred on: the Anchor FOV controller's centre while
    it is in control and has published one, else the crosshair."""
    if fov_controller_active(config):
        x = getattr(config, 'fov_center_x', None)
        y = getattr(config, 'fov_center_y', None)
        if x is not None and y is not None:
            return float(x), float(y)
    return float(getattr(config, 'crosshairX', 0)), float(getattr(config, 'crosshairY', 0))


class AnchorFovParams(FovCentreParams):
    """Settings snapshot (centre settings from :class:`FovCentreParams` + the Anchor radius settings),
    refreshed in place each frame (no allocation)."""
    __slots__ = ('radius', 'min_radius', 'max_radius', 'aspect',
                 'radius_mode', 'shrink_start', 'expand_end', 'min_scale', 'shrink_s', 'recover_s',
                 'base_hw', 'base_hh')

    def __init__(self) -> None:
        super().__init__()
        self.radius = self.min_radius = self.max_radius = 0.0
        self.aspect = 1.0
        self.radius_mode = 'fixed'
        self.shrink_start, self.expand_end = DEFAULT_SHRINK_START, DEFAULT_EXPAND_END
        self.min_scale, self.shrink_s, self.recover_s = 1.0, 0.0, 0.0
        self.base_hw = self.base_hh = 1.0

    def load(self, c) -> None:
        super().load(c)
        # The FOV size is the one FOV Width every mode uses: radius = Width / 2 (the aspect still comes
        # from FOV Height / Width). The search radius is only headroom to grow into, so it can never
        # cut the base size.
        rmin = MIN_RADIUS_PX
        base = clamp(_num(c, 'fov_size', 2.0 * DEFAULT_RADIUS_PX) * 0.5, rmin, 4096.0)
        self.min_radius = rmin
        self.radius = base
        pct = getattr(c, 'afov_search_radius_pct', None)
        if pct is None:         # a config without the setting (stubs, old scripts) keeps the fixed headroom
            self.max_radius = clamp(SEARCH_RADIUS_PX, base, 4096.0)
        else:
            self.max_radius = clamp(base * clamp(_num(c, 'afov_search_radius_pct', DEFAULT_SEARCH_PCT), 100.0, 400.0) / 100.0,
                                    base, 4096.0)
        self.aspect = _aspect(c)
        # Radius control. A config without the field (stubs, old tests) keeps the original behaviour.
        rm = str(getattr(c, 'afov_radius_mode', 'fixed'))
        self.radius_mode = rm if rm in RADIUS_MODES else 'fixed'
        start = clamp(_num(c, 'afov_shrink_start', DEFAULT_SHRINK_START), 0.0, 4.0)
        end = clamp(_num(c, 'afov_expand_end', DEFAULT_EXPAND_END), start + _MIN_SPAN, 4.0 + _MIN_SPAN)
        self.shrink_start, self.expand_end = start, end
        # Distances are normalised by the *configured* FOV (never the shrunk one), so shrinking can't
        # raise the measured distance and re-expand the FOV.
        self.base_hw = max(1.0, _num(c, 'fov_size', 2.0 * DEFAULT_RADIUS_PX) * 0.5)
        self.base_hh = max(1.0, self.base_hw * self.aspect)
        min_pct = clamp(_num(c, 'fov_min_size_pct', 25.0), 1.0, 100.0) / 100.0
        self.min_scale = clamp(max(min_pct, rmin / base), 0.0, 1.0)      # never below the radius floor
        self.shrink_s = clamp(_num(c, 'fov_min_size_duration', 0.5), 0.0, 30.0)
        self.recover_s = clamp(_num(c, 'fov_recovery_duration_ms', 300.0), 0.0, 5000.0) / 1000.0


# ── radius controller (pure helpers) ─────────────────────────────────────────

def distance_scale(d: float, start: float, end: float, min_scale: float) -> float:
    """Radius scale (``min_scale`` .. 1) for a normalised crosshair distance ``d``:
    smoothstep from ``start`` (tightest) to ``end`` (full size)."""
    span = end - start
    u = 1.0 if span <= 0.0 else clamp((d - start) / span, 0.0, 1.0)
    return min_scale + (1.0 - min_scale) * (u * u * (3.0 - 2.0 * u))


def move_towards(current: float, target: float, step: float) -> float:
    """``current`` moved at most ``step`` (>= 0) toward ``target`` without overshooting."""
    if target > current:
        return min(current + step, target)
    return max(current - step, target)


# ── the controller ───────────────────────────────────────────────────────────

class AnchorFovController(FovCentreController):
    """The shared :class:`~core.fov_centre.FovCentreController` plus the Anchor radius: holds the FOV's
    actual radius and, in follow mode, takes the radius the shrink mode computed."""
    __slots__ = ('radius', 'scale', 'dist', 'widened')

    @staticmethod
    def _new_params() -> AnchorFovParams:
        return AnchorFovParams()

    def reset(self) -> None:
        super().reset()
        self.widened = False           # follow layer: Search has widened the radius beyond the shrink mode's
        self.radius = 0.0              # FOV half width
        self.scale = 1.0               # distance-adaptive radius scale (1 = configured size)
        self.dist = None               # normalised crosshair distance the radius currently responds to

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _radius_target(p: AnchorFovParams, base_r: float, searching: bool) -> float:
        """Independent of the position: the base radius, widened to the search radius while
        looking for a lost anchor."""
        return p.max_radius if searching else base_r

    def _step_distance_radius(self, p: AnchorFovParams, s: AnchorSample, base_r: float,
                              cross_x: float, cross_y: float, searching: bool, dt: float) -> None:
        """Crosshair-distance radius: far target -> full size, near target -> ``min_scale``.

        Position and radius are independent: the anchor moves the centre, this only looks at where
        the real target is relative to the real crosshair.  No target (lost) recovers to the full
        configured size; searching may grow past it (up to the search radius)."""
        max_scale = max(1.0, p.max_radius / base_r) if searching else 1.0
        if s.has_target:
            d = math.hypot((s.tx - cross_x) / p.base_hw, (s.ty - cross_y) / p.base_hh)
            if self.dist is None or abs(d - self.dist) >= DISTANCE_DEADBAND:    # jitter filter
                self.dist = d
            desired = distance_scale(self.dist, p.shrink_start, p.expand_end, p.min_scale)
        else:
            self.dist = None
            desired = 1.0
        desired = max(desired, max_scale) if searching else desired
        span = max(1.0 - p.min_scale, 1e-6)
        dur = p.shrink_s if desired < self.scale else p.recover_s       # shared FOV shrink / recovery timing
        step = float('inf') if dur <= 0.0 else span / dur * dt
        self.scale = move_towards(self.scale, desired, step)
        self.scale = clamp(self.scale, p.min_scale, max(1.0, p.max_radius / base_r))
        self.radius = base_r * self.scale

    # -- main step ----------------------------------------------------------
    def step(self, now: float, cross_x: float, cross_y: float, bounds, ext_radius=None) -> None:
        """Advance one frame using ``self.sample`` (already resolved).

        ``bounds`` = (left, top, right, bottom) the FOV centre is kept inside.
        ``ext_radius`` (follow layer): the half width the Adaptive/Dynamic shrink mode computed this
        frame; it replaces the radius rule (already slewed there), and only Search widens it.
        """
        p, s = self.params, self.sample
        first = not self.initialised
        dt, searching = self.advance(now, cross_x, cross_y, bounds)     # the centre (core/fov_centre.py)
        if first:
            self.radius = (max(1.0, float(ext_radius)) if ext_radius is not None
                           else clamp(p.radius, p.min_radius, p.max_radius))
        base_r = clamp(p.radius, p.min_radius, p.max_radius)

        if dt > 0.0:
            # size
            if ext_radius is not None:      # follow layer: the shrink mode's radius, widened only by Search
                ext = max(1.0, float(ext_radius))
                if searching:
                    rt = max(ext, p.max_radius)
                    self.radius += (rt - self.radius) * (1.0 - math.exp(-dt / _RADIUS_TAU_S))
                    self.widened = True
                elif self.widened and self.radius > ext + 0.5:
                    # leaving Search: ease back instead of snapping. Only after Search widened it - the
                    # shrink mode's own radius is never lagged or overwritten by the follow layer.
                    self.radius = max(ext, self.radius + (ext - self.radius) * (1.0 - math.exp(-dt / _RADIUS_TAU_S)))
                else:
                    self.widened = False
                    self.radius = ext
            elif p.radius_mode == 'distance':
                self._step_distance_radius(p, s, base_r, cross_x, cross_y, searching, dt)
            else:       # fixed: the base radius (widened while searching)
                rt = self._radius_target(p, base_r, searching)
                self.radius += (rt - self.radius) * (1.0 - math.exp(-dt / _RADIUS_TAU_S))
        if ext_radius is not None:
            self.radius = clamp(self.radius, 1.0, max(p.max_radius, float(ext_radius)))
        else:
            self.radius = clamp(self.radius, p.min_radius, p.max_radius)


# ── glue used by the inference loop ──────────────────────────────────────────

def update_anchor_fov(config, state, boxes, cross_x: float, cross_y: float,
                      region: Optional[dict], now: float, confidences=None, ext_size=None):
    """Resolve the anchor, advance the controller and publish its state.

    Returns ``(centre_x, centre_y, fov_width, fov_height)`` for this frame's FOV
    filter.  The width/height keep the configured FOV's aspect ratio
    (``fov_height / fov_size``) so a rectangular FOV stays rectangular.

    ``ext_size`` = ``(width, height)`` from ``compute_effective_fov()`` switches to the follow layer:
    the shrink mode's size is kept (see ``AnchorFovController.step``), only the centre moves.
    """
    ctrl = getattr(state, 'afov', None)
    if ctrl is None:
        ctrl = state.afov = AnchorFovController()
    p = ctrl.params
    p.load(config)

    ext_r = None
    if ext_size is not None:
        ext_r = max(1.0, float(ext_size[0]) * 0.5)
        p.aspect = (float(ext_size[1]) / float(ext_size[0])) if ext_size[0] > 0 and ext_size[1] > 0 else p.aspect
    if ctrl.initialised:
        fcx, fcy = ctrl.cx, ctrl.cy
        hw = ctrl.radius
        hh = hw * p.aspect
    else:
        fcx, fcy, hw = float(cross_x), float(cross_y), (ext_r if ext_r is not None else p.radius)
        hh = hw * p.aspect

    if p.smart:
        ctrl.lead_cap_px = LEAD_CAP_FRAC * hw      # the lead can never push the FOV off its target
    ctrl.resolve(state, boxes, confidences, float(cross_x), float(cross_y), fcx, fcy, hw, hh, now)

    if region:
        bounds = (float(region.get('left', 0)), float(region.get('top', 0)),
                  float(region.get('left', 0) + region.get('width', 0)),
                  float(region.get('top', 0) + region.get('height', 0)))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            bounds = (cross_x, cross_y, cross_x, cross_y)
    else:
        bounds = (cross_x - 4096.0, cross_y - 4096.0, cross_x + 4096.0, cross_y + 4096.0)

    ctrl.step(now, float(cross_x), float(cross_y), bounds, ext_radius=ext_r)
    w = max(1, int(round(ctrl.radius * 2.0)))
    h = max(1, int(round(ctrl.radius * 2.0 * p.aspect)))
    publish_anchor_fov(config, ctrl, w, h)
    return ctrl.cx, ctrl.cy, w, h


def _aspect(config) -> float:
    fw = float(getattr(config, 'fov_size', 0) or 0)
    fh = float(getattr(config, 'fov_height', fw) or fw)
    return fh / fw if fw > 0 and fh > 0 else 1.0


def publish_anchor_fov(config, ctrl: AnchorFovController, w: int, h: int) -> None:
    """Expose the controller's real state to the overlays (runtime-only fields)."""
    config.fov_center_x = ctrl.cx
    config.fov_center_y = ctrl.cy
    config.fov_effective_size = float(w)
    config.fov_effective_height = float(h)
    config.afov_active = True
    config.afov_has_anchor = bool(ctrl.sample.valid)
    config.afov_lost = bool(ctrl.lost)
    config.afov_phase = ctrl.phase
    config.afov_anchor_x = ctrl.ax
    config.afov_anchor_y = ctrl.ay


def clear_anchor_fov(config, state) -> None:
    """Leave Anchor mode: forget the controller and the published state, so the
    other modes (and the overlays) are exactly as they were without it."""
    ctrl = getattr(state, 'afov', None)
    if ctrl is not None and ctrl.initialised:
        ctrl.reset()
    if getattr(config, 'afov_active', False) or getattr(config, 'fov_center_x', None) is not None:
        config.afov_active = False
        config.fov_center_x = None
        config.fov_center_y = None
        config.afov_has_anchor = False
        config.afov_lost = False
