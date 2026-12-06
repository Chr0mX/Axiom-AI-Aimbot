"""Projectile lead for scoped weapons: range from apparent size, time of flight, bullet drop.

Hitscan needs a lead that only covers pipeline latency; a projectile weapon also needs the target's
motion over the *flight time*, and the aim point has to sit above a distant target to cancel the drop.
Both grow with range, which is estimated from the target's box height -- no game FOV needed:

* ``range = ref_range * (ref_box * zoom) / box_h``   (``ref_box`` = box height in px at ``ref_range`` metres, zoom 1x)
* ``time_of_flight = range / projectile_speed``
* lead horizon = the configured latency horizon + the time of flight (capped)
* ``drop = 0.5 * g * tof^2`` metres, turned into pixels with ``px_per_metre = box_h / target_height``

Pure Python, a few float operations per frame; ``lead_plan`` is what ``process_aiming`` calls.
Off (``ballistics_enabled`` false) it returns the unchanged base horizon, no drop and zoom 1.
"""
from __future__ import annotations

import math
from typing import Optional

MAX_HORIZON_S = 1.5          # total lead time cap (latency + flight)
MAX_DROP_BOX_FRACTION = 1.5  # drop shift never exceeds this many box heights (a bad calibration can't go off-screen)
MIN_BOX_PX = 4.0             # a smaller box gives no usable range estimate
_MAX_RANGE_M = 2000.0


class LeadPlan:
    """What the aim point needs this frame."""
    __slots__ = ('horizon_s', 'drop_px', 'range_m', 'tof_s', 'zoom_scale', 'active')

    def __init__(self, horizon_s: float, drop_px: float = 0.0, range_m: float = 0.0, tof_s: float = 0.0,
                 zoom_scale: float = 1.0, active: bool = False) -> None:
        self.horizon_s = horizon_s
        self.drop_px = drop_px
        self.range_m = range_m
        self.tof_s = tof_s
        self.zoom_scale = zoom_scale
        self.active = active


def _num(config, name: str, default: float) -> float:
    try:
        v = float(getattr(config, name, default))
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def range_m(box_h_px: float, zoom: float, ref_box_px: float, ref_range_m: float) -> float:
    """Estimated target range in metres from its box height (0 when the inputs are unusable)."""
    if box_h_px < MIN_BOX_PX or ref_box_px <= 0.0 or ref_range_m <= 0.0 or zoom <= 0.0:
        return 0.0
    return min(_MAX_RANGE_M, ref_range_m * ref_box_px * zoom / box_h_px)


def calibrated_ref_box(box_h_px: float, zoom: float) -> float:
    """The ``ref_box_px`` (box height at zoom 1x) that makes ``range_m`` right for a target seen at this
    box height through ``zoom`` -- what the Calibrate button stores together with the known range."""
    if box_h_px <= 0.0 or zoom <= 0.0:
        return 0.0
    return box_h_px / zoom


def time_of_flight(range_metres: float, speed_mps: float) -> float:
    if range_metres <= 0.0 or speed_mps <= 0.0:
        return 0.0
    return range_metres / speed_mps


def drop_pixels(tof_s: float, gravity_mps2: float, box_h_px: float, target_height_m: float) -> float:
    """Bullet drop over ``tof_s`` in pixels at the target (positive = the aim point goes up by this much)."""
    if tof_s <= 0.0 or gravity_mps2 <= 0.0 or box_h_px <= 0.0 or target_height_m <= 0.0:
        return 0.0
    drop_m = 0.5 * gravity_mps2 * tof_s * tof_s
    px = drop_m * box_h_px / target_height_m
    return min(px, MAX_DROP_BOX_FRACTION * box_h_px)


def effective_params(config, context=None):
    """``(speed_mps, gravity, zoom)`` in effect: the manual settings, replaced by the detected weapon /
    optic's values when ``ballistics_auto_profile`` is on and the context knows them."""
    speed = _num(config, 'ballistics_projectile_speed_mps', 0.0)
    gravity = _num(config, 'ballistics_gravity', 9.81)
    zoom = _num(config, 'ballistics_zoom', 1.0)
    if context is not None and bool(getattr(config, 'ballistics_auto_profile', False)):
        if getattr(context, 'speed', None):
            speed = float(context.speed)
        if getattr(context, 'gravity', None) is not None:
            gravity = float(context.gravity)
        if getattr(context, 'zoom', None):
            zoom = float(context.zoom)
    return speed, gravity, max(0.1, zoom)


def lead_plan(config, box_h_px: float, base_horizon_s: float, context=None) -> LeadPlan:
    """The lead horizon, drop shift and zoom for this frame (see the module docstring)."""
    if not bool(getattr(config, 'ballistics_enabled', False)):
        return LeadPlan(base_horizon_s)
    speed, gravity, zoom = effective_params(config, context)
    ref_box = _num(config, 'ballistics_ref_box_px', 0.0)
    ref_range = _num(config, 'ballistics_ref_range_m', 50.0)
    rng = range_m(box_h_px, zoom, ref_box, ref_range)
    if rng <= 0.0:
        return LeadPlan(base_horizon_s, zoom_scale=zoom, active=True)   # no usable range yet: latency lead only
    tof = time_of_flight(rng, speed)
    horizon = min(MAX_HORIZON_S, max(0.0, base_horizon_s) + tof)
    drop = 0.0
    if bool(getattr(config, 'ballistics_drop_enabled', True)):
        drop = drop_pixels(tof, gravity, box_h_px, _num(config, 'ballistics_target_height_m', 1.8))
    return LeadPlan(horizon, drop, rng, tof, zoom, True)


def context_for_display(context: Optional[object]) -> str:
    """Short text for the UI: the detected weapon / optic, or empty."""
    if context is None:
        return ''
    w, o = getattr(context, 'weapon', '') or '', getattr(context, 'optic', '') or ''
    return ' / '.join(x for x in (w, o) if x)
