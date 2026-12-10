"""FOV centre controller: where the FOV is centred, independent of how big it is.

``FovCentreController`` owns the centre only -- anchor source resolution, position smoothing,
the follow speed cap and the lost-anchor phases.  It never computes or writes a FOV radius:

* Anchor mode (``core/anchor_fov.py``) adds its own independent radius on top (``AnchorFovController``
  is a subclass);
* Adaptive / Dynamic + Follow keep the radius ``compute_effective_fov()`` produced (including Smart
  Radius Control) and hand it to the same controller as ``ext_radius``;
* Fixed / Off never run it (the FOV stays crosshair centred).

Responsibilities, in separate small pieces:

* anchor source  -- :func:`resolve_detection_anchor`, :func:`resolve_tracker_anchor`,
                    :func:`resolve_manual_anchor`, :func:`resolve_closest_anchor` fill one reused
                    :class:`AnchorSample`; nothing is tracked twice (detections and ``TargetTracker``
                    are the inputs)
* anchor point   -- :func:`anchor_point` (box centre / top / bottom + X/Y offsets)
* the controller -- :class:`FovCentreController` (``resolve()`` picks the sample for the configured
                    source, ``advance()`` moves the centre)

Pure Python (no numpy/Qt/win32); a handful of float operations per frame, one reused sample, no locks.
"""
from __future__ import annotations

import math
from typing import Sequence

from .target_relations import effective_strength
from .target_tracking import TrackState, box_iou, clamp

SOURCES = ('detection', 'tracker', 'manual')
POSITIONS = ('center', 'top', 'bottom')
LOST_MODES = ('hold', 'return', 'search')

# Controller phases (also what the overlays show).
PH_FOLLOW = 0     # an anchor exists and is being followed
PH_GRACE = 1      # anchor just vanished, within the lost delay: keep gliding to it
PH_HOLD = 2       # lost: FOV stays where it is
PH_RETURN = 3     # lost: FOV glides back to the crosshair
PH_SEARCH = 4     # lost: FOV stays and expands so a new anchor can be found
PHASE_NAMES = ('follow', 'grace', 'hold', 'return', 'search')

_MAX_DT_S = 1.0            # a longer gap between frames is a stall, not motion
_SMOOTH_MAX_S = 0.25       # input low-pass time constant at smoothing == 1
SMOOTHING = 0.3            # input low-pass strength (0-1); was a slider, the default is what everyone used
MAX_SPEED_PX_S = 4000.0    # cap on how fast the FOV centre may move (never a jump); was a slider
LOST_DELAY_S = 0.15        # the anchor must be gone this long before the lost behaviour starts; was a slider
_MIN_IOU = 0.10            # locked box <-> detection match


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def _num(config, name: str, default: float) -> float:
    v = getattr(config, name, default)
    return float(v) if _finite(v) else float(default)


class FovCentreParams:
    """Centre settings snapshot, refreshed in place each frame (no allocation)."""
    __slots__ = ('source', 'position', 'off_x', 'off_y', 'follow', 'lost_mode',
                 'priority_mode', 'priority_weight', 'prox_on', 'prox_strength', 'prox_dwell_s')

    def __init__(self) -> None:
        self.off_x = self.off_y = self.follow = 0.0
        self.source = 'detection'
        self.position = 'center'
        self.lost_mode = 'hold'
        self.priority_mode = 'distance'
        self.priority_weight = 0.5
        self.prox_on = False
        self.prox_strength = 0.0
        self.prox_dwell_s = 0.12

    def load(self, c) -> None:
        src = str(getattr(c, 'afov_source', 'detection'))
        self.source = src if src in SOURCES else 'detection'
        pos = str(getattr(c, 'afov_position', 'center'))
        self.position = pos if pos in POSITIONS else 'center'
        self.off_x = _num(c, 'afov_offset_x', 0.0)
        self.off_y = _num(c, 'afov_offset_y', 0.0)
        self.follow = clamp(_num(c, 'afov_follow_speed', 12.0), 0.5, 100.0)
        lm = str(getattr(c, 'afov_lost_behavior', 'hold'))
        self.lost_mode = lm if lm in LOST_MODES else 'hold'
        pm = str(getattr(c, 'target_priority_mode', 'distance'))
        self.priority_mode = pm if pm in ('distance', 'confidence', 'composite') else 'distance'
        self.priority_weight = clamp(_num(c, 'target_priority_confidence_weight', 0.5), 0.0, 1.0)
        # Target proximity layer (core/target_relations.py): persistence + the same stability factor.
        self.prox_on = bool(getattr(c, 'proximity_enabled', False))
        self.prox_strength = effective_strength(c)
        self.prox_dwell_s = clamp(_num(c, 'proximity_dwell_ms', 120.0), 40.0, 500.0) / 1000.0


class AnchorSample:
    """What the source resolution found this frame (one reused instance).

    ``x, y`` is the anchor point (position + offsets); ``tx, ty`` is the real tracked target's centre
    (no position choice, no offsets) that the distance-adaptive radius measures, so manual offsets
    never influence the radius."""
    __slots__ = ('valid', 'x', 'y', 'has_target', 'tx', 'ty')

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.valid = False
        self.x = self.y = 0.0
        self.has_target = False
        self.tx = self.ty = 0.0


# ── anchor position ──────────────────────────────────────────────────────────

def anchor_point(box: Sequence[float], position: str, off_x: float, off_y: float):
    """Anchor coordinates from a bounding box and the configured offsets.

    ``center`` is the box centre, ``top``/``bottom`` the middle of the top /
    bottom edge.  The X/Y offsets (pixels) are added in every case.
    """
    x = (float(box[0]) + float(box[2])) * 0.5
    if position == 'top':
        y = float(min(box[1], box[3]))
    elif position == 'bottom':
        y = float(max(box[1], box[3]))
    else:
        y = (float(box[1]) + float(box[3])) * 0.5
    return x + off_x, y + off_y


# ── anchor source resolution ─────────────────────────────────────────────────

def resolve_detection_anchor(s: AnchorSample, p: FovCentreParams, boxes, locked_box,
                             tracker, now: float, fcx: float, fcy: float,
                             half_w: float, half_h: float) -> None:
    """Detection source: the detected object that is the current selection.

    That is the detection overlapping the locked target; with no lock, the
    detection nearest the FOV centre that intersects the FOV (so the FOV can
    pick up a target without anything being aimed at).  A lock whose box is not
    among this frame's detections counts as lost.
    """
    s.clear()
    if not boxes:
        return
    best = None
    if locked_box is not None:
        best_iou = _MIN_IOU
        for b in boxes:
            v = box_iou(b, locked_box)
            if v > best_iou:
                best, best_iou = b, v
    else:
        best_d = float('inf')
        for b in boxes:
            if not (b[0] < fcx + half_w and b[2] > fcx - half_w
                    and b[1] < fcy + half_h and b[3] > fcy - half_h):
                continue
            d = ((b[0] + b[2]) * 0.5 - fcx) ** 2 + ((b[1] + b[3]) * 0.5 - fcy) ** 2
            if d < best_d:
                best, best_d = b, d
    if best is None:
        return
    x, y = anchor_point(best, p.position, p.off_x, p.off_y)
    if not (math.isfinite(x) and math.isfinite(y)):
        return
    s.valid = True
    s.x, s.y = x, y
    s.has_target = True
    s.tx, s.ty = (best[0] + best[2]) * 0.5, (best[1] + best[3]) * 0.5


_SWITCH_ADVANTAGE = 0.75       # a rival's key must be <= 75 % of the held pick's to count as clearly better


def _priority_key(box, conf: float, cross_x: float, cross_y: float, p: FovCentreParams, factor: float) -> float:
    """Lower = better; mirrors ``find_closest_target()`` (distance / confidence / composite) with the
    proximity factor folded into the squared distance."""
    if p.priority_mode == 'confidence':
        return 1.0 - conf
    dx = (box[0] + box[2]) * 0.5 - cross_x
    dy = (box[1] + box[3]) * 0.5 - cross_y
    d2 = (dx * dx + dy * dy) * factor
    return d2 * (1.0 - conf * p.priority_weight) if p.priority_mode == 'composite' else d2


def resolve_closest_anchor(s: AnchorSample, p: FovCentreParams, boxes, confidences,
                           cross_x: float, cross_y: float, fcx: float, fcy: float,
                           half_w: float, half_h: float, ctrl=None, relations=None,
                           now: float = 0.0) -> None:
    """No lock yet (or the anchor was lost): take the detection the *aim* would choose.

    Among the detections that touch the FOV the winner is picked with the same priority rule as target
    selection (``target_priority_mode``: crosshair distance / confidence / composite), measured from the
    **crosshair**, not from the FOV centre (which sits at the old anchor while searching/holding) -- so
    the FOV and the aim agree on the closest target and the FOV glides straight to it and stays there.

    With the proximity layer on (``proximity_enabled``) the score also carries its stability factor and
    the choice is *persistent*: the held pick is kept until a rival is clearly better (see
    ``_SWITCH_ADVANTAGE``) for ``proximity_dwell_ms``, so two neighbours don't swap the anchor back and
    forth.
    """
    s.clear()
    if not boxes:
        return
    cands, confs = [], []
    for i, b in enumerate(boxes):
        if (b[0] < fcx + half_w and b[2] > fcx - half_w and b[1] < fcy + half_h and b[3] > fcy - half_h):
            cands.append(b)
            confs.append(confidences[i] if confidences is not None and i < len(confidences) else 0.5)
    if not cands:
        if ctrl is not None:
            ctrl.pick_box, ctrl.rival_since = None, 0.0
        return
    best = None
    if p.prox_on and ctrl is not None:
        factors = [relations.factor_for(b, p.prox_strength, now, c, p.priority_weight) if relations is not None else 1.0
                   for b, c in zip(cands, confs)]
        keys = [_priority_key(b, c, cross_x, cross_y, p, f) for b, c, f in zip(cands, confs, factors)]
        bi = min(range(len(cands)), key=keys.__getitem__)
        best = cands[bi]
        held = ctrl.pick_box
        ci = None
        if held is not None:
            ci = max(range(len(cands)), key=lambda k: box_iou(cands[k], held))
            if box_iou(cands[ci], held) < _MIN_IOU:
                ci = None
        if ci is not None and ci != bi:
            if keys[bi] <= _SWITCH_ADVANTAGE * keys[ci]:
                if ctrl.rival_since == 0.0:
                    ctrl.rival_since = now
                if now - ctrl.rival_since >= p.prox_dwell_s:
                    ctrl.rival_since = 0.0                 # held long enough: switch to the rival
                else:
                    best = cands[ci]                      # not yet: keep the current pick
            else:
                ctrl.rival_since = 0.0
                best = cands[ci]
        else:
            ctrl.rival_since = 0.0
        ctrl.pick_box = best
    else:
        from .ai_loop_utils import find_closest_target
        best_l, _ = find_closest_target(cands, confs, cross_x, cross_y, p.priority_mode, p.priority_weight)
        if not best_l:
            return
        best = best_l[0]
    x, y = anchor_point(best, p.position, p.off_x, p.off_y)
    if not (math.isfinite(x) and math.isfinite(y)):
        return
    s.valid = True
    s.x, s.y = x, y
    s.has_target = True
    s.tx, s.ty = (best[0] + best[2]) * 0.5, (best[1] + best[3]) * 0.5


def resolve_tracker_anchor(s: AnchorSample, p: FovCentreParams, tracker, now: float) -> None:
    """Tracker source: the tracker's current position for the lock, advanced by its
    own short extrapolation (it lags the detections by a frame), kept through short
    detection gaps and ended by the tracker's own lost-target timeout."""
    s.clear()
    if tracker is None or not tracker.locked or tracker.last_box is None or tracker.last_center is None:
        return
    if tracker.state is TrackState.TEMPORARILY_LOST:
        ec = tracker.predicted_center(now)
    else:
        ec = tracker.expected_center(now)
    if ec is None:
        return
    dx = ec[0] - tracker.last_center[0]
    dy = ec[1] - tracker.last_center[1]
    lb = tracker.last_box
    x, y = anchor_point((lb[0] + dx, lb[1] + dy, lb[2] + dx, lb[3] + dy), p.position, p.off_x, p.off_y)
    if not (math.isfinite(x) and math.isfinite(y)):
        return
    s.valid = True
    s.x, s.y = x, y
    s.has_target = True
    s.tx, s.ty = (lb[0] + lb[2]) * 0.5 + dx, (lb[1] + lb[3]) * 0.5 + dy


def resolve_manual_anchor(s: AnchorSample, p: FovCentreParams, cross_x: float, cross_y: float,
                          locked_box=None, tracker=None) -> None:
    """Manual source: a fixed point given as the X/Y offset from the crosshair (the same
    offset pair the other sources add to their anchor point)."""
    s.clear()
    x, y = cross_x + p.off_x, cross_y + p.off_y
    if math.isfinite(x) and math.isfinite(y):
        s.valid = True
        s.x, s.y = x, y
    # The radius still measures the real tracked target, never this manual point.
    if locked_box is not None:
        s.has_target = True
        s.tx, s.ty = (locked_box[0] + locked_box[2]) * 0.5, (locked_box[1] + locked_box[3]) * 0.5
    elif tracker is not None and getattr(tracker, 'locked', False) and tracker.last_center is not None:
        s.has_target = True
        s.tx, s.ty = float(tracker.last_center[0]), float(tracker.last_center[1])


# ── the controller ───────────────────────────────────────────────────────────

class FovCentreController:
    """Holds the FOV's actual centre and moves it toward the anchor. Centre only: the radius is
    owned by the caller (Anchor mode's controller, or ``compute_effective_fov()`` for Follow)."""
    __slots__ = ('params', 'sample', 'initialised', 'cx', 'cy', 'sx', 'sy',
                 'last_t', 'ax', 'ay', 'lost_since', 'phase', 'lost', 'pick_box', 'rival_since')

    def __init__(self) -> None:
        self.params = self._new_params()
        self.sample = AnchorSample()
        self.reset()

    @staticmethod
    def _new_params() -> FovCentreParams:
        return FovCentreParams()

    def reset(self) -> None:
        self.initialised = False
        self.cx = self.cy = 0.0        # FOV centre actually in effect
        self.sx = self.sy = 0.0        # smoothed target the centre is gliding to
        self.last_t = 0.0
        self.ax = self.ay = 0.0        # last resolved anchor point
        self.lost_since = 0.0
        self.phase = PH_FOLLOW
        self.lost = False
        self.pick_box = None           # closest-target pick held by the proximity layer's persistence
        self.rival_since = 0.0         # when a clearly better rival first appeared (0 = none)

    # -- source resolution ----------------------------------------------------
    def resolve(self, state, boxes, confidences, cross_x: float, cross_y: float,
                fcx: float, fcy: float, hw: float, hh: float, now: float) -> None:
        """Fill ``self.sample`` for the configured source. ``(fcx, fcy, hw, hh)`` is the FOV the
        candidates must touch (this frame's centre and half extents)."""
        p, s = self.params, self.sample
        locked_box = getattr(state, 'locked_box', None)
        # Search phase: the anchor has been gone past the lost delay and the behaviour is Search.
        searching = (p.lost_mode == 'search' and p.source != 'manual' and self.phase == PH_SEARCH)
        if p.source == 'tracker':
            resolve_tracker_anchor(s, p, getattr(state, 'tracker', None), now)
        elif p.source == 'manual':
            resolve_manual_anchor(s, p, float(cross_x), float(cross_y),
                                  locked_box, getattr(state, 'tracker', None))
        elif locked_box is None:
            # No lock: the FOV follows the target the aim would pick (priority from the crosshair), so with
            # Search the FOV is not pulled to whatever happens to be nearest to the old anchor.
            resolve_closest_anchor(s, p, boxes, confidences, float(cross_x), float(cross_y), fcx, fcy, hw, hh,
                                   self, getattr(state, 'relations', None), now)
        else:
            resolve_detection_anchor(s, p, boxes, locked_box,
                                     getattr(state, 'tracker', None), now, fcx, fcy, hw, hh)
        if searching and not s.valid:
            # Nothing the source could resolve (lock gone / tracker released): pick the closest candidate.
            resolve_closest_anchor(s, p, boxes, confidences, float(cross_x), float(cross_y), fcx, fcy, hw, hh,
                                   self, getattr(state, 'relations', None), now)

    # -- centre step ----------------------------------------------------------
    def advance(self, now: float, cross_x: float, cross_y: float, bounds):
        """Advance the centre one frame using ``self.sample`` (already resolved).

        ``bounds`` = (left, top, right, bottom) the FOV centre is kept inside.  Returns
        ``(dt, searching)``: the usable frame time (0 on the first / a stalled frame) and whether the
        controller is in the Search phase, so the caller can widen its radius.
        """
        s = self.sample
        p = self.params
        if not self.initialised:
            self.cx = self.sx = float(cross_x)
            self.cy = self.sy = float(cross_y)
            self.ax, self.ay = self.cx, self.cy
            self.initialised = True
            dt = 0.0
        else:
            dt = now - self.last_t
            if not math.isfinite(dt) or dt < 0.0 or dt > _MAX_DT_S:
                dt = 0.0
        self.last_t = now

        l, t, r, b = bounds
        searching = False

        if s.valid:
            self.lost_since = 0.0
            self.lost = False
            self.phase = PH_FOLLOW
            self.ax = clamp(s.x, l, r)
            self.ay = clamp(s.y, t, b)
            tx, ty = self.ax, self.ay
        else:
            self.lost = True
            if self.lost_since == 0.0:
                self.lost_since = now
            if now - self.lost_since < LOST_DELAY_S:
                self.phase = PH_GRACE
                tx, ty = self.sx, self.sy           # finish gliding to the last anchor
            elif p.lost_mode == 'return':
                self.phase = PH_RETURN
                tx, ty = float(cross_x), float(cross_y)
            elif p.lost_mode == 'search':
                self.phase = PH_SEARCH
                searching = True
                tx, ty = self.sx, self.sy
            else:
                self.phase = PH_HOLD
                tx, ty = self.sx, self.sy

        if dt > 0.0:
            # 1) input low-pass: removes detector jitter before it reaches the FOV
            a1 = 1.0 - math.exp(-dt / (SMOOTHING * _SMOOTH_MAX_S))
            self.sx += (tx - self.sx) * a1
            self.sy += (ty - self.sy) * a1
            # 2) exponential follow with a speed cap (never a jump)
            a2 = 1.0 - math.exp(-dt * p.follow)
            dx, dy = (self.sx - self.cx) * a2, (self.sy - self.cy) * a2
            lim = MAX_SPEED_PX_S * dt
            step = math.hypot(dx, dy)
            if step > lim:
                dx, dy = dx * lim / step, dy * lim / step
            self.cx = clamp(self.cx + dx, l, r)
            self.cy = clamp(self.cy + dy, t, b)
        else:
            # first/stalled frame: keep the target consistent, move nothing
            self.sx, self.sy = clamp(self.sx, l, r), clamp(self.sy, t, b)
        return dt, searching
