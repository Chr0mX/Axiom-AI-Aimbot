"""FOV centre controller: where the FOV is centred, independent of how big it is.

``FovCentreController`` owns the centre only -- anchor source resolution, position smoothing,
the follow speed cap and the lost-anchor phases.  It never computes or writes a FOV radius:

* Anchor mode (``core/anchor_fov.py``) adds its own independent radius on top (``AnchorFovController``
  is a subclass);
* Fixed / Adaptive / Dynamic / Off never run it (the FOV stays crosshair centred).

Responsibilities, in separate small pieces:

* anchor source  -- :func:`resolve_detection_anchor`, :func:`resolve_tracker_anchor`,
                    :func:`resolve_manual_anchor`, :func:`resolve_closest_anchor` fill one reused
                    :class:`AnchorSample`; nothing is tracked twice (detections and ``TargetTracker``
                    are the inputs)
* anchor point   -- :func:`anchor_point` (box centre / top / bottom + X/Y offsets)
* the controller -- :class:`FovCentreController` (``resolve()`` picks the sample for the configured
                    source, ``advance()`` moves the centre)
* noise          -- the resolved anchor goes through one :class:`~core.signal_noise.NoiseGate` before the
                    smoothing below: detector jitter inside the estimated noise is held still, genuine
                    motion passes through unchanged (and the same gate sets the Smart Centre Tracking
                    velocity dead-zone); :class:`FovDiag` publishes raw / conditioned position, noise scale,
                    state, effective velocity, lead, reliability and the final centre

Pure Python (no numpy/Qt/win32); a handful of float operations per frame, one reused sample, no locks.
"""
from __future__ import annotations

import math
from typing import Sequence

from .signal_noise import NoiseGate, velocity_noise_floor
from .target_relations import effective_strength
from .target_tracking import SPEED_TAU_S, TrackState, box_iou, clamp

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

# Smart Centre Tracking (afov_smart_tracking, off by default). Fixed constants, not settings.
STALE_TRACK_S = 0.5        # a tracker not updated this long has no usable velocity
V_DEAD_PX_S = 40.0         # tracker speeds below this are detector jitter, not motion (soft dead-zone)
V_REF_PX_S = 300.0         # speed at which the follow rate has fully opened
TURN_GAIN = 1.5            # direction-change penalty on the lead (tracker turn_ema)
LEAD_T_MAX_S = 0.12        # longest lead time (compensates the follow lag, not a new predictor)
LEAD_MAX_PX = 60.0         # absolute cap on the lead
LEAD_CAP_FRAC = 0.35       # ... and the share of the current FOV radius the caller allows (lead_cap_px)
SWITCH_BLEND_S = 0.25      # lead ramps in over this long after a new lock id
REACQ_BLEND_S = 0.15       # ... and after a reacquisition
LOST_COAST_S = 0.30        # lead of a lost target fades out over this long
BASE_RATE = 0.27         # calm-target follow rate = follow x BASE_RATE x (1 + reliability)
RATE_GAIN = 2.0            # follow rate rises by up to (1 + RATE_GAIN) for fast targets / big errors
ERR_LO_PX, ERR_HI_PX = 3.0, 30.0   # tracking error range over which the rate opens (jitter -> real motion)
DEFAULT_REL = 0.6          # reliability when there is no tracker information
GATE_RESET_LOST_S = 0.5    # the anchor was gone this long: the noise gate re-seeds on the next sample
LEAD_RISE_PX_S = 600.0     # the lead may grow no faster than this; cuts (stop, reversal, switch) are immediate


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def _num(config, name: str, default: float) -> float:
    v = getattr(config, name, default)
    return float(v) if _finite(v) else float(default)


class FovCentreParams:
    """Centre settings snapshot, refreshed in place each frame (no allocation)."""
    __slots__ = ('source', 'position', 'off_x', 'off_y', 'follow', 'lost_mode', 'smart',
                 'priority_mode', 'priority_weight', 'prox_on', 'prox_strength', 'prox_dwell_s')

    def __init__(self) -> None:
        self.off_x = self.off_y = self.follow = 0.0
        self.smart = False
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
        self.smart = bool(getattr(c, 'afov_smart_tracking', False))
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
    if p.smart:
        ec = tracker.last_center       # measured position; the controller applies one gated, bounded lead
    elif tracker.state is TrackState.TEMPORARILY_LOST:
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


# ── tracker motion (Smart Centre Tracking) ───────────────────────────────────

def _unit(v) -> float:
    return clamp(float(v), 0.0, 1.0) if _finite(v) else 0.0


class TrackMotion:
    """The motion facts the centre controller uses, read from the tracker once per frame (one reused
    instance). ``vx, vy`` is the *effective* velocity (px/s): the tracker's smoothed velocity, cut when the
    target decelerates / reverses and by a jitter dead-zone; ``rel`` (0-1) the tracker's own confidence /
    hit / stability EMAs blended."""
    __slots__ = ('valid', 'vx', 'vy', 'rel', 'lock_id', 'reacquired')

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.valid = False
        self.vx = self.vy = 0.0
        self.rel = DEFAULT_REL
        self.lock_id = 0
        self.reacquired = False


def fill_motion(m: TrackMotion, tracker, now: float, v_floor: float = 0.0) -> None:
    """Fill ``m`` from a ``TargetTracker`` using only fields it exposes (``getattr`` with safe defaults, so a
    stub or older tracker just yields no lead). ``v_floor`` (px/s) is the speed detector noise alone produces
    (``signal_noise.velocity_noise_floor``); the jitter dead-zone is never smaller than it. Never raises;
    anything non-finite or stale gives ``valid = False``."""
    m.clear()
    if tracker is None or not getattr(tracker, 'locked', False):
        return
    lu = getattr(tracker, 'last_update_t', 0.0)
    if not _finite(lu) or not _finite(now) or lu <= 0.0 or now < lu or now - lu > STALE_TRACK_S:
        return
    lid = getattr(tracker, 'lock_id', 0)
    m.lock_id = int(lid) if isinstance(lid, int) else 0
    m.reacquired = getattr(tracker, 'state', None) is TrackState.REACQUIRED
    m.rel = (0.5 * _unit(getattr(tracker, 'conf_ema', 0.0)) + 0.25 * _unit(getattr(tracker, 'hit_ema', 0.0))
             + 0.25 * _unit(getattr(tracker, 'stab_ema', 0.0)))
    vx, vy = getattr(tracker, 'vx', 0.0), getattr(tracker, 'vy', 0.0)
    ivx, ivy = getattr(tracker, 'inst_vx', 0.0), getattr(tracker, 'inst_vy', 0.0)
    if not (_finite(vx) and _finite(vy) and _finite(ivx) and _finite(ivy)):
        return
    m.valid = True
    sp = math.hypot(vx, vy)
    if sp <= 1e-6:
        return
    # Deceleration / reversal: the last step's speed along the smoothed direction. A stop or a reversal
    # cuts the lead at once; acceleration is only picked up as the smoothed velocity catches up.
    f_dec = clamp((ivx * vx + ivy * vy) / (sp * sp), 0.0, 1.0)
    turn = getattr(tracker, 'turn_ema', 0.0)
    f_turn = 1.0 - clamp(TURN_GAIN * (float(turn) if _finite(turn) else 0.0), 0.0, 1.0)
    eff = max(0.0, sp * f_dec * f_turn - max(V_DEAD_PX_S, v_floor if _finite(v_floor) else 0.0))
    ld = getattr(tracker, 'lost_duration', None)
    if callable(ld):
        lost = ld(now)
        if _finite(lost) and lost > 0.0:
            eff *= max(0.0, 1.0 - lost / LOST_COAST_S)
    k = eff / sp
    m.vx, m.vy = vx * k, vy * k


class FovDiag:
    """What the centre controller saw and decided on the last frame (one reused instance, runtime only).

    ``raw`` = the resolved anchor point, ``cond`` = after the noise gate, ``sigma`` = the gate's noise scale
    (px), ``moving`` = its STILL/MOVING state, ``vx, vy`` = effective velocity used for the lead (Smart Centre
    Tracking, px/s), ``lead`` = the lead added to the target, ``rel`` = tracker reliability 0-1, ``cx, cy`` = the
    final FOV centre, ``radius`` = the FOV half width (set by the Anchor controller)."""
    __slots__ = ('t', 'raw_x', 'raw_y', 'cond_x', 'cond_y', 'sigma', 'moving', 'vx', 'vy',
                 'lead_x', 'lead_y', 'rel', 'cx', 'cy', 'radius', 'phase')

    def __init__(self) -> None:
        for k in self.__slots__:
            setattr(self, k, 0.0)
        self.moving = False
        self.phase = PH_FOLLOW

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def line(self) -> str:
        return ('[AnchorFOV] raw=(%.1f,%.1f) cond=(%.1f,%.1f) sigma=%.2f %s v=(%.0f,%.0f) lead=(%.1f,%.1f) '
                'rel=%.2f centre=(%.1f,%.1f) r=%.1f %s' % (
                    self.raw_x, self.raw_y, self.cond_x, self.cond_y, self.sigma,
                    'MOVING' if self.moving else 'still', self.vx, self.vy, self.lead_x, self.lead_y, self.rel,
                    self.cx, self.cy, self.radius, PHASE_NAMES[self.phase]))


# ── the controller ───────────────────────────────────────────────────────────

class FovCentreController:
    """Holds the FOV's actual centre and moves it toward the anchor. Centre only: the radius is
    owned by the caller (Anchor mode's controller, or ``compute_effective_fov()`` for Follow)."""
    __slots__ = ('params', 'sample', 'initialised', 'cx', 'cy', 'sx', 'sy',
                 'last_t', 'ax', 'ay', 'lost_since', 'phase', 'lost', 'pick_box', 'rival_since',
                 'motion', 'lead_x', 'lead_y', 'lead_w', 'lead_ramp', 'lead_cap_px', 'm_lock_id', 'm_reacq',
                 'gate', 'diag', 'seen_lock', 'dt_ema')

    def __init__(self) -> None:
        self.params = self._new_params()
        self.sample = AnchorSample()
        self.motion = TrackMotion()
        self.gate = NoiseGate(2)          # detector-noise conditioning of the anchor point
        self.diag = FovDiag()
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
        # Smart Centre Tracking state (idle while afov_smart_tracking is off)
        self.motion.clear()
        self.lead_x = self.lead_y = 0.0   # bounded lead added to the target this frame (px)
        self.lead_w = 0.0              # 0-1 blend of the lead after a target switch / reacquisition
        self.lead_ramp = SWITCH_BLEND_S
        self.lead_cap_px = LEAD_MAX_PX  # the caller lowers it to a share of the FOV radius
        self.m_lock_id = 0
        self.m_reacq = False
        self.gate.reset()
        self.seen_lock = 0             # lock id the gate was seeded on (a new lock re-seeds it)
        self.dt_ema = 1.0 / 60.0       # running frame interval (for the velocity noise floor)

    def _on_new_lock(self) -> None:
        """A different target was locked: forget the noise gate's hold point (subclasses add their own)."""
        self.gate.reset()

    # -- source resolution ----------------------------------------------------
    def resolve(self, state, boxes, confidences, cross_x: float, cross_y: float,
                fcx: float, fcy: float, hw: float, hh: float, now: float) -> None:
        """Fill ``self.sample`` for the configured source. ``(fcx, fcy, hw, hh)`` is the FOV the
        candidates must touch (this frame's centre and half extents)."""
        p, s = self.params, self.sample
        locked_box = getattr(state, 'locked_box', None)
        lid = getattr(getattr(state, 'tracker', None), 'lock_id', 0)
        if isinstance(lid, int) and lid != self.seen_lock:
            self.seen_lock = lid
            self._on_new_lock()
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
        fallback = False
        if searching and not s.valid:
            # Nothing the source could resolve (lock gone / tracker released): pick the closest candidate.
            resolve_closest_anchor(s, p, boxes, confidences, float(cross_x), float(cross_y), fcx, fcy, hw, hh,
                                   self, getattr(state, 'relations', None), now)
            fallback = True
        if p.smart:
            # Only the locked target's own anchor moves with the lock's velocity: not a Manual point, and not a
            # closest-candidate pick that has nothing to do with the lock.
            own = (p.source == 'tracker' or (p.source == 'detection' and locked_box is not None)) and not fallback
            tr = getattr(state, 'tracker', None) if own else None
            floor = velocity_noise_floor(self.gate.sigma, self.dt_ema, SPEED_TAU_S) if self.gate.initialised else 0.0
            fill_motion(self.motion, tr, now, floor)
            if self.motion.valid and self.gate.initialised and not self.gate.moving:
                self.motion.vx = self.motion.vy = 0.0      # still: whatever speed the tracker reports is noise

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
        if dt > 0.0:
            self.dt_ema += (dt - self.dt_ema) * (1.0 - math.exp(-dt / 1.0))

        l, t, r, b = bounds
        searching = False

        if s.valid:
            if self.lost and self.lost_since > 0.0 and now - self.lost_since > GATE_RESET_LOST_S:
                self.gate.reset()                   # gone for a while: the old hold point means nothing
            self.lost_since = 0.0
            self.lost = False
            self.phase = PH_FOLLOW
            self.ax = clamp(s.x, l, r)
            self.ay = clamp(s.y, t, b)
            self.gate.update(self.ax, self.ay, dt)
            tx, ty = (self.gate.x, self.gate.y) if self.gate.initialised else (self.ax, self.ay)
            if p.smart:
                self._update_lead(dt)
                tx, ty = clamp(tx + self.lead_x, l, r), clamp(ty + self.lead_y, t, b)
        else:
            if p.smart:
                self._update_lead(dt)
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

        if dt > 0.0 and p.smart:
            self._follow_smart(dt, tx, ty, l, t, r, b)
        elif dt > 0.0:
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
        d = self.diag
        d.t, d.raw_x, d.raw_y = now, self.ax, self.ay
        d.cond_x, d.cond_y, d.sigma, d.moving = self.gate.x, self.gate.y, self.gate.sigma, self.gate.moving
        d.vx, d.vy, d.lead_x, d.lead_y = self.motion.vx, self.motion.vy, self.lead_x, self.lead_y
        d.rel, d.cx, d.cy, d.phase = self.motion.rel, self.cx, self.cy, self.phase
        return dt, searching

    # -- Smart Centre Tracking (afov_smart_tracking) --------------------------
    def _update_lead(self, dt: float) -> None:
        """Bounded lead from the tracker's velocity (``self.motion``, filled by ``resolve()``).

        It compensates the follow lag of a moving target: ``v_eff x lead_time x reliability``, never above
        ``min(LEAD_MAX_PX, lead_cap_px)``.  A new lock id / a reacquisition restarts the blend at 0 so the old
        track's velocity never applies to a new target; no usable tracker data means no lead."""
        m, p = self.motion, self.params
        if m.lock_id != self.m_lock_id:
            self.m_lock_id = m.lock_id
            self.lead_w, self.lead_ramp = 0.0, SWITCH_BLEND_S
        elif m.reacquired and not self.m_reacq:
            self.lead_w, self.lead_ramp = 0.0, REACQ_BLEND_S
        self.m_reacq = m.reacquired
        if dt > 0.0 and self.lead_w < 1.0:
            self.lead_w = min(1.0, self.lead_w + dt / self.lead_ramp)
        if not m.valid:
            self.lead_x = self.lead_y = 0.0
            return
        sp = math.hypot(m.vx, m.vy)
        k_v = p.follow * (BASE_RATE + BASE_RATE * m.rel) * (1.0 + RATE_GAIN * clamp(sp / V_REF_PX_S, 0.0, 1.0))
        lead_t = min(LEAD_T_MAX_S, 1.0 / k_v) * m.rel * self.lead_w
        lx, ly = m.vx * lead_t, m.vy * lead_t
        cap = min(LEAD_MAX_PX, max(0.0, self.lead_cap_px))
        mag = math.hypot(lx, ly)
        if mag > cap:
            lx, ly = lx * cap / mag, ly * cap / mag
            mag = cap
        # A lead that jumps up at once reads as the FOV lunging at noise: it may grow at most LEAD_RISE_PX_S,
        # but a cut (stop, reversal, switch: the target magnitude falls below the current one) is immediate.
        cur = math.hypot(self.lead_x, self.lead_y)
        if mag > cur and dt > 0.0:
            room = cur + LEAD_RISE_PX_S * dt
            if mag > room:
                k = room / mag
                lx, ly = lx * k, ly * k
        self.lead_x, self.lead_y = lx, ly

    def _follow_smart(self, dt: float, tx: float, ty: float, l: float, t: float, r: float, b: float) -> None:
        """One adaptive follow stage instead of input low-pass + fixed-rate follow (no cascaded lags).

        The rate is the follow speed scaled down for unreliable tracks and opened up (x1..x3) for a fast
        target or a large tracking error (real motion, not jitter), then the same speed cap as before.  (An
        explicit acceleration limit was tried and dropped: with a proportional follow it also limits braking and
        overshot a 400 px jump by ~115 px at 10000 px/s^2, while adding lag at any value that did not.)"""
        m, p = self.motion, self.params
        self.sx, self.sy = tx, ty
        ex, ey = tx - self.cx, ty - self.cy
        err = math.hypot(ex, ey)
        sp = math.hypot(m.vx, m.vy) if m.valid else 0.0
        open_ = max(clamp(sp / V_REF_PX_S, 0.0, 1.0), clamp((err - ERR_LO_PX) / (ERR_HI_PX - ERR_LO_PX), 0.0, 1.0))
        k = p.follow * (BASE_RATE + BASE_RATE * (m.rel if m.valid else DEFAULT_REL)) * (1.0 + RATE_GAIN * open_)
        a = 1.0 - math.exp(-dt * k)
        dx, dy = ex * a, ey * a
        lim = MAX_SPEED_PX_S * dt
        step = math.hypot(dx, dy)
        if step > lim:
            dx, dy = dx * lim / step, dy * lim / step
        self.cx = clamp(self.cx + dx, l, r)
        self.cy = clamp(self.cy + dy, t, b)
