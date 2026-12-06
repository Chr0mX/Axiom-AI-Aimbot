"""Target Relationship Analysis -- how nearby detections relate to each other.

When two or more detections sit beside each other the single-frame Composite score
(``distance^2 * (1 - confidence * weight)``) can flip between them on a 2 px shift or a noisy
confidence.  This module is a separate, opt-in layer (``proximity_enabled``) that adds three things
without changing the scoring or FOV systems themselves:

* **A -- crosshair proximity**: for the two detections that compete (their centres are close
  compared with a box width) it decides which one is *near* and which is *far*, measured from the
  crosshair to the aim point -- the same quantity the tracer lines draw.
* **C -- temporal proximity**: that near/far relationship has hysteresis; the pair only swaps when
  the rival has been closer by a clear margin for a minimum time, so it never flip-flops.
* **E -- confidence stability**: a light multi-object tracker gives every detection an identity,
  a smoothed confidence and a jitter estimate; a detection that has only existed for a few frames,
  or whose confidence jumps around, is rated less stable.

The result reaches the rest of the app as one number per detection (:meth:`TargetRelations.factor_for`,
a multiplier >= 1 applied to the *squared distance* the priority scoring already uses) plus a single
published :class:`Relation` for the connecting-line visual.  Screen-space proximity is **not**
physical depth: nothing here claims which target is closer to the camera.

Pure Python (no Qt/numpy), a handful of float operations per detection, O(n^2) over a few boxes.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .target_tracking import box_iou, clamp, clamp01

# --- tracker ---------------------------------------------------------------------------------
TRACK_TTL_S = 0.30        # a track unseen this long is forgotten
CONF_TAU_S = 0.30         # confidence / jitter smoothing time constant
MATURITY_S = 0.25         # time for a new detection to count as established
JITTER_REF = 0.15         # mean per-frame confidence change that rates a detection as fully unstable
MATCH_IOU = 0.30          # overlap that associates a detection with a track
_MAX_DT_S = 1.0           # a longer gap between frames is a stall, not data
# --- pairs -----------------------------------------------------------------------------------
FLIP_MARGIN_PX = 6.0      # the rival must be this much closer ...
FLIP_MARGIN_FRAC = 0.10   # ... or this fraction of the current near distance, whichever is larger
FAR_BIAS = 0.25           # extra distance^2 weight of the far member, at strength 1
UNSTABLE_BIAS = 0.5       # extra distance^2 weight of a fully unstable detection, at strength 1


class Track:
    """One tracked detection (reused across frames; never exposed after it expires)."""
    __slots__ = ('id', 'box', 'cx', 'cy', 'w', 'h', 't', 'born', 'hits', 'conf_ema', 'jitter_ema')

    def __init__(self, tid: int, box: Sequence[float], conf: float, now: float) -> None:
        self.id = tid
        self.born = now
        self.hits = 1
        self.conf_ema = conf
        self.jitter_ema = 0.0
        self._set_box(box, now)

    def _set_box(self, box: Sequence[float], now: float) -> None:
        self.box = box
        self.w = max(1.0, float(box[2]) - float(box[0]))
        self.h = max(1.0, float(box[3]) - float(box[1]))
        self.cx = (float(box[0]) + float(box[2])) * 0.5
        self.cy = (float(box[1]) + float(box[3])) * 0.5
        self.t = now

    def stability(self, now: float) -> float:
        """0..1: how consistent this detection has been (E).

        A brand-new detection starts at 0.4 and earns the rest over ``MATURITY_S``; a confidence that
        keeps jumping scales it down; the smoothed confidence level adds a little (max 20 %)."""
        maturity = clamp01((now - self.born) / MATURITY_S)
        steady = 1.0 - clamp01(self.jitter_ema / JITTER_REF)
        return clamp01(steady * (0.4 + 0.6 * maturity) * (0.8 + 0.2 * clamp01(self.conf_ema)))


class Relation:
    """The competing pair the connecting line links (published, read-only for the overlays)."""
    __slots__ = ('near_id', 'far_id', 'near_xy', 'far_xy', 'd_near', 'd_far', 'flip_since')

    def __init__(self) -> None:
        self.near_id = self.far_id = -1
        self.near_xy = self.far_xy = (0.0, 0.0)
        self.d_near = self.d_far = 0.0
        self.flip_since = 0.0


class TargetRelations:
    """Multi-object tracker + competing-pair analysis for one detection stream."""

    def __init__(self) -> None:
        self._seq = 0
        self._tracks: List[Track] = []
        self._frame: List[Track] = []        # tracks matched/created this frame, aligned with the boxes
        self._last_t = 0.0
        self.frame_t = 0.0                   # time of the last update (stale-data guard for consumers)
        self.relation: Optional[Relation] = None
        self._pair: Optional[Relation] = None
        self._pair_key = None

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Forget everything (mode switched off, target loss of every detection, stale clock)."""
        self._tracks = []
        self._frame = []
        self.relation = None
        self._pair = None
        self._pair_key = None
        self._last_t = self.frame_t = 0.0

    # ------------------------------------------------------------------ main step
    def update(self, boxes: Sequence[Sequence[float]], confs: Sequence[float],
               aim_xy: Sequence[Sequence[float]], cross_x: float, cross_y: float, now: float,
               compete_pct: float = 150.0, dwell_s: float = 0.12) -> None:
        """Advance one detection frame.  ``aim_xy[i]`` is the aim point of ``boxes[i]`` (the same
        point the tracer line is drawn to)."""
        if not math.isfinite(now):
            return
        if self._last_t and (now - self._last_t > _MAX_DT_S or now < self._last_t):
            self.reset()                                   # stalled/stale clock: start clean
        self._associate(boxes, confs, now)
        self._last_t = self.frame_t = now
        self._analyse(aim_xy, cross_x, cross_y, now, compete_pct, dwell_s)

    # ------------------------------------------------------------------ tracker
    def _associate(self, boxes, confs, now: float) -> None:
        tracks = self._tracks
        cand = []
        for di, b in enumerate(boxes):
            bw = max(1.0, float(b[2]) - float(b[0]))
            bcx, bcy = (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5
            for ti, tr in enumerate(tracks):
                iou = box_iou(b, tr.box)
                if iou >= MATCH_IOU:
                    cand.append((iou, di, ti))
                    continue
                lim = 0.5 * max(bw, tr.w)
                d = math.hypot(bcx - tr.cx, bcy - tr.cy)
                if d < lim:                                # a fast mover that out-ran its old box
                    cand.append((0.05 + 0.2 * (1.0 - d / lim), di, ti))
        cand.sort(key=lambda c: -c[0])
        det_track = [None] * len(boxes)
        used = set()
        for _s, di, ti in cand:
            if det_track[di] is None and ti not in used:
                det_track[di] = tracks[ti]
                used.add(ti)
        frame: List[Track] = []
        for di, b in enumerate(boxes):
            conf = float(confs[di]) if di < len(confs) and math.isfinite(float(confs[di])) else 0.5
            tr = det_track[di]
            if tr is None:
                self._seq += 1
                tr = Track(self._seq, b, conf, now)
                tracks.append(tr)
            else:
                dt = now - tr.t
                if dt <= 0.0 or dt > _MAX_DT_S:
                    tr.conf_ema, tr.jitter_ema = conf, 0.0
                else:
                    a = 1.0 - math.exp(-dt / CONF_TAU_S)
                    tr.jitter_ema += (abs(conf - tr.conf_ema) - tr.jitter_ema) * a
                    tr.conf_ema += (conf - tr.conf_ema) * a
                tr.hits += 1
                tr._set_box(b, now)
            frame.append(tr)
        # forget tracks nobody claimed for a while (matched ones have t == now)
        self._tracks = [t for t in tracks if now - t.t <= TRACK_TTL_S]
        self._frame = frame

    # ------------------------------------------------------------------ pairs (A + C)
    def _analyse(self, aim_xy, cross_x: float, cross_y: float, now: float,
                 compete_pct: float, dwell_s: float) -> None:
        fr = self._frame
        n = len(fr)
        if n < 2:
            self._drop_pair()
            return
        dist = [math.hypot(float(p[0]) - cross_x, float(p[1]) - cross_y) for p in aim_xy[:n]]
        scale = max(1.0, float(compete_pct)) / 100.0

        def competes(i: int, j: int) -> bool:
            a, b = fr[i], fr[j]
            return math.hypot(a.cx - b.cx, a.cy - b.cy) <= scale * 0.5 * (a.w + b.w)

        pair = self._pair
        key = self._pair_key
        i_j = None
        if key is not None:                                # keep the current pair while it still competes
            ia = next((i for i, t in enumerate(fr) if t.id == key[0]), None)
            ib = next((i for i, t in enumerate(fr) if t.id == key[1]), None)
            if ia is not None and ib is not None and competes(ia, ib):
                i_j = (ia, ib)
        if i_j is None:                                    # otherwise: the competing pair nearest the crosshair
            best = None
            for i in range(n):
                for j in range(i + 1, n):
                    if competes(i, j):
                        d = min(dist[i], dist[j])
                        if best is None or d < best[0]:
                            best = (d, i, j)
            if best is None:
                self._drop_pair()
                return
            i_j = (best[1], best[2])
            pair, key = None, None
        i, j = i_j
        ids = (min(fr[i].id, fr[j].id), max(fr[i].id, fr[j].id))
        if pair is None or key != ids:                     # new pair: near = whoever is closer right now
            pair = Relation()
            near_i = i if dist[i] <= dist[j] else j
            pair.near_id = fr[near_i].id
            pair.far_id = fr[j if near_i == i else i].id
            pair.flip_since = 0.0
            self._pair, self._pair_key = pair, ids
        ni = i if fr[i].id == pair.near_id else j
        fi = j if ni == i else i
        d_near, d_far = dist[ni], dist[fi]
        if d_far < d_near - max(FLIP_MARGIN_PX, FLIP_MARGIN_FRAC * d_near):
            if pair.flip_since == 0.0:
                pair.flip_since = now
            if now - pair.flip_since >= dwell_s:           # held long enough: the rival is now the near one
                pair.near_id, pair.far_id = pair.far_id, pair.near_id
                pair.flip_since = 0.0
                ni, fi = fi, ni
                d_near, d_far = d_far, d_near
        else:
            pair.flip_since = 0.0
        pair.near_xy = (float(aim_xy[ni][0]), float(aim_xy[ni][1]))
        pair.far_xy = (float(aim_xy[fi][0]), float(aim_xy[fi][1]))
        pair.d_near, pair.d_far = d_near, d_far
        self.relation = pair

    def _drop_pair(self) -> None:
        self.relation = None
        self._pair = None
        self._pair_key = None

    # ------------------------------------------------------------------ consumers
    def track_for(self, box: Sequence[float]) -> Optional[Track]:
        """The track of this frame's detection ``box`` (identity first, then overlap)."""
        for tr in self._frame:
            if tr.box is box:
                return tr
        best, best_iou = None, 0.6
        for tr in self._frame:
            v = box_iou(box, tr.box)
            if v > best_iou:
                best, best_iou = tr, v
        return best

    def factor_for(self, box: Sequence[float], strength: float, now: float,
                   conf: Optional[float] = None, weight: float = 0.0) -> float:
        """Multiplier for the squared distance of ``box`` in the priority score.

        * Unstable detections look farther away; the far member of the competing pair looks a little
          farther still (both >= 1).
        * E: when ``conf`` and the composite ``weight`` are given, the single-frame confidence is
          partly replaced by the smoothed one (``strength`` = how far), by scaling with
          ``(1 - conf_ema*weight) / (1 - conf*weight)`` -- a confidence spike on one frame no longer
          decides, and the (``distance^2 * (1 - conf*weight)``) sort and ``candidate_score()`` both
          see the effect through the distance slot.

        ``strength`` is 0..1; 0, stale data or an unknown box give exactly 1.0."""
        if strength <= 0.0 or not self._frame or abs(now - self.frame_t) > 0.5:
            return 1.0
        tr = self.track_for(box)
        if tr is None:
            return 1.0
        f = 1.0 + strength * UNSTABLE_BIAS * (1.0 - tr.stability(now))
        rel = self.relation
        if rel is not None and tr.id == rel.far_id:
            f *= 1.0 + strength * FAR_BIAS
        if conf is not None and weight > 0.0:
            c_use = conf + strength * (tr.conf_ema - conf)
            f *= max(1e-3, 1.0 - c_use * weight) / max(1e-3, 1.0 - conf * weight)
        return f


def apply_proximity(valid_targets, relations: Optional[TargetRelations], strength: float, now: float,
                    conf_weight: float = 0.0):
    """Fold the proximity factor into the squared-distance slot of process_aiming's candidate tuples
    ``(distance_sq, conf, tx, ty, box)``.  ``strength`` 0 / no data returns ``valid_targets`` itself."""
    if strength <= 0.0 or relations is None:
        return valid_targets
    return [(it[0] * relations.factor_for(it[4], strength, now, it[1], conf_weight),) + tuple(it[1:])
            for it in valid_targets]


def link_endpoints(rel: Optional[Relation]):
    """``(near_x, near_y, far_x, far_y)`` for the overlays, or ``None`` without a competing pair."""
    if rel is None:
        return None
    return (rel.near_xy[0], rel.near_xy[1], rel.far_xy[0], rel.far_xy[1])


def effective_strength(config) -> float:
    """``proximity_strength`` as 0..1 while the layer is enabled, else 0 (= no effect)."""
    if not bool(getattr(config, 'proximity_enabled', False)):
        return 0.0
    try:
        return clamp(float(getattr(config, 'proximity_strength', 50)) / 100.0, 0.0, 1.0)
    except (TypeError, ValueError):
        return 0.0
