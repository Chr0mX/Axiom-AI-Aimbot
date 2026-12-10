"""Deterministic FOV simulation harness (pure Python, no Qt/numpy).

Drives the real ``compute_effective_fov()`` / ``update_anchor_fov()`` and ``TargetTracker`` in the order
``ai_loop.py`` uses them: the FOV step runs first (it sees the tracker as of the *previous* frame), then
``process_aiming`` updates the tracker with this frame's detection.  Used by ``test_fov_mode_behaviour.py`` /
``test_fov_boundary_hysteresis.py`` / ``test_anchor_unchanged.py`` and by ``tools/bench_fov_modes.py`` (which can point it at another checkout's
``src`` to produce a before/after comparison), so it only touches APIs that exist in both.
"""
from __future__ import annotations

import math
import random
import statistics as st
from types import SimpleNamespace

from core import anchor_fov as af
from core.ai_loop_state import LoopState
from core.ai_loop_utils import compute_effective_fov
from core.target_tracking import TargetTracker, edge_ratio

CROSS = (320.0, 320.0)
REGION = {"left": 0, "top": 0, "width": 640, "height": 640}
T0 = 1000.0
MODES = ("fixed", "adaptive", "dynamic", "anchor")
BOX_W, BOX_H = 40.0, 80.0


def make_cfg(mode="anchor", **kw):
    """Config stub with every field the FOV code reads. ``mode`` is the FOV Mode (off/fixed/adaptive/dynamic/anchor)."""
    c = SimpleNamespace(
        fov_reduce_on_target_enabled=(mode not in ("off", "anchor")),
        fov_shrink_mode=("fixed" if mode == "off" else mode),
        fov_size=200, fov_height=200, crosshairX=int(CROSS[0]), crosshairY=int(CROSS[1]),
        fov_min_size_pct=50, fov_min_size_duration=0.5, fov_recovery_duration_ms=300,
        fov_expand_delay_ms=200, fov_circle_filter_enabled=False,
        min_confidence=0.5, tracking_confidence=0.0, lock_persistence_ms=250, lost_target_timeout_ms=1500,
        afov_source="detection", afov_position="center", afov_offset_x=0, afov_offset_y=0,
        afov_follow_speed=12.0, afov_lost_behavior="hold", afov_search_radius_pct=150,
        afov_radius_mode="distance", afov_smart_tracking=False)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


# ── detector noise models (all deterministic from the seed) ───────────────────────────────────

class Noise:
    """Per-frame detector error on one coordinate pair.

    white   independent Gaussian per frame
    ar1     correlated wander (rho 0.9) with the same marginal sigma
    bimodal the box flips between two positions (+-2 sigma, ~8 % of frames) plus a little white noise
    quant   white noise rounded to whole pixels
    none    no noise
    """

    def __init__(self, kind="white", sigma=1.5, seed=3):
        self.kind, self.sigma = kind, float(sigma)
        self.rnd = random.Random(seed)
        self._s = [0.0, 0.0]

    def _axis(self, i):
        r, s = self.rnd, self.sigma
        if self.kind == "none" or s <= 0.0:
            return 0.0
        if self.kind == "white":
            return r.gauss(0.0, s)
        if self.kind == "quant":
            return float(round(r.gauss(0.0, s)))
        if self.kind == "ar1":
            self._s[i] = 0.9 * self._s[i] + r.gauss(0.0, s * 0.436)
            return self._s[i]
        if self.kind == "bimodal":
            if r.random() < 0.08 or self._s[i] == 0.0:
                self._s[i] = -self._s[i] if self._s[i] else 2.0 * s
            return self._s[i] + r.gauss(0.0, 0.3 * s)
        raise ValueError(self.kind)

    def sample(self):
        return self._axis(0), self._axis(1)


# ── target paths: elapsed seconds -> true (x, y) ──────────────────────────────────────────────

def still(x=380.0, y=300.0):
    return lambda el: (x, y)


def constant_velocity(vx, x0=200.0, y=300.0):
    return lambda el: (x0 + vx * el, y)


def reversal(v=250.0, x0=300.0, y=300.0, t_turn=1.5):
    def p(el):
        return (x0 + v * el, y) if el < t_turn else (x0 + v * t_turn - v * (el - t_turn), y)
    return p


# ── simulation ────────────────────────────────────────────────────────────────────────────────

class Trace:
    def __init__(self):
        self.t, self.tx, self.ty, self.cx, self.cy, self.w, self.h = [], [], [], [], [], [], []
        self.fps = 60.0

    def idx(self, el):
        """First sample at or after ``el`` seconds."""
        for i, t in enumerate(self.t):
            if t - T0 >= el:
                return i
        return len(self.t)


def frame_times(fps, secs, dt_jitter=0.0, stalls=None, seed=11):
    rnd = random.Random(seed)
    t, out = T0, []
    for i in range(int(secs * fps)):
        dt = 1.0 / fps
        if dt_jitter:
            dt *= 1.0 + rnd.uniform(-dt_jitter, dt_jitter)
        if stalls and i in stalls:
            dt += stalls[i]
        t += dt
        out.append(t)
    return out


def simulate(mode, path, *, fps=60.0, secs=8.0, noise=("white", 1.5), seed=3, conf_sigma=0.05, cfg=None,
             dt_jitter=0.0, stalls=None, switch=None, box_wh=(BOX_W, BOX_H)):
    """Run one scenario and return a :class:`Trace`.

    ``switch=(t_s, path2)``: at ``t_s`` the lock moves to a different target following ``path2`` (new lock).
    """
    c = cfg if cfg is not None else make_cfg(mode)
    s = LoopState()
    s.tracker = TargetTracker()
    nz = Noise(noise[0], noise[1], seed)
    rnd = random.Random(seed + 1)
    tr = Trace()
    tr.fps = fps
    eff = (float(c.fov_size), float(c.fov_height))
    bw, bh = box_wh
    switched = False
    for t in frame_times(fps, secs, dt_jitter, stalls):
        el = t - T0
        new_lock = False
        if switch is not None and not switched and el >= switch[0]:
            switched, new_lock = True, True            # the first frame after the switch is a brand-new lock
        p = switch[1] if switched else path
        x, y = p(el)
        nx, ny = nz.sample()
        b = [x + nx - bw / 2, y + ny - bh / 2, x + nx + bw / 2, y + ny + bh / 2]
        conf = max(0.3, min(0.99, 0.85 + rnd.gauss(0.0, conf_sigma)))
        if mode == "anchor":
            r = af.update_anchor_fov(c, s, [b], CROSS[0], CROSS[1], REGION, t)
        else:
            sz = compute_effective_fov(c, s, t)
            r = (CROSS[0], CROSS[1], sz[0], sz[1])
        eff = (float(r[2]), float(r[3]))
        er = edge_ratio(b, CROSS[0], CROSS[1], eff[0], eff[1], False)
        same = (s.locked_box is not None) and not new_lock
        s.tracker.on_match(t, b, conf, edge_ratio=er, same_target=same)
        s.locked_box = b
        tr.t.append(t)
        tr.tx.append(x)
        tr.ty.append(y)
        tr.cx.append(r[0])
        tr.cy.append(r[1])
        tr.w.append(r[2])
        tr.h.append(r[3])
    tr.state = s
    return tr


# ── metrics ───────────────────────────────────────────────────────────────────────────────────

def still_metrics(tr, skip=2.5):
    """Stationary target: how much the FOV centre / width move although nothing does."""
    k = tr.idx(skip)
    cx, cy, w = tr.cx[k:], tr.cy[k:], tr.w[k:]
    n = len(cx)
    step = (st.mean(math.hypot(cx[i + 1] - cx[i], cy[i + 1] - cy[i]) for i in range(n - 1)) if n > 1 else 0.0)
    wstep = (st.mean(abs(w[i + 1] - w[i]) for i in range(n - 1)) if n > 1 else 0.0)
    return {
        "cx_std": st.pstdev(cx) if n > 1 else 0.0,
        "cy_std": st.pstdev(cy) if n > 1 else 0.0,
        "c_step": step,
        "w_min": min(w), "w_max": max(w), "w_range": max(w) - min(w), "w_step": wstep,
    }


def steady_lag(tr, t0, t1):
    """Mean (true x - FOV centre x) over [t0, t1] s: how far the centre trails a moving target."""
    a, b = tr.idx(t0), tr.idx(t1)
    return st.mean(tr.tx[i] - tr.cx[i] for i in range(a, b))


def settle_time(tr, t_event, target_x, tol=5.0, hold=0.1):
    """Seconds after ``t_event`` until |centre - target_x(el)| stays within ``tol`` for ``hold`` s (inf = never)."""
    n = len(tr.t)
    ok = [abs(tr.cx[i] - target_x(tr.t[i] - T0)) <= tol for i in range(n)]
    for i in range(tr.idx(t_event), n):
        if not ok[i]:
            continue
        j = i
        while j < n and ok[j] and tr.t[j] - tr.t[i] < hold:
            j += 1
        if j >= n or tr.t[j] - tr.t[i] >= hold:
            return tr.t[i] - T0 - t_event
    return float("inf")


def turn_latency(tr, t_turn, sign=-1.0, frames=3):
    """Seconds after ``t_turn`` until the FOV centre has moved ``frames`` frames in a row in direction ``sign``."""
    i0, run = tr.idx(t_turn), 0
    for i in range(i0 + 1, len(tr.t)):
        run = run + 1 if (tr.cx[i] - tr.cx[i - 1]) * sign > 0.0 else 0
        if run >= frames:
            return tr.t[i - frames + 1] - T0 - t_turn
    return float("inf")


def peak_error(tr, t0, t1):
    """Largest |true x - FOV centre x| over [t0, t1] s."""
    return max(abs(tr.tx[i] - tr.cx[i]) for i in range(tr.idx(t0), tr.idx(t1)))


def max_step(tr, skip=0.0):
    k = tr.idx(skip)
    return max((math.hypot(tr.cx[i + 1] - tr.cx[i], tr.cy[i + 1] - tr.cy[i]) for i in range(k, len(tr.t) - 1)),
               default=0.0)
