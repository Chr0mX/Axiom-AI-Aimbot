"""Smart Radius Control for the Adaptive / Dynamic FOV (core/fov_radius.py).

Time-series tests: they drive ``compute_effective_fov()`` frame by frame with a simulated clock and
check the *trajectory* (oscillation, overshoot, latency, frame-rate independence), not just the end
value.  Pure Python, runs without Qt/numpy.
"""
import json
import math
import os
from types import SimpleNamespace

import pytest

from core.ai_loop_state import LoopState
from core.ai_loop_utils import compute_effective_fov
from core.target_tracking import TargetTracker, edge_ratio

CROSS = (320.0, 320.0)
T0 = 1000.0
_GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "fov_radius_golden.json")


def make_cfg(mode="adaptive", **kw):
    c = SimpleNamespace(
        fov_reduce_on_target_enabled=True, fov_shrink_mode=mode,
        fov_size=200, fov_height=200, crosshairX=320, crosshairY=320,
        fov_min_size_pct=50, fov_min_size_duration=1.0, fov_recovery_duration_ms=400,
        fov_expand_delay_ms=200, fov_circle_filter_enabled=False,
        min_confidence=0.5, tracking_confidence=0.0, lock_persistence_ms=250,
        lost_target_timeout_ms=1500)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def new_state():
    s = LoopState()
    s.tracker = TargetTracker()
    return s


def box_at(x, y, w=40.0, h=80.0):
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


class Sim:
    """Mimics ai_loop's order of operations around compute_effective_fov()."""

    def __init__(self, cfg, use_crosshair=False):
        self.c = cfg
        self.s = new_state()
        self.use_crosshair = use_crosshair
        self.eff = (float(cfg.fov_size), float(cfg.fov_height))
        self.scale_log = []
        self.raw_log = []

    def frame(self, t, box, conf=0.9, miss=False, same_target=None):
        """``box`` None = the lock is released (locked_box None). ``miss`` = lock held, no detection."""
        s, c = self.s, self.c
        if box is None:
            s.locked_box = None
        elif miss:
            s.tracker.on_miss(t)
        else:
            if s.locked_box is None and s.tracker.last_box is None:
                st = False
            else:
                st = True if same_target is None else same_target
            er = edge_ratio(box, CROSS[0], CROSS[1], self.eff[0], self.eff[1], False)
            s.tracker.on_match(t, box, conf, edge_ratio=er, same_target=st)
            s.locked_box = box
        if self.use_crosshair:
            size = compute_effective_fov(c, s, t, crosshair=CROSS)
        else:
            size = compute_effective_fov(c, s, t)
        self.eff = (float(size[0]), float(size[1]))
        self.scale_log.append((t, size[0] / float(c.fov_size)))
        self.raw_log.append(s.fov_scale)
        return size


def legacy_scenario(mode, fps, **cfgkw):
    """Deterministic scenario used for the golden (pre-change) comparison."""
    c = make_cfg(mode, **cfgkw)
    sim = Sim(c)
    dt = 1.0 / fps
    n = int(6.0 * fps)
    out = []
    for i in range(n):
        t = T0 + i * dt
        el = i * dt
        if el < 1.5:                       # static, central
            x = 345.0
        elif el < 2.5:                     # outward at 90 px/s
            x = 345.0 + (el - 1.5) * 90.0
        elif el < 3.5:                     # back toward the centre
            x = 435.0 - (el - 2.5) * 100.0
        else:
            x = 335.0
        miss = 4.0 <= el < 4.1             # 100 ms flicker
        released = el >= 5.0
        if released:
            sim.frame(t, None)
        elif miss:
            sim.frame(t, box_at(x, 320.0), miss=True)
        else:
            sim.frame(t, box_at(x, 320.0))
        out.append(round(sim.scale_log[-1][1], 6))
    return out


def _step_every(seq, fps):
    k = max(1, fps // 10)           # 10 samples / s keeps the golden small
    return seq[::k]


# ── disabled == identical to the unchanged code ──────────────────────────────

def _golden():
    with open(_GOLDEN_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.parametrize("mode", ["fixed", "adaptive", "dynamic"])
@pytest.mark.parametrize("fps", [30, 60, 144])
def test_smart_off_matches_recorded_legacy_behaviour(mode, fps):
    gold = _golden()[f"{mode}-{fps}"]
    assert _step_every(legacy_scenario(mode, fps), fps) == gold
    # an explicit False / a config without the field must be the same code path
    assert _step_every(legacy_scenario(mode, fps, fov_smart_radius=False), fps) == gold


# ── helpers for the smart-radius scenarios ───────────────────────────────────

def smart_cfg(mode="adaptive", **kw):
    kw.setdefault("fov_smart_radius", True)
    return make_cfg(mode, **kw)


def trajectory(mode, fps, path, seconds, *, jitter=None, cfg_kw=None, sim_kw=None, smart=True, events=None,
               box_wh=(40.0, 80.0)):
    """Run ``path(el) -> (x, y)`` for ``seconds``. ``events(el) -> 'miss' | 'release' | None``.
    Returns (sim, [(el, scale, dist_px)])."""
    c = (smart_cfg if smart else make_cfg)(mode, **(cfg_kw or {}))
    sim = Sim(c, use_crosshair=smart)
    out = []
    n = int(seconds * fps)
    for i in range(n):
        el = i / fps
        dt_jit = 0.0 if jitter is None else jitter(i)
        t = T0 + el + dt_jit
        x, y = path(el)
        ev = events(el) if events else None
        if ev == "release":
            sim.frame(t, None)
        elif ev == "miss":
            sim.frame(t, box_at(x, y, *box_wh), miss=True)
        else:
            sim.frame(t, box_at(x, y, *box_wh), **(sim_kw(el) if sim_kw else {}))
        out.append((el, sim.scale_log[-1][1], abs(x - CROSS[0])))
    return sim, out


def reversals(vals, eps=1e-4):
    """Number of direction changes of a sequence (moves smaller than eps are ignored)."""
    last, n = 0, 0
    for a, b in zip(vals, vals[1:]):
        d = b - a
        if abs(d) <= eps:
            continue
        s = 1 if d > 0 else -1
        if last and s != last:
            n += 1
        last = s
    return n


def max_step(vals):
    return max((abs(b - a) for a, b in zip(vals, vals[1:])), default=0.0)


def sample_at(traj, t):
    return min(traj, key=lambda r: abs(r[0] - t))[1]


# ── stationary / jitter ──────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_stationary_target_settles_without_chatter(mode):
    # +-1 px detection jitter on a stationary, central target
    jit = [0.0, 1.0, -1.0, 0.5, -0.5, 1.0, 0.0, -1.0]
    _, tr = trajectory(mode, 60, lambda el: (345.0 + jit[int(el * 60) % 8], 320.0), 5.0)
    vals = [s for el, s, _ in tr if el >= 1.5]          # after the shrink
    assert max(vals) - min(vals) < 0.03
    assert reversals(vals, 1e-3) <= 1
    assert vals[-1] < 0.6                                # it did shrink


def test_no_chatter_around_the_expand_threshold():
    # adaptive: distance flips between 70 % and 80 % of the configured half-extent every 100 ms,
    # straddling the 75 % expand threshold
    def path(el):
        return (320.0 + (70.0 if int(el * 10) % 2 == 0 else 80.0), 320.0)
    sim, tr = trajectory("adaptive", 60, path, 6.0)
    vals = [s for el, s, _ in tr if el >= 1.0]
    assert reversals(vals, 2e-3) <= 4
    assert max(vals) - min(vals) < 0.3


# ── motion ───────────────────────────────────────────────────────────────────

def _radial(direction):
    def path(el):
        if el < 2.0:
            return (320.0 + (45.0 if direction == "in" else 5.0), 320.0)
        d = (el - 2.0) * 150.0
        return (320.0 + (max(5.0, 45.0 - d) if direction == "in" else min(45.0, 5.0 + d)), 320.0)
    return path


def test_dynamic_is_direction_aware():
    kw = dict(cfg_kw=dict(fov_size=100, fov_height=100), box_wh=(8.0, 16.0))
    _, inward = trajectory("dynamic", 60, _radial("in"), 3.5, **kw)
    _, outward = trajectory("dynamic", 60, _radial("out"), 3.5, **kw)
    iv = [s for el, s, _ in inward if el >= 1.95]
    assert all(b <= a + 1e-3 for a, b in zip(iv, iv[1:]))      # moving toward the centre: never widens
    assert iv[-1] <= 0.55                                      # ... and tightens
    ov = [s for el, s, _ in outward if el >= 1.95]
    assert ov[-1] > ov[0] + 0.3                                 # moving toward the boundary: opens up
    _, legacy = trajectory("dynamic", 60, _radial("out"), 3.5, smart=False, **kw)
    assert sum(1 for _, s, d in legacy if d > 50.0 * s + 0.5) > 30   # legacy left the target outside its FOV


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_outward_motion_keeps_the_target_inside_the_fov(mode):
    def path(el):
        return (320.0 + min(95.0, 25.0 + max(0.0, el - 1.5) * 120.0), 320.0)
    _, tr = trajectory(mode, 60, path, 3.0)
    for el, s, dist in tr:
        assert dist <= 100.0 * s + 0.5, (el, s, dist)    # never outside the FOV that is in effect
    assert tr[-1][1] > 0.9                               # and it opened up for the approaching target


def test_rapid_boundary_approach_responds_quickly():
    def path(el):
        return (320.0 + min(95.0, 25.0 + max(0.0, el - 2.0) * 300.0), 320.0)
    _, tr = trajectory("dynamic", 120, path, 3.0)
    base = sample_at(tr, 1.95)
    assert base < 0.6
    # within 150 ms of the target accelerating the radius already grows clearly
    assert sample_at(tr, 2.15) > base + 0.08
    for el, s, dist in tr:
        assert dist <= 100.0 * s + 0.5


def test_adaptive_and_dynamic_decide_differently():
    stationary_far = lambda el: (320.0 + 70.0, 320.0)
    _, a = trajectory("adaptive", 60, stationary_far, 4.0)
    _, d = trajectory("dynamic", 60, stationary_far, 4.0)
    assert a[-1][1] > d[-1][1] + 0.05        # distance policy stays wide; motion policy sees a calm target


def test_min_and_max_radius_are_enforced():
    path = lambda el: (320.0 + 20.0, 320.0)
    _, tr = trajectory("adaptive", 60, path, 4.0, cfg_kw=dict(fov_min_size_pct=60, fov_max_size_pct=70))
    vals = [s for _, s, _ in tr]
    assert min(vals[60:]) >= 0.6 - 0.011 and max(vals[60:]) <= 0.70 + 1e-6
    assert vals[-1] <= 0.70 + 1e-6
    # even a target far out cannot push the radius past the cap
    far = lambda el: (320.0 + 95.0, 320.0)
    _, tr = trajectory("adaptive", 60, far, 4.0, cfg_kw=dict(fov_max_size_pct=70))
    assert max(s for _, s, _ in tr[60:]) <= 0.70 + 1e-6


# ── box size ─────────────────────────────────────────────────────────────────

def test_sudden_box_growth_is_smoothed_and_respected():
    c = smart_cfg("adaptive")
    sim = Sim(c, use_crosshair=True)
    vals = []
    for i in range(int(4 * 60)):
        el = i / 60
        h = 80.0 if el < 2.0 else 170.0
        sim.frame(T0 + el, box_at(335.0, 320.0, 40.0, h))
        vals.append(sim.scale_log[-1][1])
    assert vals[110] < 0.56                       # shrunk around the small box
    assert max_step(vals) < 0.05                  # the jump in box size did not jump the radius
    assert vals[-1] >= 0.97                       # ... but it ends up containing the big box (1.25 x 170 > FOV)


# ── loss / flicker / switching ───────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_short_detection_loss_holds_the_radius(mode):
    path = lambda el: (345.0, 320.0)
    events = lambda el: "miss" if 3.0 <= el < 3.1 else None   # 100 ms, inside the 250 ms grace
    _, with_loss = trajectory(mode, 60, path, 4.0, events=events)
    _, clean = trajectory(mode, 60, path, 4.0)
    assert max(abs(a[1] - b[1]) for a, b in zip(with_loss, clean)) < 0.02
    # while the legacy code reacts to the decaying confidence signals
    _, legacy = trajectory(mode, 60, path, 4.0, events=events, smart=False)
    assert max(s for el, s, _ in legacy if 3.0 <= el < 3.3) >= sample_at(legacy, 2.95)


def test_long_loss_expands_after_the_grace_period():
    path = lambda el: (345.0, 320.0)
    events = lambda el: "miss" if 3.0 <= el < 3.6 else None
    _, tr = trajectory("adaptive", 60, path, 4.5, events=events)
    s0 = sample_at(tr, 2.99)
    assert abs(sample_at(tr, 3.2) - s0) < 0.01          # still held (grace 250 ms)
    assert sample_at(tr, 3.58) > s0 + 0.02              # then it opens up


@pytest.mark.parametrize("switch_at", [0.5, 2.0])
def test_target_switch_does_not_jump_the_radius(switch_at):
    c = smart_cfg("adaptive")
    sim = Sim(c, use_crosshair=True)
    vals = []
    for i in range(int(4 * 60)):
        el = i / 60
        x = 345.0 if el < switch_at else 360.0     # a different, still-inside target
        sim.frame(T0 + el, box_at(x, 320.0), same_target=(el != switch_at and True) if abs(el - switch_at) > 1e-9 else False)
        vals.append(sim.scale_log[-1][1])
    assert max_step(vals) < 0.03


def test_mode_change_mid_lock_does_not_jump():
    c = smart_cfg("adaptive")
    sim = Sim(c, use_crosshair=True)
    vals = []
    for i in range(240):
        el = i / 60
        if el >= 2.0:
            c.fov_shrink_mode = "dynamic"
        sim.frame(T0 + el, box_at(345.0, 320.0))
        vals.append(sim.scale_log[-1][1])
    assert max_step(vals) < 0.03


def test_switching_smart_off_and_on_keeps_the_radius_continuous():
    c = smart_cfg("adaptive")
    sim = Sim(c, use_crosshair=True)
    vals = []
    for i in range(360):
        el = i / 60
        c.fov_smart_radius = not (2.0 <= el < 3.0)
        sim.frame(T0 + el, box_at(345.0, 320.0))
        vals.append(sim.scale_log[-1][1])
        if 2.0 <= el < 3.0:
            assert c.fov_diag is None
    assert max_step(vals) < 0.03
    assert c.fov_diag is not None


# ── timing ───────────────────────────────────────────────────────────────────

def _moving(el):
    if el < 1.5:
        return 345.0, 320.0
    if el < 2.5:
        return 345.0 + (el - 1.5) * 90.0, 320.0
    return 435.0 - min(1.0, el - 2.5) * 100.0, 320.0


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_trajectory_is_frame_rate_independent(mode):
    runs = {fps: trajectory(mode, fps, _moving, 4.0)[1] for fps in (30, 60, 144)}
    # irregular timing: +-30 % jitter on the frame times around 60 fps
    seq = [0.0, 0.004, -0.003, 0.005, -0.004, 0.002, -0.002, 0.0]
    runs["jitter"] = trajectory(mode, 60, _moving, 4.0, jitter=lambda i: seq[i % 8])[1]
    for k in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        ref = sample_at(runs[144], k)
        for name in (30, 60, "jitter"):
            assert abs(sample_at(runs[name], k) - ref) < 0.08, (mode, name, k)


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_shrink_never_faster_than_the_configured_duration(mode):
    for fps in (30, 144):
        sim, _ = trajectory(mode, fps, lambda el: (345.0, 320.0), 3.0)
        vals = sim.raw_log                     # unquantised (the int FOV size is a multiple of 1/fov_size)
        span, shrink_s = 0.5, 1.0
        limit = span / shrink_s / fps
        assert max(a - b for a, b in zip(vals, vals[1:])) <= limit * 1.001 + 1e-9


@pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf"), 5.0, 1e-9])
def test_odd_timestamps_are_harmless(bad_dt):
    c = smart_cfg("dynamic")
    sim = Sim(c, use_crosshair=True)
    for i in range(60):
        sim.frame(T0 + i / 60, box_at(345.0, 320.0))
    base = sim.scale_log[-1][1]
    t = T0 + 1.0
    for k in range(5):
        t2 = t + bad_dt if not (isinstance(bad_dt, float) and (math.isnan(bad_dt) or math.isinf(bad_dt))) else bad_dt
        w, h = compute_effective_fov(c, sim.s, t2, crosshair=CROSS)
        assert 1 <= w <= 200 and 1 <= h <= 200
        assert math.isfinite(sim.s.fov_scale) and 0.0 < sim.s.fov_scale <= 1.0
    assert abs(sim.s.fov_scale - base) < 0.5 + 1e-9


@pytest.mark.parametrize("corrupt", ["nan_velocity", "no_box", "no_center", "nan_edge", "stale"])
def test_invalid_tracker_data_is_safe(corrupt):
    c = smart_cfg("dynamic", fov_dynamic_safeguards=True)
    sim = Sim(c, use_crosshair=True)
    for i in range(90):
        sim.frame(T0 + i / 60, box_at(345.0, 320.0))
    tr = sim.s.tracker
    if corrupt == "nan_velocity":
        tr.vx = tr.vy = float("nan")
    elif corrupt == "no_box":
        tr.last_box = None
    elif corrupt == "no_center":
        tr.last_center = None
    elif corrupt == "nan_edge":
        tr.edge_ratio = float("nan")
        tr.conf_ema = float("nan")
    t = T0 + 1.5
    if corrupt == "stale":
        t += 3.0
    for i in range(30):
        w, h = compute_effective_fov(c, sim.s, t + i / 60, crosshair=CROSS)
        assert 1 <= w <= 200
        assert math.isfinite(sim.s.fov_scale)


def test_without_a_crosshair_the_tracker_signals_are_used():
    c = smart_cfg("adaptive")
    sim = Sim(c, use_crosshair=False)
    for i in range(240):
        sim.frame(T0 + i / 60, box_at(345.0, 320.0))
    assert 0.45 < sim.scale_log[-1][1] < 0.7
    assert math.isfinite(sim.s.fov_scale)


# ── switch off / stubs ───────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["off", "fixed", "anchor"])
def test_smart_radius_ignored_outside_adaptive_and_dynamic(mode):
    from core.fov_radius import smart_active
    c = smart_cfg("fixed")
    if mode == "off":
        c.fov_reduce_on_target_enabled = False
    else:
        c.fov_shrink_mode = mode
    assert smart_active(c) is False
    assert smart_active(smart_cfg("adaptive")) is True and smart_active(smart_cfg("dynamic")) is True
    assert smart_active(make_cfg("adaptive")) is False


def test_slew_is_the_shared_helper():
    from core import ai_loop_utils, fov_radius
    assert ai_loop_utils._slew is fov_radius.slew


# ── diagnostics ──────────────────────────────────────────────────────────────

def test_diagnostics_are_published_and_expire():
    from core.fov_radius import diag_dict
    c = smart_cfg("dynamic")
    sim = Sim(c, use_crosshair=True)
    for i in range(120):
        sim.frame(T0 + i / 60, box_at(345.0 + i, 320.0))
    now = T0 + 119 / 60
    d = diag_dict(c, now)
    assert d is not None
    assert set(d) >= {"mode", "radius", "distance", "radial_velocity", "t_boundary", "urgency",
                      "confidence", "uncertainty", "state", "floor", "cap"}
    assert d["mode"] == "dynamic" and d["state"] in ("hold", "shrink", "expand", "grace")
    assert diag_dict(c, now + 5.0) is None                 # stale
    assert diag_dict(make_cfg("dynamic"), now) is None      # never published when off
    json.dumps(d)                                           # plain JSON-serialisable (no inf/NaN)


# ── Follow layer compatibility ───────────────────────────────────────────────

def _follow_cfg(mode, follow):
    return smart_cfg(mode, fov_follow_enabled=follow, afov_source="detection", afov_position="center",
                     afov_offset_x=0, afov_offset_y=0, afov_follow_speed=12.0,
                     afov_lost_behavior="hold", afov_search_radius_pct=150)


def _rs_snapshot(s):
    rs = s.fov_rs
    return (rs.key, rs.filt, rs.phase, rs.dir, rs.box_w, rs.box_h, rs.rebase_scale, s.fov_scale)


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_follow_layer_does_not_change_the_radius(mode):
    from core import anchor_fov as af
    region = {"left": 0, "top": 0, "width": 640, "height": 640}

    def run(follow_of):
        c = _follow_cfg(mode, False)
        sim = Sim(c, use_crosshair=True)
        out, snaps = [], []
        for i in range(300):
            el = i / 60
            c.fov_follow_enabled = follow_of(el)
            x, y = _moving(el)
            b = box_at(x, y)
            sim.frame(T0 + el, b)
            size = (int(sim.eff[0]), int(sim.eff[1]))
            if af.follow_active(c):
                cx, cy, w, h = af.update_anchor_fov(c, sim.s, [b], CROSS[0], CROSS[1], region,
                                                    T0 + el, ext_size=size)
                assert (round(w), round(h)) == size      # the controller consumes the radius as is
            out.append(size)
            snaps.append(_rs_snapshot(sim.s))
        return out, snaps

    off, off_snaps = run(lambda el: False)
    on, on_snaps = run(lambda el: True)
    toggled, tog_snaps = run(lambda el: int(el * 2) % 2 == 0)
    assert off == on == toggled                           # radius: identical whatever Follow does
    assert off_snaps == on_snaps == tog_snaps             # stabiliser state: never touched by Follow


# ── config / schema ──────────────────────────────────────────────────────────

_NEW_FIELDS = {
    "fov_smart_radius": "aim.fov_reduce.smart_radius",
    "fov_max_size_pct": "aim.fov_reduce.max_size_pct",
    "fov_adaptive_shrink_pct": "aim.fov_reduce.adaptive_shrink_pct",
    "fov_adaptive_expand_pct": "aim.fov_reduce.adaptive_expand_pct",
    "fov_radius_smoothing_ms": "aim.fov_reduce.smoothing_ms",
    "fov_dynamic_horizon_ms": "aim.fov_reduce.dynamic_horizon_ms",
}


def test_new_fields_are_persisted_and_preset_eligible():
    from core import config as cm
    from core.config_manager import _AIM_PRESET_FIELDS
    for attr, path in _NEW_FIELDS.items():
        assert cm._FIELD_MAP[attr] == path
        assert attr in _AIM_PRESET_FIELDS            # aim.* -> travels in an aim preset
    assert len(set(cm._FIELD_MAP.values())) == len(cm._FIELD_MAP)    # no duplicated keys


def _real_config():
    from unittest.mock import patch
    from core import config as cm
    with patch.object(cm, "_get_screen_size", return_value=(1920, 1080)):
        return cm.Config()


def test_defaults_keep_the_old_behaviour_and_round_trip():
    c = _real_config()
    assert c.fov_smart_radius is True and c.fov_diag is None      # fresh install: on
    assert (c.fov_max_size_pct, c.fov_adaptive_shrink_pct, c.fov_adaptive_expand_pct,
            c.fov_radius_smoothing_ms, c.fov_dynamic_horizon_ms) == (100.0, 25.0, 75.0, 150, 350)
    c.fov_smart_radius = True
    c.fov_max_size_pct = 80.0
    c.fov_adaptive_shrink_pct = 30.0
    c.fov_adaptive_expand_pct = 70.0
    c.fov_radius_smoothing_ms = 220
    c.fov_dynamic_horizon_ms = 500
    data = c.to_dict()
    assert data["aim"]["fov_reduce"]["smart_radius"] is True
    d = _real_config()
    d.from_dict(data)
    assert (d.fov_smart_radius, d.fov_max_size_pct, d.fov_adaptive_shrink_pct, d.fov_adaptive_expand_pct,
            d.fov_radius_smoothing_ms, d.fov_dynamic_horizon_ms) == (True, 80.0, 30.0, 70.0, 220, 500)
    # from_dict (presets, snapshots) never touches a field the data does not carry
    old = _real_config()
    old.fov_smart_radius = False
    old.from_dict({"aim": {"fov_reduce": {"enabled": True, "mode": "adaptive"}}})
    assert old.fov_smart_radius is False and old.fov_max_size_pct == 100.0
    keep = _real_config()
    keep.from_dict({"aim": {"fov_reduce": {"enabled": True, "mode": "adaptive"}}})
    assert keep.fov_smart_radius is True


def _load_file(tmp_path, data):
    import json
    from core import config as cm
    p = tmp_path / "config.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    c = _real_config()
    assert cm.load_config(c, str(p))
    return c


def test_existing_config_file_without_the_key_keeps_the_original_radius(tmp_path):
    old = _load_file(tmp_path, {"aim": {"fov_reduce": {"enabled": True, "mode": "adaptive"}}})
    assert old.fov_smart_radius is False
    # an explicit saved choice always wins, either way
    on = _load_file(tmp_path, {"aim": {"fov_reduce": {"smart_radius": True}}})
    off = _load_file(tmp_path, {"aim": {"fov_reduce": {"smart_radius": False}}})
    assert on.fov_smart_radius is True and off.fov_smart_radius is False


def test_missing_config_file_is_a_fresh_install_with_smart_radius_on(tmp_path):
    from core import config as cm
    c = _real_config()
    assert cm.load_config(c, str(tmp_path / "nope.json")) is False
    assert c.fov_smart_radius is True


def test_validators_clamp_and_order_the_thresholds():
    from core.config import validate_config
    c = _real_config()
    c.fov_min_size_pct = 60.0
    c.fov_max_size_pct = 20.0            # below the minimum
    c.fov_adaptive_shrink_pct = 50.0
    c.fov_adaptive_expand_pct = 10.0     # below shrink + 5
    c.fov_radius_smoothing_ms = 99999
    c.fov_dynamic_horizon_ms = -5
    validate_config(c)
    assert c.fov_max_size_pct >= c.fov_min_size_pct
    assert c.fov_adaptive_expand_pct >= c.fov_adaptive_shrink_pct + 5.0
    assert c.fov_radius_smoothing_ms == 1000 and c.fov_dynamic_horizon_ms == 100
    c.fov_adaptive_shrink_pct = float("nan")
    c.fov_max_size_pct = float("inf")
    validate_config(c)
    assert c.fov_adaptive_shrink_pct == 25.0 and c.fov_max_size_pct == 100.0


def test_web_schema_covers_the_new_fields():
    from core import web_control_settings as ws
    c = _real_config()
    got = ws.get_tab_settings(c, "inference")
    for attr in _NEW_FIELDS:
        assert attr in got
    ok = ws.apply_tab_settings(c, "inference", {"fov_smart_radius": True, "fov_max_size_pct": 70,
                                                "fov_dynamic_horizon_ms": 400})
    assert ok["ok"] and c.fov_smart_radius is True and c.fov_max_size_pct == 70
    bad = ws.apply_tab_settings(c, "inference", {"fov_dynamic_horizon_ms": 99999})
    assert not bad["ok"] or c.fov_dynamic_horizon_ms <= 1500
    assert not ws.apply_tab_settings(c, "inference", {"fov_max_size_pct": float("nan")})["ok"]
