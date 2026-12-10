"""Anchor FOV micro-jitter: noise-aware conditioning of the centre and of the radius input.

Every scenario runs the real controller through ``fov_sim`` in the order ``ai_loop.py`` uses (the FOV step *before*
the tracker update).  ``BASELINE`` are the numbers the same scenarios gave on commit 1f774e0, before the noise gate
(``tools/bench_fov_modes.py --src <worktree of 1f774e0>``); the tests assert both the absolute result and the gain
over that baseline.  Genuine motion (steady lag, reversal, target switch, irregular frame times) must not be worse.
"""
import math

import pytest

import fov_sim as fs
from core import anchor_fov as af
from core import fov_centre as fc
from core.ai_loop_state import LoopState
from core.target_tracking import TargetTracker

# Measured on 1f774e0 (white noise sigma 1.5 px unless noted; centre std px / step px per frame / width range px)
BASELINE = {
    ("white", 30, "dx50"): (0.47, 0.248, 14), ("white", 60, "dx50"): (0.40, 0.086, 13),
    ("white", 144, "dx50"): (0.23, 0.025, 11), ("quant", 60, "dx50"): (0.42, 0.089, 11),
    ("ar1", 60, "dx50"): (1.16, 0.139, 10), ("bimodal", 60, "dx50"): (2.06, 0.292, 16),
}
LAG_SUSTAINED = 39.86        # 250 px/s, default centre
LAG_SUSTAINED_SMART = 17.11
TURN_LATENCY, TURN_LATENCY_SMART = 0.133, 0.033
PEAK_ERR, PEAK_ERR_SMART = 35.84, 16.42
SWITCH_SETTLE, SWITCH_SETTLE_SMART = 0.40, 0.25


def still(kind, fps, smart=False, sigma=1.5, x=370.0, secs=8.0, **kw):
    c = fs.make_cfg("anchor", afov_smart_tracking=smart)
    return fs.still_metrics(fs.simulate("anchor", fs.still(x, 320.0), fps=fps, secs=secs, cfg=c,
                                        noise=(kind, sigma), **kw))


# ── stationary target ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("smart", [False, True])
@pytest.mark.parametrize("fps,std_max,step_max", [(30, 0.30, 0.06), (60, 0.25, 0.03), (144, 0.20, 0.012)])
def test_white_detector_noise_no_longer_moves_the_centre(fps, std_max, step_max, smart):
    m = still("white", fps, smart)
    base = BASELINE[("white", fps, "dx50")]
    assert max(m["cx_std"], m["cy_std"]) <= std_max and m["c_step"] <= step_max
    assert max(m["cx_std"], m["cy_std"]) <= 0.65 * base[0] and m["c_step"] <= 0.35 * base[1]


@pytest.mark.parametrize("smart", [False, True])
def test_integer_pixel_boxes_are_just_as_quiet(smart):
    m = still("quant", 60, smart)
    assert max(m["cx_std"], m["cy_std"]) <= 0.25 and m["c_step"] <= 0.03


def test_correlated_wander_is_reduced_and_never_made_worse():
    m = still("ar1", 60)
    base = BASELINE[("ar1", 60, "dx50")]
    assert max(m["cx_std"], m["cy_std"]) <= 0.85 and max(m["cx_std"], m["cy_std"]) <= 0.75 * base[0]
    assert m["c_step"] <= 0.5 * base[1]


def test_box_flipping_between_two_positions_is_not_made_worse():
    """The hardest shape: a flip of +-3 px that persists for ~0.2 s looks like motion. The gate then degrades to
    pass-through (the old behaviour) rather than hiding it."""
    m = still("bimodal", 60)
    base = BASELINE[("bimodal", 60, "dx50")]
    assert max(m["cx_std"], m["cy_std"]) <= 1.05 * base[0] and m["c_step"] <= 1.1 * base[1]


@pytest.mark.parametrize("kind", ["white", "quant", "ar1"])
@pytest.mark.parametrize("fps", [30, 60, 144])
def test_radius_no_longer_pulses_on_a_still_target(kind, fps):
    """The FOV width swung 10-17 px on a still target because the distance rule read the raw box centre."""
    m = still(kind, fps)
    assert m["w_range"] <= (6 if kind == "ar1" else 5)
    if kind != "ar1":
        assert m["w_range"] < BASELINE[("white", fps, "dx50")][2]


@pytest.mark.parametrize("src", ["detection", "tracker"])
def test_tracker_source_no_longer_amplifies_the_noise(src):
    """The tracker source extrapolated one frame of the last raw step (2*x[n-1] - x[n-2], noise x2.2)."""
    c = fs.make_cfg("anchor", afov_source=src)
    m = fs.still_metrics(fs.simulate("anchor", fs.still(370.0, 320.0), secs=8.0, cfg=c, noise=("white", 1.5)))
    assert max(m["cx_std"], m["cy_std"]) <= 0.3 and m["c_step"] <= 0.03 and m["w_range"] <= 5


def test_top_and_bottom_anchor_positions_with_box_size_noise():
    """With the box top/bottom as the anchor the height noise lands directly on y."""
    import random
    for pos in ("top", "bottom"):
        c = fs.make_cfg("anchor", afov_position=pos)
        s = LoopState()
        s.tracker = TargetTracker()
        rnd = random.Random(5)
        ys = []
        for i in range(480):
            t = fs.T0 + (i + 1) / 60.0
            h = 80.0 + rnd.gauss(0.0, 3.0)
            b = [350.0, 300.0 - h / 2, 390.0, 300.0 + h / 2]
            r = af.update_anchor_fov(c, s, [b], 320.0, 320.0, fs.REGION, t)
            s.tracker.on_match(t, b, 0.9, same_target=s.locked_box is not None)
            s.locked_box = b
            ys.append(r[1])
        tail = ys[150:]
        assert max(tail) - min(tail) < 1.5            # raw anchor y moves by +-3 px, the FOV centre by < 1.5 px


# ── genuine motion must not be slower or less responsive ──────────────────────────────────────────

def moving(v, smart, secs=2.4, x0=150.0, **kw):
    c = fs.make_cfg("anchor", afov_smart_tracking=smart)
    return fs.simulate("anchor", fs.constant_velocity(v, x0=x0), secs=secs, cfg=c, noise=("white", 1.0), **kw)


@pytest.mark.parametrize("smart,lag_max", [(False, 41.9), (True, 19.1)])
def test_sustained_motion_trails_by_the_same_distance(smart, lag_max):
    lag = fs.steady_lag(moving(250.0, smart), 1.6, 2.2)
    assert lag <= lag_max and lag >= (LAG_SUSTAINED if not smart else LAG_SUSTAINED_SMART) - 3.0


@pytest.mark.parametrize("smart", [False, True])
def test_slow_motion_is_followed_without_stair_stepping(smart):
    tr = moving(20.0, smart)
    mean_step = 20.0 / 60.0
    assert fs.steady_lag(tr, 1.6, 2.2) <= 3.5
    assert fs.max_step(tr, 0.5) <= 3.0 * mean_step + 0.1


@pytest.mark.parametrize("v,extra", [(10.0, 3.2), (20.0, 1.0), (50.0, 1.5), (120.0, 0.5)])
def test_motion_starting_from_rest_is_picked_up_within_a_couple_of_pixels(v, extra):
    """Worst extra lag at the onset of slow motion (the gate holds until the move is clearly more than jitter):
    1f774e0 had 1.9 / 3.3 / 7.5 / 17.5 px at 10 / 20 / 50 / 120 px/s."""
    base = {10.0: 1.93, 20.0: 3.30, 50.0: 7.54, 120.0: 17.49}[v]
    c = fs.make_cfg("anchor")
    tr = fs.simulate("anchor", lambda el: (300.0 + max(0.0, el - 3.0) * v, 300.0), secs=6.0, cfg=c, noise=("white", 1.5))
    worst = max(tr.tx[i] - tr.cx[i] for i in range(tr.idx(3.0), tr.idx(4.5)))
    assert worst <= base + extra


@pytest.mark.parametrize("smart", [False, True])
def test_a_reversal_is_followed_as_fast_as_before(smart):
    rev = fs.reversal(250.0, x0=250.0, t_turn=1.2)
    c = fs.make_cfg("anchor", afov_smart_tracking=smart)
    tr = fs.simulate("anchor", rev, secs=3.0, cfg=c, noise=("white", 1.0))
    lat = fs.turn_latency(tr, 1.2)
    peak = fs.peak_error(tr, 1.2, 2.2)
    assert lat <= (TURN_LATENCY_SMART if smart else TURN_LATENCY) + 0.03
    assert peak <= (PEAK_ERR_SMART if smart else PEAK_ERR) + 2.0


@pytest.mark.parametrize("smart", [False, True])
def test_a_new_target_is_reached_as_fast_as_before(smart):
    c = fs.make_cfg("anchor", afov_smart_tracking=smart)
    tr = fs.simulate("anchor", fs.still(300.0, 300.0), secs=3.0, cfg=c, noise=("white", 1.0),
                     switch=(1.0, fs.still(470.0, 300.0)))
    settle = fs.settle_time(tr, 1.0, lambda el: 470.0, tol=8.0)
    assert settle <= (SWITCH_SETTLE_SMART if smart else SWITCH_SETTLE) + 0.03


def test_the_gate_does_not_hold_the_old_target_after_a_switch():
    c = fs.make_cfg("anchor")
    tr = fs.simulate("anchor", fs.still(300.0, 300.0), secs=2.5, cfg=c, noise=("white", 1.5),
                     switch=(1.0, fs.still(340.0, 300.0)))          # a close new target: under 6 sigma away
    assert abs(tr.cx[-1] - 340.0) < 2.0


def test_reacquisition_after_a_gap_follows_the_target_to_its_new_place():
    s = LoopState()
    s.tracker = TargetTracker()
    c = fs.make_cfg("anchor")
    t = fs.T0
    for i in range(240):
        t = fs.T0 + (i + 1) / 60.0
        b = [280.0, 280.0, 320.0, 360.0]
        r = af.update_anchor_fov(c, s, [b], 320.0, 320.0, fs.REGION, t)
        s.tracker.on_match(t, b, 0.9, same_target=s.locked_box is not None)
        s.locked_box = b
    for i in range(36):                                                    # 0.6 s without detections
        t += 1 / 60.0
        s.tracker.on_miss(t)
        s.locked_box = None
        af.update_anchor_fov(c, s, [], 320.0, 320.0, fs.REGION, t)
    for i in range(120):                                                   # back, 60 px further right
        t += 1 / 60.0
        b = [340.0, 280.0, 380.0, 360.0]
        r = af.update_anchor_fov(c, s, [b], 320.0, 320.0, fs.REGION, t)
        s.tracker.on_match(t, b, 0.9, same_target=True)
        s.locked_box = b
    assert abs(r[0] - 360.0) < 1.5


@pytest.mark.parametrize("smart", [False, True])
def test_confidence_fluctuation_does_not_move_the_centre(smart):
    c1 = fs.make_cfg("anchor", afov_smart_tracking=smart)
    c2 = fs.make_cfg("anchor", afov_smart_tracking=smart)
    a = fs.simulate("anchor", fs.constant_velocity(60.0, x0=200.0), secs=3.0, cfg=c1, conf_sigma=0.05)
    b = fs.simulate("anchor", fs.constant_velocity(60.0, x0=200.0), secs=3.0, cfg=c2, conf_sigma=0.2)
    assert max(abs(x - y) for x, y in zip(a.cx, b.cx)) < 0.5


# ── irregular frame times, stalls, bad input ─────────────────────────────────────────────────────

def test_irregular_frame_times_and_stalls_do_not_add_jumps_or_lag():
    tr = fs.simulate("anchor", fs.constant_velocity(150.0, x0=150.0), secs=4.0, dt_jitter=0.4,
                     stalls={90: 0.12, 150: 0.12}, noise=("white", 1.0))
    assert fs.steady_lag(tr, 2.0, 3.8) <= 29.5 and fs.max_step(tr, 0.5) <= 32.0


def test_irregular_frame_times_do_not_make_a_still_target_jitter():
    tr = fs.simulate("anchor", fs.still(370.0, 320.0), secs=8.0, dt_jitter=0.4, stalls={200: 0.15, 300: 0.15},
                     noise=("white", 1.5))
    m = fs.still_metrics(tr)
    assert max(m["cx_std"], m["cy_std"]) <= 0.3 and m["c_step"] <= 0.04


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_box_never_corrupts_the_centre(bad):
    c = fs.make_cfg("anchor")
    s = LoopState()
    s.tracker = TargetTracker()
    r = None
    for i in range(120):
        t = fs.T0 + (i + 1) / 60.0
        b = [350.0, 280.0, 390.0, 360.0] if i != 60 else [bad, 280.0, bad, 360.0]
        r = af.update_anchor_fov(c, s, [b], 320.0, 320.0, fs.REGION, t)
        assert all(math.isfinite(v) for v in r)
        if i != 60:
            s.tracker.on_match(t, b, 0.9, same_target=s.locked_box is not None)
            s.locked_box = b
    assert abs(r[0] - 370.0) < 1.0


# ── prediction / lead stability (Smart Centre Tracking) ───────────────────────────────────────────

def _smart_controller():
    c = fs.make_cfg("anchor", afov_smart_tracking=True)
    ctrl = af.AnchorFovController()
    ctrl.params.load(c)
    return ctrl


def test_the_lead_may_rise_only_gradually_but_is_cut_at_once():
    ctrl = _smart_controller()
    ctrl.lead_cap_px = 60.0
    ctrl.motion.valid, ctrl.motion.rel, ctrl.motion.lock_id = True, 1.0, 1
    ctrl.m_lock_id, ctrl.lead_w = 1, 1.0
    ctrl.motion.vx, ctrl.motion.vy = 600.0, 0.0
    dt = 1.0 / 60.0
    prev = 0.0
    for _ in range(40):
        ctrl._update_lead(dt)
        assert ctrl.lead_x - prev <= fc.LEAD_RISE_PX_S * dt + 1e-9      # never a lunge
        prev = ctrl.lead_x
    assert prev > 20.0                                                   # but it does get there
    ctrl.motion.vx = 0.0                                                 # the target stops: cut in one frame
    ctrl._update_lead(dt)
    assert ctrl.lead_x == 0.0


def test_a_still_state_gates_the_tracker_velocity_so_noise_makes_no_lead():
    c = fs.make_cfg("anchor", afov_smart_tracking=True)
    s = LoopState()
    s.tracker = TargetTracker()
    nz = fs.Noise("white", 3.0, 9)
    leads = []
    for i in range(600):
        t = fs.T0 + (i + 1) / 144.0
        a, b = nz.sample()
        box = [380.0 + a - 20, 300.0 + b - 40, 380.0 + a + 20, 300.0 + b + 40]
        af.update_anchor_fov(c, s, [box], 320.0, 320.0, fs.REGION, t)
        s.tracker.on_match(t, box, 0.9, same_target=s.locked_box is not None)
        s.locked_box = box
        leads.append(math.hypot(s.afov.lead_x, s.afov.lead_y))
    assert max(leads[200:]) < 0.5


def test_the_velocity_dead_zone_grows_with_noise_and_frame_rate():
    class Tr:
        locked, last_update_t, lock_id, state = True, fs.T0, 1, None
        vx, vy, inst_vx, inst_vy = 90.0, 0.0, 90.0, 0.0
        conf_ema = hit_ema = stab_ema = 1.0
        turn_ema = 0.0

        @staticmethod
        def lost_duration(now):
            return 0.0

    m = fc.TrackMotion()
    fc.fill_motion(m, Tr, fs.T0, 0.0)
    plain = m.vx
    fc.fill_motion(m, Tr, fs.T0, 70.0)
    assert plain == pytest.approx(90.0 - fc.V_DEAD_PX_S) and m.vx == pytest.approx(20.0)
    fc.fill_motion(m, Tr, fs.T0, 100.0)
    assert m.vx == 0.0


# ── diagnostics ──────────────────────────────────────────────────────────────────────────────────

def test_diagnostics_publish_raw_conditioned_centre_and_state():
    c = fs.make_cfg("anchor", afov_smart_tracking=True)
    tr = fs.simulate("anchor", fs.still(370.0, 320.0), secs=3.0, cfg=c, noise=("white", 1.5))
    d = c.afov_diag
    assert d is tr.state.afov.diag
    row = d.as_dict()
    assert set(row) >= {"raw_x", "raw_y", "cond_x", "cond_y", "sigma", "moving", "vx", "vy", "lead_x", "lead_y",
                        "rel", "cx", "cy", "radius"}
    assert all(math.isfinite(float(v)) for v in row.values())
    assert row["cx"] == tr.cx[-1] and row["cy"] == tr.cy[-1]
    assert row["radius"] == pytest.approx(tr.w[-1] / 2.0, abs=0.51)
    assert abs(row["cond_x"] - 370.0) < 2.0 and 0.5 <= row["sigma"] <= 6.0 and row["moving"] is False
    assert "AnchorFOV" in d.line() and "still" in d.line()


def test_diagnostics_show_moving_state_and_lead_for_a_moving_target():
    c = fs.make_cfg("anchor", afov_smart_tracking=True)
    fs.simulate("anchor", fs.constant_velocity(200.0, x0=100.0), secs=2.0, cfg=c, noise=("white", 1.0))
    d = c.afov_diag
    assert d.moving is True and d.vx > 100.0 and d.lead_x > 5.0 and d.cond_x == pytest.approx(d.raw_x, abs=3.0)
