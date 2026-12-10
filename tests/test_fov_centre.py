"""FovCentreController: the centre half of the Anchor FOV controller (core/fov_centre.py).

The controller was extracted from ``AnchorFovController`` without changing behaviour.  The golden file
``fov_centre_golden.json`` was recorded from the code *before* the extraction; every scenario here replays
the public entry points (``update_anchor_fov`` / ``compute_effective_fov``) and must reproduce it bit for bit.
Pure Python, runs without Qt/numpy.
"""
import hashlib
import json
import math
import os
from types import SimpleNamespace

import pytest

from core import anchor_fov as af
from core.ai_loop_state import LoopState
from core.ai_loop_utils import compute_effective_fov, filter_boxes_by_fov
from core.target_tracking import TargetTracker

CROSS = (320.0, 320.0)
REGION = {"left": 0, "top": 0, "width": 640, "height": 640}
T0 = 1000.0
_GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "fov_centre_golden.json")


# ── scenario driver (public API only, so it also ran against the pre-extraction code) ──────────

def make_cfg(mode="anchor", follow=False, **kw):
    c = SimpleNamespace(
        fov_reduce_on_target_enabled=(mode != "off"), fov_shrink_mode=("fixed" if mode == "off" else mode),
        fov_follow_enabled=follow,
        fov_size=200, fov_height=200, crosshairX=320, crosshairY=320,
        fov_min_size_pct=50, fov_min_size_duration=0.5, fov_recovery_duration_ms=300,
        fov_expand_delay_ms=0, fov_circle_filter_enabled=False,
        min_confidence=0.5, tracking_confidence=0.0, lock_persistence_ms=250, lost_target_timeout_ms=1500,
        afov_source="detection", afov_position="center", afov_offset_x=0, afov_offset_y=0,
        afov_follow_speed=12.0, afov_lost_behavior="hold", afov_search_radius_pct=150,
        afov_radius_mode="distance")
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def new_state():
    s = LoopState()
    s.tracker = TargetTracker()
    return s


def box_at(x, y, w=40.0, h=80.0):
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def target_path(el):
    """x, y of the target at ``el`` seconds: still, moving out, back, still."""
    if el < 0.8:
        return 360.0, 300.0
    if el < 1.6:
        return 360.0 + (el - 0.8) * 150.0, 300.0 - (el - 0.8) * 40.0
    if el < 2.4:
        return 480.0 - (el - 1.6) * 120.0, 268.0 + (el - 1.6) * 30.0
    return 384.0, 292.0


def step(c, s, t, el, *, feed_tracker=True, conf=0.9):
    """One loop iteration exactly as ai_loop.py does it: lock present until 2.8 s, gone until 3.4 s, back after."""
    x, y = target_path(el)
    gone = 2.8 <= el < 3.4
    boxes = [] if gone else [box_at(x, y), box_at(560.0, 90.0)]
    locked = None if gone else box_at(x, y)
    s.locked_box = locked
    if feed_tracker:
        if locked is not None:
            s.tracker.on_match(t, locked, conf, same_target=(s.tracker.last_box is not None))
        elif s.tracker.locked:
            s.tracker.on_miss(t)
    confs = [conf] * len(boxes)
    if af.anchor_fov_active(c):
        return af.update_anchor_fov(c, s, boxes, CROSS[0], CROSS[1], REGION, t, confidences=confs)
    size = compute_effective_fov(c, s, t, crosshair=CROSS)
    if af.follow_active(c):
        return af.update_anchor_fov(c, s, boxes, CROSS[0], CROSS[1], REGION, t, confidences=confs, ext_size=size)
    af.clear_anchor_fov(c, s)
    return CROSS[0], CROSS[1], size[0], size[1]


def run_scenario(c, fps, seconds=4.0, **kw):
    s = new_state()
    dt = 1.0 / fps
    out = []
    for i in range(int(seconds * fps)):
        out.append(step(c, s, T0 + i * dt, i * dt, **kw))
    return s, out


SCENARIOS = {}
for _src in ("detection", "tracker", "manual"):
    for _lost in ("hold", "return", "search"):
        SCENARIOS[f"anchor-{_src}-{_lost}"] = dict(mode="anchor", afov_source=_src, afov_lost_behavior=_lost,
                                                   afov_offset_x=6, afov_offset_y=-4)
SCENARIOS["anchor-fixed-radius"] = dict(mode="anchor", afov_radius_mode="fixed", afov_lost_behavior="search")
SCENARIOS["anchor-top-position"] = dict(mode="anchor", afov_position="top", afov_follow_speed=30.0)
for _mode in ("adaptive", "dynamic"):
    for _smart in (False, True):
        for _src in ("detection", "tracker"):
            SCENARIOS[f"follow-{_mode}-{_src}-{'smart' if _smart else 'plain'}"] = dict(
                mode=_mode, follow=True, afov_source=_src, fov_smart_radius=_smart,
                afov_lost_behavior="search" if _src == "tracker" else "return")
    SCENARIOS[f"nofollow-{_mode}"] = dict(mode=_mode, follow=False)
SCENARIOS["fixed"] = dict(mode="fixed", follow=True)
SCENARIOS["off"] = dict(mode="off", follow=True)

FPS = (30, 60, 144)


def scenario_names():
    return [f"{n}@{f}" for n in SCENARIOS for f in FPS]


def record(name_fps):
    name, fps = name_fps.rsplit("@", 1)
    c = make_cfg(**SCENARIOS[name])
    _, out = run_scenario(c, int(fps))
    flat = [v for row in out for v in row]
    digest = hashlib.sha256(json.dumps(flat).encode()).hexdigest()
    k = max(1, len(out) // 40)
    return {"sha256": digest, "n": len(out), "samples": [list(r) for r in out[::k]]}


def _golden():
    with open(_GOLDEN_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ── extraction parity ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name_fps", scenario_names())
def test_trajectory_matches_pre_extraction_golden(name_fps):
    gold = _golden()[name_fps]
    got = record(name_fps)
    assert got["n"] == gold["n"]
    assert got["samples"] == gold["samples"]
    assert got["sha256"] == gold["sha256"]


# ── structure: the centre is shared, the radius is not ──────────────────────────────────────────

def test_anchor_controller_is_the_shared_centre_controller_plus_a_radius():
    from core.fov_centre import FovCentreController, FovCentreParams
    ctrl = af.AnchorFovController()
    assert isinstance(ctrl, FovCentreController) and isinstance(ctrl.params, FovCentreParams)
    assert not hasattr(FovCentreController(), "radius")           # the centre controller never owns a radius
    # every pre-extraction public name is still importable from anchor_fov
    for name in ("AnchorSample", "anchor_point", "resolve_detection_anchor", "resolve_tracker_anchor",
                 "resolve_manual_anchor", "resolve_closest_anchor", "PH_FOLLOW", "PH_GRACE", "PH_HOLD",
                 "PH_RETURN", "PH_SEARCH", "SOURCES", "POSITIONS", "LOST_MODES", "MAX_SPEED_PX_S",
                 "LOST_DELAY_S", "AnchorFovParams", "AnchorFovController", "update_anchor_fov"):
        assert hasattr(af, name), name


def locked_frame(c, s, t, el, *, ext=None):
    """Lock present the whole time (so the centre never depends on the radius)."""
    x, y = target_path(el)
    b = box_at(x, y)
    s.locked_box = b
    s.tracker.on_match(t, b, 0.9, same_target=(s.tracker.last_box is not None))
    return af.update_anchor_fov(c, s, [b], CROSS[0], CROSS[1], REGION, t, ext_size=ext)


@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("source", ["detection", "tracker"])
def test_anchor_centre_equals_a_bare_centre_controller(fps, source):
    from core.fov_centre import FovCentreController
    c = make_cfg(afov_source=source)
    s, bare_s = new_state(), new_state()
    bare = FovCentreController()
    for i in range(int(2.0 * fps)):
        t, el = T0 + i / fps, i / fps
        cx, cy, _, _ = locked_frame(c, s, t, el)
        x, y = target_path(el)
        bare_s.locked_box = box_at(x, y)
        bare_s.tracker.on_match(t, bare_s.locked_box, 0.9, same_target=(bare_s.tracker.last_box is not None))
        bare.params.load(c)
        bare.resolve(bare_s, [bare_s.locked_box], None, CROSS[0], CROSS[1], bare.cx, bare.cy, 100.0, 100.0, t)
        bare.advance(t, CROSS[0], CROSS[1], (0.0, 0.0, 640.0, 640.0))
        assert (cx, cy) == (bare.cx, bare.cy)


@pytest.mark.parametrize("variant", [
    dict(afov_radius_mode="fixed"), dict(fov_min_size_pct=20), dict(fov_size=300, fov_height=300),
    dict(afov_lost_behavior="search")])
def test_anchor_centre_does_not_depend_on_the_radius(variant):
    ref_c, var_c = make_cfg(), make_cfg(**variant)
    ref_s, var_s = new_state(), new_state()
    for i in range(240):
        t, el = T0 + i / 60.0, i / 60.0
        ref = locked_frame(ref_c, ref_s, t, el)
        var = locked_frame(var_c, var_s, t, el)
        assert ref[:2] == var[:2]


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
@pytest.mark.parametrize("smart", [False, True])
def test_follow_centre_does_not_depend_on_the_radius_algorithm(mode, smart):
    """Same centre whatever radius Adaptive/Dynamic/Smart Radius computes: the centre never reads it."""
    base_c = make_cfg(mode, follow=True)
    other_c = make_cfg(mode, follow=True, fov_smart_radius=smart, fov_min_size_pct=30)
    a, b = new_state(), new_state()
    for i in range(240):
        t, el = T0 + i / 60.0, i / 60.0
        sa = compute_effective_fov(base_c, a, t, crosshair=CROSS)
        sb = compute_effective_fov(other_c, b, t, crosshair=CROSS)
        x, y = target_path(el)
        for st in (a, b):
            st.locked_box = box_at(x, y)
            st.tracker.on_match(t, st.locked_box, 0.9, same_target=(st.tracker.last_box is not None))
        ra = af.update_anchor_fov(base_c, a, [box_at(x, y)], CROSS[0], CROSS[1], REGION, t, ext_size=sa)
        rb = af.update_anchor_fov(other_c, b, [box_at(x, y)], CROSS[0], CROSS[1], REGION, t, ext_size=sb)
        assert ra[:2] == rb[:2]


# ── Follow never touches the radius state ─────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
@pytest.mark.parametrize("smart", [False, True])
def test_toggling_follow_never_changes_the_radius_or_its_state(mode, smart):
    always = make_cfg(mode, follow=True, fov_smart_radius=smart)
    toggled = make_cfg(mode, follow=True, fov_smart_radius=smart)
    plain = make_cfg(mode, follow=False, fov_smart_radius=smart)
    sa, st, sp = new_state(), new_state(), new_state()
    for i in range(360):
        t, el = T0 + i / 60.0, i / 60.0
        toggled.fov_follow_enabled = (i // 25) % 2 == 0
        ra = step(always, sa, t, el)
        rt = step(toggled, st, t, el)
        step(plain, sp, t, el)
        assert ra[2:] == rt[2:]                       # the radius the loop uses, with Follow on or toggling
        assert sa.fov_scale == st.fov_scale == sp.fov_scale
        assert sa.fov_rs.__class__ is st.fov_rs.__class__
        assert sa.fov_rs.diag.as_dict() == st.fov_rs.diag.as_dict() == sp.fov_rs.diag.as_dict()
    assert sa.fov_scale == sp.fov_scale


def test_follow_off_adaptive_dynamic_stay_crosshair_centred_and_create_no_controller():
    for mode in ("adaptive", "dynamic", "fixed", "off"):
        c, s = make_cfg(mode, follow=False), new_state()
        for i in range(120):
            cx, cy, _, _ = step(c, s, T0 + i / 60.0, i / 60.0)
            assert (cx, cy) == CROSS
        assert s.afov is None
        assert af.fov_center(c) == CROSS and getattr(c, "afov_active", False) is False


@pytest.mark.parametrize("mode", ["fixed", "off"])
def test_fixed_and_off_ignore_the_follow_switch(mode):
    c, s = make_cfg(mode, follow=True), new_state()
    for i in range(120):
        cx, cy, w, h = step(c, s, T0 + i / 60.0, i / 60.0)
        assert (cx, cy) == CROSS
    assert s.afov is None and not af.fov_controller_active(c)


def test_mode_switching_resets_and_republishes_cleanly():
    c, s = make_cfg("anchor"), new_state()
    for i in range(60):
        step(c, s, T0 + i / 60.0, i / 60.0)
    assert s.afov.initialised and c.afov_active and c.fov_center_x is not None
    c.fov_shrink_mode = "adaptive"; c.fov_follow_enabled = True        # anchor -> adaptive + follow
    for i in range(60, 120):
        step(c, s, T0 + i / 60.0, i / 60.0)
    assert c.afov_active and af.follow_active(c)
    c.fov_shrink_mode = "fixed"                                         # -> fixed: controller state cleared
    step(c, s, T0 + 2.0, 2.0)
    assert not s.afov.initialised and c.afov_active is False and c.fov_center_x is None
    assert af.fov_center(c) == CROSS
    c.fov_shrink_mode = "anchor"                                        # back: starts at the crosshair, no jump
    out = step(c, s, T0 + 2.1, 2.1)
    assert (out[0], out[1]) == CROSS


# ── sources, loss and reacquisition ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("source", ["detection", "tracker"])
def test_detection_and_tracker_sources_converge_on_the_target(source):
    c, s = make_cfg(afov_source=source, afov_follow_speed=30.0), new_state()
    for i in range(120):
        out = locked_frame(c, s, T0 + i / 60.0, 3.0)        # el=3.0 -> a still target at (384, 292)
    assert out[0] == pytest.approx(384.0, abs=1.0) and out[1] == pytest.approx(292.0, abs=1.0)


def test_manual_source_sits_at_crosshair_plus_offset_whatever_the_target_does():
    c, s = make_cfg(afov_source="manual", afov_offset_x=40, afov_offset_y=-25, afov_follow_speed=30.0), new_state()
    for i in range(240):
        out = locked_frame(c, s, T0 + i / 60.0, i / 60.0)
    assert out[0] == pytest.approx(360.0, abs=0.5) and out[1] == pytest.approx(295.0, abs=0.5)


@pytest.mark.parametrize("behavior,phase", [("hold", af.PH_HOLD), ("return", af.PH_RETURN), ("search", af.PH_SEARCH)])
def test_loss_phases_and_reacquisition(behavior, phase):
    c, s = make_cfg(afov_lost_behavior=behavior, afov_follow_speed=30.0), new_state()
    t = T0
    for i in range(90):
        t = T0 + i / 60.0
        step(c, s, t, 2.5)                                      # target present (still)
    held = (s.afov.cx, s.afov.cy)
    for i in range(90, 120):
        t = T0 + i / 60.0
        step(c, s, t, 3.0)                                      # el 3.0 is inside the "gone" window
    assert s.afov.lost and s.afov.phase == phase
    if behavior == "return":
        assert math.hypot(s.afov.cx - CROSS[0], s.afov.cy - CROSS[1]) < math.hypot(held[0] - CROSS[0], held[1] - CROSS[1])
    else:
        assert (s.afov.cx, s.afov.cy) == pytest.approx(held, abs=2.0)
    for i in range(120, 240):
        t = T0 + i / 60.0
        step(c, s, t, 3.6)                                      # target back
    assert not s.afov.lost and s.afov.phase == af.PH_FOLLOW


def test_target_switch_never_moves_the_centre_faster_than_the_speed_cap():
    c, s = make_cfg(afov_follow_speed=100.0), new_state()
    prev, worst = None, 0.0
    for i in range(240):
        t = T0 + i / 60.0
        x = 120.0 if i < 120 else 560.0                          # a different target appears far away
        b = box_at(x, 300.0)
        s.locked_box = b
        s.tracker.on_match(t, b, 0.9, same_target=(i != 120))
        cx, cy, _, _ = af.update_anchor_fov(c, s, [b], CROSS[0], CROSS[1], REGION, t)
        if prev is not None:
            worst = max(worst, math.hypot(cx - prev[0], cy - prev[1]))
        prev = (cx, cy)
    assert worst <= af.MAX_SPEED_PX_S / 60.0 + 1e-6
    assert prev[0] == pytest.approx(560.0, abs=1.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0, 50.0])
def test_bad_timestamps_never_poison_the_centre(bad):
    c, s = make_cfg(), new_state()
    for i in range(30):
        locked_frame(c, s, T0 + i / 60.0, 1.0)
    before = (s.afov.cx, s.afov.cy)
    t_bad = bad if not math.isfinite(bad) else (T0 + 0.5 + bad if bad >= 0 else T0 - 1.0)
    locked_frame(c, s, t_bad, 1.0)
    assert math.isfinite(s.afov.cx) and math.isfinite(s.afov.cy)
    assert math.hypot(s.afov.cx - before[0], s.afov.cy - before[1]) < 50.0
    locked_frame(c, s, T0 + 0.6, 1.0)
    assert math.isfinite(s.afov.cx) and math.isfinite(s.afov.sx)


@pytest.mark.parametrize("source", ["detection", "tracker", "manual"])
def test_missing_tracker_or_boxes_do_not_raise(source):
    c = make_cfg(afov_source=source)
    s = SimpleNamespace(afov=None, locked_box=None)          # no tracker attribute at all
    for i in range(10):
        af.update_anchor_fov(c, s, [], CROSS[0], CROSS[1], REGION, T0 + i / 60.0)
        af.update_anchor_fov(c, s, [box_at(300, 300)], CROSS[0], CROSS[1], REGION, T0 + i / 60.0 + 0.001)
    assert math.isfinite(s.afov.cx)


# ── frame-rate independence ───────────────────────────────────────────────────────────────────

def test_centre_is_frame_rate_independent_for_a_still_target():
    ends = []
    for fps in FPS:
        c, s = make_cfg(afov_follow_speed=12.0), new_state()
        for i in range(int(1.5 * fps)):
            out = locked_frame(c, s, T0 + i / fps, 3.0)
        ends.append(out[:2])
    for e in ends[1:]:
        assert e == pytest.approx(ends[0], abs=1.0)


def test_centre_lag_is_similar_at_30_60_and_144_fps_for_a_moving_target():
    lags = []
    for fps in FPS:
        t_end = 1.4
        # a constant-velocity target (150 px/s) for 1.4 s
        c, s = make_cfg(afov_follow_speed=12.0), new_state()
        for i in range(int(t_end * fps) + 1):
            t = T0 + i / fps
            b = box_at(100.0 + 150.0 * (i / fps), 300.0)
            s.locked_box = b
            s.tracker.on_match(t, b, 0.9, same_target=(s.tracker.last_box is not None))
            out = af.update_anchor_fov(c, s, [b], CROSS[0], CROSS[1], REGION, t)
        lags.append(100.0 + 150.0 * (int(t_end * fps) / fps) - out[0])
    assert max(lags) - min(lags) < 4.0


# ── compatibility ────────────────────────────────────────────────────────────────────────────

def test_follow_with_smart_radius_keeps_publishing_the_radius_diagnostics():
    from core import fov_radius
    c, s = make_cfg("adaptive", follow=True, fov_smart_radius=True), new_state()
    for i in range(60):
        step(c, s, T0 + i / 60.0, i / 60.0)
    d = fov_radius.diag_dict(c, T0 + 59 / 60.0)
    assert isinstance(d, dict) and "radius" in d and c.fov_diag is s.fov_rs.diag


def test_filter_uses_the_published_centre_and_radius():
    c, s = make_cfg(), new_state()
    for i in range(120):
        cx, cy, w, h = step(c, s, T0 + i / 60.0, 2.5)
    near = box_at(cx, cy)
    far = box_at(cx + w, cy + h)
    boxes, _ = filter_boxes_by_fov([near, far], [0.9, 0.9], cx, cy, w, c, fov_height=h)
    assert boxes == [near]
