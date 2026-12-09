"""Follow layer: Adaptive / Dynamic FOV that also moves the FOV centre (core/anchor_fov.py).

``fov_follow_enabled`` keeps the size from ``compute_effective_fov()`` and lets the Anchor FOV
controller move the centre (Movement / Lost / Anchor settings).  Pure Python.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core import anchor_fov as af
from core.ai_loop_utils import (active_retention_fov, compute_effective_fov, filter_boxes_by_fov,
                                resolve_retained_lock)
from core.ai_loop_state import LoopState

CROSS = (320.0, 320.0)
REGION = {"left": 0, "top": 0, "width": 640, "height": 640}
T0 = 1000.0


def cfg(mode="adaptive", follow=True, **kw):
    c = SimpleNamespace(
        fov_reduce_on_target_enabled=True, fov_shrink_mode=mode, fov_follow_enabled=follow,
        fov_size=200, fov_height=200, crosshairX=320, crosshairY=320,
        fov_min_size_pct=50, fov_min_size_duration=0.0, fov_recovery_duration_ms=0,
        fov_expand_delay_ms=0,
        afov_source="detection", afov_position="center", afov_offset_x=0, afov_offset_y=0,
        afov_follow_speed=12.0, afov_lost_behavior="hold", afov_search_radius_pct=150,
        fov_circle_filter_enabled=False)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def box_at(x, y, w=40.0, h=80.0):
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def frame(c, s, boxes, locked, t):
    """One loop iteration exactly as ai_loop.py does it for the non-anchor branch."""
    s.locked_box = locked
    if locked is not None:
        s.tracker.on_match(t, locked, 0.9, same_target=(s.tracker.last_box is not None))
    size = compute_effective_fov(c, s, t)
    if af.follow_active(c):
        return af.update_anchor_fov(c, s, boxes, CROSS[0], CROSS[1], REGION, t, ext_size=size)
    af.clear_anchor_fov(c, s)
    return CROSS[0], CROSS[1], size[0], size[1]


def new_state():
    from core.target_tracking import TargetTracker
    s = LoopState()
    s.tracker = TargetTracker()
    return s


@pytest.mark.parametrize("mode,follow,expected", [
    ("off", True, False), ("fixed", True, False), ("adaptive", True, True), ("dynamic", True, True),
    ("anchor", True, False), ("adaptive", False, False), ("dynamic", False, False)])
def test_follow_active_truth_table(mode, follow, expected):
    c = cfg(follow=follow)
    if mode == "off":
        c.fov_reduce_on_target_enabled = False
    else:
        c.fov_shrink_mode = mode
    assert af.follow_active(c) is expected
    assert af.fov_controller_active(c) is (expected or mode == "anchor")


def test_follow_off_is_the_old_behaviour():
    c, s = cfg(follow=False), new_state()
    b = box_at(400, 320)
    for i in range(30):
        cx, cy, w, h = frame(c, s, [b], b, T0 + i / 144)
    assert (cx, cy) == CROSS
    assert getattr(c, "fov_center_x", None) is None and not getattr(c, "afov_active", False)
    assert af.fov_center(c) == CROSS


def test_follow_moves_the_centre_but_keeps_the_shrink_size():
    c, s = cfg(mode="adaptive"), new_state()
    b = box_at(450, 320)
    last = None
    for i in range(300):
        last = frame(c, s, [b], b, T0 + i / 144)
    assert last[0] > 420                   # the centre glided toward the locked box at x = 450
    # the width is exactly what the shrink mode computes on its own (same state, no controller)
    c_ref, s_ref = cfg(mode="adaptive", follow=False), new_state()
    for i in range(300):
        ref = frame(c_ref, s_ref, [b], b, T0 + i / 144)
    assert last[2] == ref[2] and last[3] == ref[3]
    assert last[2] < 200                   # it did shrink


def test_first_frame_starts_at_the_crosshair():
    c, s = cfg(mode="dynamic"), new_state()
    b = box_at(500, 320)
    cx, cy, w, h = frame(c, s, [b], b, T0)
    assert (cx, cy) == CROSS


def test_min_size_below_the_anchor_floor_is_not_clamped():
    c, s = cfg(mode="adaptive", fov_size=100, fov_min_size_pct=10), new_state()
    b = box_at(320, 320)
    out = None
    for i in range(60):
        out = frame(c, s, [b], b, T0 + i / 144)
    assert out[2] < 2 * af.MIN_RADIUS_PX           # the Anchor-mode 25 px radius floor does not apply here


@pytest.mark.parametrize("behavior", ["hold", "return"])
def test_lost_behaviours(behavior):
    c, s = cfg(afov_lost_behavior=behavior), new_state()
    b = box_at(450, 320)
    for i in range(200):
        frame(c, s, [b], b, T0 + i / 144)
    moved = s.afov.cx
    assert moved > 400
    t = T0 + 200 / 144
    for i in range(400):
        frame(c, s, [], None, t + i / 144)
    if behavior == "hold":
        assert s.afov.cx == pytest.approx(moved, abs=15)
    else:
        assert abs(s.afov.cx - CROSS[0]) < 10


def test_search_widens_past_the_computed_size_and_recovers():
    c, s = cfg(afov_lost_behavior="search"), new_state()
    b = box_at(450, 320)
    for i in range(200):
        out = frame(c, s, [b], b, T0 + i / 144)
    normal_w = out[2]
    t = T0 + 200 / 144
    for i in range(300):
        out = frame(c, s, [], None, t + i / 144)
    assert out[2] > normal_w                      # growing to find a new target
    t2 = t + 300 / 144
    b2 = box_at(450, 320)
    for i in range(300):
        out = frame(c, s, [b2], b2, t2 + i / 144)
    assert out[2] <= normal_w + 2                 # back to the shrink mode's size once locked again


def test_stalled_clock_moves_nothing():
    c, s = cfg(), new_state()
    b = box_at(450, 320)
    for i in range(50):
        frame(c, s, [b], b, T0 + i / 144)
    before = (s.afov.cx, s.afov.cy)
    frame(c, s, [b], b, T0 + 50 / 144 + 30.0)     # > 1 s gap = stall, not motion
    assert (s.afov.cx, s.afov.cy) == pytest.approx(before, abs=1e-6)


def test_filter_uses_the_moved_centre():
    c, s = cfg(), new_state()
    b = box_at(450, 320)
    for i in range(300):
        cx, cy, w, h = frame(c, s, [b], b, T0 + i / 144)
    far = box_at(470, 320, 10, 10)
    kept, _ = filter_boxes_by_fov([far], [0.9], cx, cy, w, c, fov_height=h)
    kept_cross, _ = filter_boxes_by_fov([far], [0.9], 320, 320, w, c, fov_height=h)
    assert kept and not kept_cross


def test_published_state_and_clear_on_switch_off():
    c, s = cfg(), new_state()
    b = box_at(450, 320)
    for i in range(20):
        frame(c, s, [b], b, T0 + i / 144)
    assert c.afov_active and c.fov_center_x is not None
    c.fov_follow_enabled = False
    frame(c, s, [b], b, T0 + 1.0)
    assert not c.afov_active and c.fov_center_x is None
    assert af.fov_center(c) == CROSS


def test_retention_is_off_while_the_follow_layer_runs():
    c = cfg(fov_retention_enabled=True, sticky_lock_enabled=True, fov_retention_pct=200)
    assert active_retention_fov(c) is None
    c.fov_follow_enabled = False
    assert active_retention_fov(c) == (400, 400)
    c.fov_follow_enabled = True
    s = new_state()
    s.locked_box = box_at(300, 300)
    assert resolve_retained_lock(c, s, [], [box_at(300, 300)], [0.9], 320, 320, T0, 0.3) is None


def test_config_field_round_trips_and_is_preset_eligible():
    from core import config as cfgmod
    from core.config_manager import _AIM_PRESET_FIELDS
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        c = cfgmod.Config()
        assert c.fov_follow_enabled is False
        c.fov_follow_enabled = True
        d = c.to_dict()
        assert d["aim"]["fov_follow"]["enabled"] is True
        c2 = cfgmod.Config()
        c2.from_dict(d)
        assert c2.fov_follow_enabled is True
        old = cfgmod.Config()
        old.from_dict({"aim": {"fov_size": 250}})
        assert old.fov_follow_enabled is False
    assert "fov_follow_enabled" in _AIM_PRESET_FIELDS


def test_web_schema_accepts_the_switch():
    from core import web_control_settings as w
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core import config as cfgmod
        c = cfgmod.Config()
    res = w.apply_tab_settings(c, "inference", {"fov_follow_enabled": True})
    assert res["ok"] and c.fov_follow_enabled is True
    assert not w.apply_tab_settings(c, "inference", {"fov_follow_enabled": "junk"})["ok"]


def test_follow_layer_takes_the_shrink_radius_as_is():
    """The controller must not lag or overwrite the Adaptive/Dynamic radius (only Search widens it):
    a shrinking radius is followed in the same frame."""
    c, s = cfg(follow=True, fov_min_size_duration=1.0), new_state()
    b = box_at(345, 320)
    seen = []
    for i in range(90):
        _, _, w, h = frame(c, s, [b], b, T0 + i / 60)
        seen.append((w, s.fov_scale))
    assert seen[-1][0] < 190                                   # it really shrank
    for w, scale in seen:
        assert w == max(1, int(round(int(200 * scale + 1e-6)))), (w, scale)
