"""Experimental Lateral Arc: pure maths (core/aim_arc.py) and its wiring in process_aiming()."""

import math
import random
import sys
import types
from types import SimpleNamespace

import pytest

from core import aim_arc
from core.aim_arc import ArcState, apply, arc_angle_deg, rotate


class TestRotate:
    def test_preserves_length(self):
        for ang in (0.1, 0.5, -0.7, 2.0):
            x, y = rotate(3.0, 4.0, ang)
            assert math.hypot(x, y) == pytest.approx(5.0)

    def test_positive_angle_turns_right_on_a_y_down_screen(self):
        x, y = rotate(1.0, 0.0, math.radians(90))      # heading east, turn right -> south = +y
        assert (round(x, 9), round(y, 9)) == (0.0, 1.0)

    def test_zero_angle_is_identity(self):
        assert rotate(2.5, -1.5, 0.0) == (2.5, -1.5)


class TestAngle:
    def test_zero_at_both_ends_peak_in_the_middle(self):
        assert arc_angle_deg(0.0, 20.0) == pytest.approx(0.0, abs=1e-12)
        assert arc_angle_deg(1.0, 20.0) == pytest.approx(0.0, abs=1e-9)
        assert arc_angle_deg(0.5, 20.0) == pytest.approx(20.0)

    def test_progress_is_clamped_and_angle_capped(self):
        assert arc_angle_deg(-3.0, 20.0) == pytest.approx(0.0, abs=1e-12)
        assert arc_angle_deg(9.0, 20.0) == pytest.approx(0.0, abs=1e-9)
        assert arc_angle_deg(0.5, 300.0) == pytest.approx(aim_arc.MAX_ANGLE_DEG)


def _step(st, dx, dy, dist, **kw):
    kw.setdefault("max_angle_deg", 20.0)
    kw.setdefault("min_distance_px", 40.0)
    return apply(st, dx, dy, dist, **kw)


class TestApply:
    def test_first_frame_of_a_lock_is_untouched(self):
        st = ArcState()
        assert _step(st, 10.0, 0.0, 400.0, side_mode="right") == (10.0, 0.0)
        assert st.dist0 == 400.0

    def test_mid_approach_turns_the_step_and_keeps_its_length(self):
        st = ArcState()
        _step(st, 10.0, 0.0, 400.0, side_mode="right")
        x, y = _step(st, 10.0, 0.0, 200.0, side_mode="right")      # halfway: full angle
        assert math.hypot(x, y) == pytest.approx(10.0)
        assert math.degrees(math.atan2(y, x)) == pytest.approx(20.0)

    def test_left_and_right_are_mirrored(self):
        a, b = ArcState(), ArcState()
        for st, mode in ((a, "right"), (b, "left")):
            _step(st, 10.0, 0.0, 400.0, side_mode=mode)
        xr, yr = _step(a, 10.0, 0.0, 200.0, side_mode="right")
        xl, yl = _step(b, 10.0, 0.0, 200.0, side_mode="left")
        assert xr == pytest.approx(xl) and yr == pytest.approx(-yl)

    def test_alternate_flips_between_locks(self):
        st = ArcState()
        sides = []
        for _ in range(4):
            st.reset()
            _step(st, 10.0, 0.0, 400.0, side_mode="alternate")
            sides.append(st.side)
        assert sides[0] == -sides[1] == sides[2] == -sides[3]

    def test_random_uses_the_injected_rng(self):
        seen = set()
        for seed in range(20):
            st = ArcState()
            _step(st, 10.0, 0.0, 400.0, side_mode="random", rng=random.Random(seed))
            seen.add(st.side)
        assert seen == {1, -1}

    def test_a_lock_that_starts_too_close_is_skipped_for_its_whole_length(self):
        st = ArcState()
        assert _step(st, 5.0, 0.0, 30.0, side_mode="right") == (5.0, 0.0)
        assert st.skip
        assert _step(st, 3.0, 0.0, 15.0, side_mode="right") == (3.0, 0.0)

    def test_distance_ratchets_up_when_the_target_moves_away(self):
        st = ArcState()
        _step(st, 10.0, 0.0, 200.0)
        _step(st, 10.0, 0.0, 300.0)
        assert st.dist0 == 300.0

    def test_reset_restarts_the_lock(self):
        st = ArcState()
        _step(st, 10.0, 0.0, 400.0, side_mode="right")
        st.reset()
        assert st.dist0 == 0.0 and not st.skip
        assert st.last_side == 1                         # kept for "alternate"

    @pytest.mark.parametrize("dx,dy,dist", [
        (0.0, 0.0, 100.0), (float("nan"), 1.0, 100.0), (1.0, float("inf"), 100.0), (1.0, 1.0, float("nan")),
        (1.0, 1.0, 0.0), (1.0, 1.0, -5.0)])
    def test_zero_or_non_finite_input_is_unchanged(self, dx, dy, dist):
        st = ArcState()
        out = _step(st, dx, dy, dist, side_mode="right")
        assert (out[0] == dx or (math.isnan(dx) and math.isnan(out[0]))) and \
               (out[1] == dy or (math.isnan(dy) and math.isnan(out[1])))
        assert st.dist0 == 0.0                           # nothing started

    def test_zero_angle_is_a_no_op(self):
        st = ArcState()
        _step(st, 10.0, 0.0, 400.0, max_angle_deg=0.0)
        assert _step(st, 10.0, 0.0, 200.0, max_angle_deg=0.0) == (10.0, 0.0)


def _simulate(max_angle, side="right", kp=0.25, frames=80, start=(0.0, 0.0), target=(400.0, 0.0)):
    """Closed loop: P controller on the error, the arc turns its step. Returns the path."""
    st = ArcState()
    x, y = start
    path = [(x, y)]
    for _ in range(frames):
        ex, ey = target[0] - x, target[1] - y
        dist = math.hypot(ex, ey)
        dx, dy = kp * ex, kp * ey
        if max_angle:
            dx, dy = apply(st, dx, dy, dist, max_angle_deg=max_angle, side_mode=side, min_distance_px=40.0)
        x, y = x + dx, y + dy
        path.append((x, y))
    return path


class TestClosedLoop:
    def test_path_bows_to_the_chosen_side_and_still_reaches_the_target(self):
        path = _simulate(20.0, side="right")
        lateral = [p[1] for p in path]
        assert max(lateral) > 10.0                       # a visible bow to the right (+y)
        assert min(lateral) > -1.0                       # never to the other side
        assert math.hypot(path[-1][0] - 400.0, path[-1][1]) < 1.0

    def test_left_bows_the_other_way(self):
        lateral = [p[1] for p in _simulate(20.0, side="left")]
        assert min(lateral) < -10.0 and max(lateral) < 1.0

    def test_without_the_arc_the_path_is_straight(self):
        assert max(abs(p[1]) for p in _simulate(0.0)) == pytest.approx(0.0)

    def test_a_bigger_angle_bows_more(self):
        small = max(p[1] for p in _simulate(10.0))
        big = max(p[1] for p in _simulate(30.0))
        assert big > small

    def test_the_path_is_only_a_little_longer(self):
        def length(path):
            return sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        assert length(_simulate(20.0)) < 1.15 * length(_simulate(0.0))


# ---------------------------------------------------------------------------
# process_aiming() wiring (core.ai_aiming imports win_utils: bind it per test, see tests/test_ai_aiming.py)
# ---------------------------------------------------------------------------

@pytest.fixture
def sent_moves(monkeypatch):
    moves = []

    def _fake(dx, dy, method=None):
        moves.append((dx, dy))

    stub = types.ModuleType("win_utils")
    stub.send_mouse_move = _fake
    monkeypatch.setitem(sys.modules, "win_utils", stub)
    import core.ai_aiming as mod
    monkeypatch.setattr(mod, "send_mouse_move", _fake)
    return moves


def _cfg(**over):
    cfg = SimpleNamespace(
        aim_part="custom", head_height_ratio=0.26, aim_custom_y_pct=50.0,
        aim_adaptive_ratio_enabled=False, aim_posture_aware_enabled=False,
        sticky_lock_enabled=False, target_priority_mode="distance", target_priority_confidence_weight=0.5,
        kalman_enabled=False, prediction_enabled=False, cam_motion_comp_enabled=False,
        aim_y_reduce_enabled=False, humanization=None, max_move_per_frame_px=0.0,
        mouse_move_method="sendinput",
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _run(cfg, sent, frames=60):
    """Crosshair fed back from the moves actually sent; one box 400 px to the right. Returns the path."""
    from core.ai_aiming import process_aiming
    from core.ai_loop_state import LoopState
    from core.inference import PIDController
    st = LoopState()
    px, py = PIDController(0.25, 0, 0), PIDController(0.25, 0, 0)
    cx, cy = 100.0, 500.0
    box = [500.0, 450.0, 600.0, 550.0]                   # centre (550, 500)
    path = [(cx, cy)]
    for i in range(frames):
        sent.clear()
        process_aiming(cfg, [box], int(round(cx)), int(round(cy)), px, py, "sendinput", st,
                       current_time=1000.0 + i * 0.016, confidences=[0.9])
        if sent:
            cx += sent[0][0]
            cy += sent[0][1]
        path.append((cx, cy))
    return path


class TestProcessAiming:
    def test_disabled_is_identical_to_the_old_behaviour(self, sent_moves):
        a = _run(_cfg(), sent_moves)
        b = _run(_cfg(aim_arc_enabled=False, aim_arc_max_angle_deg=30.0, aim_arc_side="right",
                      aim_arc_min_distance_px=40), sent_moves)
        assert a == b
        assert all(abs(p[1] - 500.0) < 1e-9 for p in a)       # straight when off

    def test_enabled_bows_and_still_converges(self, sent_moves):
        path = _run(_cfg(aim_arc_enabled=True, aim_arc_max_angle_deg=25.0, aim_arc_side="right",
                         aim_arc_min_distance_px=40), sent_moves)
        assert max(p[1] - 500.0 for p in path) > 8.0          # bowed to the right (down on screen)
        assert math.hypot(path[-1][0] - 550.0, path[-1][1] - 500.0) < 3.0

    def test_a_short_lock_is_not_turned(self, sent_moves):
        near = _run(_cfg(aim_arc_enabled=True, aim_arc_max_angle_deg=25.0, aim_arc_side="right",
                         aim_arc_min_distance_px=500), sent_moves)
        assert all(abs(p[1] - 500.0) < 1e-9 for p in near)


class TestConfig:
    def _cfg(self):
        from core.config import Config
        return Config()

    def test_defaults_keep_the_old_behaviour(self):
        c = self._cfg()
        assert c.aim_arc_enabled is False
        assert (c.aim_arc_max_angle_deg, c.aim_arc_side, c.aim_arc_min_distance_px) == (15.0, "random", 40)

    def test_round_trip_and_grouped_path(self):
        c = self._cfg()
        c.aim_arc_enabled, c.aim_arc_max_angle_deg, c.aim_arc_side, c.aim_arc_min_distance_px = True, 22.0, "left", 60
        d = c.to_dict()
        assert d["aim"]["experimental"]["arc"] == {
            "enabled": True, "max_angle_deg": 22.0, "side": "left", "min_distance_px": 60}
        c2 = self._cfg()
        c2.from_dict(d)
        assert (c2.aim_arc_enabled, c2.aim_arc_max_angle_deg, c2.aim_arc_side, c2.aim_arc_min_distance_px) == \
            (True, 22.0, "left", 60)

    def test_values_are_clamped_and_bad_side_falls_back(self):
        from core.config import validate_config
        c = self._cfg()
        c.aim_arc_max_angle_deg, c.aim_arc_side, c.aim_arc_min_distance_px = 400.0, "sideways", -3
        validate_config(c)
        assert (c.aim_arc_max_angle_deg, c.aim_arc_side, c.aim_arc_min_distance_px) == (45.0, "random", 0)

    def test_is_part_of_aim_presets(self):
        from core.config_manager import _AIM_PRESET_FIELDS
        assert {"aim_arc_enabled", "aim_arc_max_angle_deg", "aim_arc_side", "aim_arc_min_distance_px"} <= set(_AIM_PRESET_FIELDS)
