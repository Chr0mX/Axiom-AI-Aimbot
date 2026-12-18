"""Custom aim part "Snap First": pure phase machine (core/aim_snap.py) and its wiring in process_aiming()."""

import math

import pytest

from core import aim_snap
from core.aim_snap import DONE, GLIDING, SNAPPING, SnapState, advance, crosshair_inside, nearest_point

BOX = [100.0, 100.0, 200.0, 300.0]       # w=100, h=200
CUSTOM = (150.0, 160.0)                  # Custom point inside the box


class TestNearestPoint:
    @pytest.mark.parametrize("cx,cy,expected", [
        (50.0, 50.0, (100.0, 100.0)),     # above-left corner
        (150.0, 50.0, (150.0, 100.0)),    # above
        (250.0, 50.0, (200.0, 100.0)),    # above-right corner
        (50.0, 200.0, (100.0, 200.0)),    # left
        (250.0, 200.0, (200.0, 200.0)),   # right
        (50.0, 400.0, (100.0, 300.0)),    # below-left corner
        (150.0, 400.0, (150.0, 300.0)),   # below
        (250.0, 400.0, (200.0, 300.0)),   # below-right corner
        (150.0, 200.0, (150.0, 200.0)),   # inside: the crosshair itself
    ])
    def test_regions(self, cx, cy, expected):
        assert nearest_point(BOX, cx, cy) == expected

    def test_reversed_box_is_normalised(self):
        assert nearest_point([200.0, 300.0, 100.0, 100.0], 50.0, 50.0) == (100.0, 100.0)


class TestInside:
    def test_inside_and_outside(self):
        assert crosshair_inside(BOX, 150.0, 200.0)
        assert not crosshair_inside(BOX, 99.0, 200.0)
        assert crosshair_inside(BOX, 100.0, 100.0)          # the edge counts

    def test_inset_shrinks_the_inside(self):
        assert not crosshair_inside(BOX, 105.0, 200.0, inset_px=10.0)
        assert crosshair_inside(BOX, 115.0, 200.0, inset_px=10.0)

    def test_inset_never_inverts_a_tiny_box(self):
        tiny = [10.0, 10.0, 14.0, 14.0]
        assert crosshair_inside(tiny, 12.0, 12.0, inset_px=50.0)
        assert not crosshair_inside(tiny, 20.0, 12.0, inset_px=50.0)


def _run(frames_hz, glide_ms, seconds, inside_from=0.0):
    """Crosshair inside the box from ``inside_from``; returns the offset magnitude at the end."""
    st = SnapState()
    t, dt = 1000.0, 1.0 / frames_hz
    n = int(round(seconds * frames_hz))
    off = (0.0, 0.0)
    for i in range(n + 1):
        cx = 150.0 if (i * dt) >= inside_from else 20.0
        off = advance(st, BOX, cx, 200.0, CUSTOM[0], CUSTOM[1], t + i * dt, glide_ms)
    return st, math.hypot(*off)


class TestPhases:
    def test_outside_aims_at_the_nearest_part(self):
        st = SnapState()
        off = advance(st, BOX, 20.0, 200.0, *CUSTOM, 1.0, 150.0)
        assert st.phase == SNAPPING
        assert (CUSTOM[0] + off[0], CUSTOM[1] + off[1]) == (100.0, 200.0)

    def test_handover_when_the_crosshair_gets_inside(self):
        st = SnapState()
        advance(st, BOX, 20.0, 200.0, *CUSTOM, 1.0, 150.0)
        off = advance(st, BOX, 150.0, 200.0, *CUSTOM, 1.1, 150.0)
        assert st.phase == GLIDING
        # the glide starts from where the crosshair is: no step
        assert (CUSTOM[0] + off[0], CUSTOM[1] + off[1]) == (150.0, 200.0)

    def test_ends_exactly_on_the_custom_point(self):
        st, mag = _run(60, 150.0, 1.0)
        assert st.phase == DONE
        assert mag == 0.0

    def test_frame_rate_independent(self):
        # 40 ms into a 150 ms glide the remaining offset is the same at any frame rate
        vals = []
        for hz in (30, 60, 144, 240):
            st = SnapState()
            advance(st, BOX, 150.0, 200.0, *CUSTOM, 0.0, 150.0)        # handover frame
            dt = 1.0 / hz
            steps = round(0.04 / dt)
            off = (0.0, 0.0)
            for i in range(1, steps + 1):
                off = advance(st, BOX, 150.0, 200.0, *CUSTOM, i * dt, 150.0)
            vals.append((steps * dt, math.hypot(*off)))
        # compare against the closed form for each frame rate's own elapsed time
        for elapsed, mag in vals:
            p = elapsed / 0.150
            keep = 1.0 - p * p * (3.0 - 2.0 * p)
            assert mag == pytest.approx(keep * math.hypot(0.0, 40.0), rel=1e-6)

    def test_glide_zero_is_instant(self):
        st = SnapState()
        off = advance(st, BOX, 150.0, 200.0, *CUSTOM, 1.0, 0.0)
        assert st.phase == DONE
        assert off == (0.0, 0.0)

    def test_glide_set_to_zero_mid_glide_finishes(self):
        st = SnapState()
        advance(st, BOX, 150.0, 200.0, *CUSTOM, 1.0, 150.0)
        assert advance(st, BOX, 150.0, 200.0, *CUSTOM, 1.01, 0.0) == (0.0, 0.0)
        assert st.phase == DONE

    @pytest.mark.parametrize("bad_dt", [0.0, -0.5, 5.0, float("nan")])
    def test_stalled_or_bad_clock_moves_nothing(self, bad_dt):
        st = SnapState()
        advance(st, BOX, 150.0, 200.0, *CUSTOM, 100.0, 150.0)
        before = st.progress
        advance(st, BOX, 150.0, 200.0, *CUSTOM, 100.0 + bad_dt, 150.0)
        assert st.progress == before
        assert st.phase == GLIDING

    def test_reset_restarts_snapping(self):
        st, _ = _run(60, 150.0, 1.0)
        assert st.phase == DONE
        st.reset()
        assert st.phase == SNAPPING
        off = advance(st, BOX, 20.0, 200.0, *CUSTOM, 1.0, 150.0)
        assert off != (0.0, 0.0)

    def test_offset_is_relative_to_the_custom_point(self):
        # moving the whole scene (box, Custom point, crosshair) leaves the offset unchanged,
        # so the aim point follows a moving target
        st1, st2 = SnapState(), SnapState()
        a = advance(st1, BOX, 20.0, 200.0, *CUSTOM, 1.0, 150.0)
        shifted = [v + 30.0 for v in BOX]
        b = advance(st2, shifted, 50.0, 230.0, CUSTOM[0] + 30.0, CUSTOM[1] + 30.0, 1.0, 150.0)
        assert b == pytest.approx(a)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_input_is_plain_custom(self, bad):
        st = SnapState()
        assert advance(st, BOX, bad, 200.0, *CUSTOM, 1.0, 150.0) == (0.0, 0.0)
        assert st.phase == SNAPPING

    def test_module_constants(self):
        assert (aim_snap.SNAPPING, aim_snap.GLIDING, aim_snap.DONE) == (0, 1, 2)


# ---------------------------------------------------------------------------
# process_aiming() wiring (core.ai_aiming imports win_utils: bind it per test, see tests/test_ai_aiming.py)
# ---------------------------------------------------------------------------

import sys  # noqa: E402
import types  # noqa: E402
from types import SimpleNamespace  # noqa: E402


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


def _aim(cfg, crosshair, frames, sent):
    """Run process_aiming() on one box for (time, ...) frames and return the dx sent on each."""
    from core.ai_aiming import process_aiming
    from core.ai_loop_state import LoopState
    from core.inference import PIDController
    st = LoopState()
    px, py = PIDController(1, 0, 0), PIDController(1, 0, 0)
    out = []
    for t, cx, cy in frames:
        sent.clear()
        process_aiming(cfg, [[500.0, 500.0, 600.0, 700.0]], cx, cy, px, py, "sendinput", st,
                       current_time=t, confidences=[0.9])
        out.append(sent[0] if sent else (0, 0))
    return out, st


class TestProcessAiming:
    def test_disabled_is_identical_to_the_old_behaviour(self, sent_moves):
        frames = [(1000.0, 300, 600)]
        old, _ = _aim(_cfg(), None, frames, sent_moves)
        off, _ = _aim(_cfg(aim_custom_snap_enabled=False, aim_custom_snap_glide_ms=150,
                           aim_custom_snap_inset_px=0), None, frames, sent_moves)
        assert old == off == [(250, 0)]                      # Custom point (550, 600) - crosshair (300, 600)

    def test_enabled_aims_at_the_nearest_part_while_outside(self, sent_moves):
        out, st = _aim(_cfg(aim_custom_snap_enabled=True), None, [(1000.0, 300, 600)], sent_moves)
        assert out == [(200, 0)]                             # nearest box point (500, 600)
        assert st.snap.phase == SNAPPING

    def test_head_and_body_are_not_affected(self, sent_moves):
        for part in ("head", "body"):
            a, _ = _aim(_cfg(aim_part=part), None, [(1000.0, 300, 600)], sent_moves)
            b, _ = _aim(_cfg(aim_part=part, aim_custom_snap_enabled=True), None, [(1000.0, 300, 600)], sent_moves)
            assert a == b

    def test_converges_to_the_custom_point_once_inside(self, sent_moves):
        cfg = _cfg(aim_custom_snap_enabled=True, aim_custom_snap_glide_ms=100)
        frames = [(1000.0, 300, 600), (1000.02, 520, 600)]              # outside, then inside the box
        frames += [(1000.02 + 0.02 * i, 520, 600) for i in range(1, 12)]
        out, st = _aim(cfg, None, frames, sent_moves)
        assert out[1][0] == 0                                           # handover frame: aim point = crosshair
        assert out[-1][0] == 30                                         # glide done: Custom point (550) - 520
        assert st.snap.phase == DONE


class TestConfig:
    def _cfg(self):
        from core.config import Config
        return Config()

    def test_defaults_keep_the_old_behaviour(self):
        c = self._cfg()
        assert c.aim_custom_snap_enabled is False
        assert c.aim_custom_snap_glide_ms == 150
        assert c.aim_custom_snap_inset_px == 0

    def test_round_trip_and_grouped_path(self):
        c = self._cfg()
        c.aim_custom_snap_enabled, c.aim_custom_snap_glide_ms, c.aim_custom_snap_inset_px = True, 220, 12
        d = c.to_dict()
        assert d["aim"]["target_area"]["custom_snap"] == {"enabled": True, "glide_ms": 220, "inset_px": 12}
        c2 = self._cfg()
        c2.from_dict(d)
        assert (c2.aim_custom_snap_enabled, c2.aim_custom_snap_glide_ms, c2.aim_custom_snap_inset_px) == (True, 220, 12)

    def test_values_are_clamped(self):
        from core.config import validate_config
        c = self._cfg()
        c.aim_custom_snap_glide_ms, c.aim_custom_snap_inset_px = 99999, -5
        validate_config(c)
        assert (c.aim_custom_snap_glide_ms, c.aim_custom_snap_inset_px) == (1000, 0)

    def test_is_part_of_aim_presets(self):
        from core.config_manager import _AIM_PRESET_FIELDS
        assert {"aim_custom_snap_enabled", "aim_custom_snap_glide_ms", "aim_custom_snap_inset_px"} <= set(_AIM_PRESET_FIELDS)
