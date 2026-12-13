"""FOV: Radius for Adaptive / Dynamic (fov_radius_mode, fov_shrink_start, fov_expand_end).

'fixed' (default) is the original behaviour; 'distance' sets the target scale from the locked target's distance
to the crosshair through the same smoothstep Anchor's Distance Adaptive uses.
"""
import math
from types import SimpleNamespace

import pytest

from core import ai_loop_utils as U
from core.ai_loop_state import LoopState
from core.target_tracking import TargetTracker

CX = CY = 320.0


def _cfg(mode="adaptive", radius="distance", **kw):
    c = SimpleNamespace(
        fov_reduce_on_target_enabled=True, fov_shrink_mode=mode, fov_size=200, fov_height=200,
        fov_min_size_pct=50, fov_min_size_duration=0.0, fov_recovery_duration_ms=0, fov_expand_delay_ms=0,
        min_confidence=0.5, tracking_confidence=0.0, fov_radius_mode=radius,
        fov_shrink_start=0.10, fov_expand_end=0.80)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _width(cfg, dx, dy=0.0, frames=3, state=None, with_cross=True):
    st = state or LoopState()
    st.tracker = TargetTracker()
    st.locked_box = [CX + dx - 10, CY + dy - 10, CX + dx + 10, CY + dy + 10]
    w = 0
    for i in range(frames):
        t = 100.0 + i / 60.0
        st.tracker.on_match(t, st.locked_box, 0.9, edge_ratio=0.0, same_target=i > 0)
        w, _h = U.compute_effective_fov(cfg, st, t, *( (CX, CY) if with_cross else () ))
    return w


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_target_at_crosshair_is_tightest(mode):
    assert _width(_cfg(mode), 0.0) == 100          # 50 % of 200


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_far_target_gets_the_full_size(mode):
    # 0.8 x the 100 px half width = 80 px away -> full size
    assert _width(_cfg(mode), 90.0) == 200


def test_width_grows_with_distance():
    ws = [_width(_cfg(), d) for d in (0.0, 15.0, 30.0, 50.0, 70.0, 90.0)]
    assert ws == sorted(ws) and ws[0] < ws[-1]


def test_start_and_end_distances_are_honoured():
    cfg = _cfg(fov_shrink_start=0.5, fov_expand_end=1.0)
    assert _width(cfg, 40.0) == 100                # inside the start distance
    assert _width(cfg, 100.0) == 200               # at the end distance


def test_fixed_ignores_distance_and_uses_the_modes_own_signals():
    fixed_near = _width(_cfg(radius="fixed"), 0.0)
    fixed_far = _width(_cfg(radius="fixed"), 90.0)
    plain = _width(_cfg(radius="fixed"), 0.0, with_cross=False)
    assert fixed_near == plain
    assert fixed_near <= fixed_far                 # the original Adaptive edge logic, not the distance curve


def test_distance_without_a_crosshair_falls_back():
    cfg = _cfg()
    assert _width(cfg, 0.0, with_cross=False) == _width(_cfg(radius="fixed"), 0.0, with_cross=False)


def test_fixed_mode_and_off_are_unaffected():
    assert _width(_cfg("fixed"), 90.0) == 100      # Fixed shrink = always the minimum
    cfg = _cfg(fov_reduce_on_target_enabled=False)
    assert _width(cfg, 0.0) == 200


def test_no_lock_recovers_and_resets_distance():
    st = LoopState()
    cfg = _cfg()
    _width(cfg, 0.0, state=st)
    assert st.fov_dist is not None
    st.locked_box = None
    U.compute_effective_fov(cfg, st, 200.0, CX, CY)
    assert st.fov_dist is None


def test_jitter_inside_the_deadband_does_not_move_the_radius():
    st = LoopState()
    cfg = _cfg()
    ws = {_width(cfg, 40.0 + j, state=st, frames=1) for j in (0.0, 0.5, -0.5, 1.0)}
    assert len(ws) == 1


def test_config_defaults_roundtrip_and_clamp():
    from unittest import mock
    from core import config as cc
    with mock.patch.object(cc, "_get_screen_size", return_value=(1920, 1080)):
        c = cc.Config()
    assert (c.fov_radius_mode, c.fov_shrink_start, c.fov_expand_end) == ("fixed", 0.10, 0.80)
    d = c.to_dict()
    assert d["aim"]["fov_reduce"]["radius"] == {"mode": "fixed", "shrink_start": 0.10, "expand_end": 0.80}
    c.fov_radius_mode, c.fov_shrink_start, c.fov_expand_end = "bogus", 5.0, float("nan")
    cc.validate_config(c)
    assert c.fov_radius_mode == "fixed" and c.fov_shrink_start == 2.0 and math.isfinite(c.fov_expand_end)
    assert c.fov_expand_end >= c.fov_shrink_start + 0.05 - 1e-9 or c.fov_expand_end == 2.0
