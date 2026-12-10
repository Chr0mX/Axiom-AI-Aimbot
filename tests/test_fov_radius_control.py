"""Radius Control for Adaptive / Dynamic (``fov_radius_control``): ``auto`` is the existing radius code
(bit-identical, covered by the recorded goldens in test_fov_radius / test_anchor_fov); ``distance`` is
Anchor's crosshair-distance rule (``anchor_fov.distance_scale``) driving the shared ``_slew``."""
import math
from types import SimpleNamespace

import pytest

from core.ai_loop_state import LoopState
from core.ai_loop_utils import compute_effective_fov
from core.anchor_fov import DISTANCE_DEADBAND, distance_scale
from core.target_tracking import TargetTracker, edge_ratio

CROSS = (320.0, 320.0)
T0 = 1000.0


def make_cfg(mode="adaptive", **kw):
    c = SimpleNamespace(
        fov_reduce_on_target_enabled=True, fov_shrink_mode=mode,
        fov_size=200, fov_height=200, crosshairX=320, crosshairY=320,
        fov_min_size_pct=50, fov_min_size_duration=1.0, fov_recovery_duration_ms=400,
        fov_expand_delay_ms=200, fov_circle_filter_enabled=False,
        min_confidence=0.5, tracking_confidence=0.0, lock_persistence_ms=250,
        lost_target_timeout_ms=1500, fov_radius_control="distance",
        afov_shrink_start=0.10, afov_expand_end=0.80)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def box_at(x, y, w=40.0, h=80.0):
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


class Sim:
    def __init__(self, cfg, crosshair=CROSS):
        self.c, self.cross = cfg, crosshair
        self.s = LoopState()
        self.s.tracker = TargetTracker()
        self.eff = (float(cfg.fov_size), float(cfg.fov_height))
        self.log = []

    def frame(self, t, xy, miss=False):
        s = self.s
        if xy is None:
            s.locked_box = None
        elif miss:
            s.tracker.on_miss(t)
        else:
            b = box_at(*xy)
            er = edge_ratio(b, CROSS[0], CROSS[1], self.eff[0], self.eff[1], False)
            s.tracker.on_match(t, b, 0.9, edge_ratio=er, same_target=s.locked_box is not None)
            s.locked_box = b
        size = compute_effective_fov(self.c, s, t, crosshair=self.cross)
        self.eff = (float(size[0]), float(size[1]))
        self.log.append((t - T0, size[0] / float(self.c.fov_size)))
        return size


def run(cfg, path, seconds, fps=60, **kw):
    sim = Sim(cfg, **kw)
    for i in range(int(seconds * fps)):
        el = i / fps
        sim.frame(T0 + el, path(el))
    return sim


def at(sim, el):
    return min(sim.log, key=lambda p: abs(p[0] - el))[1]


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_near_target_shrinks_to_minimum_and_far_target_stays_full(mode):
    near = run(make_cfg(mode), lambda el: (322.0, 320.0), 3.0)
    far = run(make_cfg(mode), lambda el: (320.0 + 95.0, 320.0), 3.0)      # 0.95 of the half-width
    assert at(near, 2.9) == pytest.approx(0.5, abs=0.02)
    assert at(far, 2.9) == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_in_between_follows_the_smoothstep(mode):
    x = 320.0 + 0.45 * 100.0
    sim = run(make_cfg(mode), lambda el: (x, 320.0), 4.0)
    want = distance_scale(0.45, 0.10, 0.80, 0.5)
    assert 0.5 < want < 1.0
    assert at(sim, 3.9) == pytest.approx(want, abs=0.02)


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_radius_follows_the_distance_not_motion_or_confidence(mode):
    """Speed does not matter to this rule: the same positions at very different speeds end identically."""
    def path_of(speed):
        return lambda el: (min(320.0 + 60.0, 320.0 + speed * el), 320.0)
    slow = run(make_cfg(mode), path_of(20.0), 6.0)
    fast = run(make_cfg(mode), path_of(400.0), 6.0)
    assert at(slow, 5.9) == pytest.approx(at(fast, 5.9), abs=0.02)


def test_dead_band_holds_the_radius_under_small_jitter():
    cfg = make_cfg("adaptive")
    sim = Sim(cfg)
    for i in range(240):
        el = i / 60
        jitter = 0.4 * (1 if i % 2 else -1)        # 0.4 px of a 100 px half-width = 0.004 < dead-band
        sim.frame(T0 + el, (320.0 + 40.0 + jitter, 320.0))
    tail = [v for t, v in sim.log if t > 3.0]
    assert max(tail) - min(tail) < 1e-3
    assert DISTANCE_DEADBAND > 0.004


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_trajectory_is_frame_rate_independent(mode):
    def path(el):
        return (320.0 + 10.0 + min(el, 3.0) * 25.0, 320.0)
    runs = {fps: run(make_cfg(mode), path, 5.0, fps=fps) for fps in (30, 60, 144)}
    for k in (0.5, 1.0, 2.0, 3.0, 4.0):
        ref = at(runs[144], k)
        for fps in (30, 60):
            assert abs(at(runs[fps], k) - ref) < 0.06, (mode, fps, k)


def test_shrink_and_recovery_use_the_shared_durations():
    cfg = make_cfg("adaptive", fov_min_size_duration=1.0, fov_recovery_duration_ms=400)
    sim = Sim(cfg)
    for i in range(240):
        sim.frame(T0 + i / 60, (322.0, 320.0))
    assert at(sim, 3.9) == pytest.approx(0.5, abs=0.02)
    start = sim.log[-1][0]
    for i in range(1, 121):                                   # target jumps far away
        sim.frame(T0 + start + i / 60, (415.0, 320.0))
    after = [v for t, v in sim.log if t >= start]
    assert after[-1] == pytest.approx(1.0, abs=0.02)
    # growing is at most (1-0.5)/0.4s per second: 0.25 s cannot recover more than ~0.31
    assert at(sim, start + 0.25) < 0.5 + 0.5 / 0.4 * 0.25 + 0.05


def test_release_recovers_after_the_expand_delay():
    cfg = make_cfg("adaptive")
    sim = Sim(cfg)
    for i in range(180):
        sim.frame(T0 + i / 60, (322.0, 320.0))
    assert sim.eff[0] < 120
    for i in range(180, 420):
        sim.frame(T0 + i / 60, None)
    assert sim.eff[0] == pytest.approx(200, abs=2)
    assert sim.s.fov_dist is None                             # dead-band state reset with the lock


@pytest.mark.parametrize("bad", [None, (float("nan"), 320.0), (320.0, float("inf"))])
def test_unknown_or_invalid_crosshair_leaves_the_scale_alone(bad):
    sim = run(make_cfg("dynamic"), lambda el: (322.0, 320.0), 2.0)
    held = sim.s.fov_scale
    sim.cross = bad
    for i in range(30):
        sim.frame(T0 + 2.0 + i / 60, (322.0, 320.0))
    assert sim.s.fov_scale == pytest.approx(held)


@pytest.mark.parametrize("bad_t", [float("nan"), float("inf")])
def test_invalid_clock_is_harmless(bad_t):
    sim = run(make_cfg("adaptive"), lambda el: (322.0, 320.0), 1.0)
    before = sim.s.fov_scale
    size = compute_effective_fov(sim.c, sim.s, bad_t, crosshair=CROSS)
    assert sim.s.fov_scale == before and size[0] > 0 and math.isfinite(sim.s.fov_last_t)


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_smart_radius_switch_does_not_change_distance_output(mode):
    path = lambda el: (320.0 + 20.0 + min(el, 3.0) * 25.0, 320.0)
    off = run(make_cfg(mode, fov_smart_radius=False), path, 5.0)
    on = run(make_cfg(mode, fov_smart_radius=True), path, 5.0)
    assert [round(v, 6) for _t, v in off.log] == [round(v, 6) for _t, v in on.log]
    assert not on.s.fov_rs.active                             # Smart Radius never ran


def test_follow_layer_does_not_change_the_radius():
    from core import anchor_fov as af
    region = {"left": 0, "top": 0, "width": 640, "height": 640}
    path = lambda el: (320.0 + 20.0 + min(el, 3.0) * 25.0, 320.0)

    def go(follow):
        c = make_cfg("adaptive", fov_follow_enabled=follow, afov_source="detection", afov_position="center",
                     afov_offset_x=0, afov_offset_y=0, afov_follow_speed=12.0, afov_lost_behavior="hold",
                     afov_search_radius_pct=150, fov_smart_radius=False)
        sim, out = Sim(c), []
        for i in range(300):
            el = i / 60
            x, y = path(el)
            size = sim.frame(T0 + el, (x, y))
            if af.follow_active(c):
                _cx, _cy, w, h = af.update_anchor_fov(c, sim.s, [box_at(x, y)], CROSS[0], CROSS[1], region,
                                                      T0 + el, ext_size=(int(size[0]), int(size[1])))
                assert (round(w), round(h)) == (size[0], size[1])
            out.append(tuple(size))
        return out
    assert go(False) == go(True)


def test_auto_and_missing_field_use_the_original_path():
    path = lambda el: (320.0 + 45.0, 320.0)
    base = make_cfg("adaptive", fov_smart_radius=False)
    del base.fov_radius_control                                # stub config / old object: getattr default
    auto = make_cfg("adaptive", fov_smart_radius=False, fov_radius_control="auto")
    a, b = run(base, path, 3.0), run(auto, path, 3.0)
    assert a.log == b.log
    d = run(make_cfg("adaptive", fov_smart_radius=False), path, 3.0)
    assert a.log[-1] != d.log[-1]                              # and distance really differs


def test_fixed_and_off_ignore_the_setting():
    for mode in ("fixed",):
        a = run(make_cfg(mode, fov_radius_control="distance"), lambda el: (415.0, 320.0), 2.0)
        b = run(make_cfg(mode, fov_radius_control="auto"), lambda el: (415.0, 320.0), 2.0)
        assert a.log == b.log


# ── Radius Control = fixed ───────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
@pytest.mark.parametrize("x", [322.0, 365.0, 415.0])
def test_fixed_never_shrinks_wherever_the_target_is(mode, x):
    sim = run(make_cfg(mode, fov_radius_control="fixed"), lambda el: (x, 320.0), 3.0)
    assert all(v == 1.0 for _t, v in sim.log)
    assert sim.eff == (200.0, 200.0)


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_fixed_ignores_smart_radius_and_publishes_no_diagnostics(mode):
    c = make_cfg(mode, fov_radius_control="fixed", fov_smart_radius=True, fov_diag=None)
    sim = run(c, lambda el: (322.0, 320.0), 2.0)
    assert not sim.s.fov_rs.active and c.fov_diag is None
    assert sim.eff[0] == 200.0


def test_switching_to_fixed_mid_lock_eases_back_at_the_recovery_speed():
    c = make_cfg("adaptive", fov_radius_control="distance", fov_recovery_duration_ms=400)
    sim = Sim(c)
    for i in range(240):
        sim.frame(T0 + i / 60, (322.0, 320.0))
    assert sim.eff[0] == pytest.approx(100, abs=2)
    c.fov_radius_control = "fixed"
    start = sim.log[-1][0]
    for i in range(1, 61):
        sim.frame(T0 + start + i / 60, (322.0, 320.0))
    assert at(sim, start + 0.2) < 0.5 + 0.5 / 0.4 * 0.2 + 0.05       # no faster than the shared recovery
    assert sim.eff[0] == pytest.approx(200, abs=1)
    assert sim.s.fov_dist is None


def test_fixed_is_only_for_adaptive_and_dynamic():
    a = run(make_cfg("fixed", fov_radius_control="fixed"), lambda el: (322.0, 320.0), 2.0)
    b = run(make_cfg("fixed", fov_radius_control="auto"), lambda el: (322.0, 320.0), 2.0)
    assert a.log == b.log and a.eff[0] < 200                   # FOV Mode Fixed still shrinks


# ── config / schema ──────────────────────────────────────────────────────────

def _real_config():
    from unittest.mock import patch
    from core import config as cm
    with patch.object(cm, "_get_screen_size", return_value=(1920, 1080)):
        return cm.Config()


def test_field_is_persisted_preset_eligible_and_defaults_to_auto():
    from core import config as cm
    from core.config_manager import _AIM_PRESET_FIELDS
    assert cm._FIELD_MAP["fov_radius_control"] == "aim.fov_reduce.radius_control"
    assert "fov_radius_control" in _AIM_PRESET_FIELDS
    c = _real_config()
    assert c.fov_radius_control == "auto"
    c.fov_radius_control = "distance"
    d = c.to_dict()
    assert d["aim"]["fov_reduce"]["radius_control"] == "distance"
    c2 = _real_config()
    c2.from_dict(d)
    assert c2.fov_radius_control == "distance"
    c3 = _real_config()
    c3.from_dict({"aim": {"fov_size": 150}})                   # an old file without the key
    assert c3.fov_radius_control == "auto"


def test_validator_rejects_unknown_values():
    c = _real_config()
    from core.config import validate_config
    c.fov_radius_control = "bogus"
    validate_config(c)
    assert c.fov_radius_control == "auto"
    for ok in ("distance", "fixed"):
        c.fov_radius_control = ok
        validate_config(c)
        assert c.fov_radius_control == ok


def test_web_schema_accepts_only_the_three_choices():
    from core import web_control_settings as ws
    c = _real_config()
    assert ws.get_tab_settings(c, "inference")["fov_radius_control"] == "auto"
    assert ws.apply_tab_settings(c, "inference", {"fov_radius_control": "distance"})["ok"]
    assert c.fov_radius_control == "distance"
    assert ws.apply_tab_settings(c, "inference", {"fov_radius_control": "fixed"})["ok"]
    assert c.fov_radius_control == "fixed"
    assert not ws.apply_tab_settings(c, "inference", {"fov_radius_control": "bogus"})["ok"]
    assert c.fov_radius_control == "fixed"
