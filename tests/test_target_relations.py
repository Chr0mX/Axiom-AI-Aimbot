"""Target Relationship Analysis (core/target_relations.py): tracks, stability, competing pair, hysteresis.

Pure Python, simulated time.
"""
import random
import time
from types import SimpleNamespace

import pytest

from core import target_relations as tr

CROSS = (320.0, 320.0)


def box_at(x, y, w=40.0, h=80.0):
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def feed(rel, frames, fps=60.0, start=100.0, **kw):
    """frames: callable(i, t) -> list of (box, conf); returns the last (boxes, aim_xy)."""
    out = None
    for i in range(frames[0]):
        t = start + i / fps
        dets = frames[1](i, t)
        boxes = [d[0] for d in dets]
        confs = [d[1] for d in dets]
        aim = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        rel.update(boxes, confs, aim, CROSS[0], CROSS[1], t, **kw)
        out = (boxes, aim, t)
    return out


# ── tracker ──────────────────────────────────────────────────────────────────
def test_ids_persist_across_jitter_and_are_unique():
    rel = tr.TargetRelations()
    rnd = random.Random(1)
    ids = {}

    def frames(i, t):
        return [(box_at(200 + rnd.uniform(-2, 2), 300 + rnd.uniform(-2, 2)), 0.9),
                (box_at(500 + rnd.uniform(-2, 2), 300), 0.8)]
    for i in range(60):
        t = 100.0 + i / 60.0
        d = frames(i, t)
        rel.update([x[0] for x in d], [x[1] for x in d], [(0, 0), (0, 0)], *CROSS, t)
        for k, trk in enumerate(rel._frame):
            ids.setdefault(k, set()).add(trk.id)
    assert ids[0] != ids[1] and all(len(v) == 1 for v in ids.values())


def test_fast_mover_keeps_its_id_via_centre_distance():
    rel = tr.TargetRelations()
    first = None
    for i in range(10):
        b = box_at(100 + 18 * i, 300)                     # moves ~half a box width per frame: IoU ~ 0
        rel.update([b], [0.9], [(0, 0)], *CROSS, 100.0 + i / 60.0)
        first = first or rel._frame[0].id
        assert rel._frame[0].id == first


def test_track_expires_after_ttl_and_gets_a_new_id():
    rel = tr.TargetRelations()
    rel.update([box_at(200, 300)], [0.9], [(0, 0)], *CROSS, 100.0)
    old = rel._frame[0].id
    rel.update([], [], [], *CROSS, 100.1)
    assert rel._tracks                                    # still remembered inside the TTL
    rel.update([], [], [], *CROSS, 100.0 + tr.TRACK_TTL_S + 0.05)
    assert not rel._tracks
    rel.update([box_at(200, 300)], [0.9], [(0, 0)], *CROSS, 100.5)
    assert rel._frame[0].id != old


def test_stale_clock_or_backwards_time_resets():
    rel = tr.TargetRelations()
    rel.update([box_at(200, 300)], [0.9], [(0, 0)], *CROSS, 100.0)
    rel.update([box_at(200, 300)], [0.9], [(0, 0)], *CROSS, 105.0)       # 5 s gap
    assert rel._frame[0].hits == 1                                        # fresh track
    rel.update([box_at(200, 300)], [0.9], [(0, 0)], *CROSS, 104.0)       # backwards
    assert rel._frame[0].hits == 1


def test_non_finite_time_and_confidence_are_ignored():
    rel = tr.TargetRelations()
    rel.update([box_at(200, 300)], [float('nan')], [(0, 0)], *CROSS, 100.0)
    assert rel._frame[0].conf_ema == 0.5
    rel.update([box_at(200, 300)], [0.9], [(0, 0)], *CROSS, float('nan'))
    assert rel.frame_t == 100.0


# ── stability (E) ────────────────────────────────────────────────────────────
def test_new_detection_is_less_stable_than_an_established_one():
    rel = tr.TargetRelations()
    feed(rel, (30, lambda i, t: [(box_at(200, 300), 0.9)]))
    old = rel._frame[0]
    now = 100.0 + 29 / 60.0
    assert old.stability(now) > 0.9
    rel.update([box_at(200, 300), box_at(500, 300)], [0.9, 0.9], [(0, 0)] * 2, *CROSS, now + 1 / 60.0)
    new = rel._frame[1]
    assert new.stability(now + 1 / 60.0) < 0.5 < rel._frame[0].stability(now + 1 / 60.0)


def test_confidence_jitter_lowers_stability():
    rel_a, rel_b = tr.TargetRelations(), tr.TargetRelations()
    rnd = random.Random(3)
    feed(rel_a, (40, lambda i, t: [(box_at(200, 300), 0.8)]))
    feed(rel_b, (40, lambda i, t: [(box_at(200, 300), rnd.choice((0.35, 0.95)))]))
    now = 100.0 + 39 / 60.0
    assert rel_a._frame[0].stability(now) > rel_b._frame[0].stability(now) + 0.3


# ── competing pair + hysteresis (A + C) ──────────────────────────────────────
def test_two_neighbours_form_a_pair_with_the_closer_one_near():
    rel = tr.TargetRelations()
    feed(rel, (10, lambda i, t: [(box_at(330, 320), 0.9), (box_at(375, 320), 0.9)]))
    r = rel.relation
    assert r is not None and r.d_near < r.d_far
    assert r.near_xy == pytest.approx((330, 320)) and r.far_xy == pytest.approx((375, 320))


def test_distant_detections_do_not_compete():
    rel = tr.TargetRelations()
    feed(rel, (10, lambda i, t: [(box_at(100, 320), 0.9), (box_at(540, 320), 0.9)]))
    assert rel.relation is None


def test_pair_disappears_when_one_target_is_lost():
    rel = tr.TargetRelations()
    feed(rel, (10, lambda i, t: [(box_at(330, 320), 0.9), (box_at(375, 320), 0.9)]))
    assert rel.relation is not None
    feed(rel, (3, lambda i, t: [(box_at(330, 320), 0.9)]), start=100.2)
    assert rel.relation is None


def test_near_far_does_not_flicker_under_noise():
    rel = tr.TargetRelations()
    rnd = random.Random(5)
    seen = set()
    for i in range(240):
        t = 100.0 + i / 60.0
        # two targets almost equally far: distances differ by < the flip margin, with noise
        b1, b2 = box_at(335 + rnd.uniform(-1.5, 1.5), 320), box_at(305 + rnd.uniform(-1.5, 1.5), 320)
        boxes = [b1, b2]
        aim = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        rel.update(boxes, [0.9, 0.9], aim, *CROSS, t)
        if rel.relation:
            seen.add(rel.relation.near_id)
    assert len(seen) == 1


def test_near_far_flips_only_after_margin_and_dwell():
    rel = tr.TargetRelations()
    fps = 60.0

    def b_x(t):                  # B glides from 375 to 300 between t=101.0 and t=102.0
        return 375.0 - 75.0 * min(1.0, max(0.0, t - 101.0))
    near_by_time = []
    for i in range(180):
        t = 100.0 + i / fps
        boxes = [box_at(345, 320), box_at(b_x(t), 320)]            # A sits 25 px from the crosshair
        aim = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        rel.update(boxes, [0.9, 0.9], aim, *CROSS, t, dwell_s=0.12)
        near_by_time.append((t, rel.relation.near_xy[0] if rel.relation else None))
    # B beats A by the 6 px margin once it is closer than 25 - 6 = 19 px, i.e. from x = 339 (t ~ 101.48)
    t_margin = 101.0 + (375.0 - 339.0) / 75.0
    assert {x for t, x in near_by_time if t < t_margin + 0.10} == {345.0}     # margin + dwell not yet met
    assert near_by_time[-1][1] == pytest.approx(300.0)                         # swapped afterwards
    first_flip = next(t for t, x in near_by_time if x != 345.0)
    assert first_flip >= t_margin + 0.12 - 1.0 / fps


def test_a_new_pair_is_chosen_by_distance_to_the_crosshair():
    rel = tr.TargetRelations()
    feed(rel, (5, lambda i, t: [(box_at(100, 100), 0.9), (box_at(130, 100), 0.9),
                                (box_at(330, 320), 0.9), (box_at(370, 320), 0.9)]))
    assert rel.relation.near_xy == pytest.approx((330, 320))


# ── factor ───────────────────────────────────────────────────────────────────
def test_factor_is_exactly_one_without_strength_or_data():
    rel = tr.TargetRelations()
    b = box_at(330, 320)
    assert rel.factor_for(b, 0.5, 100.0) == 1.0               # nothing seen yet
    feed(rel, (10, lambda i, t: [(b, 0.9), (box_at(375, 320), 0.9)]))
    now = 100.0 + 9 / 60.0
    assert rel.factor_for(b, 0.0, now) == 1.0
    assert rel.factor_for(b, 0.5, now + 5.0) == 1.0           # stale frame data is ignored
    assert rel.factor_for(box_at(10, 10), 0.5, now) == 1.0    # unknown box


def test_far_member_and_unstable_detections_get_a_larger_factor():
    rel = tr.TargetRelations()
    near, far = box_at(330, 320), box_at(375, 320)
    feed(rel, (40, lambda i, t: [(near, 0.9), (far, 0.9)]))
    now = 100.0 + 39 / 60.0
    fn, ff = rel.factor_for(near, 0.5, now), rel.factor_for(far, 0.5, now)
    assert 1.0 <= fn < ff
    assert ff == pytest.approx(fn * (1 + 0.5 * tr.FAR_BIAS), rel=0.2)
    assert rel.factor_for(far, 1.0, now) > rel.factor_for(far, 0.5, now) > 1.0


def test_track_lookup_by_identity_and_by_overlap():
    rel = tr.TargetRelations()
    b = box_at(330, 320)
    feed(rel, (5, lambda i, t: [(b, 0.9)]))
    assert rel.track_for(b) is rel._frame[0]
    assert rel.track_for(list(map(lambda v: v + 1.0, b))) is rel._frame[0]
    assert rel.track_for(box_at(10, 10)) is None


def test_effective_strength_follows_the_switch_and_clamps():
    assert tr.effective_strength(SimpleNamespace()) == 0.0
    assert tr.effective_strength(SimpleNamespace(proximity_enabled=True, proximity_strength=50)) == 0.5
    assert tr.effective_strength(SimpleNamespace(proximity_enabled=True, proximity_strength=900)) == 1.0
    assert tr.effective_strength(SimpleNamespace(proximity_enabled=False, proximity_strength=50)) == 0.0
    assert tr.effective_strength(SimpleNamespace(proximity_enabled=True, proximity_strength="x")) == 0.0


def test_link_endpoints():
    assert tr.link_endpoints(None) is None
    rel = tr.TargetRelations()
    feed(rel, (5, lambda i, t: [(box_at(330, 320), 0.9), (box_at(375, 320), 0.9)]))
    assert tr.link_endpoints(rel.relation) == pytest.approx((330, 320, 375, 320))


def test_per_frame_cost_stays_small():
    rel = tr.TargetRelations()
    boxes = [box_at(100 + 55 * k, 300 + (k % 3) * 20) for k in range(10)]
    aim = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    confs = [0.8] * 10
    t0 = time.perf_counter()
    n = 300
    for i in range(n):
        rel.update(boxes, confs, aim, *CROSS, 100.0 + i / 60.0)
    per_frame_ms = (time.perf_counter() - t0) * 1000.0 / n
    assert per_frame_ms < 5.0, per_frame_ms          # generous CI bound; typically ~0.1 ms


# ── integration helpers (no win32 needed) ────────────────────────────────────
def _composite_order(targets, weight=0.75):
    return sorted(targets, key=lambda x: x[0] * (1.0 - x[1] * weight))


def test_apply_proximity_is_identity_when_off_or_without_data():
    targets = [(900.0, 0.9, 1, 1, box_at(350, 320)), (400.0, 0.8, 2, 2, box_at(330, 320))]
    assert tr.apply_proximity(targets, None, 0.5, 100.0) is targets
    assert tr.apply_proximity(targets, tr.TargetRelations(), 0.0, 100.0) is targets
    rel = tr.TargetRelations()                                  # no frame data yet -> every factor is 1.0
    assert [t[0] for t in tr.apply_proximity(targets, rel, 0.5, 100.0)] == [900.0, 400.0]
    assert _composite_order(targets) == _composite_order(tr.apply_proximity(targets, rel, 0.5, 100.0))


def test_apply_proximity_keeps_tuple_shape_and_penalises_the_far_member():
    rel = tr.TargetRelations()
    near, far = box_at(330, 320), box_at(375, 320)
    feed(rel, (40, lambda i, t: [(near, 0.9), (far, 0.9)]))
    now = 100.0 + 39 / 60.0
    targets = [(55.0 ** 2, 0.9, 375, 320, far), (10.0 ** 2, 0.9, 330, 320, near)]
    out = tr.apply_proximity(targets, rel, 0.5, now)
    assert all(len(o) == 5 and o[1:] == t[1:] for o, t in zip(out, targets))
    assert out[0][0] > targets[0][0] and out[1][0] >= targets[1][0]
    assert out[0][0] / targets[0][0] > out[1][0] / targets[1][0]


def test_proximity_turns_a_noisy_near_tie_into_a_stable_choice():
    """Two equidistant neighbours whose single-frame confidence alternates: plain composite flips with it,
    the proximity layer keeps one answer."""
    rnd = random.Random(11)
    rel = tr.TargetRelations()
    a_box, b_box = box_at(345, 320), box_at(295, 320)             # both 25 px from the crosshair
    plain, prox = [], []
    for i in range(300):
        t = 100.0 + i / 60.0
        ca, cb = (0.95, 0.55) if rnd.random() < 0.5 else (0.55, 0.95)
        boxes = [a_box, b_box]
        aim = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        rel.update(boxes, [ca, cb], aim, *CROSS, t)
        targets = [(25.0 ** 2, ca, aim[0][0], aim[0][1], a_box), (25.0 ** 2, cb, aim[1][0], aim[1][1], b_box)]
        plain.append(_composite_order(targets)[0][4] is a_box)
        prox.append(_composite_order(tr.apply_proximity(targets, rel, 1.0, t, 0.75))[0][4] is a_box)

    def flips(seq):
        return sum(1 for x, y in zip(seq, seq[1:]) if x != y)
    assert flips(plain) > 40                                      # the plain score follows the noise
    assert flips(prox) < flips(plain) // 2                        # the proximity layer calms it


# ── config ───────────────────────────────────────────────────────────────────
def _new_config():
    from unittest.mock import patch
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core.config import Config
        return Config()


def test_proximity_settings_default_off_persist_and_clamp():
    from core import config as cfgmod
    c = _new_config()
    assert (c.proximity_enabled, c.proximity_strength, c.proximity_compete_pct, c.proximity_dwell_ms) == (False, 50, 150, 120)
    assert c.show_target_link is False and c.target_link is None
    c.proximity_enabled, c.proximity_strength, c.show_target_link = True, 80, True
    d = c.to_dict()
    assert d["tracking"]["proximity"] == {"enabled": True, "strength": 80, "compete_pct": 150, "dwell_ms": 120}
    assert d["display"]["show_target_link"] is True and "'target_link'" not in str(d)
    c2 = _new_config()
    c2.from_dict(d)
    assert (c2.proximity_enabled, c2.proximity_strength, c2.show_target_link) == (True, 80, True)
    c.proximity_strength, c.proximity_compete_pct, c.proximity_dwell_ms = 999, 5, float("nan")
    cfgmod.validate_config(c)
    assert (c.proximity_strength, c.proximity_compete_pct, c.proximity_dwell_ms) == (100, 100, 120)
    old = _new_config()
    old.from_dict({"aim": {"fov_size": 250}})                 # an old file without any of it
    assert old.proximity_enabled is False


def test_proximity_settings_are_aim_preset_fields_but_the_link_toggle_is_not():
    from core.config_manager import _AIM_PRESET_FIELDS
    assert {"proximity_enabled", "proximity_strength", "proximity_compete_pct", "proximity_dwell_ms"} <= set(_AIM_PRESET_FIELDS)
    assert "show_target_link" not in _AIM_PRESET_FIELDS and "target_link" not in _AIM_PRESET_FIELDS


# ── Anchor FOV: persistence of the closest-target pick ───────────────────────
def _afov_cfg(**kw):
    c = SimpleNamespace(
        fov_shrink_mode="anchor", fov_size=300, fov_height=300, crosshairX=320, crosshairY=320,
        afov_source="detection", afov_position="center", afov_offset_x=0, afov_offset_y=0,
        afov_follow_speed=12.0, afov_lost_behavior="hold", fov_circle_filter_enabled=False,
        target_priority_mode="distance", proximity_enabled=True, proximity_strength=50, proximity_dwell_ms=120)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _afov_run(c, state, boxes_fn, secs, start=100.0, fps=60.0):
    from core import anchor_fov as af
    region = {"left": 0, "top": 0, "width": 640, "height": 640}
    out = None
    for i in range(int(secs * fps)):
        t = start + i / fps
        state.locked_box = None
        boxes = boxes_fn(t)
        out = af.update_anchor_fov(c, state, boxes, 320.0, 320.0, region, t, confidences=[0.9] * len(boxes))
    return out


def test_anchor_pick_is_persistent_with_proximity_and_flips_without():
    from core.target_tracking import TargetTracker

    def boxes_at(t):
        # B is slightly closer than A on every other 100 ms, then A again: a noisy near-tie
        wobble = 3.0 if int(t * 10) % 2 == 0 else -3.0
        return [box_at(350 + wobble, 320), box_at(290 + wobble, 320)]

    def picks(proximity):
        st = SimpleNamespace(afov=None, tracker=TargetTracker(), locked_box=None, relations=tr.TargetRelations() if proximity else None)
        c = _afov_cfg(proximity_enabled=proximity)
        xs = []
        from core import anchor_fov as af
        region = {"left": 0, "top": 0, "width": 640, "height": 640}
        for i in range(240):
            t = 100.0 + i / 60.0
            boxes = boxes_at(t)
            if proximity:
                aim = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
                st.relations.update(boxes, [0.9, 0.9], aim, 320.0, 320.0, t)
            af.update_anchor_fov(c, st, boxes, 320.0, 320.0, region, t, confidences=[0.9, 0.9])
            xs.append(round(st.afov.ax))
        return xs

    def changes(xs):
        return sum(1 for a, b in zip(xs, xs[1:]) if abs(a - b) > 20)
    assert changes(picks(False)) >= 8
    assert changes(picks(True)) <= 1


def test_anchor_switches_when_a_rival_is_clearly_and_durably_better():
    from core.target_tracking import TargetTracker
    st = SimpleNamespace(afov=None, tracker=TargetTracker(), locked_box=None, relations=None)
    c = _afov_cfg()
    _afov_run(c, st, lambda t: [box_at(360, 320), box_at(250, 320)], 1.0)          # pick: the nearer (360)
    assert st.afov.pick_box is not None and abs((st.afov.pick_box[0] + st.afov.pick_box[2]) / 2 - 360) < 1
    # the other target moves right next to the crosshair: >25 % better -> switch after the dwell
    _afov_run(c, st, lambda t: [box_at(360, 320), box_at(322, 320)], 1.0, start=101.0)
    assert abs((st.afov.pick_box[0] + st.afov.pick_box[2]) / 2 - 322) < 1


def test_anchor_without_proximity_is_unchanged_and_keeps_no_pick():
    from core.target_tracking import TargetTracker
    st = SimpleNamespace(afov=None, tracker=TargetTracker(), locked_box=None, relations=None)
    _afov_run(_afov_cfg(proximity_enabled=False), st, lambda t: [box_at(360, 320), box_at(250, 320)], 0.5)
    assert st.afov.pick_box is None


# ── Web Control schema ───────────────────────────────────────────────────────
def test_web_control_round_trip_for_proximity_and_target_link():
    from core import web_control_settings as wcs
    config = SimpleNamespace(proximity_enabled=False, proximity_strength=50, proximity_compete_pct=150,
                             proximity_dwell_ms=120, show_target_link=False)
    shown = wcs.get_tab_settings(config, "aim")
    assert shown["proximity_enabled"] is False and shown["proximity_strength"] == 50
    res = wcs.apply_tab_settings(config, "aim", {"proximity_enabled": True, "proximity_strength": 80,
                                                 "proximity_compete_pct": 200, "proximity_dwell_ms": 200})
    assert res["ok"] is True
    assert (config.proximity_enabled, config.proximity_strength, config.proximity_compete_pct, config.proximity_dwell_ms) == (True, 80, 200, 200)
    assert wcs.apply_tab_settings(config, "visuals", {"show_target_link": True})["ok"] is True and config.show_target_link is True
    wcs.apply_tab_settings(config, "aim", {"proximity_strength": 500})      # out of range values are clamped
    assert config.proximity_strength == 100
    assert wcs.apply_tab_settings(config, "aim", {"proximity_strength": "x"})["ok"] is False


def test_web_esp_snapshot_link_key_is_gated_and_shifted():
    from core import esp_server
    c = _new_config()
    c.screenshot_method = "mss"
    c.target_link = (920.0, 500.0, 1030.0, 520.0)
    esp_server._config = c
    c.show_target_link = False
    assert esp_server._build_snapshot()["link"] is None
    c.show_target_link = True
    snap = esp_server._build_snapshot()
    assert snap["link"] == {"near": {"x": 920, "y": 500}, "far": {"x": 1030, "y": 520}}
    assert snap["settings"]["show_target_link"] is True
    c.target_link = None
    assert esp_server._build_snapshot()["link"] is None
