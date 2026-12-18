"""Mouse Profile target loop (core/mouse_targets.py)."""
import math

import pytest

from core.mouse_targets import THEMES, TargetField, theme_for


@pytest.mark.parametrize("key", list(THEMES))
@pytest.mark.parametrize("size", [(800, 600), (1280, 720), (1920, 1080), (2560, 1440)])
def test_spawns_stay_inside_the_safe_rect(key, size):
    f = TargetField(key, *size, seed=11)
    f.start(0, (size[0] / 2, size[1] / 2))
    x0, y0, x1, y1 = f.safe_rect
    for k in range(200):
        t = f.targets[k % len(f.targets)]
        assert x0 <= t.x <= x1 and y0 <= t.y <= y1
        f.click(t.x, t.y, 1000 * (k + 1))
    for t in f.history:
        assert x0 <= t.spawn_x <= x1 and y0 <= t.spawn_y <= y1


def test_hud_band_is_kept_free():
    f = TargetField("range_grid", 1280, 720, seed=1)
    f.start(0)
    for _ in range(100):
        f.click(f.targets[0].x, f.targets[0].y, 1)
    assert min(t.spawn_y - t.radius for t in f.history) >= f.hud_clear


@pytest.mark.parametrize("key,active", [("range_grid", 1), ("flick_arena", 3), ("track_lab", 2)])
def test_active_set_size_is_constant(key, active):
    f = TargetField(key, 1280, 720, seed=2)
    f.start(0, (640, 360))
    assert len(f.targets) == active
    for k in range(30):
        f.click(f.targets[0].x, f.targets[0].y, k)
        assert len(f.targets) == active


def test_hit_miss_and_counters():
    f = TargetField("range_grid", 1280, 720, seed=3)
    f.start(0)
    t = f.targets[0]
    r = f.click(t.x + t.radius * 3, t.y, 100)                  # clearly outside
    assert r.hit is None and r.nearest is t and t.miss_count == 1
    r = f.click(t.x + t.radius * 0.5, t.y, 200)                # inside
    assert r.hit is t and t.hit_t_us == 200 and r.spawned
    assert (f.hits, f.clicks) == (1, 2)
    rec = t.as_record()
    assert rec["miss_flag"] is True and rec["hit_t_us"] == 200 and "hit_x" in rec


def test_seed_makes_the_sequence_reproducible():
    def run(seed):
        f = TargetField("flick_arena", 1280, 720, seed=seed)
        f.start(0, (100, 100))
        for k in range(10):
            f.click(f.targets[0].x, f.targets[0].y, k)
        return [(round(t.spawn_x, 3), round(t.spawn_y, 3)) for t in f.history]
    assert run(7) == run(7)
    assert run(7) != run(8)


def test_flick_arena_spawns_are_farther_from_the_cursor_than_range_grid():
    def mean_spawn_distance(key):
        f = TargetField(key, 1920, 1080, seed=4)
        f.start(0, (960.0, 540.0))
        total, n = 0.0, 0
        for k in range(80):
            t = f.targets[0]
            r = f.click(t.x, t.y, k)
            total += math.hypot(r.spawned[0].x - t.x, r.spawned[0].y - t.y)
            n += 1
        return total / n
    assert mean_spawn_distance("flick_arena") > mean_spawn_distance("range_grid")


def test_track_lab_targets_drift_and_stay_inside():
    f = TargetField("track_lab", 1280, 720, seed=5)
    f.start(0)
    x0, y0, x1, y1 = f.safe_rect
    before = [(t.x, t.y) for t in f.targets]
    for _ in range(2000):
        f.update(1 / 60)
        for t in f.targets:
            assert x0 - 1e-6 <= t.x <= x1 + 1e-6 and y0 - 1e-6 <= t.y <= y1 + 1e-6
    assert [(t.x, t.y) for t in f.targets] != before
    assert all(t.drifting for t in f.targets)


@pytest.mark.parametrize("dt", [0.0, -1.0, float("nan")])
def test_bad_dt_does_not_move_targets(dt):
    f = TargetField("track_lab", 1280, 720, seed=5)
    f.start(0)
    before = [(t.x, t.y) for t in f.targets]
    f.update(dt)
    assert [(t.x, t.y) for t in f.targets] == before


def test_canvas_too_small_is_refused():
    with pytest.raises(ValueError):
        TargetField("flick_arena", 120, 100)


def test_unknown_theme_falls_back():
    assert theme_for("nope").key == "range_grid"
