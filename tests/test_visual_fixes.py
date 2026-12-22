"""Regression tests for the visuals audit (branch better-visuals): data feed, snapshot, aim point, tracer.

Everything here is pure (no Qt); the cv2 test draws on a numpy frame.
"""
import json
import math
import queue
import sys
import types

import pytest

from core import esp_server
from core.aim_point import calculate_aim_target
from core.box_style import box_thickness
from core.makcu_buttons import button_held
from core.overlay_feed import MAX_HOLD_POLLS, OverlayFeed, drain_latest, sanitize, stale_after_s


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def q_with(*items):
    q = queue.Queue()
    for it in items:
        q.put(it)
    return q


class TestOverlayFeed:
    def test_drain_returns_the_newest_not_the_oldest(self):
        assert drain_latest(q_with([1], [2], [3])) == [3]
        assert drain_latest(queue.Queue()) != [1]

    def test_poll_catches_up_with_a_producer_that_queued_several_frames(self):
        f = OverlayFeed(Clock())
        bq = q_with([[0, 0, 10, 10]], [[5, 5, 20, 20]], [[9, 9, 30, 30]])
        cq = q_with([0.1], [0.2], [0.3])
        assert f.poll(bq, cq) is True
        assert f.boxes == [[9.0, 9.0, 30.0, 30.0]] and f.confidences == [0.3]

    def test_torn_pair_is_held_until_the_partner_arrives(self):
        f = OverlayFeed(Clock())
        bq, cq = queue.Queue(), queue.Queue()
        bq.put([[0, 0, 10, 10], [20, 20, 40, 40]])                  # boxes of frame N+1 ...
        assert f.poll(bq, cq) is False and f.boxes == []            # ... their confidences have not been put yet
        cq.put([0.9, 0.8])
        assert f.poll(bq, cq) is True and f.confidences == [0.9, 0.8]
        assert f.torn_holds == 1

    def test_mismatched_lengths_are_published_after_a_bounded_wait(self):
        f = OverlayFeed(Clock())
        bq = q_with([[0, 0, 10, 10], [1, 1, 5, 5]])
        cq = q_with([0.9])                                          # permanently one short
        results = [f.poll(bq, cq)] + [f.poll(queue.Queue(), queue.Queue()) for _ in range(MAX_HOLD_POLLS)]
        assert results[-1] is True and len(f.boxes) == 2             # not frozen forever

    def test_non_finite_boxes_are_dropped_with_their_confidence(self):
        boxes, confs, dropped = sanitize(
            [[0, 0, 10, 10], [float("nan"), 0, 5, 5], [0, 0, float("inf"), 4], [1, 2, 3], [2, 2, 8, 8]],
            [0.9, 0.8, 0.7, 0.6, float("nan")])
        assert boxes == [[0.0, 0.0, 10.0, 10.0], [2.0, 2.0, 8.0, 8.0]]
        assert confs == [0.9, 0.0] and dropped == 3                   # a NaN confidence becomes 0

    def test_expiry_clears_boxes_when_the_producer_goes_quiet(self):
        clock = Clock()
        f = OverlayFeed(clock)
        f.poll(q_with([[0, 0, 10, 10]]), q_with([0.9]))
        clock.t += 1.0
        assert f.expire(1.5) is False and f.boxes
        clock.t += 1.0
        assert f.expire(1.5) is True and f.boxes == [] and f.age_s() == pytest.approx(2.0)
        assert f.expire(1.5) is False                                 # already empty

    def test_stale_after_is_generous_but_never_below_1_5_s(self):
        assert stale_after_s(0.016) == 1.5
        assert stale_after_s(1.0) == 5.0
        assert stale_after_s(float("nan")) == 1.5 and stale_after_s(None) == 1.5 and stale_after_s(-1) == 1.5


class TestBoxThickness:
    def test_non_finite_confidence_does_not_raise(self):
        class Cfg:
            box_line_thickness = 0
        for bad in (float("nan"), float("inf"), None, "x"):
            assert box_thickness(Cfg(), bad) in (1, 2, 3)
        assert box_thickness(Cfg(), 1.0) == 3 and box_thickness(Cfg(), 0.0) == 1


class TestMakcuButtons:
    def test_every_trigger_reads_its_own_button(self):
        mm = types.SimpleNamespace(lmb_held=False, rmb_held=False, mmb_held=True, side1_held=False, side2_held=False)
        assert button_held(mm, "mmb") is True
        assert button_held(mm, "lmb") is False and button_held(mm, "rmb") is False
        assert button_held(mm, "side1") is False and button_held(mm, "side2") is False
        mm.side2_held, mm.lmb_held = True, True
        assert button_held(mm, "side2") is True
        assert button_held(mm, "nonsense") is True                     # unknown name = the left button, as ai_loop

    def test_status_panel_and_ai_loop_share_the_mapping(self):
        from core import makcu_buttons
        assert set(makcu_buttons.BUTTON_ATTRS) == {"lmb", "rmb", "mmb", "side1", "side2"}


class _Cfg:
    """Snapshot-capable config: just what _build_snapshot reads."""
    width, height = 1920, 1080
    crosshairX, crosshairY = 960, 540
    fov_size = 200
    detect_range_size = 640
    aim_part = "custom"
    aim_custom_y_pct = 30.0
    head_height_ratio = 0.26
    aim_y_offset_frac = 0.10
    aim_x_offset_frac = 0.0
    latest_all_boxes = [[100, 200, 160, 300]]
    latest_all_confidences = [0.9]
    web_esp_fps = 60


class TestSnapshotAimPoints:
    def test_aim_points_use_the_real_formula_including_offsets(self):
        esp_server._config = _Cfg()
        snap = esp_server._build_snapshot()
        # custom 30% of the height 100 + y offset 0.10 * 100 = 40 below the top
        assert snap["aim_points"] == [[130.0, 240.0]]
        assert snap["aim_points"][0] == list(calculate_aim_target([100, 200, 160, 300], "custom", 0.26, _Cfg()))

    def test_boxes_and_aim_points_stay_aligned_when_a_box_is_invalid(self):
        class C(_Cfg):
            latest_all_boxes = [[0, 0, 10, 10], [float("nan"), 0, 5, 5], [20, 20, 40, 60]]
            latest_all_confidences = [0.9, 0.8, 0.7]
        esp_server._config = C()
        snap = esp_server._build_snapshot()
        assert len(snap["boxes"]) == len(snap["aim_points"]) == 2

    def test_detect_region_at_the_left_edge_is_the_real_crop_not_a_square_around_the_crosshair(self):
        class C(_Cfg):
            crosshairX, crosshairY = 100, 540
        esp_server._config = C()
        reg = esp_server._build_snapshot()["detect_region"]
        # the real crop slides to x=0 (left = max(0, 100 - 320)); a square centred on the crosshair would start at -220
        assert reg == {"x": 0, "y": 220, "w": 640, "h": 640}

    def test_detect_region_at_the_right_edge_is_truncated(self):
        class C(_Cfg):
            crosshairX, crosshairY = 1800, 540
        esp_server._config = C()
        reg = esp_server._build_snapshot()["detect_region"]
        assert reg == {"x": 1480, "y": 220, "w": 1920 - 1480, "h": 640}

    def test_detect_region_in_the_middle_is_the_full_square(self):
        esp_server._config = _Cfg()
        reg = esp_server._build_snapshot()["detect_region"]
        assert reg == {"x": 640, "y": 220, "w": 640, "h": 640}


class TestSnapshotEncoding:
    def test_non_finite_floats_become_null_not_bare_nan(self):
        snap = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": -math.inf, "e": 2.5}}
        text = esp_server._encode_snapshot(snap)

        def strict(const):
            raise ValueError(const)
        data = json.loads(text, parse_constant=strict)                # a browser's JSON.parse would also reject NaN
        assert data == {"a": None, "b": [1.0, None], "c": {"d": None, "e": 2.5}}

    def test_finite_snapshot_takes_the_fast_path_unchanged(self):
        snap = {"a": 1, "b": [1.5, 2], "c": "x"}
        assert esp_server._encode_snapshot(snap) == json.dumps(snap, separators=(",", ":"))

    def test_real_snapshot_with_a_nan_confidence_is_valid_json(self):
        class C(_Cfg):
            latest_all_confidences = [float("nan")]
        esp_server._config = C()
        text = esp_server._encode_snapshot(esp_server._build_snapshot())
        assert json.loads(text, parse_constant=lambda c: pytest.fail(c))["confidences"] == [None]


cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def sc():
    """core.screen_capture imported against a real cv2 (it needs no Windows modules)."""
    from core import screen_capture
    return screen_capture


class TestPreviewTracer:
    def _cfg(self, **kw):
        base = dict(AimToggle=True, crosshairX=200, crosshairY=200, fov_size=200, fov_height=200,
                    show_tracer_line=True, show_boxes=False, show_fov=False, aim_part="custom",
                    aim_custom_y_pct=50.0, head_height_ratio=0.26, tracer_line_thickness=2,
                    latest_boxes=[], latest_confidences=[])
        base.update(kw)
        return types.SimpleNamespace(**base)

    def _frame(self):
        import numpy as np
        return np.zeros((400, 400, 3), dtype=np.uint8)

    def test_box_that_intersects_the_fov_gets_a_tracer_even_if_its_centre_is_outside(self, sc):
        # FOV half-width 100 around x=200 -> [100, 300]; box x 250..450 intersects it, its centre 350 does not.
        cfg = self._cfg(latest_boxes=[[250.0, 180.0, 450.0, 220.0]])
        out = sc._draw_detection_overlay(self._frame(), None, cfg)
        assert out.any(), "the tracer for a selectable box must be drawn"

    def test_tracer_ends_at_the_aim_point_not_the_box_centre(self, sc):
        # aim_part custom 10% -> aim y = 100 + 0.10*100 = 110; box centre y would be 150
        cfg = self._cfg(latest_boxes=[[250.0, 100.0, 290.0, 200.0]], aim_custom_y_pct=10.0)
        out = sc._draw_detection_overlay(self._frame(), None, cfg)
        ys, xs = (out.sum(axis=2) > 0).nonzero()
        assert ys.min() <= 112 and xs.max() >= 268                     # reaches the aim point (270, 110)
        assert not ((abs(ys - 150) < 3) & (xs > 280)).any()            # nothing near the centre (270, 150)

    def test_box_outside_the_fov_gets_no_tracer(self, sc):
        cfg = self._cfg(latest_boxes=[[350.0, 180.0, 395.0, 220.0]])
        assert not sc._draw_detection_overlay(self._frame(), None, cfg).any()

    def test_non_finite_box_is_skipped(self, sc):
        cfg = self._cfg(latest_boxes=[[float("nan"), 0, 10, 10], [250.0, 180.0, 450.0, 220.0]])
        assert sc._draw_detection_overlay(self._frame(), None, cfg).any()


class TestPreviewPublication:
    def test_frame_and_region_are_published_and_read_together(self, sc):
        import numpy as np
        f = np.zeros((2, 2, 3), dtype=np.uint8)
        sc.set_preview(f, {"left": 1, "top": 2, "width": 3, "height": 4})
        frame, region = sc.get_preview()
        assert frame is f and region == {"left": 1, "top": 2, "width": 3, "height": 4}
        assert sc.preview_wanted() is True                              # reading counts as demand, like get_preview_frame


def test_pure_modules_do_not_pull_in_win32():
    """aim_point / overlay_feed / makcu_buttons are importable on any machine (a fresh interpreter, so what other
    tests imported cannot hide a dependency)."""
    import pathlib
    import subprocess
    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    code = ("import sys; sys.path.insert(0, %r); import core.aim_point, core.overlay_feed, core.makcu_buttons; "
            "print('win32api' in sys.modules, 'PyQt6' in sys.modules)" % str(src))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False False"
