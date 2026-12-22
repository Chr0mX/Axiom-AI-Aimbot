"""Surfaces agree with each other: crosshair shape, Detection Range shape, crosshair while Aim Toggle is off, and
what "Aim Status" means. (Decisions Q1 / Q3 / Q4 / Q5 of docs/VISUAL_DEBUG.md.)"""
from __future__ import annotations

import re
import types
from pathlib import Path

import pytest

from core.aim_status import aim_engaged
from core.box_style import CROSSHAIR_ARM_FACTOR, crosshair_geometry, crosshair_key

ROOT = Path(__file__).resolve().parent.parent


def _cfg(**kw):
    base = dict(AimToggle=True, crosshairX=200, crosshairY=200, fov_size=200, fov_height=200, show_boxes=False,
                show_fov=False, show_tracer_line=False, show_crosshair=True, crosshair_style="dot", crosshair_size=4,
                crosshair_color_r=255, crosshair_color_g=0, crosshair_color_b=0, latest_boxes=[],
                latest_confidences=[])
    base.update(kw)
    return types.SimpleNamespace(**base)


class TestCrosshairGeometry:
    def test_dot_radius_is_the_size_and_cross_arm_is_three_times_it(self):
        g = crosshair_geometry(_cfg(crosshair_size=4, crosshair_style="cross"))
        assert g["dot_radius"] == 4 and g["arm"] == 4 * CROSSHAIR_ARM_FACTOR == 12 and g["style"] == "cross"

    def test_defaults_for_a_bare_config(self):
        g = crosshair_geometry(types.SimpleNamespace())
        assert (g["style"], g["size"], g["rgb"]) == ("dot", 4, (255, 255, 255))

    @pytest.mark.parametrize("bad", [None, "x", float("nan"), float("inf"), -5, 0, 10 ** 9])
    def test_bad_size_never_raises_and_stays_in_range(self, bad):
        g = crosshair_geometry(_cfg(crosshair_size=bad))
        assert 1 <= g["size"] <= 200 and g["arm"] == g["size"] * CROSSHAIR_ARM_FACTOR

    def test_colour_channels_are_clamped(self):
        g = crosshair_geometry(_cfg(crosshair_color_r=999, crosshair_color_g=-4, crosshair_color_b="x"))
        assert g["rgb"] == (255, 0, 255)

    def test_unknown_style_is_a_dot(self):
        assert crosshair_geometry(_cfg(crosshair_style="banana"))["style"] == "dot"

    def test_key_changes_with_everything_that_changes_the_picture(self):
        base = crosshair_key(_cfg())
        assert crosshair_key(_cfg()) == base
        for kw in (dict(crosshairX=201), dict(crosshairY=1), dict(crosshair_size=5), dict(crosshair_style="cross"),
                   dict(crosshair_color_g=9), dict(show_crosshair=False)):
            assert crosshair_key(_cfg(**kw)) != base, kw

    def test_hidden_crosshair_key_ignores_the_rest(self):
        assert crosshair_key(_cfg(show_crosshair=False, crosshair_size=9)) == crosshair_key(_cfg(show_crosshair=False))


cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def sc():
    from core import screen_capture
    return screen_capture


def _frame(alpha=False):
    return np.zeros((400, 400, 4 if alpha else 3), dtype=np.uint8)


class TestPreviewCrosshair:
    def test_dot_is_drawn_with_the_shared_radius_and_colour(self, sc):
        out = sc._draw_detection_overlay(_frame(), None, _cfg())
        ys, xs = (out.sum(axis=2) > 0).nonzero()
        assert xs.min() >= 200 - 4 - 1 and xs.max() <= 200 + 4 + 1 and ys.min() >= 200 - 5 and ys.max() <= 205
        assert tuple(out[200, 200]) == (0, 0, 255)                      # BGR of (r=255, g=0, b=0)

    def test_cross_arm_matches_the_shared_arm(self, sc):
        out = sc._draw_detection_overlay(_frame(), None, _cfg(crosshair_style="cross", crosshair_size=4))
        ys, xs = (out.sum(axis=2) > 0).nonzero()
        # anti-aliased lines may spill one pixel past the arm end
        assert 200 - 13 <= xs.min() <= 200 - 12 and 200 + 12 <= xs.max() <= 200 + 13
        assert 200 - 13 <= ys.min() <= 200 - 12 and 200 + 12 <= ys.max() <= 200 + 13

    def test_bgra_frame(self, sc):
        out = sc._draw_detection_overlay(_frame(alpha=True), None, _cfg(), has_alpha=True)
        assert tuple(out[200, 200]) == (0, 0, 255, 255)

    def test_nothing_drawn_when_show_crosshair_is_off(self, sc):
        assert not sc._draw_detection_overlay(_frame(), None, _cfg(show_crosshair=False)).any()

    def test_crosshair_stays_while_aim_toggle_is_off_but_nothing_else_does(self, sc):
        cfg = _cfg(AimToggle=False, show_fov=True, show_detect_range=True, show_boxes=True,
                   latest_boxes=[[10.0, 10.0, 90.0, 90.0]], latest_confidences=[0.9])
        out = sc._draw_detection_overlay(_frame(), None, cfg)
        ys, xs = (out.sum(axis=2) > 0).nonzero()
        assert out.any()
        assert xs.min() >= 195 and xs.max() <= 205 and ys.min() >= 195 and ys.max() <= 205    # only the dot

    def test_aim_toggle_off_and_crosshair_hidden_is_still_a_blank_frame(self, sc):
        assert not sc._draw_detection_overlay(_frame(), None, _cfg(AimToggle=False, show_crosshair=False)).any()

    def test_off_centre_and_off_frame_crosshair_never_raises(self, sc):
        for x, y in ((0, 0), (399, 399), (-50, 9000), (10 ** 6, 5)):
            sc._draw_detection_overlay(_frame(), None, _cfg(crosshairX=x, crosshairY=y))

    def test_non_numeric_crosshair_position_is_skipped_not_fatal(self, sc):
        for bad in ("x", float("nan"), None):
            frame = _frame()
            sc._draw_crosshair_cv(frame, _cfg(crosshairX=bad), False)
            assert not frame.any()


class TestDetectionRangeIsARectangle:
    @pytest.mark.parametrize("circle", [False, True])
    def test_preview_draws_the_same_rectangle_for_either_fov_shape(self, sc, circle):
        cfg = _cfg(show_crosshair=False, show_detect_range=True, fov_circle_filter_enabled=circle,
                   detect_range_line_thickness=1)
        region = {"left": 100, "top": 100, "width": 200, "height": 200}
        out = sc._draw_detection_overlay(_frame(), region, cfg)
        mask = out.sum(axis=2) > 0
        for x, y in ((100, 100), (300, 100), (100, 300), (300, 300)):     # the corners are on it: not an ellipse
            assert mask[y - 1:y + 2, x - 1:x + 2].any(), (x, y, circle)

    def test_both_fov_shapes_give_pixel_identical_detection_ranges(self, sc):
        region = {"left": 50, "top": 60, "width": 180, "height": 180}
        a = sc._draw_detection_overlay(_frame(), region, _cfg(show_crosshair=False, show_detect_range=True,
                                                             fov_circle_filter_enabled=False))
        b = sc._draw_detection_overlay(_frame(), region, _cfg(show_crosshair=False, show_detect_range=True,
                                                             fov_circle_filter_enabled=True))
        assert np.array_equal(a, b)


class TestSourceAgreement:
    """The overlay (Qt) and the web page are drawn by code that cannot be imported here, so what must agree is
    pinned on their source."""

    def test_web_page_uses_the_same_arm_factor(self):
        js = (ROOT / "src/web_overlay/app.js").read_text(encoding="utf-8")
        m = re.search(r"const CROSSHAIR_ARM_FACTOR = (\d+);", js)
        assert m and int(m.group(1)) == CROSSHAIR_ARM_FACTOR

    def test_web_page_crosshair_dot_radius_is_the_size(self):
        js = (ROOT / "src/web_overlay/app.js").read_text(encoding="utf-8")
        assert "ctx.ellipse(cx, cy, Math.max(1, sxr), Math.max(1, syr)" in js     # was sxr / 2

    def test_web_page_detect_range_is_always_a_rectangle(self):
        js = (ROOT / "src/web_overlay/app.js").read_text(encoding="utf-8")
        block = js[js.index("if (st.show_detect_range)"):]
        block = block[:block.index("// FOV")]
        assert "strokeRect" in block and "ellipse" not in block

    def test_qt_overlay_detect_range_is_always_a_rectangle(self):
        src = (ROOT / "src/gui/overlay.py").read_text(encoding="utf-8")
        i = src.index("reg['width'] > 0 and reg['height'] > 0")
        block = src[i:i + 700]
        assert "drawRect" in block and "drawEllipse" not in block

    def test_qt_overlay_uses_the_shared_crosshair_shape_and_survives_aim_toggle_off(self):
        src = (ROOT / "src/gui/overlay.py").read_text(encoding="utf-8")
        assert "_crosshair_geometry(self.config)" in src and "size * 3" not in src
        i = src.index("if not self.config.AimToggle:\n            # Aim Toggle off")
        assert "self._draw_crosshair(painter)" in src[i:i + 500]

    def test_status_panel_reads_the_loops_verdict_not_the_physical_button(self):
        src = (ROOT / "src/gui/status_panel.py").read_text(encoding="utf-8")
        assert "aim_engaged(self.config)" in src and "button_held" not in src


class TestAimEngaged:
    def test_follows_the_loops_verdict_including_the_disengage_delay(self):
        # ai_loop keeps makcu_aim_active True for makcu_disengage_delay seconds after the button is released
        assert aim_engaged(types.SimpleNamespace(AimToggle=True, makcu_aim_active=True))

    def test_idle_when_the_loop_is_not_aiming(self):
        assert not aim_engaged(types.SimpleNamespace(AimToggle=True, makcu_aim_active=False))

    def test_toggle_off_wins(self):
        assert not aim_engaged(types.SimpleNamespace(AimToggle=False, makcu_aim_active=True))

    def test_bare_config_is_idle(self):
        assert not aim_engaged(types.SimpleNamespace())
