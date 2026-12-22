"""Visual Debug panels are movable: the placement rules (pure), the saved setting, every surface that draws them,
and the copies of the rules the web pages carry."""
from __future__ import annotations

import json
import math
import re
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from core import debug_layout as dl
from core import visual_debug as vd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


class TestRules:
    @pytest.mark.parametrize("name,expect", [("readout", (8, 8)), ("timing", (1920 - 300 - 8, 8)),
                                             ("filters", (1920 - 300 - 8, 1080 - 100 - 8)), ("legend", (8, 1080 - 100 - 8))])
    def test_no_saved_position_is_exactly_the_old_corner_layout(self, name, expect):
        assert dl.place({}, name, 1920, 1080, 300, 100) == expect

    def test_anchor_tables_agree(self):
        assert set(dl.ANCHOR_OF) == set(dl.PANELS) and dl.PANEL_OF_ANCHOR == {"tl": "readout", "tr": "timing",
                                                                              "br": "filters", "bl": "legend"}
        assert [dl.default_fraction(n) for n in dl.PANELS] == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

    def test_sanitize_keeps_good_entries_only(self):
        raw = {"readout": [0.25, 0.75], "timing": [2, -1], "filters": ["a", 0], "legend": [0.1], "bogus": [0, 0],
               "extra": 1}
        assert dl.sanitize(raw) == {"readout": (0.25, 0.75), "timing": (1.0, 0.0)}      # clamped, the rest dropped

    @pytest.mark.parametrize("raw", [None, [], "x", 5, {"readout": None}, {"readout": [math.nan, 0.5]},
                                     {"readout": [math.inf, 0]}, {"readout": [True, False]}, {"readout": "ab"},
                                     {"readout": {"x": 1, "y": 2}}])
    def test_sanitize_never_raises_on_garbage(self, raw):
        assert dl.sanitize(raw) == {}

    def test_encode_is_json_safe_and_rounded(self):
        out = dl.encode({"readout": (0.123456, 1 / 3)})
        assert out == {"readout": [0.1235, 0.3333]}
        json.dumps(out, allow_nan=False)

    @pytest.mark.parametrize("fx,fy", [(0, 0), (1, 1), (0.5, 0.25), (0.9, 0.1)])
    def test_place_stays_inside_the_surface(self, fx, fy):
        x, y = dl.place({"legend": [fx, fy]}, "legend", 800, 600, 300, 120)
        assert dl.MARGIN <= x <= 800 - 300 - dl.MARGIN and dl.MARGIN <= y <= 600 - 120 - dl.MARGIN

    def test_a_panel_bigger_than_the_surface_is_pinned_to_the_margin(self):
        assert dl.place({"timing": [1, 1]}, "timing", 200, 100, 400, 300) == (dl.MARGIN, dl.MARGIN)

    @pytest.mark.parametrize("bad", [None, math.nan, math.inf, "x", -50])
    def test_bad_sizes_give_the_margin_not_an_exception(self, bad):
        x, y = dl.place({"readout": [0.5, 0.5]}, "readout", bad, bad, bad, bad)
        assert (x, y) == (dl.MARGIN, dl.MARGIN)

    @pytest.mark.parametrize("fx,fy", [(0.0, 0.0), (0.3, 0.8), (1.0, 1.0)])
    def test_to_fractions_inverts_place(self, fx, fy):
        x, y = dl.place({"readout": [fx, fy]}, "readout", 1280, 720, 280, 90)
        got = dl.to_fractions(x, y, 1280, 720, 280, 90)
        assert got == pytest.approx((fx, fy), abs=1e-9)

    def test_dragging_past_the_edge_is_clamped(self):
        assert dl.to_fractions(-500, 9999, 1280, 720, 280, 90) == (0.0, 1.0)

    def test_the_same_fraction_lands_in_the_same_relative_spot_on_any_size(self):
        a = dl.place({"readout": [0.5, 0.5]}, "readout", 1920, 1080, 300, 100)
        b = dl.place({"readout": [0.5, 0.5]}, "readout", 640, 360, 150, 60)
        assert a[0] + 150 == pytest.approx((1920) / 2, abs=1) and b[0] + 75 == pytest.approx(640 / 2, abs=1)

    def test_set_position_and_reset(self):
        lay = dl.set_position({}, "timing", 0.2, 0.4)
        lay = dl.set_position(lay, "legend", 1, 1)
        assert lay == {"timing": [0.2, 0.4], "legend": [1.0, 1.0]}
        assert dl.set_position(lay, "nope", 0, 0) == lay
        assert dl.set_position(lay, "timing", math.nan, 0) == lay
        assert dl.reset(lay, "timing") == {"legend": [1.0, 1.0]}
        assert dl.reset(lay) == {}
        assert dl.is_custom(lay, "timing") and not dl.is_custom(lay, "readout")


class TestSetting:
    def _config(self):
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_default_is_empty_and_persisted_path_is_display_debug(self):
        from core.config import _FIELD_MAP
        c = self._config()
        assert c.debug_panel_positions == {}
        assert _FIELD_MAP["debug_panel_positions"] == "display.debug.panel_positions"

    def test_round_trip_through_the_config_file(self):
        c = self._config()
        c.debug_panel_positions = {"readout": [0.1, 0.9], "legend": [1.0, 0.0]}
        data = json.loads(json.dumps(c.to_dict()))
        assert data["display"]["debug"]["panel_positions"] == {"readout": [0.1, 0.9], "legend": [1.0, 0.0]}
        d = self._config()
        d.from_dict(data)
        assert d.debug_panel_positions == c.debug_panel_positions

    def test_validation_cleans_a_hand_edited_file(self):
        from core.config import validate_config
        c = self._config()
        c.debug_panel_positions = {"readout": [5, -5], "timing": "x", "zzz": [0, 0], "filters": [math.nan, 0]}
        validate_config(c)
        assert c.debug_panel_positions == {"readout": [1.0, 0.0]}
        c.debug_panel_positions = "garbage"
        validate_config(c)
        assert c.debug_panel_positions == {}

    def test_positions_travel_in_snapshots_but_the_master_switch_does_not(self):
        from core.config_manager import _SNAPSHOT_EXCLUDED_FIELDS
        assert "debug_panel_positions" not in _SNAPSHOT_EXCLUDED_FIELDS
        assert "debug_visuals_enabled" in _SNAPSHOT_EXCLUDED_FIELDS


class _Cfg:
    """Just enough config for the pure builder + a preview frame."""
    width, height = 400, 400
    crosshairX, crosshairY = 200, 200
    fov_size = fov_height = 200
    fov_effective_size = fov_effective_height = 200
    detect_range_size = 300
    detect_interval = 0.016
    AimToggle = True
    screenshot_method = "uvc"
    min_confidence = 0.5
    aim_part = "custom"
    aim_custom_y_pct = 50.0
    head_height_ratio = 0.26
    chroma_box_speed = 0.0
    mouse_move_method = "sendinput"
    show_boxes = show_fov = show_tracer_line = show_crosshair = show_detect_range = False
    latest_boxes = []
    latest_all_boxes = []
    latest_all_confidences = []
    latest_confidences = []
    debug_visuals_enabled = True
    debug_guides = debug_raw_vs_final = debug_labels = debug_timing = debug_legend = False
    debug_readout = True
    debug_opacity = 100
    debug_panel_positions: dict = {}


def _lit(frame):
    return (frame.sum(axis=2) > 0)


class TestPreview:
    @pytest.fixture(autouse=True)
    def _sc(self):
        pytest.importorskip("cv2")
        pytest.importorskip("numpy")
        from core import screen_capture
        self.sc = screen_capture
        yield
        vd.drop_monitor("preview")

    def _render(self, positions):
        import numpy as np
        c = _Cfg()
        c.debug_panel_positions = positions
        return self.sc._draw_detection_overlay(np.zeros((400, 400, 3), np.uint8), None, c)

    def test_default_puts_the_readout_in_the_top_left_corner(self):
        ys, xs = _lit(self._render({})).nonzero()
        assert xs.min() >= 8 and xs.min() <= 14 and ys.min() >= 8 and ys.min() <= 14

    def test_a_saved_position_moves_the_panel(self):
        corner = _lit(self._render({}))
        moved = _lit(self._render({"readout": [1.0, 1.0]}))
        ys, xs = moved.nonzero()
        assert xs.max() >= 400 - 24 and ys.max() >= 400 - 24           # now against the bottom-right margin (text sits 6 px inside its plate)
        assert not (corner & moved).all()
        assert ys.min() > 200                                         # nothing left in the top half (the panel is wide, so x is not checked)

    def test_centre_position_is_roughly_centred(self):
        ys, xs = _lit(self._render({"readout": [0.5, 0.5]})).nonzero()
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        assert abs(cx - 200) < 25 and abs(cy - 200) < 25

    def test_garbage_positions_fall_back_to_the_corner(self):
        a = self._render({"readout": ["x", None]})
        b = self._render({})
        assert (a == b).all()

    def test_panel_stays_on_a_tiny_frame(self):
        import numpy as np
        c = _Cfg()
        c.debug_panel_positions = {"readout": [1, 1]}
        out = self.sc._draw_detection_overlay(np.zeros((60, 80, 3), np.uint8), None, c)
        assert out.shape == (60, 80, 3)


class TestWebSnapshot:
    def test_snapshot_carries_the_apps_layout_and_it_is_valid_json(self):
        from core import esp_server
        c = _Cfg()
        c.debug_panel_positions = {"timing": [0.3, 0.6], "junk": [1, 1]}
        c.web_esp_fps = 60
        esp_server._config = c
        try:
            dbg = esp_server._build_snapshot()["debug"]
        finally:
            vd.drop_monitor("web")
        assert dbg["layout"] == {"timing": [0.3, 0.6]}
        json.dumps(dbg, allow_nan=False)

    def test_no_layout_means_an_empty_object(self):
        from core import esp_server
        c = _Cfg()
        c.web_esp_fps = 60
        esp_server._config = c
        try:
            assert esp_server._build_snapshot()["debug"]["layout"] == {}
        finally:
            vd.drop_monitor("web")


class TestWebControl:
    def test_set_and_get(self):
        from core import web_control_settings as wcs
        c = types.SimpleNamespace(width=2560, height=1440, debug_panel_positions={})
        out = wcs.set_debug_layout(c, {"readout": [0.2, 0.3], "x": [1, 1], "timing": [9, 9]})
        assert out == {"ok": True, "layout": {"readout": [0.2, 0.3], "timing": [1.0, 1.0]}}
        got = wcs.get_debug_layout(c)
        assert got["debug_panel_positions"] == c.debug_panel_positions
        assert (got["debug_screen_w"], got["debug_screen_h"]) == (2560, 1440)

    def test_empty_layout_resets_everything(self):
        from core import web_control_settings as wcs
        c = types.SimpleNamespace(debug_panel_positions={"readout": [0.1, 0.1]})
        assert wcs.set_debug_layout(c, {}) == {"ok": True, "layout": {}}
        assert c.debug_panel_positions == {}

    @pytest.mark.parametrize("bad", [None, [], "x", 3, [["readout", [0, 0]]]])
    def test_non_objects_are_refused_and_nothing_changes(self, bad):
        from core import web_control_settings as wcs
        c = types.SimpleNamespace(debug_panel_positions={"readout": [0.1, 0.1]})
        assert wcs.set_debug_layout(c, bad) == {"ok": False, "reason": "invalid_layout"}
        assert c.debug_panel_positions == {"readout": [0.1, 0.1]}

    def test_screen_size_falls_back_for_bad_config_values(self):
        from core import web_control_settings as wcs
        c = types.SimpleNamespace(width="x", height=-5)
        got = wcs.get_debug_layout(c)
        assert (got["debug_screen_w"], got["debug_screen_h"]) == (1920, 1080)

    def test_route_is_registered_with_a_real_body_class(self):
        src = (SRC / "core/web_control_server.py").read_text(encoding="utf-8")
        assert '@app.post("/api/debug_layout"' in src and "class DebugLayoutBody(BaseModel):" in src
        assert "body: DebugLayoutBody" in src and not re.search(r"^from __future__ import", src, re.M)


class TestCopiesOfTheRules:
    """Three pages carry their own copy of the rules (the Web ESP page, the Web Control editor, the Qt dialog)."""

    def test_web_esp_page_panel_names(self):
        js = (SRC / "web_overlay/app.js").read_text(encoding="utf-8")
        m = re.search(r"const DBG_PANEL_OF = (\{[^}]*\});", js)
        assert m
        table = dict(re.findall(r"(\w+):\s*\"(\w+)\"", m.group(1)))
        assert table == dl.PANEL_OF_ANCHOR
        assert re.search(rf"const DBG_MARGIN = {int(dl.MARGIN)};", js)

    def test_web_esp_page_renders_a_saved_layout_exactly_like_place(self):
        js = (SRC / "web_overlay/app.js").read_text(encoding="utf-8")
        assert "DBG_MARGIN + layout[name][0] * dbgFree(view.w, pw)" in js
        assert "DBG_MARGIN + layout[name][1] * dbgFree(view.h, ph)" in js
        assert "Math.max(0, total - size - 2 * DBG_MARGIN)" in js

    def test_web_control_editor_matches_the_pure_module(self):
        js = (SRC / "web_control_client/app.js").read_text(encoding="utf-8")
        corner = re.search(r"var CORNER = \{([^}]*)\};", js).group(1)
        got = {n: (int(a), int(b)) for n, a, b in re.findall(r"(\w+):\s*\[(\d),\s*(\d)\]", corner)}
        assert got == {n: tuple(int(v) for v in dl.default_fraction(n)) for n in dl.PANELS}
        assert re.search(rf"var MARGIN_PX = {int(dl.MARGIN)};", js)

    def test_the_two_editors_draw_panels_the_same_size(self):
        js = (SRC / "web_control_client/app.js").read_text(encoding="utf-8")
        web = re.search(r"var NOMINAL = \{(.*?)\};", js).group(1)
        parsed = {n: (float(a), float(b)) for n, a, b in re.findall(r"(\w+):\s*\[([\d.]+),\s*([\d.]+)\]", web)}
        qt = (SRC / "gui/fluent_app/components/debug_layout_dialog.py").read_text(encoding="utf-8")
        block = re.search(r"NOMINAL = \{(.*?)\}\n", qt, re.S).group(1)
        qt_parsed = {n: (float(a), float(b)) for n, a, b in re.findall(r"\"(\w+)\":\s*\(([\d.]+),\s*([\d.]+)\)", block)}
        assert parsed == qt_parsed and set(parsed) == set(dl.PANELS)

    def test_both_editors_know_which_option_each_panel_needs(self):
        qt = (SRC / "gui/fluent_app/components/debug_layout_dialog.py").read_text(encoding="utf-8")
        opt = dict(re.findall(r"\"(\w+)\":\s*\"(debug_\w+)\"", re.search(r"OPTION_OF = \{(.*?)\}", qt, re.S).group(1)))
        js = (SRC / "web_control_client/app.js").read_text(encoding="utf-8")
        web = dict(re.findall(r"(\w+):\s*\"vis-(debug_\w+)\"", re.search(r"var OPTION = \{(.*?)\};", js).group(1)))
        assert opt == web == {"readout": "debug_readout", "timing": "debug_timing", "filters": "debug_labels",
                              "legend": "debug_legend"}

    def test_web_control_page_has_the_four_panels_and_a_reset_button(self):
        html = (SRC / "web_control_client/index.html").read_text(encoding="utf-8")
        for n in dl.PANELS:
            assert f'data-panel="{n}"' in html
        assert 'id="vis-debug-layout-reset-btn"' in html and 'id="vis-debug-layout"' in html

    def test_qt_group_wires_the_editor_and_overlay_uses_the_rules(self):
        grp = (SRC / "gui/fluent_app/components/visual_debug_group.py").read_text(encoding="utf-8")
        assert "DebugLayoutDialog" in grp and "debug_layout.reset" in grp
        ov = (SRC / "gui/overlay.py").read_text(encoding="utf-8")
        assert "_debug_layout.place(" in ov and "px = 8 if anchor" not in ov
        sc = (SRC / "core/screen_capture.py").read_text(encoding="utf-8")
        assert "_debug_layout.place(" in sc and 'px = 8 if anchor in ("tl", "bl")' not in sc
