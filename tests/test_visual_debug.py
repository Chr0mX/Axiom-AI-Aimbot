"""Visual debug (core/visual_debug.py): off by default, read-only, and honest about coordinates.

Pure tests: no Qt. The cv2 / Web ESP surfaces are exercised through their real entry points.
"""
import copy
import json
import time
import types

import pytest

from core import esp_server
from core import visual_debug as vd
from core.capture_geometry import screen_and_offset


class Cfg:
    """A config with every debug option available; attributes can be overridden per test."""
    width, height = 1920, 1080
    crosshairX, crosshairY = 960, 540
    fov_size = fov_height = 200
    fov_effective_size = fov_effective_height = 200
    fov_circle_filter_enabled = False
    detect_range_size = 640
    min_confidence = 0.5
    aim_part = "custom"
    aim_custom_y_pct = 30.0
    head_height_ratio = 0.26
    screenshot_method = "mss"
    detect_interval = 0.016
    latest_boxes = [[900.0, 480.0, 1000.0, 600.0]]
    latest_all_boxes = [[900.0, 480.0, 1000.0, 600.0], [100.0, 100.0, 140.0, 190.0]]
    latest_all_confidences = [0.9, 0.6]
    latest_confidences = [0.9]
    display_locked_box = None
    web_esp_fps = 60
    debug_visuals_enabled = True
    debug_guides = debug_readout = debug_raw_vs_final = debug_labels = debug_timing = debug_legend = True
    debug_opacity = 70


def cfg(**kw):
    c = Cfg()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def surface(**kw):
    base = dict(kind="overlay", view_w=1920, view_h=1080)
    base.update(kw)
    return vd.SurfaceInfo(**base)


def texts(frame):
    return [o[3] for o in frame.ops if o[0] == "text"] + [t for lines in frame.panels.values() for t, _s in lines]


def styles(frame, kind=None):
    return [o[-1] for o in frame.ops if kind is None or o[0] == kind]


class TestOptions:
    def test_everything_is_off_by_default(self):
        from core.config import Config
        names = ("debug_visuals_enabled", "debug_guides", "debug_readout", "debug_raw_vs_final", "debug_labels",
                 "debug_timing", "debug_legend")
        from unittest.mock import patch
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            c = Config()
        assert all(getattr(c, n) is False for n in names)
        assert c.debug_opacity == 70
        assert vd.options(c) is None and vd.master_on(c) is False

    def test_master_off_wins_over_every_option(self):
        assert vd.options(cfg(debug_visuals_enabled=False)) is None

    def test_master_on_with_no_option_draws_nothing(self):
        c = cfg(debug_guides=False, debug_readout=False, debug_raw_vs_final=False, debug_labels=False,
                debug_timing=False, debug_legend=False)
        assert vd.options(c) is None

    def test_opacity_is_clamped(self):
        assert vd.options(cfg(debug_opacity=500)).opacity == 1.0
        assert vd.options(cfg(debug_opacity=1)).opacity == 0.2
        assert vd.options(cfg(debug_opacity="junk")).opacity == 0.7
        assert vd.options(cfg(debug_opacity=float("nan"))).opacity == 0.7

    def test_config_validator_repairs_bad_values(self):
        from core.config import _validate_debug_visuals
        c = types.SimpleNamespace(debug_visuals_enabled="yes", debug_guides="false", debug_readout=1, debug_raw_vs_final=None,
                                  debug_labels=True, debug_timing=False, debug_legend="0", debug_opacity=999)
        _validate_debug_visuals(c)
        assert c.debug_visuals_enabled is True and c.debug_guides is False and c.debug_opacity == 100
        c.debug_opacity = "x"
        _validate_debug_visuals(c)
        assert c.debug_opacity == 70

    def test_master_switch_is_not_part_of_a_shared_snapshot(self):
        from core.config_manager import _SNAPSHOT_EXCLUDED_FIELDS
        assert "debug_visuals_enabled" in _SNAPSHOT_EXCLUDED_FIELDS


class TestReadOnly:
    def test_build_never_writes_the_config(self):
        class Locked(Cfg):
            _frozen = False

            def __setattr__(self, k, v):
                if getattr(self, "_frozen", False):
                    raise AssertionError("debug code wrote config.%s" % k)
                object.__setattr__(self, k, v)

        c = Locked()
        c.latest_boxes = [[900.0, 480.0, 1000.0, 600.0]]
        c._frozen = True
        opts = vd.options(c)
        vd.build(c, opts, surface(), c.latest_all_boxes, c.latest_all_confidences, monitor=vd.RenderMonitor())
        vd.snapshot(c)

    def test_build_does_not_mutate_the_box_lists(self):
        c = cfg()
        boxes, confs = copy.deepcopy(c.latest_all_boxes), list(c.latest_all_confidences)
        before = (copy.deepcopy(c.latest_boxes), copy.deepcopy(c.latest_all_boxes))
        vd.build(c, vd.options(c), surface(), boxes, confs)
        assert boxes == c.latest_all_boxes and confs == c.latest_all_confidences
        assert (c.latest_boxes, c.latest_all_boxes) == before


class TestGuides:
    def test_raw_and_transformed_guides_are_told_apart(self):
        f = vd.build(cfg(), vd.options(cfg()), surface(), [], [])
        sty = styles(f)
        assert "raw_ref" in sty and "xform" in sty                    # both kinds are present ...
        raw_rects = [o for o in f.ops if o[0] == "rect" and o[-1] == "raw_ref"]
        assert raw_rects == [("rect", 0.5, 0.5, 1919, 1079, "raw_ref")]  # ... and the raw one is the surface's own bounds
        assert vd.STYLES["raw_ref"][2] == "solid" and vd.STYLES["xform"][2] == "dash"

    def test_raw_guides_ignore_the_config_entirely(self):
        a = vd.build(cfg(crosshairX=10, width=1), vd.options(cfg()), surface(), [], [])
        b = vd.build(cfg(), vd.options(cfg()), surface(), [], [])
        raw = lambda f: [o for o in f.ops if o[-1] == "raw_ref"]       # noqa: E731
        assert raw(a) == raw(b)

    def test_surface_without_raw_refs_gets_only_transformed_guides(self):
        f = vd.build(cfg(), vd.options(cfg()), surface(kind="web", raw_refs=False), [], [])
        assert "raw_ref" not in styles(f)
        assert not any(t.startswith("RAW") for t in texts(f))

    def test_transformed_crosshair_and_roi_follow_the_config_and_the_offset(self):
        c = cfg(crosshairX=320, crosshairY=320, screenshot_method="udp", udp_width=640, udp_height=640)
        sw, sh, ox, oy = screen_and_offset(c)
        assert (ox, oy) == ((1920 - 640) // 2, (1080 - 640) // 2)
        f = vd.build(c, vd.options(c), surface(kind="web", view_w=sw, view_h=sh, offset=(ox, oy), raw_refs=False), [], [])
        cross = [o for o in f.ops if o[0] == "cross" and o[-1] == "xform"][0]
        assert (cross[1], cross[2]) == (320 + ox, 320 + oy)
        roi = [o for o in f.ops if o[0] == "rect" and o[-1] == "xform"][0]
        assert roi[1] >= ox and roi[2] >= oy and roi[3] == 640

    def test_configured_fov_is_drawn_only_when_it_differs_from_the_effective_one(self):
        same = vd.build(cfg(), vd.options(cfg()), surface(), [], [])
        assert not any("FOV cfg" in t for t in texts(same))
        shrunk = cfg(fov_effective_size=120, fov_effective_height=120)
        f = vd.build(shrunk, vd.options(shrunk), surface(), [], [])
        assert any("FOV cfg 200x200 (eff 120x120)" in t for t in texts(f))

    def test_centre_mismatch_draws_a_delta_line(self):
        c = cfg(crosshairX=1000)
        f = vd.build(c, vd.options(c), surface(), [], [])
        assert ("line", 960.0, 540.0, 1000.0, 540.0, "delta") in f.ops

    def test_degenerate_view_sizes_are_safe(self):
        for w, h in ((0, 0), (float("nan"), 100), (1e12, 1e12), (-5, 10)):
            f = vd.build(cfg(), vd.options(cfg()), surface(view_w=w, view_h=h), [], [])
            assert len(f.ops) < 3000                                    # ticks are capped, no runaway loop


class TestReadout:
    def test_reports_raw_config_and_transform_numbers(self):
        s = surface(window=(0, 0, 1920, 1080), dpr=1.0, os_dpi_scale=1.0, screens=[(0, 0, 1920, 1080, 1.0)])
        t = texts(vd.build(cfg(), vd.options(cfg()), s, [], []))
        assert any(x.startswith("RAW   view 1920x1080") for x in t)
        assert any("CFG   screen 1920x1080" in x for x in t)
        assert any(x.startswith("XFORM offset 0,0") for x in t)

    def test_overlay_size_mismatch_is_flagged(self):
        t = texts(vd.build(cfg(), vd.options(cfg()), surface(view_w=1280, view_h=720), [], []))
        assert any(x.startswith("!! overlay 1280x720 != config 1920x1080") for x in t)

    def test_dpi_scale_mismatch_is_flagged(self):
        t = texts(vd.build(cfg(), vd.options(cfg()), surface(dpr=1.0, os_dpi_scale=1.5), [], []))
        assert any("os scale 1.50 vs toolkit dpr 1.00" in x for x in t)

    def test_negative_origin_monitors_are_highlighted(self):
        s = surface(screens=[(-1920, 0, 1920, 1080, 1.0), (0, 0, 1920, 1080, 1.0)])
        f = vd.build(cfg(), vd.options(cfg()), s, [], [])
        lines = dict((t, st) for t, st in f.panels["tl"])
        assert lines["RAW   screen0 @-1920,0 1920x1080 dpr 1.00"] == "warn"
        assert lines["RAW   screen1 @0,0 1920x1080 dpr 1.00"] == "raw_ref"

    def test_makcu_link_is_read_live_not_assumed(self, monkeypatch):
        import sys
        fake = types.ModuleType("win_utils.makcu_mouse")
        fake.makcu_connection_info = lambda: {"connected": True, "summary": "Forwarding - virtual COM12 @ 4,000,000 baud"}
        monkeypatch.setitem(sys.modules, "win_utils", types.ModuleType("win_utils"))
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake)
        c = cfg(mouse_move_method="makcu")
        assert any("MAKCU: Forwarding - virtual COM12" in t for t in texts(vd.build(c, vd.options(c), surface(), [], [])))
        fake.makcu_connection_info = lambda: {"connected": False, "summary": ""}
        assert any("MAKCU: not connected" in t for t in texts(vd.build(c, vd.options(c), surface(), [], [])))
        assert vd.link_line(cfg(mouse_move_method="sendinput")) is None


class TestRawVsFinal:
    def test_raw_float_box_and_aim_point_are_drawn(self):
        c = cfg()
        f = vd.build(c, vd.options(c), surface(), [[10.4, 20.6, 50.4, 100.6]], [0.9])
        assert ("rect", 10.4, 20.6, 40.0, 80.0, "raw_geo") in f.ops
        assert any(o[0] == "dot" and o[-1] == "raw_geo" for o in f.ops)

    def test_rounding_delta_line_only_when_it_is_visible(self):
        c = cfg()
        # aim x = centre = 30.4 -> drawn 30 (delta .4); aim y = 20.6 + .3*80 = 44.6 -> 45 (delta .4): hypot .57 >= .5
        f = vd.build(c, vd.options(c), surface(), [[10.4, 20.6, 50.4, 100.6]], [0.9])
        assert any(o[0] == "line" and o[-1] == "delta" for o in f.ops)
        exact = vd.build(c, vd.options(c), surface(), [[10.0, 20.0, 50.0, 100.0]], [0.9])
        assert not any(o[0] == "line" and o[-1] == "delta" and o[1] != 960 for o in exact.ops)

    def test_web_surface_draws_floats_so_no_rounding_delta(self):
        c = cfg()
        f = vd.build(c, vd.options(c), surface(kind="web", raw_refs=False), [[10.4, 20.6, 50.4, 100.6]], [0.9])
        assert not any(o[0] == "line" and o[-1] == "delta" for o in f.ops)

    def test_clipped_box_is_marked(self):
        c = cfg()
        f = vd.build(c, vd.options(c), surface(), [[-20.0, 10.0, 60.0, 90.0]], [0.9])
        assert any(o[0] == "rect" and o[-1] == "oob" for o in f.ops)
        assert any(o[0] == "text" and o[3] == "clip L" for o in f.ops)

    def test_off_screen_box_is_marked_at_the_nearest_edge(self):
        c = cfg()
        f = vd.build(c, vd.options(c), surface(), [[2000.0, 10.0, 2100.0, 90.0]], [0.9])
        cross = [o for o in f.ops if o[0] == "cross" and o[-1] == "oob"][0]
        assert cross[1] == 1919 and cross[2] == 50.0
        assert any(o[0] == "text" and o[3] == "off-screen" for o in f.ops)

    def test_predicted_aim_point_is_compared_with_the_raw_one(self):
        c = cfg(aim_prediction_active=True, display_locked_box=[900, 480, 1000, 600],
                aim_predicted_x=962.0, aim_predicted_y=520.0)
        f = vd.build(c, vd.options(c), surface(), [], [])
        assert any(o[0] == "text" and o[3].startswith("pred d(") for o in f.ops)

    def test_non_finite_boxes_are_skipped_not_drawn(self):
        c = cfg()
        f = vd.build(c, vd.options(c), surface(), [[float("nan"), 0, 10, 10], [0, 0, float("inf"), 10]], [0.9, 0.9])
        assert not any(o[-1] == "raw_geo" for o in f.ops)


class TestLabelsAndReasons:
    def test_flags_and_age(self):
        now = 1000.0
        c = cfg(last_detection_time=now - 0.25)
        f = vd.build(c, vd.options(c), surface(), c.latest_all_boxes, c.latest_all_confidences, now=now)
        t = [x for x in texts(f) if x.startswith("#0")][0]
        assert "250ms" in t and "V+ E+ C- S-" in t

    def test_stale_flag_after_the_stale_limit(self):
        now = 1000.0
        c = cfg(last_detection_time=now - (vd.STALE_FLAG_S + 0.1))
        f = vd.build(c, vd.options(c), surface(), c.latest_all_boxes, c.latest_all_confidences, now=now)
        assert "S+" in [x for x in texts(f) if x.startswith("#0")][0]

    def test_rejection_reasons(self):
        c = cfg()
        d = vd.box_decisions(c, c.latest_all_boxes, c.latest_all_confidences, (1920, 1080))
        assert d[0]["reason"] == "" and d[0]["enabled"] is True
        assert d[1]["reason"] == "outside FOV" and d[1]["enabled"] is False
        off = vd.box_decisions(c, [[3000.0, 0.0, 3100.0, 50.0]], [0.9], (1920, 1080))
        assert off[0]["reason"] == "off-screen"
        nan = vd.box_decisions(c, [[float("nan"), 0, 5, 5]], [0.9], (1920, 1080))
        assert nan[0]["reason"] == "invalid/NaN" and nan[0]["valid"] is False

    def test_single_target_mode_reason(self):
        c = cfg(single_target_mode=True, latest_boxes=[])
        d = vd.box_decisions(c, [[900.0, 480.0, 1000.0, 600.0]], [0.9], (1920, 1080))
        assert d[0]["reason"] == "single-target mode"

    def test_below_min_confidence_is_tracking_only(self):
        c = cfg()
        d = vd.box_decisions(c, [[900.0, 480.0, 1000.0, 600.0]], [0.2], (1920, 1080))
        assert d[0]["reason"] == "tracking only (below min conf)"

    def test_circle_fov_uses_the_ellipse_test(self):
        # a box in the corner of the FOV rectangle but outside its inscribed circle
        c = cfg(fov_circle_filter_enabled=True, fov_size=100, fov_height=100, fov_effective_size=100,
                fov_effective_height=100, latest_boxes=[])
        d = vd.box_decisions(c, [[1005.0, 565.0, 1015.0, 575.0]], [0.9], (1920, 1080))
        assert d[0]["reason"] == "outside FOV"

    def test_filter_chain_line_uses_the_recorded_counts(self):
        vd.record_filters(12, 11, 10, 5, 2)
        c = cfg()
        f = vd.build(c, vd.options(c), surface(), [], [])
        assert any(t == "filters: det 12 > class 11 > semantic 10 > conf 5 > FOV 2" for t in texts(f))

    def test_labels_are_capped(self):
        boxes = [[10.0 * i, 10.0, 10.0 * i + 5, 50.0] for i in range(60)]
        c = cfg()
        f = vd.build(c, vd.options(c), surface(), boxes, [0.9] * 60)
        assert len([t for t in texts(f) if t.startswith("#")]) == vd.MAX_LABELS


class TestTimingAndLegend:
    def test_render_monitor_statistics(self):
        m = vd.RenderMonitor()
        for i in range(100):
            m.tick(0.001 * (1 + i % 10), now=10.0 + i * 0.01, data_count=i)
        st = m.stats(now=11.0)
        assert st["n"] == 100 and st["max_ms"] == pytest.approx(10.0) and st["avg_ms"] == pytest.approx(5.5)
        assert st["p95_ms"] >= 9.0 and st["fps"] > 0 and st["data_hz"] == pytest.approx(100.0, rel=0.05)

    def test_monitor_is_bounded(self):
        m = vd.RenderMonitor()
        for i in range(vd.RenderMonitor.N * 3):
            m.tick(0.002, now=float(i))
        assert m.stats(now=float(vd.RenderMonitor.N * 3))["n"] == vd.RenderMonitor.N

    def test_timing_panel_shows_rates_and_counters(self):
        m = vd.RenderMonitor()
        for i in range(30):
            m.tick(0.002, now=time.perf_counter() - 0.5 + i * 0.01, data_count=i)
        c = cfg()
        f = vd.build(c, vd.options(c), surface(), [], [], monitor=m,
                     counters={"stale": 1, "dropped": 2, "torn": 3, "expired": 4, "queue_depth": "1/1"})
        t = [x for x, _s in f.panels["tr"]]
        assert any(x.startswith("render ") and "p95" in x for x in t)
        assert any("data " in x and " vs render " in x for x in t)
        assert "stale 1  dropped 2  torn-held 3  expired 4" in t
        assert "overlay queue depth 1/1" in t

    def test_timing_without_a_monitor_says_so(self):
        c = cfg()
        t = [x for x, _s in vd.build(c, vd.options(c), surface(), [], []).panels["tr"]]
        assert "render: no frames timed yet" in t

    def test_legend_reads_live_values_not_copies(self):
        a = vd.build(cfg(min_confidence=0.5), vd.options(cfg()), surface(), [], [])
        b = vd.build(cfg(min_confidence=0.33, aim_part="head"), vd.options(cfg()), surface(), [], [])
        la = [x for x, _s in a.panels["bl"] if x.startswith("min_conf")][0]
        lb = [x for x, _s in b.panels["bl"] if x.startswith("min_conf")][0]
        assert "min_conf 0.50" in la and "min_conf 0.33" in lb and "aim head" in lb
        assert any("stale(> %.2fs)" % vd.STALE_FLAG_S in x for x, _s in a.panels["bl"])


class TestSnapshot:
    def test_snapshot_is_strict_json_even_with_non_finite_values(self):
        c = cfg(latest_all_boxes=[[float("nan"), 0, 5, 5], [900.0, 480.0, 1000.0, 600.0]],
                latest_all_confidences=[float("nan"), 0.9], fov_effective_size=float("inf"))
        text = json.dumps(vd.snapshot(c), allow_nan=False)
        data = json.loads(text, parse_constant=lambda s: pytest.fail(s))
        assert data["filters"]["decisions"][0]["reason"] == "invalid/NaN"
        assert data["config"]["fov_effective_size"] is None

    def test_snapshot_holds_config_viewport_raw_transformed_and_decisions(self):
        c = cfg(last_detection_time=time.time() - 0.1)
        s = vd.snapshot(c)
        assert {"config", "viewport", "raw", "transformed", "filters", "timing", "taken_at_iso"} <= set(s)
        assert s["config"]["fov_size"] == 200 and s["viewport"]["detect_region"]["width"] == 640
        assert s["raw"]["boxes"] == [list(b) for b in c.latest_all_boxes]
        assert s["filters"]["decisions"][0]["aim_point"] == list(vd.calculate_aim_target(
            [900.0, 480.0, 1000.0, 600.0], "custom", 0.26, c))

    def test_snapshot_never_contains_secrets(self):
        c = cfg(web_control_token="SECRET-TOKEN", vigem_net_token="SECRET2", uvc_ffmpeg_path="C:/x/ffmpeg.exe")
        text = json.dumps(vd.snapshot(c))
        assert "SECRET" not in text and "ffmpeg" not in text

    def test_save_snapshot_writes_a_file_and_prunes_old_ones(self, tmp_path):
        c = cfg()
        paths = [vd.save_snapshot(c, directory=str(tmp_path), keep=3) for _ in range(5)]
        assert all(p.endswith(".json") for p in paths)
        assert len(list(tmp_path.glob("visual-debug-*.json"))) == 3
        assert json.loads(open(paths[-1], encoding="utf-8").read())["schema"] == 1
        assert not list(tmp_path.glob("*.tmp"))

    def test_default_location_is_the_user_folder(self):
        import os
        from core.paths import user_path
        p = vd.save_snapshot(cfg())
        assert os.path.dirname(p) == user_path("debug_snapshots")


class TestSurfacesStayQuietWhenOff:
    def test_web_snapshot_has_no_debug_payload_and_no_monitor_when_off(self):
        esp_server._config = cfg(debug_visuals_enabled=False)
        vd.MONITORS.clear()
        assert esp_server._build_snapshot()["debug"] is None
        assert vd.MONITORS == {}

    def test_web_snapshot_carries_ops_styles_and_panels_when_on(self):
        esp_server._config = cfg()
        dbg = esp_server._build_snapshot()["debug"]
        assert dbg["opts"]["guides"] is True and dbg["opacity"] == 0.7
        assert "raw_ref" in dbg["styles"] and dbg["ops"] and "tl" in dbg["panels"]
        assert not any(o[-1] == "raw_ref" for o in dbg["ops"])          # the page draws its own raw canvas guides
        json.dumps(dbg, allow_nan=False)                                # and it is valid JSON
        assert "web" in vd.MONITORS
        esp_server._config = cfg(debug_visuals_enabled=False)
        esp_server._build_snapshot()
        assert "web" not in vd.MONITORS                                 # switching it off releases the monitor

    def test_preview_overlay_is_pixel_identical_with_debug_off(self):
        cv2 = pytest.importorskip("cv2")
        import numpy as np
        from core import screen_capture as sc
        base = dict(AimToggle=True, crosshairX=200, crosshairY=200, fov_size=200, fov_height=200, show_boxes=True,
                    show_fov=True, chroma_box_speed=0.0, aim_part="custom", aim_custom_y_pct=50.0, head_height_ratio=0.26,
                    latest_boxes=[[150.0, 150.0, 250.0, 250.0]], latest_confidences=[0.9])
        off = types.SimpleNamespace(**base, debug_visuals_enabled=False, debug_guides=True)
        frame_a = sc._draw_detection_overlay(np.zeros((400, 400, 3), np.uint8), None, off)
        plain = types.SimpleNamespace(**base)                          # a config that has no debug fields at all
        frame_b = sc._draw_detection_overlay(np.zeros((400, 400, 3), np.uint8), None, plain)
        assert (frame_a == frame_b).all()
        assert vd.MONITORS.get("preview") is None
        on = types.SimpleNamespace(**base, debug_visuals_enabled=True, debug_guides=True, debug_readout=False,
                                   debug_raw_vs_final=False, debug_labels=False, debug_timing=False,
                                   debug_legend=False, debug_opacity=100)
        frame_c = sc._draw_detection_overlay(np.zeros((400, 400, 3), np.uint8), None, on)
        assert (frame_c != frame_b).any()                                # debug really draws when it is on
        assert cv2 is not None
        vd.drop_monitor("preview")

    def test_master_off_never_calls_the_builder(self, monkeypatch):
        import numpy as np
        from core import screen_capture as sc

        def boom(*a, **k):
            raise AssertionError("debug builder ran while the master switch was off")
        monkeypatch.setattr(vd, "build", boom)
        c = types.SimpleNamespace(AimToggle=True, crosshairX=50, crosshairY=50, debug_visuals_enabled=False,
                                  debug_guides=True, latest_boxes=[], latest_confidences=[])
        sc._draw_detection_overlay(np.zeros((100, 100, 3), np.uint8), None, c)
        esp_server._config = cfg(debug_visuals_enabled=False)
        esp_server._build_snapshot()


class TestCaptureGeometry:
    def test_udp_crop_is_centred(self):
        c = cfg(screenshot_method="udp", udp_width=640, udp_height=360)
        assert screen_and_offset(c) == (1920, 1080, 640, 360)

    def test_uvc_fixed_crop_offset_is_even_rounded(self):
        c = cfg(screenshot_method="uvc", uvc_crop_mode="fixed", detect_range_size=641, uvc_actual_width=1921,
                uvc_actual_height=1081)
        sw, sh, ox, oy = screen_and_offset(c)
        assert (sw, sh) == (1921, 1081) and ox % 2 == 0 and oy % 2 == 0

    def test_default_is_the_capture_itself(self):
        assert screen_and_offset(cfg()) == (1920, 1080, 0, 0)
