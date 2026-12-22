"""Unit tests for core/web_control_settings.py.

Covers the generic get_tab_settings()/apply_tab_settings() mechanism (pure
logic, no faking needed) plus the model-notes/game-profiles/hud-models file
helpers (tmp_path-based) and the model-info/UVC-probe/NDI-sources
functions, which need sys.modules faking for their deferred heavy imports
(model_detect, core.screen_capture) — same technique already established in
test_app_controller.py for win_utils.makcu_mouse/core.session_utils.
"""

import sys
import types

import pytest

from core import web_control_settings as wcs
from core.config_manager import _settings_from_file


def _config(**kwargs):
    return types.SimpleNamespace(**kwargs)


class TestGetTabSettings:
    def test_unknown_tab_returns_empty_dict(self):
        assert wcs.get_tab_settings(_config(), "nonsense") == {}

    def test_reads_bool_int_float_str_fields(self):
        config = _config(
            fov_size=250,
            fov_follow_mouse=1,  # truthy non-bool, must coerce to real bool
            screenshot_method="dxcam",
        )
        result = wcs.get_tab_settings(config, "inference")
        assert result["fov_size"] == 250
        assert result["fov_follow_mouse"] is True

        result = wcs.get_tab_settings(config, "capture")
        assert result["screenshot_method"] == "dxcam"

    def test_applies_display_scale(self):
        # detect_interval is stored in seconds; scale=1000 shows ms.
        config = _config(detect_interval=0.01)
        result = wcs.get_tab_settings(config, "inference")
        assert result["detect_interval"] == pytest.approx(10.0)

    def test_capture_fps_limit_shows_screenshot_interval_as_fps(self):
        config = _config(screenshot_interval=0.01)
        result = wcs.get_tab_settings(config, "capture")
        assert result["capture_fps_limit"] == 100
        assert "screenshot_interval" not in result

    def test_capture_fps_limit_zero_interval_is_none(self):
        result = wcs.get_tab_settings(_config(screenshot_interval=0.0), "capture")
        assert result["capture_fps_limit"] is None

    def test_missing_field_is_none(self):
        config = _config()
        result = wcs.get_tab_settings(config, "inference")
        assert result["fov_size"] is None

    def test_capture_adds_extra_computed_keys(self):
        config = _config(uvc_actual_width=1920, uvc_actual_height=1080, uvc_actual_fps=59.9)
        result = wcs.get_tab_settings(config, "capture")
        assert "system_ip" in result
        assert "bind_ip_options" in result
        assert result["bind_ip_options"][0] == "0.0.0.0"
        assert result["uvc_actual_width"] == 1920

    def test_model_tab_has_no_capture_extras(self):
        result = wcs.get_tab_settings(_config(), "model")
        assert "system_ip" not in result


class TestApplyTabSettings:
    def test_unknown_tab(self):
        assert wcs.apply_tab_settings(_config(), "nonsense", {}) == {"ok": False, "reason": "unknown_tab"}

    def test_non_dict_body(self):
        assert wcs.apply_tab_settings(_config(), "capture", "not a dict") == {
            "ok": False, "reason": "invalid_body",
        }

    def test_unknown_field_rejected_without_touching_config(self):
        config = _config(fov_size=100)
        result = wcs.apply_tab_settings(config, "inference", {"fov_size": 200, "bogus_field": 1})
        assert result == {"ok": False, "reason": "unknown_field", "field": "bogus_field"}
        # Atomic: the valid field in the same body must NOT have been
        # applied either, since the whole body failed validation.
        assert config.fov_size == 100

    def test_invalid_choice_rejected(self):
        config = _config(screenshot_method="mss")
        result = wcs.apply_tab_settings(config, "capture", {"screenshot_method": "not_a_real_method"})
        assert result == {"ok": False, "reason": "invalid_choice", "field": "screenshot_method"}
        assert config.screenshot_method == "mss"

    def test_choice_is_case_insensitive(self):
        config = _config(screenshot_method="mss")
        result = wcs.apply_tab_settings(config, "capture", {"screenshot_method": "UVC"})
        assert result["ok"] is True
        assert config.screenshot_method == "uvc"

    def test_invalid_numeric_value_rejected(self):
        config = _config(fov_size=100)
        result = wcs.apply_tab_settings(config, "inference", {"fov_size": "not_a_number"})
        assert result == {"ok": False, "reason": "invalid_value", "field": "fov_size"}
        assert config.fov_size == 100

    def test_bool_coercion(self):
        config = _config(keep_detecting=False)
        wcs.apply_tab_settings(config, "inference", {"keep_detecting": 1})
        assert config.keep_detecting is True

    @pytest.mark.parametrize("raw, expected", [
        ("false", False), ("False", False), ("0", False), ("off", False), (0, False),
        ("true", True), ("yes", True), ("1", True), (True, True),
    ])
    def test_bool_strings_parse_strictly(self, raw, expected):
        config = _config(keep_detecting=not expected)
        result = wcs.apply_tab_settings(config, "inference", {"keep_detecting": raw})
        assert result["ok"] is True
        assert config.keep_detecting is expected

    @pytest.mark.parametrize("raw", ["maybe", 2, [], {}])
    def test_bool_junk_rejected(self, raw):
        config = _config(keep_detecting=True)
        result = wcs.apply_tab_settings(config, "inference", {"keep_detecting": raw})
        assert result == {"ok": False, "reason": "invalid_value", "field": "keep_detecting"}
        assert config.keep_detecting is True

    @pytest.mark.parametrize("raw", [float("nan"), float("inf"), float("-inf"), "nan", "inf"])
    def test_non_finite_numbers_rejected(self, raw):
        config = _config(fov_size=100, detect_interval=0.01)
        for field in ("fov_size", "detect_interval"):
            result = wcs.apply_tab_settings(config, "inference", {field: raw})
            assert result == {"ok": False, "reason": "invalid_value", "field": field}
        assert config.fov_size == 100 and config.detect_interval == 0.01

    def test_ffmpeg_path_cannot_be_set_remotely(self):
        config = _config(uvc_ffmpeg_path="")
        result = wcs.apply_tab_settings(config, "capture",
                                        {"uvc_ffmpeg_path": r"C:\\Users\\Public\\evil.exe"})
        assert result == {"ok": False, "reason": "unknown_field", "field": "uvc_ffmpeg_path"}
        assert config.uvc_ffmpeg_path == ""
        assert "uvc_ffmpeg_path" not in wcs.get_tab_settings(config, "capture")

    def test_scale_round_trips_through_config(self):
        """A display value of 10 (ms) for detect_interval (scale=1000)
        must be stored on config as 0.01 (seconds)."""
        config = _config(detect_interval=0.0)
        wcs.apply_tab_settings(config, "inference", {"detect_interval": 10})
        assert config.detect_interval == pytest.approx(0.01)

    def test_capture_fps_limit_stores_exact_reciprocal(self):
        config = _config(screenshot_interval=0.01)
        result = wcs.apply_tab_settings(config, "capture", {"capture_fps_limit": 144})
        assert config.screenshot_interval == pytest.approx(1 / 144)
        assert result["applied"]["capture_fps_limit"] == 144

    def test_capture_fps_limit_clamps_to_range(self):
        config = _config(screenshot_interval=0.01)
        wcs.apply_tab_settings(config, "capture", {"capture_fps_limit": 5})
        assert config.screenshot_interval == pytest.approx(0.1)
        wcs.apply_tab_settings(config, "capture", {"capture_fps_limit": 5000})
        assert config.screenshot_interval == pytest.approx(0.001)

    def test_screenshot_interval_key_no_longer_accepted(self):
        config = _config(screenshot_interval=0.01)
        result = wcs.apply_tab_settings(config, "capture", {"screenshot_interval": 5})
        assert result == {"ok": False, "reason": "unknown_field", "field": "screenshot_interval"}
        assert config.screenshot_interval == 0.01

    def test_clamps_to_min_and_max(self):
        config = _config(fov_size=100)
        wcs.apply_tab_settings(config, "inference", {"fov_size": 9999})
        assert config.fov_size == 500  # schema max
        wcs.apply_tab_settings(config, "inference", {"fov_size": -5})
        assert config.fov_size == 50  # schema min

    def test_partial_update_does_not_touch_unrelated_fields(self):
        config = _config(fov_size=100, fov_height=200, keep_detecting=True)
        wcs.apply_tab_settings(config, "inference", {"fov_size": 300})
        assert config.fov_size == 300
        assert config.fov_height == 200
        assert config.keep_detecting is True

    def test_success_returns_applied_settings(self):
        config = _config(fov_size=100)
        result = wcs.apply_tab_settings(config, "inference", {"fov_size": 150})
        assert result["ok"] is True
        assert result["applied"]["fov_size"] == 150


class TestModelNotes:
    def test_empty_model_name_returns_empty_string(self):
        assert wcs.get_model_notes("") == ""

    def test_no_saved_file_returns_default_template(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        text = wcs.get_model_notes("my_model.onnx")
        assert "my_model.onnx" in text
        assert "Game Settings" in text

    def test_save_then_get_round_trips(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.save_model_notes("my_model.onnx", "custom notes here") is True
        assert wcs.get_model_notes("my_model.onnx") == "custom notes here"

    def test_save_empty_model_name_returns_false(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.save_model_notes("", "text") is False

    def test_save_preserves_other_models_notes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        wcs.save_model_notes("a.onnx", "notes for a")
        wcs.save_model_notes("b.onnx", "notes for b")
        assert wcs.get_model_notes("a.onnx") == "notes for a"
        assert wcs.get_model_notes("b.onnx") == "notes for b"

    def test_corrupt_notes_file_falls_back_to_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        (tmp_path / "model_info.json").write_text("not valid json", encoding="utf-8")
        text = wcs.get_model_notes("x.onnx")
        assert "x.onnx" in text


class TestOpenModelFolder:
    def test_missing_model_dir_returns_false(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.open_model_folder() is False

    def test_no_startfile_returns_false(self, tmp_path, monkeypatch):
        (tmp_path / "Model").mkdir()
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        monkeypatch.delattr("os.startfile", raising=False)
        assert wcs.open_model_folder() is False


class TestGameProfiles:
    def test_missing_game_json_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.get_game_profiles() == {"games": {}}

    def test_reads_game_json(self, tmp_path, monkeypatch):
        import json
        (tmp_path / "game.json").write_text(
            json.dumps({"Apex Legends": "1490,953,1870,1041"}), encoding="utf-8"
        )
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.get_game_profiles() == {"games": {"Apex Legends": "1490,953,1870,1041"}}

    def test_corrupt_game_json_returns_empty(self, tmp_path, monkeypatch):
        (tmp_path / "game.json").write_text("not json", encoding="utf-8")
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.get_game_profiles() == {"games": {}}


class TestHudModels:
    def test_no_dir_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.get_hud_models() == []

    def test_returns_sorted_onnx_basenames(self, tmp_path, monkeypatch):
        hud_dir = tmp_path / "Model_Hud"
        hud_dir.mkdir()
        (hud_dir / "zeta.onnx").write_bytes(b"")
        (hud_dir / "alpha.onnx").write_bytes(b"")
        (hud_dir / "notes.txt").write_bytes(b"")
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        assert wcs.get_hud_models() == ["alpha.onnx", "zeta.onnx"]


class TestGetModelInfo:
    @pytest.fixture(autouse=True)
    def _model_root(self, tmp_path, monkeypatch):
        """Model paths from a web request must lie inside <root>/Model: point the root at the test's folder."""
        from core import app_controller
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        (tmp_path / "Model").mkdir(exist_ok=True)

    def test_a_path_outside_the_model_folder_is_refused(self, tmp_path):
        outside = tmp_path / "elsewhere.onnx"
        outside.write_bytes(b"")
        config = _config(current_provider="")
        assert wcs.get_model_info(config, str(outside)) == {"ok": False, "reason": "outside_model_folder"}
        assert wcs.get_model_info(config, "Model/../elsewhere.onnx") == {"ok": False, "reason": "outside_model_folder"}
        assert wcs.get_model_info(config, "\\\\attacker\\share\\m.onnx") == {"ok": False, "reason": "outside_model_folder"}

    def test_missing_file_returns_reason(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        config = _config(current_provider="")
        result = wcs.get_model_info(config, "Model/does_not_exist.onnx")
        assert result == {"ok": False, "reason": "not_found"}

    def test_happy_path_formats_parts_string(self, tmp_path, monkeypatch):
        model_file = tmp_path / "Model" / "real.onnx"
        model_file.write_bytes(b"")
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))

        fake_module = types.ModuleType("model_detect")
        fake_module.inspect_model = lambda path: {
            "format": "ONNX", "input_size": "640×640", "num_classes": 2,
            "precision": None, "file_size": "10.0 MB",
        }
        monkeypatch.setitem(sys.modules, "model_detect", fake_module)

        config = _config(current_provider="")
        result = wcs.get_model_info(config, str(model_file))
        assert result["ok"] is True
        lines = result["text"].splitlines()
        assert lines[0] == "ONNX  •  Input: 640×640  •  Classes: 2  •  10.0 MB"
        assert "not loaded yet" in lines[1]                 # nothing loaded: the selection is stated, not a fake "running"
        assert result["runtime"]["state"] == "idle"

    def test_prefers_cached_trt_engine_when_tensorrt_active(self, tmp_path, monkeypatch):
        model_file = tmp_path / "Model" / "real.onnx"
        model_file.write_bytes(b"")
        trt_cache = tmp_path / "trt_cache"
        trt_cache.mkdir()
        fp16_engine = trt_cache / "real_sm86_fp16.engine"
        fp16_engine.write_bytes(b"")
        (trt_cache / "real_sm86_fp32.engine").write_bytes(b"")   # sorts AFTER fp16: used to win
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))

        # session_utils imports onnxruntime at module level; stand one in for this test only.
        import importlib
        import core
        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.get_available_providers = lambda: []
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.delitem(sys.modules, "core.session_utils", raising=False)
        monkeypatch.delattr(core, "session_utils", raising=False)
        su = importlib.import_module("core.session_utils")
        monkeypatch.setattr(su, "_TRT_CACHE_DIR", str(trt_cache))

        seen_paths = []
        fake_module = types.ModuleType("model_detect")

        def _fake_inspect(path):
            seen_paths.append(path)
            return {"format": "TensorRT Engine", "input_size": "640×640",
                    "num_classes": None, "precision": "FP32", "file_size": "5.0 MB"}

        fake_module.inspect_model = _fake_inspect
        monkeypatch.setitem(sys.modules, "model_detect", fake_module)

        config = _config(current_provider="TensorrtExecutionProvider", trt_fp16_enabled=True,
                         loaded_model_path=str(model_file), loaded_model_fp16=True)
        result = wcs.get_model_info(config, str(model_file))
        assert result["ok"] is True
        assert seen_paths == [str(fp16_engine)]
        assert "Precision in use: FP16" in result["text"]    # from the live session, not the filename's "FP32"
        assert "Precision: FP32" not in result["text"]
        sys.modules.pop("core.session_utils", None)
        if hasattr(core, "session_utils"):
            delattr(core, "session_utils")

    def test_model_detect_unavailable(self, tmp_path, monkeypatch):
        model_file = tmp_path / "Model" / "real.onnx"
        model_file.write_bytes(b"")
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))
        monkeypatch.setitem(sys.modules, "model_detect", None)  # forces ImportError on import

        config = _config(current_provider="")
        result = wcs.get_model_info(config, str(model_file))
        assert result["ok"] is False
        assert result["reason"] == "model_detect_unavailable"

    def test_inspect_failure_returns_message_as_text(self, tmp_path, monkeypatch):
        model_file = tmp_path / "Model" / "real.onnx"
        model_file.write_bytes(b"")
        monkeypatch.setattr(wcs, "project_root", str(tmp_path))

        fake_module = types.ModuleType("model_detect")

        def _raise(path):
            raise RuntimeError("corrupt model file")

        fake_module.inspect_model = _raise
        monkeypatch.setitem(sys.modules, "model_detect", fake_module)

        config = _config(current_provider="")
        result = wcs.get_model_info(config, str(model_file))
        assert result["ok"] is True and result["text"] == "corrupt model file"


class TestProbeUvc:
    def test_screen_capture_unavailable(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "core.screen_capture", None)
        result = wcs.probe_uvc(0, "msmf", 1920, 1080)
        assert result["ok"] is False
        assert result["reason"] == "screen_capture_unavailable"

    def test_happy_path_combines_three_calls(self, monkeypatch):
        fake_module = types.ModuleType("core.screen_capture")
        fake_module.list_supported_uvc_resolutions = lambda device, method: [(1920, 1080), (1280, 720)]
        fake_module.list_supported_uvc_fps = lambda device, w, h, method: [30, 60]
        fake_module.list_uvc_device_names = lambda: ["Webcam A", "Webcam B"]
        monkeypatch.setitem(sys.modules, "core.screen_capture", fake_module)

        result = wcs.probe_uvc(0, "msmf", 1920, 1080)
        assert result["ok"] is True
        assert result["resolutions"] == [[1920, 1080], [1280, 720]]
        assert result["fps_list"] == [30, 60]
        assert result["device_names"] == ["Webcam A", "Webcam B"]

    def test_partial_failure_still_returns_ok_with_empty_lists(self, monkeypatch):
        fake_module = types.ModuleType("core.screen_capture")

        def _raise(*a, **k):
            raise RuntimeError("device busy")

        fake_module.list_supported_uvc_resolutions = _raise
        fake_module.list_supported_uvc_fps = _raise
        fake_module.list_uvc_device_names = _raise
        monkeypatch.setitem(sys.modules, "core.screen_capture", fake_module)

        result = wcs.probe_uvc(0, "msmf", 1920, 1080)
        assert result == {"ok": True, "resolutions": [], "fps_list": [], "device_names": []}


class TestGetNdiSources:
    def test_screen_capture_unavailable(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "core.screen_capture", None)
        result = wcs.get_ndi_sources()
        assert result["ok"] is False
        assert result["reason"] == "screen_capture_unavailable"

    def test_happy_path(self, monkeypatch):
        fake_module = types.ModuleType("core.screen_capture")
        fake_module.list_available_ndi_source_details = lambda: [{"name": "PC (Cam)", "label": "PC (Cam)"}]
        monkeypatch.setitem(sys.modules, "core.screen_capture", fake_module)

        result = wcs.get_ndi_sources()
        assert result == {"ok": True, "sources": [{"name": "PC (Cam)", "label": "PC (Cam)"}]}


class TestGetLocalIps:
    def test_returns_a_list(self):
        # Network-dependent — just confirm it degrades to a list (possibly
        # empty in a sandboxed/offline environment) rather than raising.
        assert isinstance(wcs.get_local_ips(), list)


class TestNestedFieldPaths:
    """_get_nested()/_set_nested() (exercised indirectly through
    get_tab_settings()/apply_tab_settings()) for dotted attribute paths
    (config.humanization.*, the "aim" tab) and list-index paths
    (config.AimKeys[N], the "keys" tab)."""

    def _humanization_config(self, **overrides):
        base = dict(
            enabled=True, intensity=0.5,
            micro_jitter_enabled=True, micro_jitter_base=0.2, micro_jitter_scale=0.025,
            micro_jitter_idle_enabled=False,
            motion_variation_enabled=True, motion_variation_range=0.06,
            speed_shaping_enabled=True, speed_shaping_low=4.0, speed_shaping_high=22.0,
            speed_shaping_low_factor=0.88,
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    def test_get_reads_dotted_humanization_field(self):
        # Schema exposes Intensity in desktop % units (scale 100); Config stores 0–1.
        config = _config(humanization=self._humanization_config(intensity=0.7))
        result = wcs.get_tab_settings(config, "aim")
        assert result["humanization.intensity"] == 70.0

    def test_apply_writes_dotted_humanization_field_without_touching_siblings(self):
        config = _config(humanization=self._humanization_config())
        result = wcs.apply_tab_settings(config, "aim", {"humanization.intensity": 90})
        assert result["ok"] is True
        assert config.humanization.intensity == 0.9
        assert config.humanization.enabled is True  # untouched

    def test_get_reads_list_index_field(self):
        config = _config(AimKeys=[1, 6, 2])
        result = wcs.get_tab_settings(config, "keys")
        assert result["AimKeys.0"] == 1
        assert result["AimKeys.1"] == 6
        assert result["AimKeys.2"] == 2

    def test_apply_writes_list_index_field_without_touching_siblings(self):
        config = _config(AimKeys=[1, 6, 2])
        result = wcs.apply_tab_settings(config, "keys", {"AimKeys.1": 4})
        assert result["ok"] is True
        assert config.AimKeys == [1, 4, 2]

    def test_get_missing_intermediate_object_is_none(self):
        config = _config()  # no .humanization attribute at all
        result = wcs.get_tab_settings(config, "aim")
        assert result["humanization.intensity"] is None

    def test_apply_missing_intermediate_object_does_not_raise(self):
        config = _config()  # no .humanization
        # _set_nested() returns False for a missing intermediate object;
        # the write loop discards that return value (there's nothing to
        # meaningfully report per-field once validation has already
        # passed), so the overall apply still reports ok.
        result = wcs.apply_tab_settings(config, "aim", {"humanization.intensity": 90})
        assert result["ok"] is True

    def test_plain_field_unaffected_by_nested_path_generalization(self):
        """A bare (non-dotted) field must behave exactly as before —
        _get_nested()/_set_nested()'s loop runs zero iterations for a
        single-segment path, falling straight through to getattr/setattr."""
        config = _config(fov_size=100)
        result = wcs.apply_tab_settings(config, "inference", {"fov_size": 200})
        assert result["ok"] is True
        assert config.fov_size == 200


class TestIntValuedChoices:
    """"choice" fields whose choices list holds ints (preview_fps_cap) instead of the usual strings — must
    round-trip as int, not get coerced into a string."""

    def test_preview_fps_cap_round_trips_as_int(self):
        config = _config(preview_fps_cap=0)
        result = wcs.apply_tab_settings(config, "capture", {"preview_fps_cap": 30})
        assert result["ok"] is True
        assert config.preview_fps_cap == 30
        assert isinstance(config.preview_fps_cap, int)
        # a page posts a <select>'s value as text
        assert wcs.apply_tab_settings(config, "capture", {"preview_fps_cap": "60"})["ok"] is True
        assert config.preview_fps_cap == 60 and isinstance(config.preview_fps_cap, int)

    def test_a_value_outside_the_choices_is_refused(self):
        config = _config(preview_fps_cap=30)
        result = wcs.apply_tab_settings(config, "capture", {"preview_fps_cap": 45})
        assert result["ok"] is False and result["reason"] == "invalid_choice"
        assert config.preview_fps_cap == 30

    def test_the_baud_rate_is_no_longer_a_web_setting(self):
        """connect() always opens the port at 4 Mbaud, so the old picker never reached the wire (the saved value
        still loads from older config files, it is just not offered or written here)."""
        config = _config(makcu_baud_rate=4_000_000)
        result = wcs.apply_tab_settings(config, "keys", {"makcu_baud_rate": 115200})
        assert result["ok"] is False and result["reason"] == "unknown_field"
        assert config.makcu_baud_rate == 4_000_000


class TestListVkOptions:
    def test_missing_win_utils_falls_back_to_none_only(self, monkeypatch):
        """Forced-unavailable case, not a "real sandbox condition" test:
        other test files in this suite (test_makcu_mouse.py) leave a
        working win32api stand-in cached in sys.modules for the rest of
        the process once they've run, which makes the real
        win_utils.vk_codes genuinely importable again later in a full
        `pytest tests/` run — so asserting "win_utils is unimportable here"
        would be order-dependent. Force it explicitly instead."""
        # Both keys: "win_utils.vk_codes" can already be cached in
        # sys.modules independently of its parent package (e.g. from an
        # earlier real import elsewhere in the same process), so forcing
        # only the parent to None isn't sufficient to guarantee the import
        # fails here too.
        monkeypatch.setitem(sys.modules, "win_utils", None)
        monkeypatch.setitem(sys.modules, "win_utils.vk_codes", None)
        options = wcs.list_vk_options()
        assert options == [{"code": 0, "label": "None / Unbound"}]

    def test_happy_path_includes_named_entries(self, monkeypatch):
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.vk_codes")
        fake_submodule.VK_CODE_MAP = {0x01: "Mouse Left", 0x41: "A"}
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.vk_codes", fake_submodule)

        options = wcs.list_vk_options()
        assert options[0] == {"code": 0, "label": "None / Unbound"}
        assert {"code": 1, "label": "Mouse Left"} in options
        assert {"code": 0x41, "label": "A"} in options
        assert len(options) == 3


class TestGetSerialPorts:
    def test_serial_unavailable(self, monkeypatch):
        """Forced-unavailable case (see TestListVkOptions's equivalent test
        for why this can't rely on ambient sandbox state across the full
        suite)."""
        monkeypatch.setitem(sys.modules, "serial", None)
        result = wcs.get_serial_ports()
        assert result["ok"] is False
        assert result["reason"] == "serial_unavailable"

    def test_happy_path(self, monkeypatch):
        class _FakePortInfo:
            def __init__(self, device):
                self.device = device

        fake_serial = types.ModuleType("serial")
        fake_tools = types.ModuleType("serial.tools")
        fake_list_ports = types.ModuleType("serial.tools.list_ports")
        fake_list_ports.comports = lambda: [_FakePortInfo("COM3"), _FakePortInfo("COM5")]
        fake_tools.list_ports = fake_list_ports
        fake_serial.tools = fake_tools
        monkeypatch.setitem(sys.modules, "serial", fake_serial)
        monkeypatch.setitem(sys.modules, "serial.tools", fake_tools)
        monkeypatch.setitem(sys.modules, "serial.tools.list_ports", fake_list_ports)

        result = wcs.get_serial_ports()
        assert result == {"ok": True, "ports": ["COM3", "COM5"]}


class TestResetHumanization:
    def test_replaces_humanization_with_fresh_defaults(self):
        stale = types.SimpleNamespace(enabled=True, intensity=0.1)
        config = _config(humanization=stale)
        result = wcs.reset_humanization(config)
        assert result == {"ok": True}
        # core.humanization is pure Python (no Qt/onnxruntime), genuinely
        # importable here — real HumanizationConfig() defaults, not faked.
        assert config.humanization is not stale
        assert config.humanization.enabled is False       # fresh defaults: Humanization is opt-in
        assert config.humanization.intensity == 0.5

    def test_humanization_unavailable(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "core.humanization", None)
        config = _config()
        result = wcs.reset_humanization(config)
        assert result["ok"] is False
        assert result["reason"] == "humanization_unavailable"


class TestAimAndKeysSchemaCoverage:
    """Sanity checks that the aim/keys schemas are internally consistent —
    complements the cross-file data-key-vs-schema check done by hand while
    building the frontend (every data-key in index.html resolves to a real
    schema entry, and vice versa for anything wired to a live field)."""

    def test_get_tab_settings_returns_every_schema_key(self):
        config = _config()
        result = wcs.get_tab_settings(config, "aim")
        assert set(result.keys()) >= set(wcs._SCHEMA["aim"].keys())

    def test_apply_empty_update_is_a_no_op_success(self):
        config = _config(fov_size=123)
        result = wcs.apply_tab_settings(config, "aim", {})
        assert result["ok"] is True
        assert config.fov_size == 123


def _fake_esp_server_module(monkeypatch, **attrs):
    """Fakes core.esp_server for a deferred `from core import esp_server`.

    Patching sys.modules["core.esp_server"] alone isn't sufficient once
    something elsewhere in a full-suite run has already done a REAL `from
    core import esp_server` (test_esp_server.py does, at module level):
    that binds a real `esp_server` attribute directly on the `core`
    package object, and `from core import esp_server` resolves via a
    plain getattr(core, "esp_server") first — succeeding against that
    cached real attribute — before it would ever fall back to consulting
    sys.modules. So the package attribute has to be patched too, same
    two-level fix as TestListVkOptions/TestGetSerialPorts' "module
    unavailable" tests above.
    """
    fake_module = types.ModuleType("core.esp_server")
    for key, value in attrs.items():
        setattr(fake_module, key, value)
    monkeypatch.setitem(sys.modules, "core.esp_server", fake_module)
    import core
    monkeypatch.setattr(core, "esp_server", fake_module, raising=False)
    return fake_module


def _clear_esp_server_module(monkeypatch):
    """Forces `from core import esp_server` to fail with ImportError —
    both levels again (see _fake_esp_server_module's docstring): a bare
    sys.modules[...] = None wouldn't be seen at all if core.esp_server is
    already a real cached attribute on the core package."""
    monkeypatch.setitem(sys.modules, "core.esp_server", None)
    import core
    monkeypatch.delattr(core, "esp_server", raising=False)


class TestVisualsSchema:
    """_SCHEMA["visuals"] round-trip + its read-only web_esp_* extras.
    core.esp_server has no win32api/Qt import (see CLAUDE.md's testability
    note), so it's faked via sys.modules the same way core.screen_capture
    is above — purely to avoid a real get_tab_settings() call binding an
    actual socket/thread, not because the real module is unimportable."""

    def _install_fake_esp_server(self, monkeypatch, running=False, url=""):
        _fake_esp_server_module(monkeypatch, is_running=lambda: running, connect_url=lambda: url)

    def test_get_tab_settings_returns_every_schema_key(self, monkeypatch):
        self._install_fake_esp_server(monkeypatch)
        result = wcs.get_tab_settings(_config(), "visuals")
        assert set(result.keys()) >= set(wcs._SCHEMA["visuals"].keys())

    def test_reads_bool_choice_int_fields(self, monkeypatch):
        self._install_fake_esp_server(monkeypatch)
        config = _config(
            show_fov=True, box_color_theme="cyan", chroma_box_speed=5,
            crosshair_color_r=10, crosshair_color_g=20, crosshair_color_b=30,
        )
        result = wcs.get_tab_settings(config, "visuals")
        assert result["show_fov"] is True
        assert result["box_color_theme"] == "cyan"
        assert result["chroma_box_speed"] == 5
        assert result["crosshair_color_r"] == 10

    def test_apply_rejects_invalid_box_color_theme(self, monkeypatch):
        self._install_fake_esp_server(monkeypatch)
        config = _config(box_color_theme="default")
        result = wcs.apply_tab_settings(config, "visuals", {"box_color_theme": "not_a_theme"})
        assert result == {"ok": False, "reason": "invalid_choice", "field": "box_color_theme"}
        assert config.box_color_theme == "default"

    def test_apply_clamps_crosshair_size(self, monkeypatch):
        self._install_fake_esp_server(monkeypatch)
        config = _config(crosshair_size=5)
        wcs.apply_tab_settings(config, "visuals", {"crosshair_size": 999})
        assert config.crosshair_size == 20  # schema max

    def test_web_esp_enabled_is_not_a_writable_schema_field(self):
        """Deliberately excluded — see the _SCHEMA["visuals"] comment.
        Enabling/disabling must go through the dedicated action route
        (app_controller.set_web_esp_enabled), not a plain setattr, since a
        bare Config write wouldn't start/stop the real server."""
        assert "web_esp_enabled" not in wcs._SCHEMA["visuals"]

    def test_extras_reflect_not_running(self, monkeypatch):
        self._install_fake_esp_server(monkeypatch, running=False)
        config = _config(web_esp_enabled=True)
        result = wcs.get_tab_settings(config, "visuals")
        assert result["web_esp_enabled"] is True
        assert result["web_esp_running"] is False
        assert result["web_esp_url"] == ""

    def test_extras_reflect_running_with_url(self, monkeypatch):
        self._install_fake_esp_server(monkeypatch, running=True, url="http://127.0.0.1:8080/?ws=8765")
        config = _config(web_esp_enabled=True)
        result = wcs.get_tab_settings(config, "visuals")
        assert result["web_esp_running"] is True
        assert result["web_esp_url"] == "http://127.0.0.1:8080/?ws=8765"

    def test_extras_degrade_gracefully_when_esp_server_unavailable(self, monkeypatch):
        _clear_esp_server_module(monkeypatch)
        config = _config(web_esp_enabled=False)
        result = wcs.get_tab_settings(config, "visuals")
        assert result["web_esp_running"] is False
        assert result["web_esp_url"] == ""


class TestOpenWebEspInBrowser:
    def test_returns_false_when_not_running(self, monkeypatch):
        _fake_esp_server_module(monkeypatch, is_running=lambda: False)
        assert wcs.open_web_esp_in_browser() is False

    def test_returns_false_when_url_empty(self, monkeypatch):
        _fake_esp_server_module(monkeypatch, is_running=lambda: True, connect_url=lambda: "")
        assert wcs.open_web_esp_in_browser() is False

    def test_opens_browser_when_running(self, monkeypatch):
        _fake_esp_server_module(
            monkeypatch, is_running=lambda: True,
            connect_url=lambda: "http://127.0.0.1:8080/?ws=8765",
        )
        opened = []
        monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
        assert wcs.open_web_esp_in_browser() is True
        assert opened == ["http://127.0.0.1:8080/?ws=8765"]

    def test_esp_server_unavailable_returns_false(self, monkeypatch):
        _clear_esp_server_module(monkeypatch)
        assert wcs.open_web_esp_in_browser() is False


class TestConfigPresets:
    """Preset CRUD wrappers around core.config_manager.ConfigManager — a
    pure-Python module (no Qt/onnxruntime), so real ConfigManager instances
    are used here rather than faked, pointed at a tmp_path directory via
    monkeypatching wcs._config_manager() (the same one-ConfigManager-per-
    call factory the real routes use). src/core/presets/ currently ships no
    bundled built-in presets (the one that used to live there, "Apex MAKCU
    UDP Precision", was removed), so a fresh ConfigManager's
    _seed_builtin_presets() is a no-op and a brand-new directory starts
    genuinely empty.
    """

    @pytest.fixture(autouse=True)
    def _patch_config_manager(self, tmp_path, monkeypatch):
        from core.config_manager import ConfigManager
        self.configs_dir = tmp_path / "config"
        monkeypatch.setattr(wcs, "_config_manager", lambda: ConfigManager(str(self.configs_dir)))

    def _real_config(self):
        # Config() calls _get_screen_size(), which uses ctypes.windll —
        # unavailable outside Windows (see test_config.py's _make_config(),
        # the same established pattern for this sandbox).
        from unittest.mock import patch
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_fresh_directory_has_no_presets(self):
        assert wcs.list_config_presets() == []

    def test_save_then_list(self):
        result = wcs.save_config_preset(self._real_config(), "my_preset")
        assert result == {"ok": True}
        assert "my_preset" in wcs.list_config_presets()

    def test_save_empty_name_fails(self):
        result = wcs.save_config_preset(self._real_config(), "")
        assert result == {"ok": False}

    def test_preview_identical_config_returns_no_changes(self):
        config = self._real_config()
        wcs.save_config_preset(config, "identical")
        result = wcs.preview_config_preset(config, "identical")
        assert result == {"ok": True, "changes": []}

    def test_preview_missing_preset_returns_read_failed(self):
        result = wcs.preview_config_preset(self._real_config(), "does_not_exist")
        assert result == {"ok": False, "reason": "read_failed"}

    def test_preview_reports_a_real_change(self):
        config = self._real_config()
        config.fov_size = 150
        wcs.save_config_preset(config, "wide_fov")
        config.fov_size = 50
        result = wcs.preview_config_preset(config, "wide_fov")
        assert result["ok"] is True
        assert len(result["changes"]) >= 1

    def test_load_applies_saved_values(self):
        saved = self._real_config()
        saved.fov_size = 275
        wcs.save_config_preset(saved, "custom_fov")

        target = self._real_config()
        target.fov_size = 100
        result = wcs.load_config_preset(target, "custom_fov")
        assert result == {"ok": True}
        assert target.fov_size == 275

    def test_load_missing_preset_fails(self):
        result = wcs.load_config_preset(self._real_config(), "no_such_preset")
        assert result == {"ok": False}

    def test_delete_removes_preset(self):
        wcs.save_config_preset(self._real_config(), "to_delete")
        assert wcs.delete_config_preset("to_delete") == {"ok": True}
        assert "to_delete" not in wcs.list_config_presets()

    def test_delete_missing_preset_fails(self):
        assert wcs.delete_config_preset("never_existed") == {"ok": False}

    def test_rename_updates_list(self):
        wcs.save_config_preset(self._real_config(), "old_name")
        result = wcs.rename_config_preset("old_name", "new_name")
        assert result == {"ok": True}
        presets = wcs.list_config_presets()
        assert "new_name" in presets
        assert "old_name" not in presets

    def test_rename_missing_preset_fails(self):
        result = wcs.rename_config_preset("does_not_exist", "whatever")
        assert result == {"ok": False}

    def test_open_configs_folder_missing_dir_returns_false(self):
        # The autouse fixture points configs_dir at a path ConfigManager
        # itself creates via ensure_configs_directory() — remove it first
        # so this genuinely exercises the "not os.path.isdir" guard.
        import shutil
        shutil.rmtree(self.configs_dir, ignore_errors=True)
        assert wcs.open_configs_folder() is False

    def test_open_configs_folder_no_startfile_returns_false(self, monkeypatch):
        wcs.save_config_preset(self._real_config(), "anything")  # ensures dir exists
        monkeypatch.delattr("os.startfile", raising=False)
        assert wcs.open_configs_folder() is False


class TestExportImportConfigPreset:
    @pytest.fixture(autouse=True)
    def _patch_config_manager(self, tmp_path, monkeypatch):
        from core.config_manager import ConfigManager
        self.configs_dir = tmp_path / "config"
        monkeypatch.setattr(wcs, "_config_manager", lambda: ConfigManager(str(self.configs_dir)))

    def _real_config(self):
        # Config() calls _get_screen_size(), which uses ctypes.windll —
        # unavailable outside Windows (see test_config.py's _make_config(),
        # the same established pattern for this sandbox).
        from unittest.mock import patch
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_export_missing_preset_returns_not_found(self):
        result = wcs.export_config_preset_content("does_not_exist")
        assert result == {"ok": False, "reason": "not_found"}

    def test_export_returns_raw_json_content(self):
        config = self._real_config()
        config.fov_size = 321
        wcs.save_config_preset(config, "export_me")
        result = wcs.export_config_preset_content("export_me")
        assert result["ok"] is True
        assert result["name"] == "export_me"
        import json
        parsed = json.loads(result["content"])
        assert _settings_from_file(parsed)["fov_size"] == 321

    def test_import_invalid_json_rejected(self):
        result = wcs.import_config_preset_content("not valid json")
        assert result == {"ok": False, "reason": "invalid_json"}

    def test_import_non_dict_json_rejected(self):
        result = wcs.import_config_preset_content("[1, 2, 3]")
        assert result == {"ok": False, "reason": "invalid_json"}

    @pytest.mark.parametrize("content", [
        "{}", '{"name": "x"}', '{"config": {}}', '{"settings": {}}', '{"hello": "world", "n": 3}',
        '{"config": {"not_a_setting": 1}}', '{"kind": "preset", "settings": []}'])
    def test_import_of_a_file_without_settings_is_refused(self, content):
        result = wcs.import_config_preset_content(content)
        assert result["ok"] is False and result["reason"] == "no_settings" and result["detail"]
        assert wcs.list_config_presets() == []                      # nothing was written

    def test_an_aim_preset_import_needs_aim_settings(self):
        import json
        only_capture = json.dumps({"name": "cap", "config": {"screenshot_method": "mss"}})
        assert wcs.import_config_preset_content(only_capture)["reason"] == "no_settings"      # not an aim setting
        assert wcs.import_full_config_content(only_capture)["ok"] is True                     # a full config may

    def test_import_is_written_atomically(self, monkeypatch):
        import json
        calls = []
        import core.config as cfg_mod
        real = cfg_mod._atomic_write_text
        monkeypatch.setattr(cfg_mod, "_atomic_write_text", lambda path, text: calls.append(path) or real(path, text))
        assert wcs.import_config_preset_content(json.dumps({"name": "n1", "config": {"fov_size": 3}}))["ok"]
        assert len(calls) == 1 and calls[0].endswith("n1.json")

    def test_import_uses_name_field_from_content(self):
        import json
        content = json.dumps({"name": "imported_preset", "config": {"fov_size": 111}})
        result = wcs.import_config_preset_content(content)
        assert result == {"ok": True, "name": "imported_preset"}
        assert "imported_preset" in wcs.list_config_presets()

    def test_import_missing_name_falls_back_to_default(self):
        import json
        content = json.dumps({"config": {"fov_size": 111}})
        result = wcs.import_config_preset_content(content)
        assert result["ok"] is True
        assert result["name"] == "imported_config"

    def test_import_never_overwrites_existing_preset(self):
        import json
        wcs.save_config_preset(self._real_config(), "dup_name")
        content = json.dumps({"name": "dup_name", "config": {"fov_size": 999}})
        result = wcs.import_config_preset_content(content)
        assert result["ok"] is True
        assert result["name"] == "dup_name_1"
        assert "dup_name" in wcs.list_config_presets()
        assert "dup_name_1" in wcs.list_config_presets()

    def test_import_sanitizes_unsafe_name(self):
        import json
        content = json.dumps({"name": "../../evil", "config": {"fov_size": 5}})
        result = wcs.import_config_preset_content(content)
        assert result["ok"] is True
        # basename() strips the path traversal — only "evil" (or its
        # sanitized form) should ever land inside configs_dir.
        assert "/" not in result["name"]
        assert ".." not in result["name"]

    def test_export_then_import_round_trips_via_content(self):
        """The whole content-based Export -> (client downloads) -> Import
        flow, without ever touching a host-side file path."""
        config = self._real_config()
        config.fov_size = 456
        wcs.save_config_preset(config, "round_trip_source")
        exported = wcs.export_config_preset_content("round_trip_source")
        assert exported["ok"] is True

        wcs.delete_config_preset("round_trip_source")
        imported = wcs.import_config_preset_content(exported["content"])
        assert imported["ok"] is True
        assert imported["name"] == "round_trip_source"

        fresh = self._real_config()
        fresh.fov_size = 1
        wcs.load_config_preset(fresh, "round_trip_source")
        assert fresh.fov_size == 456


class TestFullConfigs:
    """Full-config-snapshot CRUD wrappers — the counterpart to
    TestConfigPresets above, pointed at wcs._full_config_manager() instead
    of wcs._config_manager(). Same ConfigManager class, aim_only=False, so
    every test here mirrors one in TestConfigPresets but additionally
    proves a non-aim field (screenshot_method) round-trips — the one thing
    an aim-only preset could never do."""

    @pytest.fixture(autouse=True)
    def _patch_full_config_manager(self, tmp_path, monkeypatch):
        from core.config_manager import ConfigManager
        self.configs_dir = tmp_path / "configs"
        monkeypatch.setattr(
            wcs, "_full_config_manager",
            lambda: ConfigManager(str(self.configs_dir), aim_only=False),
        )

    def _real_config(self):
        from unittest.mock import patch
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_fresh_directory_has_no_configs(self):
        assert wcs.list_full_configs() == []

    def test_save_then_list(self):
        result = wcs.save_full_config(self._real_config(), "my_config")
        assert result == {"ok": True}
        assert "my_config" in wcs.list_full_configs()

    def test_save_includes_a_non_aim_field(self):
        config = self._real_config()
        config.screenshot_method = "udp"
        wcs.save_full_config(config, "with_non_aim")
        result = wcs.export_full_config_content("with_non_aim")
        import json
        parsed = json.loads(result["content"])
        assert _settings_from_file(parsed)["screenshot_method"] == "udp"

    def test_load_applies_non_aim_field(self):
        saved = self._real_config()
        saved.screenshot_method = "ndi"
        wcs.save_full_config(saved, "custom")

        target = self._real_config()
        target.screenshot_method = "mss"
        result = wcs.load_full_config(target, "custom")
        assert result == {"ok": True}
        assert target.screenshot_method == "ndi"

    def test_load_missing_config_fails(self):
        result = wcs.load_full_config(self._real_config(), "no_such_config")
        assert result == {"ok": False}

    def test_delete_removes_config(self):
        wcs.save_full_config(self._real_config(), "to_delete")
        assert wcs.delete_full_config("to_delete") == {"ok": True}
        assert "to_delete" not in wcs.list_full_configs()

    def test_rename_updates_list(self):
        wcs.save_full_config(self._real_config(), "old_name")
        result = wcs.rename_full_config("old_name", "new_name")
        assert result == {"ok": True}
        configs = wcs.list_full_configs()
        assert "new_name" in configs
        assert "old_name" not in configs

    def test_preview_reports_a_non_aim_change(self):
        config = self._real_config()
        config.screenshot_method = "mss"
        wcs.save_full_config(config, "baseline")
        config.screenshot_method = "udp"
        result = wcs.preview_full_config(config, "baseline")
        assert result["ok"] is True
        assert len(result["changes"]) >= 1

    def test_open_full_configs_folder_missing_dir_returns_false(self):
        import shutil
        shutil.rmtree(self.configs_dir, ignore_errors=True)
        assert wcs.open_full_configs_folder() is False

    def test_open_full_configs_folder_no_startfile_returns_false(self, monkeypatch):
        wcs.save_full_config(self._real_config(), "anything")
        monkeypatch.delattr("os.startfile", raising=False)
        assert wcs.open_full_configs_folder() is False

    def test_independent_from_the_aim_only_manager(self, tmp_path, monkeypatch):
        """A preset saved through the aim-only manager and a config saved
        through the full manager, same name, must never collide — they're
        pointed at separate directories entirely."""
        from core.config_manager import ConfigManager
        preset_dir = tmp_path / "presets_side"
        monkeypatch.setattr(wcs, "_config_manager", lambda: ConfigManager(str(preset_dir)))

        config = self._real_config()
        config.fov_size = 111
        wcs.save_config_preset(config, "shared_name")
        config.fov_size = 222
        wcs.save_full_config(config, "shared_name")

        assert "shared_name" in wcs.list_config_presets()
        assert "shared_name" in wcs.list_full_configs()

        preset_target = self._real_config()
        wcs.load_config_preset(preset_target, "shared_name")
        assert preset_target.fov_size == 111

        full_target = self._real_config()
        wcs.load_full_config(full_target, "shared_name")
        assert full_target.fov_size == 222


class TestExportImportFullConfig:
    @pytest.fixture(autouse=True)
    def _patch_full_config_manager(self, tmp_path, monkeypatch):
        from core.config_manager import ConfigManager
        self.configs_dir = tmp_path / "configs"
        monkeypatch.setattr(
            wcs, "_full_config_manager",
            lambda: ConfigManager(str(self.configs_dir), aim_only=False),
        )

    def _real_config(self):
        from unittest.mock import patch
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_export_missing_config_returns_not_found(self):
        result = wcs.export_full_config_content("does_not_exist")
        assert result == {"ok": False, "reason": "not_found"}

    def test_import_uses_name_field_from_content(self):
        import json
        content = json.dumps({"name": "imported_config", "config": {"fov_size": 111, "screenshot_method": "udp"}})
        result = wcs.import_full_config_content(content)
        assert result == {"ok": True, "name": "imported_config"}
        assert "imported_config" in wcs.list_full_configs()

    def test_import_never_overwrites_existing_config(self):
        import json
        wcs.save_full_config(self._real_config(), "dup_name")
        content = json.dumps({"name": "dup_name", "config": {"fov_size": 999}})
        result = wcs.import_full_config_content(content)
        assert result["ok"] is True
        assert result["name"] == "dup_name_1"

    def test_export_then_import_round_trips_a_non_aim_field(self):
        config = self._real_config()
        config.screenshot_method = "udp"
        wcs.save_full_config(config, "round_trip_source")
        exported = wcs.export_full_config_content("round_trip_source")
        assert exported["ok"] is True

        wcs.delete_full_config("round_trip_source")
        imported = wcs.import_full_config_content(exported["content"])
        assert imported["ok"] is True

        fresh = self._real_config()
        fresh.screenshot_method = "mss"
        wcs.load_full_config(fresh, "round_trip_source")
        assert fresh.screenshot_method == "udp"


class TestPresetSlots:
    """get_preset_slots()/set_preset_slot() — the web control client's
    5-button "Quick Presets" sidebar. Persistence goes through
    core.config.save_config(), so it's patched to a tmp-dir config.json the
    same way test_app_controller.py patches it for other Config-writing
    functions; preset-name validation goes through wcs._config_manager(),
    patched exactly like TestConfigPresets/TestExportImportConfigPreset
    above."""

    @pytest.fixture(autouse=True)
    def _patch_config_manager(self, tmp_path, monkeypatch):
        from core.config_manager import ConfigManager
        self.configs_dir = tmp_path / "config"
        monkeypatch.setattr(wcs, "_config_manager", lambda: ConfigManager(str(self.configs_dir)))

    def _real_config(self):
        from unittest.mock import patch
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_default_slots_are_five_blank_strings(self):
        config = self._real_config()
        assert wcs.get_preset_slots(config) == ["", "", "", "", ""]

    def test_get_pads_a_short_list(self):
        config = self._real_config()
        config.preset_slots = ["only_one"]
        assert wcs.get_preset_slots(config) == ["only_one", "", "", "", ""]

    def test_get_truncates_a_long_list(self):
        config = self._real_config()
        config.preset_slots = ["a", "b", "c", "d", "e", "f", "g"]
        assert wcs.get_preset_slots(config) == ["a", "b", "c", "d", "e"]

    def test_get_handles_missing_attribute(self):
        config = self._real_config()
        del config.preset_slots
        assert wcs.get_preset_slots(config) == ["", "", "", "", ""]

    def test_set_rejects_negative_index(self):
        config = self._real_config()
        result = wcs.set_preset_slot(config, -1, "")
        assert result == {"ok": False, "reason": "invalid_index"}

    def test_set_rejects_index_out_of_range(self):
        config = self._real_config()
        result = wcs.set_preset_slot(config, 5, "")
        assert result == {"ok": False, "reason": "invalid_index"}

    def test_set_rejects_non_int_index(self):
        config = self._real_config()
        result = wcs.set_preset_slot(config, "0", "")
        assert result == {"ok": False, "reason": "invalid_index"}

    def test_set_rejects_a_name_that_is_not_a_saved_preset(self):
        config = self._real_config()
        result = wcs.set_preset_slot(config, 0, "no_such_preset")
        assert result == {"ok": False, "reason": "not_found"}
        assert wcs.get_preset_slots(config)[0] == ""

    def test_set_assigns_a_real_preset_name(self, monkeypatch):
        config = self._real_config()
        wcs.save_config_preset(config, "my_aim_preset")

        saved = {}
        monkeypatch.setattr(
            "core.config.save_config",
            lambda cfg: saved.update(called=True, slots=list(cfg.preset_slots)),
        )

        result = wcs.set_preset_slot(config, 2, "my_aim_preset")
        assert result == {"ok": True}
        assert config.preset_slots[2] == "my_aim_preset"
        assert config.preset_slots == ["", "", "my_aim_preset", "", ""]
        assert saved.get("called") is True

    def test_set_empty_name_clears_a_slot_without_needing_a_real_preset(self, monkeypatch):
        config = self._real_config()
        wcs.save_config_preset(config, "my_aim_preset")
        monkeypatch.setattr("core.config.save_config", lambda cfg: None)
        wcs.set_preset_slot(config, 1, "my_aim_preset")

        result = wcs.set_preset_slot(config, 1, "")
        assert result == {"ok": True}
        assert config.preset_slots[1] == ""

    def test_set_survives_save_config_raising(self, monkeypatch):
        """A persistence failure must not surface as a route-level error —
        the in-memory assignment (and the eventual real config.json write on
        some later successful save) is what matters. It is no longer silent,
        though: the reply says "persisted": false so the page can warn that
        the assignment will not survive a restart."""
        config = self._real_config()
        wcs.save_config_preset(config, "my_aim_preset")
        monkeypatch.setattr(
            "core.config.save_config",
            lambda cfg: (_ for _ in ()).throw(RuntimeError("disk full")),
        )
        result = wcs.set_preset_slot(config, 0, "my_aim_preset")
        assert result == {"ok": True, "persisted": False}
        assert config.preset_slots[0] == "my_aim_preset"

    def test_set_reports_not_persisted_when_save_config_returns_false(self, monkeypatch, caplog):
        """save_config() reports an I/O failure by returning False (it logs and
        swallows the exception itself) — that is the signal that used to be ignored."""
        import logging
        config = self._real_config()
        wcs.save_config_preset(config, "my_aim_preset")
        monkeypatch.setattr("core.config.save_config", lambda cfg: False)
        with caplog.at_level(logging.WARNING):
            result = wcs.set_preset_slot(config, 3, "my_aim_preset")
        assert result == {"ok": True, "persisted": False}
        assert config.preset_slots[3] == "my_aim_preset"
        assert "not saved to config.json" in caplog.text

    def test_a_save_that_works_adds_no_extra_key(self, monkeypatch):
        config = self._real_config()
        wcs.save_config_preset(config, "my_aim_preset")
        monkeypatch.setattr("core.config.save_config", lambda cfg: True)
        assert wcs.set_preset_slot(config, 0, "my_aim_preset") == {"ok": True}


class TestTriggerSchema:
    def test_get_tab_settings_returns_every_schema_key(self):
        config = _config()
        result = wcs.get_tab_settings(config, "trigger")
        assert set(result.keys()) >= set(wcs._SCHEMA["trigger"].keys())

    def test_reads_all_fields(self):
        config = _config(
            auto_fire_target_part="head", always_auto_fire=True,
            mouse_click_method="makcu", auto_fire_delay=0.5, auto_fire_interval=0.2,
        )
        result = wcs.get_tab_settings(config, "trigger")
        assert result["auto_fire_target_part"] == "head"
        assert result["always_auto_fire"] is True
        assert result["mouse_click_method"] == "makcu"
        assert result["auto_fire_delay"] == 0.5
        assert result["auto_fire_interval"] == 0.2

    def test_apply_rejects_invalid_target_part(self):
        config = _config(auto_fire_target_part="both")
        result = wcs.apply_tab_settings(config, "trigger", {"auto_fire_target_part": "legs"})
        assert result == {"ok": False, "reason": "invalid_choice", "field": "auto_fire_target_part"}
        assert config.auto_fire_target_part == "both"

    def test_apply_rejects_mouse_click_method_outside_triggers_narrower_list(self):
        """The "trigger" tab's mouse_click_method entry is independently
        validated against trigger_page.py's own 6-item combo list, tighter
        than the "aim" tab's unrestricted "str" entry for the same field —
        see _SCHEMA["trigger"]'s comment."""
        config = _config(mouse_click_method="mouse_event")
        result = wcs.apply_tab_settings(config, "trigger", {"mouse_click_method": "not_a_real_method"})
        assert result == {"ok": False, "reason": "invalid_choice", "field": "mouse_click_method"}
        # The "aim" tab's own (looser) entry for the same field must be
        # completely unaffected by "trigger"'s stricter validation.
        result2 = wcs.apply_tab_settings(config, "aim", {"mouse_click_method": "not_a_real_method"})
        assert result2["ok"] is True
        assert config.mouse_click_method == "not_a_real_method"

    def test_apply_clamps_auto_fire_delay_and_interval(self):
        config = _config(auto_fire_delay=1.0, auto_fire_interval=0.5)
        wcs.apply_tab_settings(config, "trigger", {"auto_fire_delay": 99, "auto_fire_interval": 99})
        assert config.auto_fire_delay == 2.0  # schema max
        assert config.auto_fire_interval == 1.0  # schema max

    def test_always_auto_fire_bool_coercion(self):
        config = _config(always_auto_fire=False)
        wcs.apply_tab_settings(config, "trigger", {"always_auto_fire": 1})
        assert config.always_auto_fire is True


class TestConvertSchema:
    def test_get_tab_settings_returns_every_schema_key(self):
        config = _config()
        result = wcs.get_tab_settings(config, "convert")
        assert set(result.keys()) >= set(wcs._SCHEMA["convert"].keys())

    def test_reads_and_writes_trt_fp16_enabled(self):
        config = _config(trt_fp16_enabled=False)
        result = wcs.get_tab_settings(config, "convert")
        assert result["trt_fp16_enabled"] is False

        wcs.apply_tab_settings(config, "convert", {"trt_fp16_enabled": True})
        assert config.trt_fp16_enabled is True


class TestFovTrackingFields:
    """Inference-tab FOV shrink / retention fields and the Aim-tab lock timing fields (web client parity
    with the Qt pages: the lock settings moved from Inference to Aim, next to Sticky Target Lock)."""

    LOCK_KEYS = ("min_lock_duration_ms", "tracking_confidence", "target_switch_threshold",
                 "reacquire_radius_px", "lost_target_timeout_ms")

    def test_new_fields_are_in_the_schema_and_exist_on_config(self):
        from core.config import _FIELD_MAP
        assert "fov_mode" in wcs._SCHEMA["inference"] and "fov_expand_delay_ms" in _FIELD_MAP   # the delay is fixed, not a control
        for key in ("fov_shrink_mode", "fov_dynamic_safeguards",
                    "fov_recovery_duration_ms", "fov_retention_enabled", "fov_retention_pct"):
            assert key in wcs._SCHEMA["inference"], key
            assert key in _FIELD_MAP, key          # a typo would otherwise create an unpersisted attribute
        for key in self.LOCK_KEYS:
            assert key in wcs._SCHEMA["aim"], key
            assert key not in wcs._SCHEMA["inference"], key   # one home: the Aim tab
            assert key in _FIELD_MAP, key

    def test_read_uses_display_units_and_sticky_extra(self):
        config = _config(tracking_confidence=0.55, target_switch_threshold=0.35,
                         fov_shrink_mode="dynamic", sticky_lock_enabled=True)
        r = wcs.get_tab_settings(config, "inference")
        assert r["fov_shrink_mode"] == "dynamic"
        assert r["sticky_lock_enabled"] is True      # the retention cards still need Sticky Lock
        a = wcs.get_tab_settings(config, "aim")
        assert a["tracking_confidence"] == pytest.approx(55.0)
        assert a["target_switch_threshold"] == pytest.approx(35.0)

    def test_write_converts_back_and_validates(self):
        config = _config(tracking_confidence=0.0, fov_shrink_mode="adaptive", fov_retention_pct=100.0,
                         fov_retention_enabled=False)
        res = wcs.apply_tab_settings(config, "inference", {
            "fov_shrink_mode": "Dynamic", "fov_retention_enabled": True, "fov_retention_pct": 150})
        assert res["ok"] is True
        assert config.fov_shrink_mode == "dynamic"
        assert config.fov_retention_enabled is True and config.fov_retention_pct == 150
        assert wcs.apply_tab_settings(config, "aim", {"tracking_confidence": 60})["ok"] is True
        assert config.tracking_confidence == pytest.approx(0.6)

    def test_moved_lock_keys_are_rejected_on_the_inference_tab(self):
        config = _config(reacquire_radius_px=150)
        res = wcs.apply_tab_settings(config, "inference", {"reacquire_radius_px": 10})
        assert res["ok"] is False and res["reason"] == "unknown_field"
        assert config.reacquire_radius_px == 150

    def test_bad_choice_rejected_without_writing(self):
        config = _config(fov_shrink_mode="adaptive")
        res = wcs.apply_tab_settings(config, "inference", {"fov_shrink_mode": "bogus"})
        assert res["ok"] is False and config.fov_shrink_mode == "adaptive"

    @pytest.mark.parametrize("tab,field,val,want", [("inference", "fov_retention_pct", 50, 100),
                                                    ("inference", "fov_retention_pct", 9999, 400),
                                                    ("aim", "reacquire_radius_px", -1, 0)])
    def test_out_of_range_numbers_are_clamped_like_other_fields(self, tab, field, val, want):
        config = _config(fov_retention_pct=100.0, reacquire_radius_px=150)
        res = wcs.apply_tab_settings(config, tab, {field: val})
        assert res["ok"] is True and getattr(config, field) == want


class TestAnchorPredictionSettings:
    ANCHOR_KEYS = ("anchor_enabled", "anchor_mode", "anchor_horizon_ms", "anchor_strength",
                   "anchor_velocity_smoothing", "anchor_accel_comp", "anchor_confidence_threshold",
                   "anchor_history_len", "anchor_max_distance_pct", "anchor_fov_influence_adaptive",
                   "anchor_fov_influence_dynamic")
    ESTIMATOR_KEYS = ("anchor_mode", "anchor_strength", "anchor_velocity_smoothing", "anchor_accel_comp",
                      "anchor_confidence_threshold", "anchor_history_len", "anchor_max_distance_pct")

    def test_every_schema_field_is_a_real_persisted_config_field(self):
        from unittest.mock import patch
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            from core.config import Config, _FIELD_MAP
            c = Config()
        for k in self.ANCHOR_KEYS:
            tab = "aim" if k in self.ESTIMATOR_KEYS else "inference"     # the estimator tuning is edited on the Aim tab
            assert k in wcs._SCHEMA[tab] and hasattr(c, k) and k in _FIELD_MAP
        assert "show_anchor_debug" in wcs._SCHEMA["visuals"] and "show_anchor_debug" in _FIELD_MAP

    def test_round_trip_uses_percent_display_units_for_fractions(self):
        config = _config(anchor_enabled=False, anchor_mode="adaptive", anchor_horizon_ms=100.0, anchor_strength=1.0,
                         anchor_velocity_smoothing=0.4, anchor_accel_comp=0.35, anchor_confidence_threshold=0.35,
                         anchor_history_len=6, anchor_max_distance_pct=25.0, anchor_fov_influence_adaptive=0.5,
                         anchor_fov_influence_dynamic=0.5)
        shown = wcs.get_tab_settings(config, "aim")
        assert shown["anchor_strength"] == pytest.approx(100.0) and shown["anchor_accel_comp"] == pytest.approx(35.0)
        assert shown["anchor_mode"] == "adaptive"
        assert wcs.get_tab_settings(config, "inference")["anchor_fov_influence_dynamic"] == pytest.approx(50.0)
        result = wcs.apply_tab_settings(config, "aim", {
            "anchor_mode": "Velocity_Accel", "anchor_strength": 80, "anchor_history_len": 9})
        assert result["ok"] is True
        result = wcs.apply_tab_settings(config, "inference", {
            "anchor_enabled": True, "anchor_horizon_ms": 250, "anchor_fov_influence_adaptive": 30})
        assert result["ok"] is True
        assert config.anchor_enabled is True and config.anchor_mode == "velocity_accel"
        assert config.anchor_horizon_ms == 250 and config.anchor_strength == pytest.approx(0.8)
        assert config.anchor_fov_influence_adaptive == pytest.approx(0.3) and config.anchor_history_len == 9

    def test_bad_values_are_rejected_atomically_and_out_of_range_is_clamped(self):
        config = _config(anchor_mode="adaptive", anchor_strength=1.0, anchor_history_len=6)
        bad = wcs.apply_tab_settings(config, "aim", {"anchor_strength": 50, "anchor_mode": "turbo"})
        assert bad["ok"] is False and bad["field"] == "anchor_mode"
        assert config.anchor_strength == 1.0                           # nothing written
        ok = wcs.apply_tab_settings(config, "aim", {"anchor_strength": 9999, "anchor_history_len": 99})
        assert ok["ok"] is True and config.anchor_strength == pytest.approx(1.5) and config.anchor_history_len == 12

    def test_debug_toggle_lives_on_the_visuals_tab(self):
        config = _config(show_anchor_debug=False)
        assert wcs.apply_tab_settings(config, "visuals", {"show_anchor_debug": True})["ok"] is True
        assert config.show_anchor_debug is True


class TestAnchorAimLeadSettings:
    """The Anchor Estimator tuning on the Aim tab + the read-only extra the Inference tab uses to
    show the shared Anchor tuning cards (client: updateAimTuningVisibility() / d.anchor_enabled)."""

    def test_prediction_method_is_gone(self):
        assert "prediction_method" not in wcs._SCHEMA["aim"]
        assert wcs.apply_tab_settings(_config(), "aim", {"prediction_method": "anchor"})["reason"] == "unknown_field"

    def test_the_estimator_tuning_lives_on_the_aim_tab_only(self):
        """Mode/strength/smoothing/accel/confidence/history/max distance belong to Box Prediction
        and are edited in one place: the Aim tab (Anchor Estimator)."""
        moved = ("anchor_mode", "anchor_strength", "anchor_velocity_smoothing", "anchor_accel_comp",
                 "anchor_confidence_threshold", "anchor_history_len", "anchor_max_distance_pct")
        for k in moved:
            assert k in wcs._SCHEMA["aim"] and k not in wcs._SCHEMA["inference"], k
        # the FOV-layer controls stay on the Inference tab
        for k in ("anchor_enabled", "anchor_horizon_ms", "anchor_fov_influence_adaptive", "anchor_fov_influence_dynamic"):
            assert k in wcs._SCHEMA["inference"] and k not in wcs._SCHEMA["aim"], k

    def test_aim_tab_extra_reports_the_box_prediction_switch(self):
        assert wcs.get_tab_settings(_config(anchor_enabled=True), "aim")["anchor_enabled"] is True
        assert wcs.get_tab_settings(_config(anchor_enabled=False), "aim")["anchor_enabled"] is False
        assert wcs.get_tab_settings(_config(), "aim")["anchor_enabled"] is False        # bare config

    def test_the_old_inference_extra_is_gone(self):
        assert "aim_uses_anchor" not in wcs.get_tab_settings(_config(prediction_enabled=True), "inference")

    def test_moved_fields_are_still_written_through_the_aim_route(self):
        c = _config(anchor_strength=1.0)
        assert wcs.apply_tab_settings(c, "aim", {"anchor_strength": 80, "anchor_mode": "smoothed"})["ok"] is True
        assert c.anchor_strength == pytest.approx(0.8) and c.anchor_mode == "smoothed"
        assert wcs.apply_tab_settings(c, "inference", {"anchor_strength": 80})["reason"] == "unknown_field"


class TestAnchorFovSettings:
    KEYS = ("afov_source", "afov_position", "afov_offset_x", "afov_offset_y",
            "afov_follow_speed", "afov_lost_behavior")
    RETIRED = ("afov_manual_x", "afov_manual_y", "afov_predict_strength", "afov_radius", "afov_min_radius",
               "afov_smoothing", "afov_max_speed", "afov_predict_time_ms", "afov_lost_delay_ms", "afov_reacquire",
               "afov_max_radius", "afov_dynamic_radius", "afov_fit_box_enabled", "afov_fit_padding_pct")

    def test_every_schema_field_is_a_real_persisted_config_field(self):
        from unittest.mock import patch
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            from core.config import Config, _FIELD_MAP
            c = Config()
        for k in self.KEYS:
            assert k in wcs._SCHEMA["inference"] and hasattr(c, k) and k in _FIELD_MAP
        assert "anchor" in wcs._SCHEMA["inference"]["fov_shrink_mode"]["choices"]

    def test_retired_options_are_gone_from_the_schema(self):
        for k in self.RETIRED:
            assert k not in wcs._SCHEMA["inference"], k

    def test_round_trip_and_percent_units(self):
        config = _config(afov_source="detection", afov_lost_behavior="hold", afov_follow_speed=12.0,
                         fov_shrink_mode="adaptive", fov_reduce_on_target_enabled=True)
        shown = wcs.get_tab_settings(config, "inference")
        assert shown["afov_follow_speed"] == pytest.approx(12.0) and shown["fov_mode"] == "adaptive"
        res = wcs.apply_tab_settings(config, "inference", {
            "fov_mode": "Anchor", "afov_source": "tracker", "afov_follow_speed": 30,
            "afov_lost_behavior": "search"})
        assert res["ok"] is True
        assert config.fov_shrink_mode == "anchor" and config.afov_source == "tracker"
        assert config.afov_follow_speed == pytest.approx(30.0) and config.afov_lost_behavior == "search"

    def test_bad_values_are_rejected_atomically(self):
        config = _config(afov_source="detection", afov_follow_speed=12.0)
        bad = wcs.apply_tab_settings(config, "inference", {"afov_follow_speed": 20, "afov_source": "psychic"})
        assert bad["ok"] is False and bad["field"] == "afov_source" and config.afov_follow_speed == 12.0

    def test_retired_values_from_old_scripts_are_still_accepted_and_normalised(self):
        config = _config(afov_position="top", anchor_mode="adaptive", anchor_enabled=True, anchor_accel_comp=0.35)
        assert wcs.apply_tab_settings(config, "inference", {"afov_position": "custom"})["ok"] is True
        assert config.afov_position == "center"
        assert wcs.apply_tab_settings(config, "aim", {"anchor_mode": "linear"})["ok"] is True
        assert (config.anchor_mode, config.anchor_accel_comp) == ("velocity_accel", 0.0)
        assert wcs.apply_tab_settings(config, "aim", {"anchor_mode": "disabled"})["ok"] is True
        assert config.anchor_enabled is False and config.anchor_mode == "adaptive"


class TestWriteOnlySecret:
    """vigem_net_token is a credential: the API accepts it but never gives it back."""

    @staticmethod
    def cfg(token="s3cret"):
        from types import SimpleNamespace as NS
        return NS(vigem_net_token=token)

    def test_get_never_returns_the_token_only_that_it_is_set(self):
        from core import web_control_settings as wcs
        out = wcs.get_tab_settings(self.cfg(), "keys")
        assert out["vigem_net_token"] == "" and out["vigem_net_token_set"] is True
        assert "s3cret" not in str(out)
        assert wcs.get_tab_settings(self.cfg(""), "keys")["vigem_net_token_set"] is False

    def test_a_new_value_replaces_it(self):
        from core import web_control_settings as wcs
        c = self.cfg()
        assert wcs.apply_tab_settings(c, "keys", {"vigem_net_token": "other"})["ok"] is True
        assert c.vigem_net_token == "other"

    def test_an_empty_write_keeps_the_stored_secret(self):
        from core import web_control_settings as wcs
        c = self.cfg()
        res = wcs.apply_tab_settings(c, "keys", {"vigem_net_token": ""})
        assert res["ok"] is True and c.vigem_net_token == "s3cret"
        assert res["applied"]["vigem_net_token"] == ""


class TestTargetClasses:
    """The Inference tab's Target Classes list: ids from the page, names from the loaded model."""

    def _cfg(self, **kw):
        base = dict(aim_target_class_ids=[], _detect_class_names={})
        base.update(kw)
        return _config(**base)

    def test_read_returns_the_ids_and_the_names_of_a_multi_class_model(self):
        cfg = self._cfg(aim_target_class_ids=[1], _detect_class_names={1: "duiyou", 0: "diren"})
        got = wcs.get_tab_settings(cfg, "inference")
        assert got["aim_target_class_ids"] == [1]
        assert got["target_class_names"] == [{"id": 0, "name": "diren"}, {"id": 1, "name": "duiyou"}]

    @pytest.mark.parametrize("names", [None, {}, {0: "only"}, "garbage"])
    def test_a_single_class_or_nameless_model_has_no_list(self, names):
        assert wcs.get_tab_settings(self._cfg(_detect_class_names=names), "inference")["target_class_names"] == []

    def test_write_stores_a_clean_list(self):
        cfg = self._cfg()
        result = wcs.apply_tab_settings(cfg, "inference", {"aim_target_class_ids": [1, 1.0, 0, 1]})
        assert result["ok"] is True and cfg.aim_target_class_ids == [1, 0]
        assert result["applied"]["aim_target_class_ids"] == [1, 0]

    def test_an_empty_list_means_every_class(self):
        cfg = self._cfg(aim_target_class_ids=[1])
        assert wcs.apply_tab_settings(cfg, "inference", {"aim_target_class_ids": []})["ok"] is True
        assert cfg.aim_target_class_ids == []

    @pytest.mark.parametrize("bad", ["1,2", 3, None, [True], ["0"], [1.5], [-1], [10000], [[1]], [float("nan")],
                                      list(range(65))])
    def test_anything_else_is_refused_and_nothing_is_written(self, bad):
        cfg = self._cfg(aim_target_class_ids=[0])
        result = wcs.apply_tab_settings(cfg, "inference", {"aim_target_class_ids": bad})
        assert result == {"ok": False, "reason": "invalid_value", "field": "aim_target_class_ids"}
        assert cfg.aim_target_class_ids == [0]


class TestCrossFieldRules:
    """What the desktop page enforces between fields now holds for every API client."""

    def _aim(self, **kw):
        base = dict(pid_unsafe_mode=False, pid_kp_x=0.2, pid_kp_y=0.2, hud_game="", hud_roi_coords="",
                    fov_shrink_start=0.10, fov_expand_end=0.80, afov_shrink_start=0.10, afov_expand_end=0.80)
        base.update(kw)
        return _config(**base)

    def test_a_p_gain_above_the_cap_is_held_at_the_cap_without_unsafe_mode(self):
        cfg = self._aim()
        res = wcs.apply_tab_settings(cfg, "aim", {"pid_kp_x": 0.9})
        assert res["ok"] and cfg.pid_kp_x == 0.5 and res["applied"]["pid_kp_x"] == 0.5

    def test_with_unsafe_mode_the_full_range_is_allowed(self):
        cfg = self._aim(pid_unsafe_mode=True)
        wcs.apply_tab_settings(cfg, "aim", {"pid_kp_x": 0.9})
        assert cfg.pid_kp_x == 0.9

    def test_unsafe_mode_and_the_gain_can_arrive_in_one_request(self):
        cfg = self._aim()
        wcs.apply_tab_settings(cfg, "aim", {"pid_unsafe_mode": True, "pid_kp_x": 0.9})
        assert cfg.pid_kp_x == 0.9

    def test_leaving_unsafe_mode_brings_both_gains_back_under_the_cap(self):
        cfg = self._aim(pid_unsafe_mode=True, pid_kp_x=0.9, pid_kp_y=0.7)
        wcs.apply_tab_settings(cfg, "aim", {"pid_unsafe_mode": False})
        assert (cfg.pid_kp_x, cfg.pid_kp_y) == (0.5, 0.5)

    def test_picking_a_game_sets_its_hud_region(self, monkeypatch):
        monkeypatch.setattr(wcs, "get_game_profiles", lambda: {"games": {"Apex Legends": "1490,953,1870,1041", "Other": "1,2,3,4"}})
        cfg = self._aim()
        wcs.apply_tab_settings(cfg, "model", {"hud_game": "Other"})
        assert cfg.hud_game == "Other" and cfg.hud_roi_coords == "1,2,3,4"
        wcs.apply_tab_settings(cfg, "model", {"hud_game": "Unknown game"})
        assert cfg.hud_roi_coords == ""                                   # like the desktop page: no coordinates configured

    def test_an_explicit_region_in_the_same_request_wins(self, monkeypatch):
        monkeypatch.setattr(wcs, "get_game_profiles", lambda: {"games": {"Other": "1,2,3,4"}})
        cfg = self._aim()
        wcs.apply_tab_settings(cfg, "model", {"hud_game": "Other", "hud_roi_coords": "9,9,9,9"})
        assert cfg.hud_roi_coords == "9,9,9,9"

    @pytest.mark.parametrize("prefix", ["fov", "afov"])
    def test_full_expansion_stays_five_points_past_shrink_start(self, prefix):
        cfg = self._aim()
        res = wcs.apply_tab_settings(cfg, "inference", {f"{prefix}_expand_end": 5})
        assert res["ok"] and getattr(cfg, f"{prefix}_expand_end") == pytest.approx(0.15)       # 0.10 + 0.05, like validate_config
        assert res["applied"][f"{prefix}_expand_end"] == pytest.approx(15.0)
        wcs.apply_tab_settings(cfg, "inference", {f"{prefix}_shrink_start": 70})
        assert getattr(cfg, f"{prefix}_expand_end") == pytest.approx(0.75)

    def test_the_schema_bounds_never_exceed_what_the_validator_accepts(self):
        """A value the page can offer must survive the next load: every numeric schema bound lies inside the
        validator's range for fields that have a static one (the dynamic couplings are the rules above)."""
        from unittest.mock import patch
        from core.config import Config, validate_config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            probe = Config()
        problems = []
        for tab, fields in wcs._SCHEMA.items():
            for name, spec in fields.items():
                if spec["type"] not in ("int", "float") or spec.get("derived") or "." in name or spec.get("reciprocal"):
                    continue
                attr = spec.get("attr", name)
                if not hasattr(probe, attr):
                    continue
                for edge in ("min", "max"):
                    if spec.get(edge) is None:
                        continue
                    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
                        cfg = Config()
                    setattr(cfg, attr, spec[edge] / spec.get("scale", 1.0))
                    before = getattr(cfg, attr)
                    validate_config(cfg)
                    after = getattr(cfg, attr)
                    if abs(after - before) > 1e-9 * max(1.0, abs(before)):
                        problems.append((tab, name, edge, before, after))
        # known, context-dependent ones: they depend on another field's value, handled by the cross-field rules
        allowed = {"detect_range_size", "tracking_confidence", "fov_expand_end", "afov_expand_end"}
        problems = [p for p in problems if p[1] not in allowed]
        assert not problems, problems
