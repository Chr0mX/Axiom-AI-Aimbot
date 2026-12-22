"""Unit tests for core/app_controller.py.

Covers set_always_aim() and the connect_makcu()/disconnect_makcu() thin
wrappers. The AI-thread lifecycle functions (start_ai_threads/
stop_ai_threads/pause_ai_inference/resume_ai_inference) depend
transitively on win32api/onnxruntime/cv2 (via .ai_loop/.auto_fire/
.session_utils) that aren't installed in this sandbox; they're moved
verbatim from main.py with no behavior change (see the module's own
docstring), so there's nothing new to unit-test there beyond what
importing this module already exercises (see test_module_importable_
without_windows_deps below).
"""

import sys
import threading
import time
import types

import pytest

from core import app_controller


@pytest.fixture(autouse=True)
def _reset_restart_guard(monkeypatch):
    """restart_axiom() is single-flight through a module-level marker; a test that schedules a restart (with
    _exit_process patched, so nothing really exits) must not make the next test's restart look like a duplicate.

    It also makes a stray restart harmless: a scheduled restart that fires after its test has ended would call the
    real os._exit() (killing the whole pytest run mid-way) and spawn ``[sys.executable] + sys.argv`` (a new pytest).
    Every test gets safe defaults; the ones that check the restart override them."""
    monkeypatch.setattr(app_controller, "_exit_process", lambda: None)
    monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: None)
    monkeypatch.setattr(app_controller, "_quit_handler", None)
    monkeypatch.setattr(app_controller, "_GRACEFUL_EXIT_GRACE_S", 0.05)    # a registered handler arms a watchdog timer
    app_controller._restart_due = None
    yield
    app_controller._restart_due = None


class _FakeConfig:
    """Minimal stand-in carrying just the fields these functions touch."""
    always_aim = False
    idle_detect_enabled = True
    makcu_com_port = ""
    makcu_baud_rate = 4_000_000
    model_path = ""
    Running = False
    inference_backend = "auto"


def test_module_importable_without_windows_deps():
    """Importing app_controller must never require win32api/onnxruntime/cv2.

    Those are only needed by the AI-thread lifecycle functions, and only
    once actually *called* — see the module docstring's "Sandbox note".
    This test is really just documentation-as-a-test: the module import at
    the top of this file already either succeeded (passing) or the whole
    file would have failed collection (the exact class of bug CLAUDE.md
    describes for ai_loop.py itself).
    """
    assert hasattr(app_controller, "set_always_aim")
    assert hasattr(app_controller, "start_ai_threads")
    assert hasattr(app_controller, "stop_ai_threads")
    assert hasattr(app_controller, "connect_makcu")
    assert hasattr(app_controller, "disconnect_makcu")
    assert hasattr(app_controller, "resolve_model_path")
    assert hasattr(app_controller, "request_model_change")
    assert hasattr(app_controller, "list_models")


def test_set_always_aim_no_longer_rewrites_the_idle_choice():
    """It used to force idle_detect_enabled off and never restore it, discarding the user's own
    "When Not Aiming" choice. ai_loop already ignores the reduced rate under Always Aim, so the
    saved choice stays exactly as the user left it, in both directions."""
    for idle in (True, False):
        config = _FakeConfig()
        config.idle_detect_enabled = idle
        app_controller.set_always_aim(config, True)
        assert config.always_aim is True and config.idle_detect_enabled is idle
        app_controller.set_always_aim(config, False)
        assert config.always_aim is False and config.idle_detect_enabled is idle


def test_set_always_aim_coerces_truthy_values():
    config = _FakeConfig()
    app_controller.set_always_aim(config, 1)
    assert config.always_aim is True
    assert isinstance(config.always_aim, bool)


def test_set_always_aim_is_reentrant_under_concurrent_calls():
    """Two threads calling set_always_aim concurrently must never interleave.

    Not a proof of correctness under adversarial scheduling (that's what
    _multi_field_lock's design docstring argues from first principles), but
    a smoke test that acquiring/releasing the module-level lock repeatedly
    from multiple threads doesn't deadlock or raise.
    """
    config = _FakeConfig()
    errors = []

    def worker(enabled):
        try:
            for _ in range(200):
                app_controller.set_always_aim(config, enabled)
        except Exception as exc:  # pragma: no cover - failure path only
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i % 2 == 0,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)

    assert not errors
    assert not any(th.is_alive() for th in threads)
    # Whichever call landed last, the saved idle choice is untouched.
    assert config.idle_detect_enabled is True


class TestConnectMakcu:
    """connect_makcu()'s own decide logic — the guard clause and the
    ImportError fallback are both genuinely exercisable here with no
    mocking; the true delegate-to-win_utils happy path needs sys.modules
    faked (see _fake_makcu_module below), since the real win_utils package
    transitively imports win32api, unavailable in this sandbox.
    """

    def test_empty_port_means_auto_detect_and_needs_win_utils(self):
        """An empty COM port is no longer refused up front: it asks win_utils to probe the physical MAKCU and the
        MAKCU Toolkit's virtual COM ports. Here win_utils is genuinely unimportable (no win32api), so the deferred
        import fails and the call returns False instead of raising."""
        config = _FakeConfig()
        config.makcu_com_port = ""
        assert app_controller.connect_makcu(config) is False

    def test_empty_port_auto_connects_and_remembers_the_port_that_answered(self, monkeypatch):
        calls = []
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.connect_makcu_auto = lambda preferred="": calls.append(preferred) or True
        fake_submodule.connect_makcu = lambda *a: pytest.fail("an empty port must not use the fixed-port connect")
        fake_submodule.makcu_connection_info = lambda: {"transport": "serial", "port": "COM12", "kind": "virtual"}
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        config.makcu_com_port = ""
        assert app_controller.connect_makcu(config) is True
        assert calls == [""] and config.makcu_com_port == "COM12"

    def test_empty_port_auto_failure_leaves_the_port_alone(self, monkeypatch):
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.connect_makcu_auto = lambda preferred="": False
        fake_submodule.makcu_last_error = lambda: "COM5 is already open in another program."
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        config.makcu_com_port = ""
        assert app_controller.connect_makcu(config) is False
        assert config.makcu_com_port == ""
        assert "already open" in app_controller.makcu_connect_error()

    def test_missing_win_utils_returns_false(self):
        """Real sandbox condition, not a simulated one: win_utils.makcu_mouse
        is genuinely unimportable here (missing win32api), so this exercises
        the try/except ImportError fallback for real.
        """
        config = _FakeConfig()
        config.makcu_com_port = "COM5"
        assert app_controller.connect_makcu(config) is False

    def test_delegates_to_win_utils_makcu_mouse_when_available(self, monkeypatch):
        """Fakes win_utils/win_utils.makcu_mouse in sys.modules so the
        deferred `from win_utils.makcu_mouse import connect_makcu` resolves
        against the fake without ever executing the real win_utils/
        __init__.py (which is what actually pulls in win32api) — this is
        the technique any app_controller function with a deferred heavy
        import needs for a real happy-path test in this sandbox.
        """
        calls = []

        def _fake_connect(com_port, baud_rate):
            calls.append((com_port, baud_rate))
            return True

        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.connect_makcu = _fake_connect
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        config.makcu_com_port = "COM7"
        config.makcu_baud_rate = 115200

        assert app_controller.connect_makcu(config) is True
        assert calls == [("COM7", 115200)]

    def test_propagates_a_false_result_from_win_utils(self, monkeypatch):
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.connect_makcu = lambda com_port, baud_rate: False
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        config.makcu_com_port = "COM7"

        assert app_controller.connect_makcu(config) is False

    def test_default_baud_used_when_config_field_is_falsy(self, monkeypatch):
        """getattr(..., 4_000_000) only supplies a default when the attribute
        is missing — an explicit 0/None/"" on Config must fall back too.
        """
        calls = []
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.connect_makcu = lambda com_port, baud_rate: calls.append(baud_rate) or True
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        config.makcu_com_port = "COM7"
        config.makcu_baud_rate = 0

        app_controller.connect_makcu(config)
        assert calls == [4_000_000]

    def test_udp_empty_host_returns_false(self):
        config = _FakeConfig()
        config.makcu_connection = "udp"
        config.makcu_udp_host = "  "
        assert app_controller.connect_makcu(config) is False

    def test_udp_delegates_to_connect_makcu_udp(self, monkeypatch):
        calls = []
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.connect_makcu_udp = lambda host, port: calls.append((host, port)) or True
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        config.makcu_connection = "udp"
        config.makcu_udp_host = "192.168.1.50"
        config.makcu_udp_port = 9000
        assert app_controller.connect_makcu(config) is True
        assert calls == [("192.168.1.50", 9000)]

    def test_udp_bad_port_falls_back_to_8080(self, monkeypatch):
        calls = []
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.connect_makcu_udp = lambda host, port: calls.append(port) or True
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        config.makcu_connection = "udp"
        config.makcu_udp_host = "10.0.0.2"
        config.makcu_udp_port = "nope"
        app_controller.connect_makcu(config)
        assert calls == [8080]


class TestDisconnectMakcu:
    def test_missing_win_utils_does_not_raise(self):
        """Same real-sandbox-condition test as connect_makcu's fallback —
        disconnect_makcu() must degrade to a no-op, never propagate.
        """
        config = _FakeConfig()
        assert app_controller.disconnect_makcu(config) is None

    def test_delegates_to_win_utils_makcu_mouse_when_available(self, monkeypatch):
        calls = []
        fake_pkg = types.ModuleType("win_utils")
        fake_submodule = types.ModuleType("win_utils.makcu_mouse")
        fake_submodule.disconnect_makcu = lambda: calls.append(True)
        monkeypatch.setitem(sys.modules, "win_utils", fake_pkg)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", fake_submodule)

        config = _FakeConfig()
        app_controller.disconnect_makcu(config)
        assert calls == [True]


class TestMakcuUserDisconnectedFlag:
    """Disconnect must stop the GUI's MAKCU auto-connect/background retry
    (runtime flag on Config); any manual connect re-enables it."""

    def test_disconnect_sets_flag(self):
        config = _FakeConfig()
        app_controller.disconnect_makcu(config)
        assert config.makcu_user_disconnected is True

    def test_connect_clears_flag(self):
        config = _FakeConfig()
        config.makcu_user_disconnected = True
        config.makcu_com_port = ""
        app_controller.connect_makcu(config)
        assert config.makcu_user_disconnected is False

class TestResolveModelPath:
    """resolve_model_path() is pure os.path logic — no onnxruntime/win32api
    import at all — so every branch is genuinely testable here with no
    faking, unlike the rest of start_ai_threads().
    """

    def test_empty_path(self):
        assert app_controller.resolve_model_path("") == (None, "no_model_path")

    def test_wrong_extension(self):
        assert app_controller.resolve_model_path("model.txt") == (None, "invalid_model_path")

    def test_nonexistent_absolute_path(self, tmp_path):
        missing = str(tmp_path / "does_not_exist.onnx")
        assert app_controller.resolve_model_path(missing) == (None, "not_found")

    def test_existing_absolute_path(self, tmp_path):
        model_file = tmp_path / "real.onnx"
        model_file.write_bytes(b"")
        resolved, reason = app_controller.resolve_model_path(str(model_file))
        assert reason is None
        assert resolved == str(model_file)

    def test_existing_relative_path_resolved_against_project_root(self, tmp_path, monkeypatch):
        (tmp_path / "Model").mkdir()
        model_file = tmp_path / "Model" / "real.onnx"
        model_file.write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

        resolved, reason = app_controller.resolve_model_path("Model/real.onnx")
        assert reason is None
        assert resolved == str(model_file)

    def test_nonexistent_relative_path(self, tmp_path, monkeypatch):
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        assert app_controller.resolve_model_path("Model/missing.onnx") == (None, "not_found")


class TestListModels:
    """list_models() is pure os.path/glob logic — no onnxruntime/win32api
    import, no dependency on model_page.py — so every branch is genuinely
    testable here with no faking, same as TestResolveModelPath above.
    """

    def test_no_model_dir_returns_empty_list(self, tmp_path, monkeypatch):
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        assert app_controller.list_models() == []

    def test_empty_model_dir_returns_empty_list(self, tmp_path, monkeypatch):
        (tmp_path / "Model").mkdir()
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        assert app_controller.list_models() == []

    def test_returns_sorted_onnx_basenames(self, tmp_path, monkeypatch):
        model_dir = tmp_path / "Model"
        model_dir.mkdir()
        (model_dir / "zeta.onnx").write_bytes(b"")
        (model_dir / "alpha.onnx").write_bytes(b"")
        (model_dir / "mid.onnx").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

        assert app_controller.list_models() == ["alpha.onnx", "mid.onnx", "zeta.onnx"]

    def test_ignores_non_onnx_files(self, tmp_path, monkeypatch):
        model_dir = tmp_path / "Model"
        model_dir.mkdir()
        (model_dir / "real.onnx").write_bytes(b"")
        (model_dir / "notes.txt").write_bytes(b"")
        (model_dir / "real.engine").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

        assert app_controller.list_models() == ["real.onnx"]


class TestGetModelCacheStatus:
    """get_model_cache_status() mirrors model_page.py's own
    _computeEngineCacheStatus()/_isTensorRtActive() — same fake-core.session_utils-
    in-sys.modules technique as TestRequestModelChange below (find_trt_engine_cache/
    effective_first_provider live in session_utils.py, which imports onnxruntime
    at module top level and so can't be imported for real in this sandbox).
    """

    def _fake_session_utils(self, monkeypatch, cached_names=(), trt_active=True, raise_on_provider=False):
        fake_module = types.ModuleType("core.session_utils")

        def _fake_find_trt_engine_cache(name, cache_dir=None, fp16=None):
            return f"trt_cache/{name}.engine" if name in cached_names else None

        def _fake_effective_first_provider(cfg):
            if raise_on_provider:
                raise RuntimeError("boom")
            return "TensorrtExecutionProvider" if trt_active else "CPUExecutionProvider"

        fake_module.find_trt_engine_cache = _fake_find_trt_engine_cache
        fake_module.effective_first_provider = _fake_effective_first_provider
        monkeypatch.setitem(sys.modules, "core.session_utils", fake_module)

    def _model_dir(self, tmp_path, monkeypatch, names):
        model_dir = tmp_path / "Model"
        model_dir.mkdir()
        for name in names:
            (model_dir / name).write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

    def test_reports_cached_and_uncached_models(self, tmp_path, monkeypatch):
        self._model_dir(tmp_path, monkeypatch, ["cached.onnx", "uncached.onnx"])
        self._fake_session_utils(monkeypatch, cached_names={"cached.onnx"}, trt_active=True)

        result = app_controller.get_model_cache_status(_FakeConfig())

        cached = {"cached.onnx": True, "uncached.onnx": False}
        assert result == {
            "cached": cached,
            "cached_fp16": cached,
            "cached_fp32": cached,
            "trt_active": True,
        }

    def test_trt_active_false_when_backend_isnt_tensorrt(self, tmp_path, monkeypatch):
        self._model_dir(tmp_path, monkeypatch, ["a.onnx"])
        self._fake_session_utils(monkeypatch, cached_names=set(), trt_active=False)

        result = app_controller.get_model_cache_status(_FakeConfig())

        assert result["trt_active"] is False

    def test_no_models_returns_empty_cached_dict(self, tmp_path, monkeypatch):
        self._model_dir(tmp_path, monkeypatch, [])
        self._fake_session_utils(monkeypatch, trt_active=True)

        result = app_controller.get_model_cache_status(_FakeConfig())

        assert result == {
            "cached": {},
            "cached_fp16": {},
            "cached_fp32": {},
            "trt_active": True,
        }

    def test_provider_lookup_failure_falls_back_to_false(self, tmp_path, monkeypatch):
        """effective_first_provider() raising (e.g. a malformed config) must
        never propagate — trt_active just reads as False, same as the Qt
        page's own _isTensorRtActive() try/except."""
        self._model_dir(tmp_path, monkeypatch, ["a.onnx"])
        self._fake_session_utils(monkeypatch, raise_on_provider=True)

        result = app_controller.get_model_cache_status(_FakeConfig())

        assert result["trt_active"] is False


class TestRequestModelChange:
    """request_model_change()'s refusal branches (not_found/invalid_model_path/
    invalid_backend/needs_restart) are reachable with zero faking — they
    return before the deferred `from .session_utils import needs_trt_build`.
    The needs_conversion/success branches fake core.session_utils in
    sys.modules, the same technique already established for
    win_utils.makcu_mouse: `from .session_utils import needs_trt_build`
    inside core/app_controller.py resolves against sys.modules
    ["core.session_utils"] without ever importing the real module (which
    needs onnxruntime, unavailable in this sandbox).
    """

    @pytest.fixture(autouse=True)
    def _model_root(self, tmp_path, monkeypatch):
        """A model path from a web request must lie inside <root>/Model: point the root at this test's folder."""
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

    def _model_file(self, tmp_path):
        (tmp_path / "Model").mkdir(exist_ok=True)
        model_file = tmp_path / "Model" / "real.onnx"
        model_file.write_bytes(b"")
        return str(model_file)

    def _fake_session_utils(self, monkeypatch, needs_build):
        calls = []
        fake_module = types.ModuleType("core.session_utils")

        def _fake_needs_trt_build(cfg, model_path):
            calls.append(cfg.inference_backend)
            return needs_build

        fake_module.needs_trt_build = _fake_needs_trt_build
        monkeypatch.setitem(sys.modules, "core.session_utils", fake_module)
        return calls

    def test_refuses_missing_file(self):
        config = _FakeConfig()
        result = app_controller.request_model_change(config, "Model/does_not_exist.onnx")
        assert result == {"ok": False, "reason": "not_found"}
        assert config.model_path == ""

    @pytest.mark.parametrize("bad", [
        "does/not/exist.onnx",                      # relative, but not under Model/
        "Model/../secret.onnx",                     # a dot-dot out of Model/
        "C:/Windows/evil.onnx",
        "/etc/evil.onnx",
        "\\\\attacker\\share\\m.onnx",       # a network path: Windows would send credentials to that host
    ])
    def test_refuses_a_path_outside_the_model_folder(self, bad, tmp_path):
        outside = tmp_path / "secret.onnx"
        outside.write_bytes(b"")
        config = _FakeConfig()
        config.model_path = "unchanged"
        assert app_controller.request_model_change(config, bad) == {"ok": False, "reason": "outside_model_folder"}
        assert app_controller.request_model_change(config, str(outside)) == {"ok": False, "reason": "outside_model_folder"}
        assert config.model_path == "unchanged"

    def test_refuses_bad_extension(self, tmp_path):
        bad_file = tmp_path / "real.txt"
        bad_file.write_bytes(b"")
        config = _FakeConfig()
        result = app_controller.request_model_change(config, str(bad_file))
        assert result == {"ok": False, "reason": "invalid_model_path"}

    def test_refuses_invalid_backend(self, tmp_path):
        config = _FakeConfig()
        result = app_controller.request_model_change(
            config, self._model_file(tmp_path), inference_backend="rocm")
        assert result == {"ok": False, "reason": "invalid_backend"}
        assert config.model_path == ""

    def test_refuses_crossing_into_directml(self, tmp_path):
        config = _FakeConfig()
        config.inference_backend = "cuda"
        result = app_controller.request_model_change(
            config, self._model_file(tmp_path), inference_backend="directml")
        assert result == {"ok": False, "reason": "needs_restart"}
        assert config.inference_backend == "cuda"  # untouched
        assert config.model_path == ""

    def test_refuses_crossing_out_of_directml(self, tmp_path):
        config = _FakeConfig()
        config.inference_backend = "directml"
        result = app_controller.request_model_change(
            config, self._model_file(tmp_path), inference_backend="cuda")
        assert result == {"ok": False, "reason": "needs_restart"}
        assert config.inference_backend == "directml"  # untouched

    def test_allows_staying_on_directml(self, tmp_path, monkeypatch):
        """Same backend on both sides — not a crossing — must fall through
        to the (faked) needs_trt_build check instead of refusing just
        because DirectML is involved at all.
        """
        self._fake_session_utils(monkeypatch, needs_build=False)
        config = _FakeConfig()
        config.inference_backend = "directml"
        result = app_controller.request_model_change(
            config, self._model_file(tmp_path), inference_backend="directml")
        assert result["ok"] is True
        assert config.inference_backend == "directml"

    def test_refuses_when_trt_build_needed(self, tmp_path, monkeypatch):
        self._fake_session_utils(monkeypatch, needs_build=True)
        config = _FakeConfig()
        model_file = self._model_file(tmp_path)
        result = app_controller.request_model_change(config, model_file, inference_backend="tensorrt")
        assert result == {"ok": False, "reason": "needs_conversion"}
        assert config.model_path == ""
        assert config.inference_backend == "auto"  # untouched

    def test_applies_both_fields_on_success(self, tmp_path, monkeypatch):
        self._fake_session_utils(monkeypatch, needs_build=False)
        config = _FakeConfig()
        config.Running = True
        model_file = self._model_file(tmp_path)

        result = app_controller.request_model_change(config, model_file, inference_backend="cpu")

        assert result["ok"] is True
        assert result["model_path"] == model_file
        assert result["inference_backend"] == "cpu"
        assert result["applied_live"] is True
        assert config.model_path == model_file
        assert config.inference_backend == "cpu"

    def test_applied_live_false_when_not_running(self, tmp_path, monkeypatch):
        self._fake_session_utils(monkeypatch, needs_build=False)
        config = _FakeConfig()
        config.Running = False
        result = app_controller.request_model_change(config, self._model_file(tmp_path))
        assert result["applied_live"] is False

    def test_defaults_to_current_backend_when_none_requested(self, tmp_path, monkeypatch):
        calls = self._fake_session_utils(monkeypatch, needs_build=False)
        config = _FakeConfig()
        config.inference_backend = "cuda"
        app_controller.request_model_change(config, self._model_file(tmp_path))
        assert config.inference_backend == "cuda"
        assert calls == ["cuda"]

    def test_needs_trt_build_is_evaluated_against_requested_backend_not_current(self, tmp_path, monkeypatch):
        """The deepcopy passed to needs_trt_build must reflect the
        *requested* backend, not whatever config.inference_backend
        currently is — otherwise a model+backend switch in one call would
        evaluate the TRT-build question against the wrong provider.
        """
        calls = self._fake_session_utils(monkeypatch, needs_build=False)
        config = _FakeConfig()
        config.inference_backend = "cpu"
        app_controller.request_model_change(
            config, self._model_file(tmp_path), inference_backend="tensorrt")
        # The fake saw "tensorrt" (the requested backend), not "cpu" (what
        # config.inference_backend was at call time) — proving the check
        # ran against the deepcopy's simulated value.
        assert calls == ["tensorrt"]
        # Only written to the real config afterward, since needs_build=False.
        assert config.inference_backend == "tensorrt"


class _FakeEspServer:
    """Stand-in for core.esp_server with the same running-state semantics
    the real module has (module-level state toggled by start()/stop()) —
    faked via sys.modules so set_web_esp_enabled()/
    restart_web_esp_if_running() never bind a real socket/thread in this
    unit test, same "fake the deferred import" technique as win_utils.
    makcu_mouse above.
    """

    def __init__(self):
        self.running = False
        self.start_calls = []
        self.stop_calls = 0

    def start(self, config):
        self.running = True
        self.start_calls.append(config)
        return True

    def stop(self):
        self.running = False
        self.stop_calls += 1

    def is_running(self):
        return self.running


def _install_fake_esp_server(monkeypatch):
    """Fakes core.esp_server for the deferred `from core import esp_server`
    in set_web_esp_enabled()/restart_web_esp_if_running().

    Patching sys.modules["core.esp_server"] alone isn't sufficient once
    something elsewhere in a full-suite run has done a REAL `from core
    import esp_server` (test_esp_server.py does, at module level): that
    binds a real `esp_server` attribute directly on the `core` package
    object, and `from core import esp_server` resolves via a plain
    getattr(core, "esp_server") first — succeeding against that cached
    real attribute — before it would ever fall back to consulting
    sys.modules. So the package attribute has to be patched too, same
    two-level fix as vk_codes/get_serial_ports' "module unavailable" tests
    (see web_control_settings.py's TestListVkOptions/TestGetSerialPorts).
    """
    fake = _FakeEspServer()
    fake_module = types.ModuleType("core.esp_server")
    fake_module.start = fake.start
    fake_module.stop = fake.stop
    fake_module.is_running = fake.is_running
    monkeypatch.setitem(sys.modules, "core.esp_server", fake_module)
    import core
    monkeypatch.setattr(core, "esp_server", fake_module, raising=False)
    return fake


class TestSetWebEspEnabled:
    def test_enabling_writes_config_and_starts_server(self, monkeypatch):
        fake = _install_fake_esp_server(monkeypatch)
        config = _FakeConfig()
        config.web_esp_enabled = False
        result = app_controller.set_web_esp_enabled(config, True)
        assert result is True
        assert config.web_esp_enabled is True
        assert fake.start_calls == [config]
        assert fake.stop_calls == 0

    def test_disabling_writes_config_and_stops_server(self, monkeypatch):
        fake = _install_fake_esp_server(monkeypatch)
        fake.running = True
        config = _FakeConfig()
        config.web_esp_enabled = True
        result = app_controller.set_web_esp_enabled(config, False)
        assert result is False
        assert config.web_esp_enabled is False
        assert fake.stop_calls == 1
        assert fake.start_calls == []

    def test_enabled_flag_coerced_to_real_bool(self, monkeypatch):
        """A truthy non-bool (e.g. from a loosely-deserialized JSON body)
        must still be stored as an actual bool on config, not the raw
        truthy value — mirrors set_always_aim()'s own bool() coercion."""
        _install_fake_esp_server(monkeypatch)
        config = _FakeConfig()
        app_controller.set_web_esp_enabled(config, 1)
        assert config.web_esp_enabled is True

    def test_a_server_that_did_not_come_up_turns_the_flag_back_off(self, monkeypatch):
        """Port taken: leaving web_esp_enabled on would show "on" over nothing and retry (and fail) at every launch."""
        _install_fake_esp_server(monkeypatch)
        sys.modules["core.esp_server"].start = lambda config: False        # nothing starts, is_running() stays False
        config = _FakeConfig()
        assert app_controller.set_web_esp_enabled(config, True) is False
        assert config.web_esp_enabled is False

    def test_last_error_comes_from_the_server_and_is_safe_without_one(self, monkeypatch):
        _install_fake_esp_server(monkeypatch)
        assert app_controller.web_esp_last_error() == ""                  # the fake has no last_error()
        sys.modules["core.esp_server"].last_error = lambda: "Port 8080 is already in use"
        assert app_controller.web_esp_last_error() == "Port 8080 is already in use"


class TestRestartWebEspIfRunning:
    def test_noop_when_not_running(self, monkeypatch):
        fake = _install_fake_esp_server(monkeypatch)
        fake.running = False
        config = _FakeConfig()
        result = app_controller.restart_web_esp_if_running(config)
        assert result is False
        assert fake.stop_calls == 0
        assert fake.start_calls == []

    def test_restarts_when_running(self, monkeypatch):
        fake = _install_fake_esp_server(monkeypatch)
        fake.running = True
        config = _FakeConfig()
        result = app_controller.restart_web_esp_if_running(config)
        assert result is True
        assert fake.stop_calls == 1
        assert fake.start_calls == [config]

    def test_a_restart_that_cannot_rebind_turns_the_flag_off(self, monkeypatch):
        fake = _install_fake_esp_server(monkeypatch)
        fake.running = True
        sys.modules["core.esp_server"].start = lambda config: False        # the new port is taken
        config = _FakeConfig()
        config.web_esp_enabled = True
        assert app_controller.restart_web_esp_if_running(config) is False
        assert config.web_esp_enabled is False


class _FakePopen:
    """Stand-in for subprocess.Popen — records the exact cmd it was built
    with and hands back a canned stdout/returncode, so
    _run_conversion_worker()'s subprocess plumbing is exercised without
    ever spawning a real convert_to_engine.py process."""

    def __init__(self, cmd, lines=(), returncode=0, **kwargs):
        self.cmd = cmd
        self.stdout = iter(lines)
        self.returncode = returncode

    def wait(self):
        pass


@pytest.fixture
def _reset_convert_state():
    """_convert_state is module-level shared mutable state — snapshot and
    restore it so tests can freely mutate/inspect it without leaking into
    each other or into a real (non-test) caller within the same process."""
    original = dict(app_controller._convert_state)
    yield
    app_controller._convert_state.clear()
    app_controller._convert_state.update(original)


class TestStartConversion:
    @pytest.fixture(autouse=True)
    def _model_root(self, tmp_path, monkeypatch):
        """A web request may only name a model inside <root>/Model: point the root at this test's folder."""
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

    def _model_file(self, tmp_path, under_model_dir=True):
        if under_model_dir:
            model_dir = tmp_path / "Model"
            model_dir.mkdir(exist_ok=True)
            model_file = model_dir / "real.onnx"
        else:
            model_file = tmp_path / "real.onnx"
        model_file.write_bytes(b"")
        return str(model_file)

    def test_refuses_missing_model_path(self, _reset_convert_state):
        config = _FakeConfig()
        result = app_controller.start_conversion(config, "Model/does_not_exist.onnx")
        assert result == {"ok": False, "reason": "not_found"}
        assert app_controller._convert_state["running"] is False

    def test_a_web_request_cannot_name_a_model_outside_the_model_folder(self, tmp_path, _reset_convert_state):
        outside = self._model_file(tmp_path, under_model_dir=False)
        result = app_controller.start_conversion(_FakeConfig(), outside)
        assert result == {"ok": False, "reason": "outside_model_folder"}
        assert app_controller._convert_state["running"] is False

    def test_the_convert_page_may_pick_any_onnx_file(self, tmp_path, monkeypatch, _reset_convert_state):
        outside = self._model_file(tmp_path, under_model_dir=False)
        monkeypatch.setattr(app_controller.threading, "Thread", lambda *a, **k: types.SimpleNamespace(start=lambda: None))
        assert app_controller.start_conversion(_FakeConfig(), outside, source="local") == {"ok": True}

    def test_refuses_when_already_running(self, tmp_path, _reset_convert_state):
        app_controller._convert_state["running"] = True
        config = _FakeConfig()
        result = app_controller.start_conversion(config, self._model_file(tmp_path))
        assert result == {"ok": False, "reason": "already_running"}

    def test_starts_background_worker_and_pauses_inference(self, tmp_path, monkeypatch, _reset_convert_state):
        model_file = self._model_file(tmp_path)
        calls = []
        started = threading.Event()

        def _fake_worker(config, onnx_path, cache_dir, fp16, workspace_mb):
            calls.append((onnx_path, fp16, workspace_mb))
            started.set()

        monkeypatch.setattr(app_controller, "_run_conversion_worker", _fake_worker)
        config = _FakeConfig()
        result = app_controller.start_conversion(config, model_file, fp16=False, workspace_mb=4096)

        assert result == {"ok": True}
        assert config.inference_paused is True
        assert started.wait(timeout=2), "background worker never ran"
        assert calls == [(model_file, False, 4096)]

    def test_bad_workspace_value_falls_back_to_2048(self, tmp_path, monkeypatch, _reset_convert_state):
        model_file = self._model_file(tmp_path)
        calls = []
        started = threading.Event()

        def _fake_worker(config, onnx_path, cache_dir, fp16, workspace_mb):
            calls.append(workspace_mb)
            started.set()

        monkeypatch.setattr(app_controller, "_run_conversion_worker", _fake_worker)
        config = _FakeConfig()
        app_controller.start_conversion(config, model_file, workspace_mb=9999)
        assert started.wait(timeout=2)
        assert calls == [2048]

    def test_two_simultaneous_requests_start_exactly_one_build(self, tmp_path, monkeypatch, _reset_convert_state):
        """Both requests pass the cheap "is one running?" check before either claims the slot (forced here by
        making them meet inside the path validation). In production this was a coin flip: 202 of 300 simultaneous
        pairs started two TensorRT builds and both callers were told ok."""
        model_file = self._model_file(tmp_path)
        meet = threading.Barrier(2, timeout=5)
        real_resolve = app_controller.resolve_model_path

        def _both_past_the_first_check(path, **kwargs):
            meet.wait()
            return real_resolve(path, **kwargs)

        started = []
        release = threading.Event()

        def _fake_worker(config, onnx_path, cache_dir, fp16, workspace_mb):
            started.append(onnx_path)
            release.wait(timeout=5)

        monkeypatch.setattr(app_controller, "resolve_model_path", _both_past_the_first_check)
        monkeypatch.setattr(app_controller, "_run_conversion_worker", _fake_worker)

        results = []

        def _request():
            results.append(app_controller.start_conversion(_FakeConfig(), model_file))

        threads = [threading.Thread(target=_request) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        release.set()

        assert sorted(r["ok"] for r in results) == [False, True]
        assert {"ok": False, "reason": "already_running"} in results
        assert len(started) == 1

    def test_a_build_thread_that_cannot_start_releases_the_claim(self, tmp_path, monkeypatch, _reset_convert_state):
        model_file = self._model_file(tmp_path)

        class _NoThread:
            def __init__(self, *a, **k):
                pass

            def start(self):
                raise RuntimeError("can't start new thread")

        monkeypatch.setattr(app_controller.threading, "Thread", _NoThread)
        config = _FakeConfig()
        with pytest.raises(RuntimeError):
            app_controller.start_conversion(config, model_file)

        assert app_controller._convert_state["running"] is False
        assert config.inference_paused is False


class TestRunConversionWorker:
    """_run_conversion_worker() itself — called directly (not through the
    background thread start_conversion() spawns) so success/failure/
    exception outcomes are deterministic instead of racing a real thread.
    """

    def test_success_updates_config_and_state(self, tmp_path, monkeypatch, _reset_convert_state):
        model_dir = tmp_path / "Model"
        model_dir.mkdir()
        onnx_path = str(model_dir / "real.onnx")
        (model_dir / "real.onnx").write_bytes(b"")
        cache_dir = str(tmp_path / "trt_cache")

        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        monkeypatch.setattr(
            app_controller.subprocess, "Popen",
            lambda cmd, **k: _FakePopen(cmd, lines=["line1", "line2"], returncode=0),
        )
        saved = []
        fake_config_module = types.ModuleType("core.config")
        fake_config_module.save_config = lambda cfg: saved.append(cfg) or True
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        config = _FakeConfig()
        config.model_path = ""
        app_controller._run_conversion_worker(config, onnx_path, cache_dir, True, 2048)

        assert config.inference_paused is False
        assert config.trt_fp16_enabled is True
        # Re-derived as "Model/real.onnx" (portable relative form), not the
        # absolute tmp_path — mirrors convert_page.py's own storage format.
        # Always forward-slash portable form (spaces/Windows paths safe).
        assert config.model_path.replace("\\", "/") == "Model/real.onnx"
        assert saved == [config]
        assert app_controller._convert_state["running"] is False
        assert app_controller._convert_state["done"] is True
        assert app_controller._convert_state["success"] is True
        assert app_controller._convert_state["message"] == cache_dir
        assert app_controller._convert_state["log"] == ["line1", "line2"]

    def test_nonzero_returncode_is_a_failure_not_an_exception(self, tmp_path, monkeypatch, _reset_convert_state):
        onnx_path = str(tmp_path / "real.onnx")
        (tmp_path / "real.onnx").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        monkeypatch.setattr(
            app_controller.subprocess, "Popen",
            lambda cmd, **k: _FakePopen(cmd, lines=["boom"], returncode=1),
        )
        config = _FakeConfig()
        config.model_path = "unchanged"
        app_controller._run_conversion_worker(config, onnx_path, str(tmp_path / "trt_cache"), True, 2048)

        assert app_controller._convert_state["success"] is False
        assert "code 1" in app_controller._convert_state["message"]
        assert config.inference_paused is False
        # A failed build must never touch model_path/trt_fp16_enabled —
        # the app keeps running whatever it was running before.
        assert config.model_path == "unchanged"

    def test_popen_exception_is_caught_and_reported(self, tmp_path, monkeypatch, _reset_convert_state):
        onnx_path = str(tmp_path / "real.onnx")
        (tmp_path / "real.onnx").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

        def _raise(cmd, **k):
            raise OSError("no such file or directory")

        monkeypatch.setattr(app_controller.subprocess, "Popen", _raise)
        config = _FakeConfig()
        app_controller._run_conversion_worker(config, onnx_path, str(tmp_path / "trt_cache"), True, 2048)

        assert app_controller._convert_state["success"] is False
        assert "OSError" in app_controller._convert_state["message"]
        assert config.inference_paused is False

    def test_fp16_false_adds_no_fp16_flag(self, tmp_path, monkeypatch, _reset_convert_state):
        onnx_path = str(tmp_path / "real.onnx")
        (tmp_path / "real.onnx").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        captured = {}

        def _fake_popen(cmd, **k):
            captured["cmd"] = cmd
            return _FakePopen(cmd, lines=[], returncode=0)

        monkeypatch.setattr(app_controller.subprocess, "Popen", _fake_popen)
        config = _FakeConfig()
        app_controller._run_conversion_worker(config, onnx_path, str(tmp_path / "trt_cache"), False, 2048)

        assert "--no-fp16" in captured["cmd"]
        assert config.trt_fp16_enabled is False

    def test_save_config_failure_does_not_propagate(self, tmp_path, monkeypatch, _reset_convert_state):
        """save_config() is wrapped in its own try/except in the worker —
        a failure to persist must never turn a successful build into a
        reported failure."""
        model_dir = tmp_path / "Model"
        model_dir.mkdir()
        onnx_path = str(model_dir / "real.onnx")
        (model_dir / "real.onnx").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        monkeypatch.setattr(
            app_controller.subprocess, "Popen",
            lambda cmd, **k: _FakePopen(cmd, lines=[], returncode=0),
        )
        fake_config_module = types.ModuleType("core.config")

        def _raise_save(cfg):
            raise OSError("disk full")

        fake_config_module.save_config = _raise_save
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        config = _FakeConfig()
        app_controller._run_conversion_worker(config, onnx_path, str(tmp_path / "trt_cache"), True, 2048)

        assert app_controller._convert_state["success"] is True

    @pytest.mark.parametrize("save_result", [False, OSError("disk full")])
    def test_a_failed_save_after_a_good_build_is_logged(self, tmp_path, monkeypatch, _reset_convert_state,
                                                        caplog, save_result):
        """save_config() returns False (it swallows I/O errors itself) or raises — either way the user
        selected a model that may not survive a restart, and the log used to say nothing."""
        import logging
        model_dir = tmp_path / "Model"
        model_dir.mkdir()
        onnx_path = str(model_dir / "real.onnx")
        (model_dir / "real.onnx").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        monkeypatch.setattr(
            app_controller.subprocess, "Popen",
            lambda cmd, **k: _FakePopen(cmd, lines=[], returncode=0),
        )
        fake_config_module = types.ModuleType("core.config")

        def _save(cfg):
            if isinstance(save_result, Exception):
                raise save_result
            return save_result

        fake_config_module.save_config = _save
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        with caplog.at_level(logging.WARNING):
            app_controller._run_conversion_worker(
                _FakeConfig(), onnx_path, str(tmp_path / "trt_cache"), True, 2048)

        assert app_controller._convert_state["success"] is True
        assert "config.json" in caplog.text


class TestGetConversionStatus:
    def test_reports_current_state(self, _reset_convert_state):
        app_controller._convert_state.update(
            running=True, log=["a", "b", "c"], done=False, success=None,
            message="", model_path="/x/real.onnx",
        )
        result = app_controller.get_conversion_status(since=0)
        assert result["running"] is True
        assert result["log_lines"] == ["a", "b", "c"]
        assert result["next_since"] == 3

    def test_since_cursor_returns_only_new_lines(self, _reset_convert_state):
        app_controller._convert_state.update(log=["a", "b", "c", "d"])
        result = app_controller.get_conversion_status(since=2)
        assert result["log_lines"] == ["c", "d"]
        assert result["next_since"] == 4

    def test_since_beyond_log_length_returns_empty(self, _reset_convert_state):
        app_controller._convert_state.update(log=["a"])
        result = app_controller.get_conversion_status(since=999)
        assert result["log_lines"] == []
        assert result["next_since"] == 1

    def test_negative_since_clamped_to_zero(self, _reset_convert_state):
        app_controller._convert_state.update(log=["a", "b"])
        result = app_controller.get_conversion_status(since=-5)
        assert result["log_lines"] == ["a", "b"]


class TestRestartAxiom:
    """restart_axiom() — the same subprocess.Popen([sys.executable] +
    sys.argv) + hard-exit mechanism model_page.py's own _restartApp() uses,
    just delayed on a background thread so the {"ok": True} response can
    reach the caller first. _exit_process is monkeypatched rather than
    os._exit itself (which would actually kill this test process) —
    see its own docstring for why it's split out as its own function.
    """

    def test_returns_immediately_with_restarting_in(self, monkeypatch):
        # Waits for the background thread to finish before returning (even
        # though this test only asserts the synchronous return value) —
        # otherwise it outlives this test function and can race a *later*
        # test's own sys.modules["core.config"] fake, calling that test's
        # save_config() with this test's config object instead of its own
        # (a real, reproduced flake this exact fix resolves).
        exited = threading.Event()
        monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: None)
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())
        config = _FakeConfig()
        result = app_controller.restart_axiom(config, delay_seconds=0.01)
        assert result == {"ok": True, "restarting_in": 0.01}
        assert exited.wait(timeout=2)

    def test_background_thread_saves_config_then_spawns_and_exits(self, monkeypatch):
        popen_calls = []
        saved = []
        exited = threading.Event()

        monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: popen_calls.append(cmd))
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())

        fake_config_module = types.ModuleType("core.config")
        fake_config_module.save_config = lambda cfg: saved.append(cfg) or True
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        config = _FakeConfig()
        app_controller.restart_axiom(config, delay_seconds=0.01)

        assert exited.wait(timeout=2), "background restart thread never ran"
        assert saved == [config]
        assert popen_calls == [[sys.executable] + sys.argv]

    def test_save_config_failure_does_not_block_the_actual_restart(self, monkeypatch):
        """save_config() is wrapped in its own try/except — a failure to
        persist must never prevent the process from actually restarting."""
        popen_calls = []
        exited = threading.Event()
        monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: popen_calls.append(cmd))
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())

        fake_config_module = types.ModuleType("core.config")

        def _raise(cfg):
            raise OSError("disk full")

        fake_config_module.save_config = _raise
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        config = _FakeConfig()
        app_controller.restart_axiom(config, delay_seconds=0.01)

        assert exited.wait(timeout=2)
        assert len(popen_calls) == 1

    def test_a_second_request_while_one_is_scheduled_starts_no_second_process(self, monkeypatch):
        """A double click, or two browser tabs answering the confirm dialog, used to schedule two restarts:
        two new Axiom processes and two hard exits."""
        popen_calls = []
        exits = []
        exited = threading.Event()
        monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: popen_calls.append(cmd))
        monkeypatch.setattr(app_controller, "_exit_process", lambda: (exits.append(1), exited.set()))
        fake_config_module = types.ModuleType("core.config")
        fake_config_module.save_config = lambda cfg: True
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        config = _FakeConfig()
        first = app_controller.restart_axiom(config, delay_seconds=0.15)
        second = app_controller.restart_axiom(config, delay_seconds=0.15)

        assert first == {"ok": True, "restarting_in": 0.15}
        assert second["ok"] is True and second["already_scheduled"] is True
        assert 0.0 <= second["restarting_in"] <= 0.15
        assert exited.wait(timeout=2)
        threading.Event().wait(0.3)               # a duplicate would have fired by now
        assert len(popen_calls) == 1
        assert len(exits) == 1

    def test_a_failed_spawn_keeps_the_app_running_and_allows_another_attempt(self, monkeypatch):
        """If the new process cannot start, exiting would leave nothing running — stay up, and do not leave
        the single-flight marker set, or the restart could never be retried."""
        attempts = []
        exited = threading.Event()

        def _spawn(cmd, **k):
            attempts.append(cmd)
            if len(attempts) == 1:
                raise OSError("no such executable")

        monkeypatch.setattr(app_controller.subprocess, "Popen", _spawn)
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())
        fake_config_module = types.ModuleType("core.config")
        fake_config_module.save_config = lambda cfg: True
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        config = _FakeConfig()
        assert app_controller.restart_axiom(config, delay_seconds=0.01) == {"ok": True, "restarting_in": 0.01}
        for _ in range(200):                      # the worker clears the marker right after the failed spawn
            if len(attempts) == 1 and app_controller._restart_due is None:
                break
            threading.Event().wait(0.01)

        assert len(attempts) == 1 and app_controller._restart_due is None
        assert not exited.is_set()                # the failed spawn did not take the running app down
        again = app_controller.restart_axiom(config, delay_seconds=0.01)
        assert "already_scheduled" not in again   # a retry is accepted ...
        assert exited.wait(timeout=2)             # ... and goes through
        assert len(attempts) == 2

    def test_save_failures_before_the_restart_are_logged_not_swallowed(self, monkeypatch, caplog):
        import logging
        exited = threading.Event()
        monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: None)
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())
        fake_config_module = types.ModuleType("core.config")
        fake_config_module.save_config = lambda cfg: False            # save_config's own failure signal
        monkeypatch.setitem(sys.modules, "core.config", fake_config_module)

        with caplog.at_level(logging.WARNING):
            app_controller.restart_axiom(_FakeConfig(), delay_seconds=0.01)
            assert exited.wait(timeout=2)
        assert "could not be saved" in caplog.text


class TestConfirmModelChangeWithRestart:
    """confirm_model_change_with_restart() — the confirmed-restart
    counterpart to request_model_change()'s needs_restart refusal.
    restart_axiom() itself is monkeypatched here (already covered directly
    above) so these tests stay focused on the apply-then-restart decision
    logic, with no background thread/timing involved.
    """

    @pytest.fixture(autouse=True)
    def _model_root(self, tmp_path, monkeypatch):
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))

    def _model_file(self, tmp_path):
        (tmp_path / "Model").mkdir(exist_ok=True)
        model_file = tmp_path / "Model" / "real.onnx"
        model_file.write_bytes(b"")
        return str(model_file)

    def test_refuses_missing_model_path(self):
        config = _FakeConfig()
        result = app_controller.confirm_model_change_with_restart(config, "Model/does_not_exist.onnx")
        assert result == {"ok": False, "reason": "not_found"}

    def test_refuses_a_model_outside_the_model_folder_without_restarting(self, tmp_path, monkeypatch):
        called = []
        monkeypatch.setattr(app_controller, "restart_axiom", lambda cfg: called.append(1) or {"ok": True})
        config = _FakeConfig()
        config.model_path = "unchanged"
        result = app_controller.confirm_model_change_with_restart(config, str(tmp_path / "x.onnx"))
        assert result == {"ok": False, "reason": "outside_model_folder"}
        assert called == [] and config.model_path == "unchanged"

    def test_refuses_invalid_backend(self, tmp_path):
        config = _FakeConfig()
        result = app_controller.confirm_model_change_with_restart(
            config, self._model_file(tmp_path), inference_backend="not_a_real_backend")
        assert result == {"ok": False, "reason": "invalid_backend"}

    def test_refused_call_never_touches_config(self):
        config = _FakeConfig()
        config.model_path = "unchanged.onnx"
        config.inference_backend = "unchanged_backend"
        app_controller.confirm_model_change_with_restart(config, "Model/does_not_exist.onnx")
        assert config.model_path == "unchanged.onnx"
        assert config.inference_backend == "unchanged_backend"

    def test_applies_pending_change_then_calls_restart_axiom(self, tmp_path, monkeypatch):
        model_file = self._model_file(tmp_path)
        restart_calls = []
        monkeypatch.setattr(
            app_controller, "restart_axiom",
            lambda cfg: restart_calls.append(cfg) or {"ok": True, "restarting_in": 5.0},
        )

        config = _FakeConfig()
        config.model_path = "old.onnx"
        config.inference_backend = "tensorrt"

        result = app_controller.confirm_model_change_with_restart(
            config, model_file, inference_backend="directml")

        assert result == {"ok": True, "restarting_in": 5.0}
        assert config.model_path == model_file
        assert config.inference_backend == "directml"
        assert restart_calls == [config]

    def test_backend_none_leaves_existing_backend_untouched(self, tmp_path, monkeypatch):
        model_file = self._model_file(tmp_path)
        monkeypatch.setattr(app_controller, "restart_axiom", lambda cfg: {"ok": True, "restarting_in": 5.0})
        config = _FakeConfig()
        config.inference_backend = "cpu"
        app_controller.confirm_model_change_with_restart(config, model_file)
        assert config.inference_backend == "cpu"


class TestRestartEndsTheProcessGracefully:
    """With a quit handler registered (main.py does) the restart asks Qt to quit so main._shutdown runs; the hard
    exit stays only as a watchdog for a shutdown that hangs, and as the fallback when there is no GUI."""

    def test_the_new_process_is_told_to_wait_for_the_old_ones_lock(self, monkeypatch):
        seen = []
        exited = threading.Event()
        monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: seen.append(k))
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())
        app_controller.restart_axiom(_FakeConfig(), delay_seconds=0.01)
        assert exited.wait(timeout=2)
        assert seen and seen[0]["env"]["AXIOM_RESTARTED"] == "1"

    def test_the_gui_is_asked_to_quit_and_no_hard_exit_happens_while_it_does(self, monkeypatch):
        quit_calls, exits = [], []
        monkeypatch.setattr(app_controller, "_GRACEFUL_EXIT_GRACE_S", 5.0)
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exits.append(1))
        asked = threading.Event()
        app_controller.set_quit_handler(lambda: (quit_calls.append(1), asked.set()))
        try:
            app_controller.restart_axiom(_FakeConfig(), delay_seconds=0.01)
            assert asked.wait(timeout=2)
            time.sleep(0.1)
            assert quit_calls == [1] and exits == []           # waiting for the orderly shutdown
        finally:
            app_controller.set_quit_handler(None)

    def test_a_hung_shutdown_is_ended_by_the_watchdog(self, monkeypatch):
        exited = threading.Event()
        monkeypatch.setattr(app_controller, "_GRACEFUL_EXIT_GRACE_S", 0.1)
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())
        app_controller.set_quit_handler(lambda: None)          # the quit request goes nowhere
        try:
            app_controller.restart_axiom(_FakeConfig(), delay_seconds=0.01)
            assert exited.wait(timeout=3)
        finally:
            app_controller.set_quit_handler(None)

    def test_a_failing_quit_request_falls_back_to_the_hard_exit(self, monkeypatch):
        exited = threading.Event()
        monkeypatch.setattr(app_controller, "_exit_process", lambda: exited.set())

        def broken():
            raise RuntimeError("no Qt application")
        app_controller.set_quit_handler(broken)
        try:
            app_controller.restart_axiom(_FakeConfig(), delay_seconds=0.01)
            assert exited.wait(timeout=2)
        finally:
            app_controller.set_quit_handler(None)


class TestConversionLogCursor:
    """The build log is bounded, and its cursors are absolute line numbers that survive both the trimming and the
    start of the next build (a client polling with the previous build's cursor must not lose the new build's lines)."""

    def test_log_is_bounded_and_cursor_stays_absolute(self, _reset_convert_state, monkeypatch):
        monkeypatch.setattr(app_controller, "_CONVERT_LOG_MAX_LINES", 100)
        app_controller._convert_state.update(running=True, log=[], log_base=0)
        for i in range(250):
            app_controller._append_convert_log(f"l{i}")
        assert len(app_controller._convert_state["log"]) == 100
        full = app_controller.get_conversion_status(since=0)
        assert full["log_lines"][0] == "l150" and full["log_lines"][-1] == "l249" and full["next_since"] == 250
        tail = app_controller.get_conversion_status(since=240)
        assert tail["log_lines"] == [f"l{i}" for i in range(240, 250)]
        assert app_controller.get_conversion_status(since=250)["log_lines"] == []

    def test_a_new_build_continues_the_numbering(self, tmp_path, monkeypatch, _reset_convert_state):
        app_controller._convert_state.update(running=False, log=["a", "b", "c"], log_base=10, done=True)
        model = tmp_path / "m.onnx"
        model.write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        monkeypatch.setattr(app_controller.threading, "Thread", lambda *a, **k: types.SimpleNamespace(start=lambda: None))
        assert app_controller.start_conversion(_FakeConfig(), str(model), source="local")["ok"] is True
        status = app_controller.get_conversion_status(since=13)       # the previous build ended at line 13
        assert status["log_lines"] == [] and status["next_since"] == 13
        app_controller._append_convert_log("first line of the new build")
        assert app_controller.get_conversion_status(since=13)["log_lines"] == ["first line of the new build"]

    def test_status_says_who_started_it_and_with_what(self, tmp_path, monkeypatch, _reset_convert_state):
        model = tmp_path / "m.onnx"
        model.write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        monkeypatch.setattr(app_controller.threading, "Thread", lambda *a, **k: types.SimpleNamespace(start=lambda: None))
        app_controller.start_conversion(_FakeConfig(), str(model), fp16=False, workspace_mb=4096, source="local")
        status = app_controller.get_conversion_status()
        assert (status["source"], status["fp16"], status["workspace_mb"], status["cancelled"]) == ("local", False, 4096, False)


class TestCancelConversion:
    def test_nothing_to_cancel(self, _reset_convert_state):
        app_controller._convert_state["running"] = False
        assert app_controller.cancel_conversion() == {"ok": False, "reason": "not_running"}

    def test_cancel_terminates_the_running_process(self, _reset_convert_state, monkeypatch):
        killed = []
        proc = types.SimpleNamespace(terminate=lambda: killed.append("terminate"), poll=lambda: 0, kill=lambda: killed.append("kill"))
        app_controller._convert_state["running"] = True
        monkeypatch.setattr(app_controller, "_convert_proc", proc)
        assert app_controller.cancel_conversion() == {"ok": True}
        assert killed == ["terminate"] and app_controller.get_conversion_status()["cancelled"] is True

    def test_cancel_before_the_process_exists_is_remembered(self, _reset_convert_state, monkeypatch):
        monkeypatch.setattr(app_controller, "_convert_proc", None)
        app_controller._convert_state["running"] = True
        assert app_controller.cancel_conversion() == {"ok": True}
        assert app_controller._convert_state["cancelled"] is True

    def test_a_cancelled_build_reports_cancelled_and_restores_the_selection(self, tmp_path, monkeypatch, _reset_convert_state):
        onnx_path = str(tmp_path / "real.onnx")
        (tmp_path / "real.onnx").write_bytes(b"")
        monkeypatch.setattr(app_controller, "project_root", str(tmp_path))
        terminated = []
        pop = _FakePopen(["x"], lines=["building..."], returncode=-15)
        pop.terminate = lambda: terminated.append(1)
        monkeypatch.setattr(app_controller.subprocess, "Popen", lambda cmd, **k: pop)
        monkeypatch.setattr(app_controller.threading, "Timer", lambda *a, **k: types.SimpleNamespace(
            daemon=False, start=lambda: None))
        app_controller._convert_state.update(running=True, cancelled=True)       # Cancel was pressed at once
        config = _FakeConfig()
        config.model_path = "unchanged"
        app_controller._run_conversion_worker(config, onnx_path, str(tmp_path / "trt_cache"), True, 2048)
        state = app_controller._convert_state
        assert terminated == [1]                                  # the new process was ended straight away
        assert state["success"] is False and state["message"].startswith("Cancelled.")
        assert state["running"] is False and config.inference_paused is False
        assert config.model_path == "unchanged"
