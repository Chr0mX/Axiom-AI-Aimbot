"""The virtual Xbox controller must never start an installer or end the process by itself.

Loaded by file path: the ``win_utils`` package imports pywin32, the controller module itself is plain stdlib.
"""
import importlib.util
import pathlib
import sys
import types

import pytest

_PATH = pathlib.Path(__file__).resolve().parents[1] / "src" / "win_utils" / "xbox_controller.py"


@pytest.fixture
def xc(monkeypatch):
    spec = importlib.util.spec_from_file_location("axiom_xbox_controller_under_test", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    # The old code ended the process with os._exit: make that a loud test failure instead of a silent exit.
    def _boom(*a, **k):
        raise AssertionError("os._exit must never be called by the controller")
    monkeypatch.setattr(mod.os, "_exit", _boom)
    launched = []
    import subprocess
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: launched.append(a) or object())
    mod._launched = launched
    yield mod
    sys.modules.pop(spec.name, None)


def _fake_vgamepad(error=None):
    fake = types.SimpleNamespace()

    class Pad:
        def __init__(self):
            if error is not None:
                raise error
            self.calls = []

        def reset(self): pass
        def update(self): pass
    fake.VX360Gamepad = Pad
    return fake


class TestDriverMissingDetection:
    @pytest.mark.parametrize("text", [
        "VIGEM_ERROR_BUS_NOT_FOUND", "vigem_error_bus_not_found", "VIGEM_ERROR_BUS_VERSION_MISMATCH", "Bus not found"])
    def test_driver_problems_are_recognised(self, xc, text):
        assert xc.is_vigem_driver_missing(Exception(text))

    @pytest.mark.parametrize("text", [
        "No free slot", "VIGEM_ERROR_NO_FREE_SLOT", "DLL load failed while importing", "file not found: ViGEmClient.dll",
        "failed to connect to the display driver", "Access is denied", "driver", "not found"])
    def test_everything_else_is_not(self, xc, text):
        assert not xc.is_vigem_driver_missing(Exception(text))


class TestConnectNeverKillsTheProcess:
    def test_missing_driver_is_reported_not_acted_on(self, xc, monkeypatch):
        monkeypatch.setattr(xc, "vg", _fake_vgamepad(Exception("VIGEM_ERROR_BUS_NOT_FOUND")))
        x = xc.XboxController()
        assert x.connect() is False
        assert x.driver_missing is True
        assert "VIGEM_ERROR_BUS_NOT_FOUND" in x.last_error
        assert xc._launched == []                    # no installer was started behind the user's back

    def test_other_failures_are_not_blamed_on_the_driver(self, xc, monkeypatch):
        monkeypatch.setattr(xc, "vg", _fake_vgamepad(Exception("failed to connect to something else, driver hiccup")))
        x = xc.XboxController()
        assert x.connect() is False and x.driver_missing is False and xc._launched == []

    def test_success_clears_the_previous_failure(self, xc, monkeypatch):
        x = xc.XboxController()
        monkeypatch.setattr(xc, "vg", _fake_vgamepad(Exception("VIGEM_ERROR_BUS_NOT_FOUND")))
        assert not x.connect() and x.driver_missing
        monkeypatch.setattr(xc, "vg", _fake_vgamepad())
        assert x.connect() is True
        assert x.driver_missing is False and x.last_error == "" and x.is_connected()

    def test_import_failures_never_exit_or_launch(self, xc, monkeypatch):
        monkeypatch.setattr(xc, "vg", None)
        for exc in (ImportError("no module"), OSError("[WinError 126] DLL load failed"),
                    Exception("VIGEM_ERROR_BUS_NOT_FOUND")):
            def fake_import(name, *a, _exc=exc, **k):
                if name == "vgamepad":
                    raise _exc
                return real_import(name, *a, **k)
            import builtins
            real_import = builtins.__import__
            monkeypatch.setattr(builtins, "__import__", fake_import)
            try:
                assert xc._import_vgamepad() is False
            finally:
                monkeypatch.setattr(builtins, "__import__", real_import)
            assert xc.import_error
        assert xc._launched == []

    def test_import_failure_with_missing_driver_marks_the_controller(self, xc, monkeypatch):
        monkeypatch.setattr(xc, "vg", None)
        monkeypatch.setattr(xc, "_import_vgamepad", lambda: setattr(xc, "import_error", "VIGEM_ERROR_BUS_NOT_FOUND") or False)
        x = xc.XboxController()
        assert x.connect() is False and x.driver_missing is True


class TestRetryBackoff:
    def test_a_failed_connect_is_not_retried_every_frame(self, xc, monkeypatch):
        attempts = []
        x = xc.XboxController()
        monkeypatch.setattr(x, "connect", lambda: attempts.append(1) or False)
        clock = [1000.0]
        monkeypatch.setattr(xc.time, "monotonic", lambda: clock[0])
        for _ in range(500):                         # 500 frames within one second
            assert x.ensure_initialized() is False
            clock[0] += 0.002
        assert len(attempts) == 1
        clock[0] += 5.1
        assert x.ensure_initialized() is False
        assert len(attempts) == 2                    # tries again after the back-off

    def test_a_connected_controller_skips_the_whole_thing(self, xc, monkeypatch):
        x = xc.XboxController()
        x._gamepad, x._connected = object(), True
        monkeypatch.setattr(x, "connect", lambda: (_ for _ in ()).throw(AssertionError("must not reconnect")))
        assert x.ensure_initialized() is True


class TestInstallerLauncher:
    def test_missing_installer_returns_false(self, xc, monkeypatch):
        monkeypatch.setattr(xc, "_VIGEM_INSTALLER", str(_PATH.parent / "does_not_exist.exe"))
        assert xc.launch_vigem_installer() is False and xc._launched == []

    def test_present_installer_is_started_and_the_app_keeps_running(self, xc, monkeypatch, tmp_path):
        fake = tmp_path / "ViGEmBus_setup.exe"
        fake.write_bytes(b"MZ")
        monkeypatch.setattr(xc, "_VIGEM_INSTALLER", str(fake))
        assert xc.launch_vigem_installer() is True
        assert xc._launched and xc._launched[0][0] == [str(fake)]

    def test_launch_failure_is_reported(self, xc, monkeypatch, tmp_path):
        fake = tmp_path / "setup.exe"
        fake.write_bytes(b"MZ")
        monkeypatch.setattr(xc, "_VIGEM_INSTALLER", str(fake))
        import subprocess
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(OSError("blocked")))
        assert xc.launch_vigem_installer() is False
