"""apex_detector.paddle_setup: AppData path handling and the gated 'Install PaddleOCR.bat' auto-run."""

import sys

import pytest

from apex_detector import paddle_setup as ps
from apex_detector.analyzer import Analyzer
from apex_detector.cli import _install_mode, build_parser
from apex_detector.config import DetectorConfig
from apex_detector.hud.profile import default_profile


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    ps.reset_attempts()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "lad"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "paddleocr", raising=False)
    yield
    ps.reset_attempts()


def make_pkg(tmp_path):
    d = tmp_path / "lad" / "AxiomAI" / "site-packages" / "paddleocr"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("")
    return d.parent


class TestPath:
    def test_packages_dir_from_env(self, monkeypatch, tmp_path):
        assert ps.packages_dir().endswith("site-packages")
        monkeypatch.delenv("LOCALAPPDATA")
        assert ps.packages_dir() is None

    def test_appended_once_never_shadows(self, tmp_path):
        d = make_pkg(tmp_path)
        first = sys.path[0]
        assert ps.ensure_packages_on_path() and ps.ensure_packages_on_path()
        assert sys.path.count(str(d)) == 1 and sys.path[-1] == str(d) and sys.path[0] == first

    def test_foreign_abi_folder_is_not_added(self, tmp_path):
        d = make_pkg(tmp_path)
        n = d / "numpy" / "_core"
        n.mkdir(parents=True)
        (n / "_multiarray_umath.cp399-win_amd64.pyd").write_text("")
        assert ps.abi_mismatch() == "cp399"
        assert ps.ensure_packages_on_path() is False and str(d) not in sys.path
        assert not ps.paddleocr_available()

    def test_matching_abi_is_fine(self, tmp_path):
        d = make_pkg(tmp_path)
        n = d / "numpy" / "_core"
        n.mkdir(parents=True)
        (n / f"_multiarray_umath.{ps.python_tag()}-win_amd64.pyd").write_text("")
        assert ps.abi_mismatch() is None and ps.ensure_packages_on_path()

    def test_missing_dir_not_added(self):
        assert ps.ensure_packages_on_path() is False

    def test_available_only_with_package(self, tmp_path):
        assert not ps.paddleocr_available()
        make_pkg(tmp_path)
        assert ps.paddleocr_available()


class TestEnsure:
    def fake_win(self, monkeypatch, bat=True):
        monkeypatch.setattr(ps, "is_windows", lambda: True)
        monkeypatch.setattr(ps, "installer_path", lambda: "C:/x/Install PaddleOCR.bat" if bat else None)

    def run(self, mode, calls, **kw):
        def installer():
            calls.append(1)
            return kw.get("result", True)
        return ps.ensure_paddleocr(mode, confirm=kw.get("confirm", lambda p: True), installer=installer,
                                   say=lambda m: None)

    def test_already_available_no_installer(self, tmp_path, monkeypatch):
        make_pkg(tmp_path)
        self.fake_win(monkeypatch)
        calls = []
        assert self.run(ps.ALWAYS, calls) and not calls

    def test_never(self, monkeypatch):
        self.fake_win(monkeypatch)
        calls = []
        assert not self.run(ps.NEVER, calls) and not calls

    def test_abi_mismatch_explains_and_never_installs(self, tmp_path, monkeypatch):
        self.fake_win(monkeypatch)
        d = make_pkg(tmp_path)
        (d / "paddle").mkdir()
        (d / "paddle" / "core.cp399-win_amd64.pyd").write_text("")
        said, calls = [], []
        ok = ps.ensure_paddleocr(ps.ALWAYS, installer=lambda: calls.append(1) or True, say=said.append)
        assert not ok and not calls and "cp399" in said[0] and "python.exe" in said[0]

    def test_not_windows(self, monkeypatch):
        monkeypatch.setattr(ps, "is_windows", lambda: False)
        calls = []
        assert not self.run(ps.ALWAYS, calls) and not calls

    def test_no_bat(self, monkeypatch):
        self.fake_win(monkeypatch, bat=False)
        calls = []
        assert not self.run(ps.ALWAYS, calls) and not calls

    def test_ask_non_interactive_does_not_launch(self, monkeypatch):
        self.fake_win(monkeypatch)
        monkeypatch.setattr(ps, "_interactive", lambda: False)
        calls = []
        assert not self.run(ps.ASK, calls) and not calls

    def test_ask_yes_and_no(self, monkeypatch):
        self.fake_win(monkeypatch)
        monkeypatch.setattr(ps, "_interactive", lambda: True)
        calls = []
        assert not self.run(ps.ASK, calls, confirm=lambda p: False) and not calls
        assert self.run(ps.ASK, calls, confirm=lambda p: True) and calls == [1]

    def test_always_skips_prompt(self, monkeypatch):
        self.fake_win(monkeypatch)
        calls = []
        assert self.run(ps.ALWAYS, calls, confirm=lambda p: pytest.fail("prompted")) and calls == [1]

    def test_single_attempt_per_process(self, monkeypatch):
        self.fake_win(monkeypatch)
        calls = []
        assert not self.run(ps.ALWAYS, calls, result=False)
        assert not self.run(ps.ALWAYS, calls, result=False)
        assert calls == [1]


class TestRunInstaller:
    def test_success_requires_package(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ps, "is_windows", lambda: True)
        monkeypatch.setattr(ps, "installer_path", lambda: str(tmp_path / "Install PaddleOCR.bat"))
        seen = {}

        def runner(cmd, **kw):
            seen["cmd"] = cmd
            make_pkg(tmp_path)
        assert ps.run_installer(runner) is True and seen["cmd"][:2] == ["cmd", "/c"]

    def test_installer_ran_but_nothing_installed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ps, "is_windows", lambda: True)
        monkeypatch.setattr(ps, "installer_path", lambda: str(tmp_path / "x.bat"))
        assert ps.run_installer(lambda cmd, **kw: None) is False

    def test_oserror_is_swallowed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ps, "is_windows", lambda: True)
        monkeypatch.setattr(ps, "installer_path", lambda: str(tmp_path / "x.bat"))

        def boom(cmd, **kw):
            raise OSError("nope")
        assert ps.run_installer(boom) is False

    def test_non_windows(self, monkeypatch):
        monkeypatch.setattr(ps, "is_windows", lambda: False)
        assert ps.run_installer(lambda *a, **k: pytest.fail("ran")) is False


class TestAnalyzerAndCli:
    cfg = DetectorConfig().validate()

    def test_missing_ocr_degrades_to_template_only(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        modes = []
        monkeypatch.setattr(ps, "ensure_paddleocr", lambda mode="ask", **k: modes.append(mode) or False)
        an = Analyzer.from_config(self.cfg, default_profile(), use_ocr=True, ocr_install="never")
        assert an.ocr is None and modes == ["never"]

    def test_ocr_built_when_available(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(ps, "ensure_paddleocr", lambda mode="ask", **k: True)
        assert Analyzer.from_config(self.cfg, default_profile(), use_ocr=True).ocr is not None

    def test_no_ocr_never_checks(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(ps, "ensure_paddleocr", lambda *a, **k: pytest.fail("checked"))
        assert Analyzer.from_config(self.cfg, default_profile(), use_ocr=False).ocr is None

    def test_cli_flags(self):
        p = build_parser()
        assert _install_mode(p.parse_args(["analyze", "v.mp4"])) == "ask"
        assert _install_mode(p.parse_args(["analyze", "v.mp4", "--install-ocr"])) == "always"
        assert _install_mode(p.parse_args(["build-templates", "v.mp4", "--no-auto-install"])) == "never"
        with pytest.raises(SystemExit):
            p.parse_args(["analyze", "v.mp4", "--install-ocr", "--no-auto-install"])
