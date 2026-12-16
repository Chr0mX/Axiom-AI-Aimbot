"""install_paddleocr_local: embedded-Python guard and wrong-ABI cleanup (pure, tmp dirs)."""

import importlib
import sys
from pathlib import Path

import pytest


@pytest.fixture()
def inst(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "lad"))
    monkeypatch.delenv("AXIOM_PADDLE_RELAUNCHED", raising=False)
    sys.modules.pop("install_paddleocr_local", None)
    mod = importlib.import_module("install_paddleocr_local")
    yield mod
    sys.modules.pop("install_paddleocr_local", None)


def touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("")


def make_numpy(root: Path, tag: str, version="2.4.4"):
    touch(root / "numpy" / "__init__.py")
    touch(root / "numpy" / "_core" / f"_multiarray_umath.{tag}-win_amd64.pyd")
    touch(root / "numpy.libs" / "openblas.dll")
    touch(root / f"numpy-{version}.dist-info" / "METADATA")
    (root / f"numpy-{version}.dist-info" / "RECORD").write_text("numpy/__init__.py,,\nnumpy.libs/openblas.dll,,\n")


class TestAbiCleanup:
    def test_python_tag(self, inst):
        assert inst.python_tag((3, 11, 9)) == "cp311"

    def test_finds_foreign_numpy_with_libs_and_dist_info(self, inst, tmp_path):
        make_numpy(tmp_path, "cp312")
        names = {p.name for p in inst.find_foreign_abi_packages(tmp_path, "cp311")}
        assert names == {"numpy", "numpy.libs", "numpy-2.4.4.dist-info"}

    def test_matching_and_pure_python_are_kept(self, inst, tmp_path):
        make_numpy(tmp_path, "cp311")
        touch(tmp_path / "flatbuffers" / "__init__.py")
        touch(tmp_path / "plain.py")
        assert inst.find_foreign_abi_packages(tmp_path, "cp311") == []

    def test_foreign_single_file_module(self, inst, tmp_path):
        touch(tmp_path / "_speedups.cp313-win_amd64.pyd")
        assert [p.name for p in inst.find_foreign_abi_packages(tmp_path, "cp311")] == ["_speedups.cp313-win_amd64.pyd"]

    def test_linux_style_tag(self, inst, tmp_path):
        touch(tmp_path / "x" / "m.cpython-312-x86_64-linux-gnu.so")
        assert [p.name for p in inst.find_foreign_abi_packages(tmp_path, "cp311")] == ["x"]

    def test_remove_only_foreign(self, inst, tmp_path):
        make_numpy(tmp_path, "cp312")
        touch(tmp_path / "keep" / "__init__.py")
        removed = inst.remove_foreign_abi_packages(tmp_path, "cp311")
        assert len(removed) == 3
        assert not (tmp_path / "numpy").exists() and not (tmp_path / "numpy.libs").exists()
        assert (tmp_path / "keep").exists()

    def test_missing_dir(self, inst, tmp_path):
        assert inst.find_foreign_abi_packages(tmp_path / "nope", "cp311") == []


class TestRelaunch:
    def fake_embedded(self, inst, monkeypatch, tmp_path):
        exe = tmp_path / "python.exe"
        exe.write_text("")
        monkeypatch.setattr(inst, "embedded_python", lambda: exe)
        return exe

    def test_no_embedded_no_relaunch(self, inst, monkeypatch):
        monkeypatch.setattr(inst, "embedded_python", lambda: None)
        assert inst.relaunch_under_embedded(runner=lambda *a, **k: pytest.fail("ran")) is None

    def test_already_embedded(self, inst, monkeypatch, tmp_path):
        exe = self.fake_embedded(inst, monkeypatch, tmp_path)
        assert inst.relaunch_under_embedded(runner=lambda *a, **k: pytest.fail("ran"), current=str(exe)) is None

    def test_other_python_relaunches_and_returns_code(self, inst, monkeypatch, tmp_path):
        exe = self.fake_embedded(inst, monkeypatch, tmp_path)
        seen = {}

        class R:
            returncode = 7

        def runner(cmd, env=None):
            seen["cmd"], seen["env"] = cmd, env
            return R()

        assert inst.relaunch_under_embedded(runner=runner, argv=[], current="C:/Python313/python.exe") == 7
        assert seen["cmd"][0] == str(exe) and seen["env"]["AXIOM_PADDLE_RELAUNCHED"] == "1"

    def test_no_loop(self, inst, monkeypatch, tmp_path):
        self.fake_embedded(inst, monkeypatch, tmp_path)
        monkeypatch.setenv("AXIOM_PADDLE_RELAUNCHED", "1")
        assert inst.relaunch_under_embedded(runner=lambda *a, **k: pytest.fail("ran"), current="other") is None
