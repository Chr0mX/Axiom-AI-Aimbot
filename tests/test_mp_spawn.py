"""core.mp_spawn: OCR/HUD spawn children must not re-import main.py (splash, GUI imports)."""
import multiprocessing as mp
import multiprocessing.spawn as spawn_mod
import os
import subprocess
import sys
import textwrap

import pytest

import core.mp_spawn as mps

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


@pytest.fixture
def restore_spawn():
    orig, flag = spawn_mod.get_preparation_data, mps._installed
    yield
    spawn_mod.get_preparation_data, mps._installed = orig, flag


def _fake_original(name):
    return {"name": name, "sys_path": ["x"], "init_main_from_path": "/m/main.py", "init_main_from_name": "m"}


def test_strips_main_only_for_light_names(monkeypatch, restore_spawn):
    monkeypatch.setattr(spawn_mod, "get_preparation_data", _fake_original)
    monkeypatch.setattr(mps, "_installed", False)
    mps.install_light_spawn()
    ocr = spawn_mod.get_preparation_data("OCRProcess")
    assert "init_main_from_path" not in ocr and "init_main_from_name" not in ocr and ocr["sys_path"] == ["x"]
    assert "init_main_from_path" not in spawn_mod.get_preparation_data("HUDProcess")
    other = spawn_mod.get_preparation_data("Process-1")
    assert other["init_main_from_path"] == "/m/main.py" and other["init_main_from_name"] == "m"


def test_install_is_idempotent(monkeypatch, restore_spawn):
    monkeypatch.setattr(spawn_mod, "get_preparation_data", _fake_original)
    monkeypatch.setattr(mps, "_installed", False)
    mps.install_light_spawn()
    first = spawn_mod.get_preparation_data
    mps.install_light_spawn()
    assert spawn_mod.get_preparation_data is first


def test_light_context_is_spawn(restore_spawn):
    assert isinstance(mps.light_context(), type(mp.get_context("spawn")))


_CHILD = textwrap.dedent('''
    def work(q):
        q.put("hi")
''')

_SCRIPT = textwrap.dedent('''
    import os, sys
    with open(os.environ["MARKER"], "a") as f:
        f.write("run\\n")                      # module-level start-up work, like main.py's splash
    if __name__ == "__main__":
        import multiprocessing as mp
        light = os.environ["LIGHT"] == "1"
        if light:
            from core.mp_spawn import light_context
            ctx = light_context()
        else:
            ctx = mp.get_context("spawn")
        import child_mod
        q = ctx.Queue()
        p = ctx.Process(target=child_mod.work, args=(q,), name="OCRProcess", daemon=True)
        p.start()
        print(q.get(timeout=60))
        p.join(30)
''')


def _run(tmp_path, light):
    (tmp_path / "child_mod.py").write_text(_CHILD)
    (tmp_path / "app.py").write_text(_SCRIPT)
    marker = tmp_path / ("m_light" if light else "m_plain")
    env = dict(os.environ, MARKER=str(marker), LIGHT="1" if light else "0",
               PYTHONPATH=os.pathsep.join([SRC, str(tmp_path)]))
    r = subprocess.run([sys.executable, str(tmp_path / "app.py")], env=env, capture_output=True,
                       text=True, timeout=120, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "hi"
    return marker.read_text().count("run")


def test_child_does_not_rerun_main_module(tmp_path):
    assert _run(tmp_path, light=False) == 2        # baseline: plain spawn re-imports the script
    assert _run(tmp_path, light=True) == 1         # light spawn: parent only
