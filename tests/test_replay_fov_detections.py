"""tools/replay_fov_detections.py: replay of recorded detections through the real FOV / lock code (pure Python)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
from types import SimpleNamespace

import pytest

TOOL = os.path.join(os.path.dirname(__file__), "..", "tools", "replay_fov_detections.py")
SRC = os.path.join(os.path.dirname(__file__), "..", "src")


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("replay_fov_detections", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def det_file(tmp_path):
    """A locked target near the crosshair plus a jittery rival whose box edge sits on the (shrunk) FOV edge."""
    rnd = random.Random(4)
    frames = []
    for i in range(300):
        t = i / 60.0
        ax, ay = 320 + 3 * math.sin(t * 2) + rnd.gauss(0, 1.5), 336 + rnd.gauss(0, 1.5)
        bx, by = 320 + 56 + rnd.gauss(0, 1.5), 320 + rnd.gauss(0, 1.5)
        frames.append({"t": t, "boxes": [[ax - 20, ay - 40, ax + 20, ay + 40], [bx - 20, by - 40, bx + 20, by + 40]],
                       "conf": [0.85, 0.8]})
    p = tmp_path / "det.json"
    p.write_text(json.dumps({"fps": 60, "crosshair": [320, 320], "frame_size": [640, 640], "frames": frames}))
    return str(p)


@pytest.fixture()
def preset_file(tmp_path):
    p = tmp_path / "preset.json"
    p.write_text(json.dumps({"kind": "preset", "settings": {"aim": {
        "fov_size": 150, "fov_height": 150, "fov_circle_filter_enabled": True,
        "fov_reduce": {"enabled": True, "mode": "adaptive", "min_size_pct": 25.0, "duration": 1.0,
                       "recovery_ms": 50, "expand_delay_ms": 0}}}}))
    return str(p)


def run(tool, tmp_path, det, preset, mode=None, name="out.json", variant=None):
    out = str(tmp_path / name)
    args = SimpleNamespace(detections=det, preset=preset, mode=mode, src=SRC, json=out, dynamic_variant=variant)
    assert tool.replay(args) == 0
    return json.load(open(out))


class TestReplay:
    def test_reports_every_metric(self, tool, tmp_path, det_file, preset_file):
        r = run(tool, tmp_path, det_file, preset_file)
        for k in ("frames", "fov_w_min", "fov_w_max", "fov_w_mean", "fov_w_reversals", "inclusion_flips",
                  "lock_ids", "lock_losses", "selected_jumps", "selected_none"):
            assert k in r
        assert r["frames"] == 300 and r["frames_with_detections"] == 300

    def test_adaptive_shrinks_below_full_and_uses_the_band(self, tool, tmp_path, det_file, preset_file):
        r = run(tool, tmp_path, det_file, preset_file)
        assert r["mode"] == "adaptive" and r["hysteresis"] is True
        assert r["fov_w_min"] < 150 and r["fov_w_max"] == 150

    def test_dynamic_variant_old_has_no_band_and_stays_wider(self, tool, tmp_path, det_file, preset_file):
        new = run(tool, tmp_path, det_file, preset_file, mode="dynamic", name="n.json", variant="new")
        old = run(tool, tmp_path, det_file, preset_file, mode="dynamic", name="o.json", variant="old")
        assert new["hysteresis"] is True and old["hysteresis"] is False
        assert old["fov_w_mean"] > new["fov_w_mean"]

    def test_fixed_mode_override_has_no_band(self, tool, tmp_path, det_file, preset_file):
        r = run(tool, tmp_path, det_file, preset_file, mode="fixed")
        assert r["mode"] == "fixed" and r["hysteresis"] is False

    def test_off_keeps_the_full_fov(self, tool, tmp_path, det_file, preset_file):
        r = run(tool, tmp_path, det_file, preset_file, mode="off")
        assert r["fov_w_min"] == r["fov_w_max"] == 150 and r["inclusion_flips"] == 0

    def test_band_never_flips_more_than_the_plain_filter(self, tool, tmp_path, det_file, preset_file):
        adaptive = run(tool, tmp_path, det_file, preset_file, name="a.json")
        fixed = run(tool, tmp_path, det_file, preset_file, mode="fixed", name="f.json")
        assert adaptive["inclusion_flips"] <= fixed["inclusion_flips"] + 2

    def test_replay_is_deterministic(self, tool, tmp_path, det_file, preset_file):
        assert run(tool, tmp_path, det_file, preset_file, name="1.json") == run(tool, tmp_path, det_file, preset_file, name="2.json")

    def test_works_without_a_preset(self, tool, tmp_path, det_file):
        assert run(tool, tmp_path, det_file, None)["frames"] == 300

    def test_empty_recording(self, tool, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text(json.dumps({"fps": 60, "crosshair": [320, 320], "frames": []}))
        assert run(tool, tmp_path, str(p), None)["frames"] == 0


def test_compare_prints_both_columns(tool, tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"fov_w_reversals": 360, "lock_ids": 1, "hysteresis": False}))
    b.write_text(json.dumps({"fov_w_reversals": 63, "lock_ids": 1, "hysteresis": True}))
    assert tool.compare(SimpleNamespace(before=str(a), after=str(b))) == 0
    out = capsys.readouterr().out
    assert "360" in out and "63" in out and "(lower)" in out
