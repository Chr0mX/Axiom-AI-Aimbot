"""Anchor FOV must behave exactly as before the detector-noise work (commit 621ed91's parent, 1f774e0).

``anchor_unchanged_golden.json`` holds sha256 digests of

* full Anchor trajectories (FOV centre x / y and width / height per frame) -- default, Smart Centre Tracking, the
  tracker source, the ``top`` anchor position and the fixed radius -- with white and correlated detector noise at
  30 / 60 / 144 FPS, through a move, a reversal, a stop and a target switch; and
* the tracker signals the Anchor code reads (``vx vy inst_vx inst_vy turn_ema conf_ema hit_ema stab_ema lock_id
  state last_center``) over noisy, reversing and gapped traces.

They were recorded by running ``record_all()`` against a checkout of the parent commit (see ``write_golden``), so a
pass means the current code reproduces the parent's Anchor output bit for bit.  Adaptive / Dynamic changes (the
noise-aware tracker signals, boundary hysteresis) must never move any of it.
"""
import hashlib
import json
import math
import os

import pytest

import fov_sim as fs
from core.target_tracking import TargetTracker

_GOLDEN = os.path.join(os.path.dirname(__file__), "anchor_unchanged_golden.json")
FPS = (30, 60, 144)
NOISES = (("white", 1.5), ("ar1", 1.5))

CONFIGS = {
    "default": {},
    "smart": dict(afov_smart_tracking=True),
    "tracker-source": dict(afov_source="tracker"),
    "tracker-smart": dict(afov_source="tracker", afov_smart_tracking=True),
    "top-position": dict(afov_position="top", afov_follow_speed=30.0),
    "fixed-radius": dict(afov_radius_mode="fixed", afov_lost_behavior="search"),
    "manual": dict(afov_source="manual", afov_offset_x=30, afov_offset_y=-10),
}


def _path(el):
    """Still, a 200 px/s move, a reversal at 2.0 s, then a stop at 3.0 s."""
    if el < 0.6:
        return 330.0, 310.0
    if el < 2.0:
        return 330.0 + 200.0 * (el - 0.6), 310.0
    if el < 3.0:
        return 330.0 + 200.0 * 1.4 - 200.0 * (el - 2.0), 310.0
    return 330.0 + 200.0 * 1.4 - 200.0, 310.0


def _digest(values):
    h = hashlib.sha256()
    for v in values:
        h.update((repr(v) + ",").encode())
    return h.hexdigest()


def _anchor_digest(cfg_kw, fps, noise):
    c = fs.make_cfg("anchor", **cfg_kw)
    tr = fs.simulate("anchor", _path, fps=fps, secs=4.5, cfg=c, noise=noise, seed=7,
                     switch=(3.6, fs.still(150.0, 330.0)))
    flat = []
    for i in range(len(tr.t)):
        flat += [tr.cx[i], tr.cy[i], tr.w[i], tr.h[i]]
    return _digest(flat)


def _tracker_digest(fps, noise, gap):
    tr = TargetTracker()
    nz = fs.Noise(noise[0], noise[1], 5)
    out = []
    for i in range(int(4.0 * fps)):
        t = fs.T0 + (i + 1) / fps
        el = t - fs.T0
        x, y = _path(el)
        a, b = nz.sample()
        if gap and 1.5 <= el < 1.9:
            tr.on_miss(t)
        else:
            box = [x + a - 20, y + b - 40, x + a + 20, y + b + 40]
            tr.on_match(t, box, 0.8 + 0.1 * math.sin(i / 7.0), edge_ratio=0.3, same_target=i > 0)
        out += [tr.vx, tr.vy, tr.inst_vx, tr.inst_vy, tr.turn_ema, tr.conf_ema, tr.hit_ema, tr.stab_ema,
                tr.lock_id, tr.state.value, tr.last_center]
    return _digest(out)


def record_all():
    out = {}
    for name, kw in CONFIGS.items():
        for kind, sigma in NOISES:
            for fps in FPS:
                out[f"anchor/{name}/{kind}/{fps}"] = _anchor_digest(kw, fps, (kind, sigma))
    for kind, sigma in NOISES:
        for fps in FPS:
            for gap in (False, True):
                out[f"tracker/{kind}/{fps}/{'gap' if gap else 'steady'}"] = _tracker_digest(fps, (kind, sigma), gap)
    return out


def write_golden(path=_GOLDEN):
    """Run against the PARENT checkout (PYTHONPATH=<parent>/src:tests) to (re)record the golden."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record_all(), fh, indent=0, sort_keys=True)


def _golden():
    with open(_GOLDEN, "r", encoding="utf-8") as fh:
        return json.load(fh)


GOLD = _golden() if os.path.exists(_GOLDEN) else {}


@pytest.mark.parametrize("key", sorted(GOLD))
def test_anchor_matches_the_parent_bit_for_bit(key):
    kind, *rest = key.split("/")
    if kind == "anchor":
        name, noise_kind, fps = rest
        sigma = dict(NOISES)[noise_kind]
        assert _anchor_digest(CONFIGS[name], int(fps), (noise_kind, sigma)) == GOLD[key]
    else:
        noise_kind, fps, gap = rest
        assert _tracker_digest(int(fps), (noise_kind, dict(NOISES)[noise_kind]), gap == "gap") == GOLD[key]


def test_the_golden_covers_every_configuration():
    assert len(GOLD) == len(CONFIGS) * len(NOISES) * len(FPS) + len(NOISES) * len(FPS) * 2
