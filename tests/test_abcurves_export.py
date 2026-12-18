"""ABCurves-style event export (core/abcurves_export.py)."""
import json
import os
import sys

import numpy as np
import pytest

from core import mouse_profile as mp
from core.abcurves_export import PROFILE_TICKS, build_events, export_abcurves
from mouse_sim import simulate_session

ABCURVES = "/home/user/optima-manent/abcurves"


@pytest.fixture(scope="module")
def rec():
    r = simulate_session(seconds=8.0, seed=5).result()
    r.segments = mp.segment(r)[0]
    r.name = "sim"
    return r


def test_event_arrays_match_the_abcurves_example_layout(rec):
    events, skipped = build_events(rec)
    assert len(events) >= 8 and not skipped
    ev = events[3]
    assert ev["raw_dxdy"].dtype == np.int16 and ev["raw_dxdy"].ndim == 2 and ev["raw_dxdy"].shape[1] == 2
    assert ev["profile_raw_dxdy"].shape == (PROFILE_TICKS, 2) and ev["profile_raw_dxdy"].dtype == np.int16
    assert np.array_equal(ev["profile_raw_dxdy"], ev["profile_before_a"])
    assert ev["target_rel_a"].shape == (2,) and ev["target_rel_a"].dtype == np.float64
    assert float(ev["target_radius"]) == pytest.approx(26.0)           # radius 26 px at 1 px/count
    assert ev["end_unix_ns"] > ev["begin_unix_ns"] > 1_700_000_000_000_000_000


def test_y_is_flipped_and_sums_reach_the_target(rec):
    events, _ = build_events(rec)
    segs = [s for s in rec.segments if s["target_id"] is not None]
    for ev, seg in list(zip(events, segs))[1:6]:
        net = ev["raw_dxdy"].astype(np.int64).sum(axis=0)
        assert net[0] == seg["net_counts"][0] or abs(net[0] - seg["net_counts"][0]) <= 1     # x unchanged
        assert abs(net[1] + seg["net_counts"][1]) <= 1                                         # y flipped
        assert np.hypot(*(net - ev["target_rel_a"])) < 8                                       # lands on the target


def test_first_window_pads_the_profile_with_zeros_and_says_so(rec):
    events, _ = build_events(rec)
    first = events[0]
    assert first["_profile_padded_ticks"] > 0
    pad = first["_profile_padded_ticks"]
    assert not first["profile_raw_dxdy"][:pad].any()


def test_drifting_and_unusable_windows_are_skipped_with_reasons():
    r = simulate_session(theme="track_lab", seconds=6.0, seed=3).result()
    r.segments = mp.segment(r)[0]
    events, skipped = build_events(r)
    assert not events and skipped and all(s["reason"] == "drifting_target" for s in skipped)
    with pytest.raises(mp.ProfileError):
        export_abcurves(r, "/nonexistent-dir-not-created")

    t = np.arange(600) * 1000
    plain = mp.build_recording(t, np.full(600, 2), np.zeros(600))
    ev, sk = build_events(plain)
    assert not ev and sk and sk[0]["reason"] == "no_target_metadata"


def test_missing_scale_is_reported(rec):
    import copy
    r = copy.copy(rec)
    r.meta = {**rec.meta, "px_per_count": None}
    events, skipped = build_events(r)
    assert not events and {s["reason"] for s in skipped} == {"no_px_per_count"}


def test_files_and_index(rec, tmp_path):
    index = export_abcurves(rec, str(tmp_path / "out"))
    assert index["format"] == "abcurves-style-static-event" and index["events"]
    assert "b_index" in index["not_written"] and "Y up" in index["units"]
    first = index["events"][0]["file"]
    z = np.load(tmp_path / "out" / first, allow_pickle=False)
    assert set(z.files) == {"raw_dxdy", "target_rel_a", "target_radius", "profile_raw_dxdy", "profile_before_a",
                            "begin_unix_ns", "end_unix_ns"}
    assert json.loads((tmp_path / "out" / "index.json").read_text())["events"][0]["file"] == first


@pytest.mark.skipif(not os.path.isdir(ABCURVES), reason="ABCurves clone not available")
def test_abcurves_btrigger_accepts_the_events(rec, tmp_path):
    """Cross-check with ABCurves' own causal B trigger (pure numpy): the events must be consumable by it."""
    sys.path.insert(0, ABCURVES)
    try:
        from abcurves.seam import BFire, BReject, BTrigger
    finally:
        sys.path.remove(ABCURVES)
    events, _ = build_events(rec)
    fired = rejected = 0
    for ev in events:
        raw, target, radius = ev["raw_dxdy"], ev["target_rel_a"], float(ev["target_radius"])
        trig = BTrigger.recommended()
        trig.arm(target, radius)
        for k, delta in enumerate(raw):
            now = target - raw[:k + 1].sum(axis=0, dtype=np.float64)
            out = trig.push_tick(*delta, target_rel_now=now, target_radius_now=radius)
            if isinstance(out, BReject):
                rejected += 1
                break
            if isinstance(out, BFire):
                fired += 1
                break
    assert fired >= 1, f"BTrigger never fired (fired={fired}, rejected={rejected}, events={len(events)})"
