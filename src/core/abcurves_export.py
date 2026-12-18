"""ABCurves-style event export for Mouse Profiles (pure Python + numpy).

ABCurves' Static Planner trains on *events*: a recorded movement from its onset A toward a fixed target, with the
256 reports before A as the Renderer's texture profile. Its own example (``examples/data/static_event.npz``) has
``raw_dxdy`` int16 (N, 2) 1 ms ticks, ``target_rel_a`` (2,), ``target_radius``, ``profile_raw_dxdy`` and
``profile_before_a`` int16 (256, 2), and ``begin_unix_ns`` / ``end_unix_ns``. This module writes the same arrays from a
recording's target windows. ABCurves defines its units as **native mouse counts, X right, Y up**; screen y is down, so the
y of the deltas and of the target vector is flipped.

Not written: ``b_index``, ``progress_center``, ``progress_edge``, ``threshold``, ``current_at_b`` and ``target_rel_b``.
ABCurves' causal ``BTrigger`` derives those from ``raw_dxdy`` and the target, so they are not guessed here.

This follows ABCurves' published example layout only. It has not been used to train ABCurves; whether the events are
good training data is unverified (``docs/MOUSE_PROFILE.md``).
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np

from .mouse_profile import EVENT_MOVE, ProfileError, Recording, segment

PROFILE_TICKS = 256
INT16_MAX = 32767


def _ticks(rec: Recording, t0_us: int, n: int) -> np.ndarray:
    """Sum the move events into ``n`` consecutive 1 ms ticks starting at ``t0_us`` (events before 0 are absent)."""
    out = np.zeros((n, 2), np.int64)
    i0 = int(np.searchsorted(rec.t_us, t0_us, "left"))
    i1 = int(np.searchsorted(rec.t_us, t0_us + n * 1000, "left"))
    if i1 > i0:
        idx = ((rec.t_us[i0:i1] - t0_us) // 1000).astype(np.int64)
        mv = rec.event_type[i0:i1] == EVENT_MOVE
        np.add.at(out[:, 0], idx[mv], rec.dx[i0:i1][mv])
        np.add.at(out[:, 1], idx[mv], rec.dy[i0:i1][mv])
    return out


def build_events(rec: Recording) -> tuple[List[dict], List[dict]]:
    """``(events, skipped)``: one dict of arrays per usable target window, and why the others were left out."""
    px = rec.meta.get("px_per_count")
    start_ns = int(rec.meta.get("start_unix_ns", 0) or 0)
    targets = {int(t["target_id"]): t for t in rec.targets if "target_id" in t}
    segments = rec.segments or segment(rec)[0]
    events, skipped = [], []
    for seg in segments:
        tid = seg.get("target_id")
        info = {"target_id": tid, "t_start_us": seg.get("t_start_us")}
        if tid is None or int(tid) not in targets:
            skipped.append({**info, "reason": "no_target_metadata"})
            continue
        if seg.get("drifting"):
            skipped.append({**info, "reason": "drifting_target"})     # ABCurves' Static events have a fixed target
            continue
        if not px or float(px) <= 0:
            skipped.append({**info, "reason": "no_px_per_count"})
            continue
        onset, end = int(seg["onset_us"]), int(seg["t_end_us"])
        i_on = int(np.searchsorted(rec.t_us, onset, "left"))
        cx, cy = float(rec.cx[min(i_on, len(rec) - 1)]), float(rec.cy[min(i_on, len(rec) - 1)])
        if not (np.isfinite(cx) and np.isfinite(cy)):
            skipped.append({**info, "reason": "no_cursor_positions"})
            continue
        n = int((end - onset) // 1000) + 1
        raw = _ticks(rec, onset, n)
        profile_t0 = onset - PROFILE_TICKS * 1000           # may be before the session start: those ticks are zeros
        prof = _ticks(rec, profile_t0, PROFILE_TICKS)
        padded = int(min(PROFILE_TICKS, max(0, -(profile_t0 // 1000))))
        if max(np.abs(raw).max(initial=0), np.abs(prof).max(initial=0)) > INT16_MAX:
            skipped.append({**info, "reason": "tick_exceeds_int16"})
            continue
        tg = targets[int(tid)]
        tx, ty = float(tg["tx"]), float(tg["ty"])
        flip = np.array([1.0, -1.0])
        events.append({
            "raw_dxdy": (raw * np.array([1, -1])).astype(np.int16),
            "target_rel_a": np.array([(tx - cx) / float(px), (ty - cy) / float(px)]) * flip,
            "target_radius": np.float64(float(tg["radius"]) / float(px)),
            "profile_raw_dxdy": (prof * np.array([1, -1])).astype(np.int16),
            "profile_before_a": (prof * np.array([1, -1])).astype(np.int16),
            "begin_unix_ns": np.int64(start_ns + onset * 1000),
            "end_unix_ns": np.int64(start_ns + end * 1000),
            "_target_id": int(tid), "_profile_padded_ticks": int(padded),
        })
    return events, skipped


def export_abcurves(rec: Recording, out_dir: str) -> dict:
    """Write ``event_0001.npz`` ... and ``index.json`` into ``out_dir``; returns the index."""
    events, skipped = build_events(rec)
    if not events:
        raise ProfileError("No usable target windows to export" + (f" (e.g. {skipped[0]['reason']})." if skipped else "."))
    os.makedirs(out_dir, exist_ok=True)
    listing = []
    for k, ev in enumerate(events, start=1):
        arrays = {key: v for key, v in ev.items() if not key.startswith("_")}
        fname = f"event_{k:04d}.npz"
        np.savez_compressed(os.path.join(out_dir, fname), **arrays)
        listing.append({"file": fname, "target_id": ev["_target_id"], "ticks": int(arrays["raw_dxdy"].shape[0]),
                        "profile_padded_ticks": ev["_profile_padded_ticks"]})
    index = {
        "format": "abcurves-style-static-event", "source_profile": rec.name, "events": listing, "skipped": skipped,
        "units": "native mouse counts, X right, Y up (y flipped from the screen's y-down)",
        "tick": "1 ms sums of the raw deltas (timing quantised to 1 ms)",
        "not_written": ["b_index", "progress_center", "progress_edge", "threshold", "current_at_b", "target_rel_b"],
        "note": "Follows ABCurves' published example layout; not verified as training data.",
        "px_per_count": rec.meta.get("px_per_count"),
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    return index


def default_export_dir(name: Optional[str]) -> str:
    from .paths import user_path
    from .mouse_profile import sanitize_name
    return user_path("mouse_profiles", "export_abcurves_" + sanitize_name(name or "profile"))
