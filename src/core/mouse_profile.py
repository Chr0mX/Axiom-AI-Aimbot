"""Mouse profiles: recorded raw mouse movement plus the target loop it was recorded against (pure Python + numpy).

A *recording* is a set of parallel arrays, one entry per raw input event (``t_us``, ``dx``, ``dy``, ``buttons``,
``event_type``) plus the virtual cursor position after each event (``cx``, ``cy``) and the target metadata. Raw values are
stored exactly as received: nothing is smoothed, resampled or noised here. The segmentation only stores **index ranges**
into the raw arrays (approach / decel / click dwell / post-click) so a downstream profile builder does not have to guess
boundaries.

A *profile package* is ``user/mouse_profiles/<name>.json`` (metadata, summary, targets, segments, the checksum of the data
file) plus ``<name>.npz`` (the raw arrays). The JSON is written last, after the npz, so a half-written package is never
listed. Importers accept our package, a standalone NPZ and CSV; everything read from a file is validated (size, count,
finite values, bounds, timestamps) before it is used.

Units: ``dx``/``dy`` are raw mouse counts, **y down as received**. Time is integer microseconds since the session start.
Canvas coordinates (targets, virtual cursor) are pixels. See ``docs/MOUSE_PROFILE.md``.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCHEMA_VERSION = 1
KIND = "mouse_profile"

EVENT_MOVE, EVENT_DOWN, EVENT_UP, EVENT_WHEEL = 0, 1, 2, 3
BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, BTN_X1, BTN_X2 = 1, 2, 4, 8, 16

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_SAMPLES = 2_000_000
MAX_DURATION_US = 3600 * 1_000_000
MAX_ABS_COUNTS = 32767
MIN_EFFECTIVE_HZ = 20.0
MAX_BAD_ROW_FRACTION = 0.01
MAX_NAME_LEN = 40
BIN_US = 4000                         # segmentation works on 4 ms bins
MIN_SPEED = 0.05                      # counts per ms: below this a bin is "not moving"
DWELL_US = 80_000

_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


class ProfileError(ValueError):
    """A file or recording that cannot be used; the message is shown to the user."""


# ---------------------------------------------------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Recording:
    t_us: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    buttons: np.ndarray
    event_type: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)
    targets: List[dict] = field(default_factory=list)
    segments: List[dict] = field(default_factory=list)
    name: str = ""

    def __len__(self) -> int:
        return int(self.t_us.shape[0])

    @property
    def duration_us(self) -> int:
        return int(self.t_us[-1] - self.t_us[0]) if len(self) else 0


def build_recording(t_us, dx, dy, buttons=None, event_type=None, cx=None, cy=None,
                    meta: Optional[dict] = None, targets: Optional[list] = None, rebase: bool = False) -> Recording:
    """Validate arrays and build a ``Recording`` (raises ``ProfileError`` with a readable message).

    ``t_us`` is microseconds since the session start and is kept as given (target times refer to it). Importers pass
    ``rebase=True`` to start an arbitrary clock at 0.
    """
    try:
        t = np.asarray(t_us, dtype=np.float64)
        ddx = np.asarray(dx, dtype=np.float64)
        ddy = np.asarray(dy, dtype=np.float64)
    except (TypeError, ValueError):
        raise ProfileError("The file has non-numeric values.")
    n = t.shape[0] if t.ndim == 1 else -1
    if n < 2 or ddx.shape != t.shape or ddy.shape != t.shape:
        raise ProfileError("Need at least 2 samples with matching t, dx and dy columns.")
    if n > MAX_SAMPLES:
        raise ProfileError(f"Too many samples ({n}); the limit is {MAX_SAMPLES}.")
    if not (np.isfinite(t).all() and np.isfinite(ddx).all() and np.isfinite(ddy).all()):
        raise ProfileError("The file contains NaN or infinite values.")
    if np.abs(ddx).max() > MAX_ABS_COUNTS or np.abs(ddy).max() > MAX_ABS_COUNTS:
        raise ProfileError(f"A delta is larger than {MAX_ABS_COUNTS} counts; the file is not raw mouse deltas.")
    if np.any(np.diff(t) < 0):
        raise ProfileError("Timestamps go backwards.")
    if t[-1] - t[0] > MAX_DURATION_US:
        raise ProfileError("The recording is longer than one hour.")
    if rebase:
        t = t - t[0]
    elif t[0] < 0:
        raise ProfileError("Timestamps must not be negative.")
    t = np.rint(t).astype(np.int64)
    ddx = np.rint(ddx).astype(np.int32)
    ddy = np.rint(ddy).astype(np.int32)
    b = np.zeros(n, np.uint8) if buttons is None else np.asarray(buttons).astype(np.uint8)
    et = np.zeros(n, np.uint8) if event_type is None else np.asarray(event_type).astype(np.uint8)
    cxx = np.full(n, np.nan, np.float32) if cx is None else np.asarray(cx, dtype=np.float32)
    cyy = np.full(n, np.nan, np.float32) if cy is None else np.asarray(cy, dtype=np.float32)
    if not (b.shape == et.shape == cxx.shape == cyy.shape == t.shape):
        raise ProfileError("The columns have different lengths.")
    rec = Recording(t, ddx, ddy, b, et, cxx, cyy, dict(meta or {}), list(targets or []))
    if effective_hz(rec) < MIN_EFFECTIVE_HZ:
        raise ProfileError(f"The movement is sampled at less than {MIN_EFFECTIVE_HZ:g} Hz; it is not usable.")
    return rec


# ---------------------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------------------

def _moving_dts(rec: Recording) -> np.ndarray:
    moves = rec.t_us[rec.event_type == EVENT_MOVE]
    if moves.shape[0] < 2:
        return np.empty(0, np.int64)
    d = np.diff(moves)
    return d[(d > 0) & (d <= 20_000)]


def effective_hz(rec: Recording) -> float:
    """1 / median gap between consecutive move events while the mouse is moving (gaps over 20 ms are pauses)."""
    d = _moving_dts(rec)
    return float(1e6 / np.median(d)) if d.shape[0] else 0.0


def summarize(rec: Recording) -> dict:
    d = _moving_dts(rec)
    median_dt = float(np.median(d)) if d.shape[0] else 0.0
    moves = rec.event_type == EVENT_MOVE
    speed = np.hypot(rec.dx[moves], rec.dy[moves]) if moves.any() else np.zeros(1)
    downs = int(np.count_nonzero((rec.event_type == EVENT_DOWN) & ((rec.buttons & BTN_LEFT) != 0)))
    hits = sum(1 for t in rec.targets if int(t.get("hit_t_us", -1)) >= 0)
    flags = []
    if median_dt > 0 and effective_hz(rec) < 100:
        flags.append("low_rate")
    if d.shape[0] and float(np.mean(d > 5 * median_dt)) > 0.05:
        flags.append("irregular_timing")
    if speed.max() > 8000:
        flags.append("extreme_delta")
    return {
        "duration_s": round(rec.duration_us / 1e6, 3),
        "samples": int(len(rec)),
        "median_dt_us": round(median_dt, 1),
        "effective_hz": round(effective_hz(rec), 1),
        "measured_hz": float(rec.meta.get("measured_hz", effective_hz(rec)) or 0.0),
        "targets": int(len(rec.targets)),
        "hits": int(hits),
        "clicks": downs,
        "accuracy": round(hits / downs, 3) if downs else None,
        "max_delta_counts": int(speed.max()),
        "flags": flags,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Segmentation (index ranges only; raw data is never modified)
# ---------------------------------------------------------------------------------------------------------------------

def _bin_speeds(rec: Recording, t0: int, t1: int) -> np.ndarray:
    """Speed in counts per ms for each 4 ms bin of [t0, t1)."""
    nbins = max(1, int(math.ceil((t1 - t0) / BIN_US)))
    i0 = int(np.searchsorted(rec.t_us, t0, "left"))
    i1 = int(np.searchsorted(rec.t_us, t1, "left"))
    sx = np.zeros(nbins)
    sy = np.zeros(nbins)
    if i1 > i0:
        idx = np.minimum((rec.t_us[i0:i1] - t0) // BIN_US, nbins - 1).astype(np.int64)
        mv = rec.event_type[i0:i1] == EVENT_MOVE
        np.add.at(sx, idx[mv], rec.dx[i0:i1][mv])
        np.add.at(sy, idx[mv], rec.dy[i0:i1][mv])
    return np.hypot(sx, sy) / (BIN_US / 1000.0)


def _idx(rec: Recording, t_us: int) -> int:
    return int(np.searchsorted(rec.t_us, t_us, "left"))


def _phase(rec: Recording, a_us: int, b_us: int) -> Optional[dict]:
    if b_us <= a_us:
        return None
    return {"t_start_us": int(a_us), "t_end_us": int(b_us), "start_idx": _idx(rec, a_us), "end_idx": _idx(rec, b_us)}


def _first_up_after(rec: Recording, t_us: int, limit_us: int = 1_000_000) -> Optional[int]:
    i = _idx(rec, t_us)
    j = _idx(rec, t_us + limit_us)
    for k in range(i, j):
        if rec.event_type[k] == EVENT_UP and (rec.buttons[k] & BTN_LEFT) == 0:
            return int(rec.t_us[k])
    return None


def _segment_targets(rec: Recording) -> Tuple[List[dict], List[dict]]:
    out, skipped = [], []
    hits = sorted((t for t in rec.targets if int(t.get("hit_t_us", -1)) >= 0), key=lambda t: int(t["hit_t_us"]))
    prev_hit = 0
    for tg in hits:
        hit_t = int(tg["hit_t_us"])
        start = max(int(tg.get("spawn_t_us", 0)), prev_hit)
        prev_hit = hit_t
        if hit_t - start < 60_000:
            skipped.append({"target_id": tg.get("target_id"), "reason": "window_too_short"})
            continue
        speeds = _bin_speeds(rec, start, hit_t)
        peak = float(speeds.max())
        if peak < 0.2:
            skipped.append({"target_id": tg.get("target_id"), "reason": "no_movement"})
            continue
        thr = max(MIN_SPEED, 0.06 * peak)
        onset_bin = int(np.argmax(speeds > thr))
        peak_bin = int(np.argmax(speeds))
        after = np.nonzero(speeds[peak_bin:] < 0.5 * peak)[0]
        appr_bin = peak_bin + int(after[0]) if after.shape[0] else len(speeds) - 1
        onset_t = start + onset_bin * BIN_US
        appr_end = min(start + appr_bin * BIN_US, hit_t)
        up_t = _first_up_after(rec, hit_t) or (hit_t + DWELL_US)
        dwell_start = max(onset_t, hit_t - DWELL_US)
        phases = {"approach": _phase(rec, onset_t, max(appr_end, onset_t + 1)),
                  "decel": _phase(rec, appr_end, dwell_start),
                  "click_dwell": _phase(rec, dwell_start, up_t),
                  "post_click": None}
        i0, i1 = _idx(rec, onset_t), _idx(rec, hit_t)
        out.append({
            "kind": "target_window", "target_id": tg.get("target_id"), "t_start_us": int(start), "onset_us": int(onset_t),
            "t_end_us": int(hit_t), "click_up_us": int(up_t), "drifting": bool(tg.get("drifting", False)),
            "net_counts": [int(rec.dx[i0:i1].sum()), int(rec.dy[i0:i1].sum())], "peak_counts_per_ms": round(peak, 3),
            "phases": phases})
    end_all = int(rec.t_us[-1])
    for k, seg in enumerate(out):
        nxt = out[k + 1]["onset_us"] if k + 1 < len(out) else min(seg["click_up_us"] + 300_000, end_all)
        seg["phases"]["post_click"] = _phase(rec, seg["click_up_us"], max(nxt, seg["click_up_us"] + 1))
    return out, skipped


def _segment_speed_only(rec: Recording) -> Tuple[List[dict], List[dict]]:
    """No target data (an import): rest-to-rest gestures found from speed alone."""
    t_end = int(rec.t_us[-1]) + 1
    speeds = _bin_speeds(rec, 0, t_end)
    nz = speeds[speeds > 0]
    if not nz.shape[0]:
        return [], [{"reason": "no_movement"}]
    thr = max(MIN_SPEED, 0.04 * float(np.percentile(nz, 95)))
    moving = speeds > thr
    out, skipped = [], []
    gap_bins = 12
    i, n = 0, len(moving)
    runs = []
    while i < n:
        if not moving[i]:
            i += 1
            continue
        j, last = i, i
        while j < n and (moving[j] or j - last <= gap_bins):
            if moving[j]:
                last = j
            j += 1
        runs.append((i, last))
        i = last + 1
    for a, b in runs:
        t0, t1 = a * BIN_US, (b + 1) * BIN_US
        i0, i1 = _idx(rec, t0), _idx(rec, t1)
        net = (int(rec.dx[i0:i1].sum()), int(rec.dy[i0:i1].sum()))
        dur = t1 - t0
        if math.hypot(*net) < 15 or dur < 60_000 or dur > 2_500_000:
            skipped.append({"t_start_us": int(t0), "reason": "not_a_gesture"})
            continue
        seg_speeds = speeds[a:b + 1]
        peak = float(seg_speeds.max())
        pk = int(np.argmax(seg_speeds))
        after = np.nonzero(seg_speeds[pk:] < 0.5 * peak)[0]
        appr_end = t0 + (pk + int(after[0])) * BIN_US if after.shape[0] else t1
        out.append({"kind": "gesture", "target_id": None, "t_start_us": int(t0), "onset_us": int(t0), "t_end_us": int(t1),
                    "drifting": False, "net_counts": [net[0], net[1]], "peak_counts_per_ms": round(peak, 3),
                    "phases": {"approach": _phase(rec, t0, max(appr_end, t0 + 1)), "decel": _phase(rec, appr_end, t1),
                               "click_dwell": None, "post_click": None}})
    return out, skipped


def segment(rec: Recording) -> Tuple[List[dict], List[dict]]:
    """Training-ready windows: ``(segments, skipped)``. Uses the target metadata when there is any."""
    has_hits = any(int(t.get("hit_t_us", -1)) >= 0 for t in rec.targets)
    return _segment_targets(rec) if has_hits else _segment_speed_only(rec)


# ---------------------------------------------------------------------------------------------------------------------
# Names and folders
# ---------------------------------------------------------------------------------------------------------------------

def profiles_dir() -> str:
    from .paths import user_path
    d = user_path("mouse_profiles")
    os.makedirs(d, exist_ok=True)
    return d


def sanitize_name(name: str) -> str:
    """ASCII letters, digits, ``-`` and ``_`` only; never a Windows device name; never empty."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "")).strip("_-")[:MAX_NAME_LEN]
    if not s or s.lower() in _RESERVED:
        s = "profile"
    return s


def unique_name(folder: str, base: str) -> str:
    base = sanitize_name(base)
    name, k = base, 2
    while os.path.exists(os.path.join(folder, name + ".json")) or os.path.exists(os.path.join(folder, name + ".npz")):
        suffix = f"_{k}"
        name = base[:MAX_NAME_LEN - len(suffix)] + suffix
        k += 1
    return name


# ---------------------------------------------------------------------------------------------------------------------
# Package I/O
# ---------------------------------------------------------------------------------------------------------------------

def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def save_package(rec: Recording, name: str = "", folder: Optional[str] = None) -> str:
    """Write ``<name>.npz`` then ``<name>.json``; returns the (possibly suffixed) name. Never overwrites."""
    folder = folder or profiles_dir()
    os.makedirs(folder, exist_ok=True)
    name = unique_name(folder, name or rec.meta.get("theme", "profile"))
    segments, skipped = segment(rec)
    rec.segments, rec.name = segments, name
    buf = io.BytesIO()
    np.savez_compressed(buf, t_us=rec.t_us, dx=rec.dx, dy=rec.dy, buttons=rec.buttons, event_type=rec.event_type,
                        cx=rec.cx, cy=rec.cy)
    npz_path = os.path.join(folder, name + ".npz")
    _atomic_write_bytes(npz_path, buf.getvalue())
    meta = {k: v for k, v in rec.meta.items()}
    doc = {
        "kind": KIND, "schema_version": SCHEMA_VERSION, "name": name,
        "created_at": meta.pop("created_at", time.strftime("%Y-%m-%dT%H:%M:%S")),
        "theme": meta.pop("theme", ""), "seed": meta.pop("seed", 0), "duration_s": round(rec.duration_us / 1e6, 3),
        "nominal_hz": meta.pop("nominal_hz", 1000), "measured_hz": round(effective_hz(rec), 1),
        "capture_mode": meta.pop("capture_mode", "imported"), "px_per_count": meta.pop("px_per_count", None),
        "canvas": meta.pop("canvas", {}), "start_unix_ns": meta.pop("start_unix_ns", 0), "extra": meta,
        "summary": summarize(rec), "targets": rec.targets, "segments": segments, "skipped_segments": skipped,
        "data": {"file": name + ".npz", "sha256": _sha256(npz_path), "samples": int(len(rec))},
    }
    _atomic_write_bytes(os.path.join(folder, name + ".json"), json.dumps(doc, indent=1).encode("utf-8"))
    return name


def _read_json(path: str) -> dict:
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise ProfileError(f"Cannot read {os.path.basename(path)}: {e.strerror or e}")
    if size > MAX_FILE_BYTES:
        raise ProfileError("The file is larger than 50 MB.")
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise ProfileError(f"{os.path.basename(path)} is not valid JSON ({e}).")
    if not isinstance(doc, dict):
        raise ProfileError("The JSON file is not a profile (expected an object).")
    return doc


def _arrays_from_npz(path: str) -> dict:
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            raise ProfileError("The data file is larger than 50 MB.")
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except ProfileError:
        raise
    except (OSError, ValueError, KeyError) as e:
        raise ProfileError(f"Cannot read the data file {os.path.basename(path)} ({e}).")


def load_package(name_or_path: str, folder: Optional[str] = None) -> Recording:
    """Load ``<name>.json`` + ``<name>.npz`` and verify the checksum."""
    folder = folder or profiles_dir()
    json_path = name_or_path if name_or_path.lower().endswith(".json") else os.path.join(folder, sanitize_name(name_or_path) + ".json")
    doc = _read_json(json_path)
    if doc.get("kind") != KIND:
        raise ProfileError("This JSON file is not a Mouse Profile.")
    if int(doc.get("schema_version", 0)) > SCHEMA_VERSION or int(doc.get("schema_version", 0)) < 1:
        raise ProfileError("This profile was written by a newer version of Axiom.")
    data = doc.get("data") or {}
    npz_name = os.path.basename(str(data.get("file", "")))
    if not npz_name.lower().endswith(".npz"):
        raise ProfileError("The profile has no data file.")
    npz_path = os.path.join(os.path.dirname(json_path), npz_name)
    if not os.path.isfile(npz_path):
        raise ProfileError(f"The data file {npz_name} is missing.")
    if data.get("sha256") and _sha256(npz_path) != data["sha256"]:
        raise ProfileError("The data file does not match its checksum (it was changed or is damaged).")
    a = _arrays_from_npz(npz_path)
    if not {"t_us", "dx", "dy"} <= set(a):
        raise ProfileError("The data file has no t_us, dx, dy arrays.")
    canvas = doc.get("canvas") if isinstance(doc.get("canvas"), dict) else {}
    meta = {"theme": doc.get("theme", ""), "seed": doc.get("seed", 0), "nominal_hz": doc.get("nominal_hz", 1000),
            "measured_hz": doc.get("measured_hz", 0), "capture_mode": doc.get("capture_mode", "imported"),
            "px_per_count": doc.get("px_per_count"), "canvas": canvas, "start_unix_ns": doc.get("start_unix_ns", 0),
            "created_at": doc.get("created_at", "")}
    meta.update(doc.get("extra") if isinstance(doc.get("extra"), dict) else {})
    targets = [t for t in (doc.get("targets") or []) if isinstance(t, dict)]
    rec = build_recording(a["t_us"], a["dx"], a["dy"], a.get("buttons"), a.get("event_type"), a.get("cx"), a.get("cy"),
                          meta, targets)
    rec.segments = [s for s in (doc.get("segments") or []) if isinstance(s, dict)]
    rec.name = os.path.splitext(os.path.basename(json_path))[0]
    return rec


def list_profiles(folder: Optional[str] = None) -> List[dict]:
    """``[{name, created_at, theme, summary}]`` for every readable package (newest first). Bad files are skipped."""
    folder = folder or profiles_dir()
    rows = []
    try:
        names = [f for f in os.listdir(folder) if f.lower().endswith(".json")]
    except OSError:
        return []
    for f in names:
        try:
            doc = _read_json(os.path.join(folder, f))
        except ProfileError:
            continue
        if doc.get("kind") != KIND or not isinstance((doc.get("data") or {}).get("file"), str):
            continue
        base = os.path.splitext(f)[0]
        if not os.path.isfile(os.path.join(folder, base + ".npz")):
            continue
        rows.append({"name": base, "created_at": str(doc.get("created_at", "")), "theme": str(doc.get("theme", "")),
                     "summary": doc.get("summary") if isinstance(doc.get("summary"), dict) else {}})
    rows.sort(key=lambda r: r["created_at"], reverse=True)
    return rows


def delete_profile(name: str, folder: Optional[str] = None) -> bool:
    folder = folder or profiles_dir()
    name = sanitize_name(name)
    gone = False
    for ext in (".json", ".npz"):
        try:
            os.remove(os.path.join(folder, name + ext))
            gone = True
        except OSError:
            pass
    return gone


# ---------------------------------------------------------------------------------------------------------------------
# Importers
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class ImportResult:
    recording: Recording
    notes: List[str]
    source: str


_TIME_COLS = {"t_us": 1.0, "time_us": 1.0, "timestamp_us": 1.0, "t_ms": 1000.0, "time_ms": 1000.0, "timestamp_ms": 1000.0,
              "t": 1000.0, "time": 1000.0, "t_s": 1e6, "time_s": 1e6}
_DX_COLS = ("dx", "x")
_DY_COLS = ("dy", "y")
_EVENT_NAMES = {"move": EVENT_MOVE, "down": EVENT_DOWN, "up": EVENT_UP, "wheel": EVENT_WHEEL,
                "0": EVENT_MOVE, "1": EVENT_DOWN, "2": EVENT_UP, "3": EVENT_WHEEL}


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def parse_csv(text: str, rate_hz: float = 1000.0) -> Tuple[Recording, List[str]]:
    notes: List[str] = []
    rows = [r for r in csv.reader(io.StringIO(text)) if r and any(c.strip() for c in r)]
    if len(rows) < 3:
        raise ProfileError("The CSV has too few rows.")
    header = None
    if not all(_is_number(c.strip()) for c in rows[0]):
        header = [c.strip().lower() for c in rows[0]]
        rows = rows[1:]
    if len(rows) > MAX_SAMPLES:
        raise ProfileError(f"Too many rows ({len(rows)}); the limit is {MAX_SAMPLES}.")
    if header:
        def col(names):
            for nme in names:
                if nme in header:
                    return header.index(nme)
            return -1
        tcol = next((header.index(c) for c in header if c in _TIME_COLS), -1)
        scale = _TIME_COLS[header[tcol]] if tcol >= 0 else 1.0
        dxc, dyc = col(_DX_COLS), col(_DY_COLS)
        bc, ec = col(("buttons", "button", "btn")), col(("event_type", "event", "type"))
        if dxc < 0 or dyc < 0:
            raise ProfileError("The CSV needs dx and dy columns.")
    else:
        width = len(rows[0])
        if width == 3:
            tcol, dxc, dyc, scale, bc, ec = 0, 1, 2, 1000.0, -1, -1
            notes.append("No header: assumed columns t_ms, dx, dy.")
        elif width == 2:
            tcol, dxc, dyc, scale, bc, ec = -1, 0, 1, 1.0, -1, -1
            notes.append(f"No header and no time column: assumed dx, dy at {rate_hz:g} Hz.")
        else:
            raise ProfileError("A CSV without a header must have 2 (dx, dy) or 3 (t_ms, dx, dy) columns.")
    t, dx, dy, bt, ev = [], [], [], [], []
    bad = 0
    for i, r in enumerate(rows):
        try:
            row = (float(r[tcol]) * scale if tcol >= 0 else i * 1e6 / rate_hz, float(r[dxc]), float(r[dyc]),
                   int(float(r[bc])) if bc >= 0 and r[bc].strip() else 0,
                   _EVENT_NAMES.get(r[ec].strip().lower(), EVENT_MOVE) if ec >= 0 else EVENT_MOVE)
        except (ValueError, IndexError):
            bad += 1
            continue
        t.append(row[0]); dx.append(row[1]); dy.append(row[2]); bt.append(row[3]); ev.append(row[4])
    if bad / max(1, len(rows)) > MAX_BAD_ROW_FRACTION:
        raise ProfileError(f"{bad} of {len(rows)} rows could not be read.")
    if bad:
        notes.append(f"{bad} unreadable row(s) skipped.")
    if any(abs(v - round(v)) > 1e-6 for v in dx[:1000] + dy[:1000]):
        notes.append("Non-integer deltas were rounded to whole counts.")
    return build_recording(t, dx, dy, bt, ev, meta={"capture_mode": "imported"}, rebase=True), notes


def parse_npz(path: str) -> Tuple[Recording, List[str]]:
    a = _arrays_from_npz(path)
    notes: List[str] = []
    if {"t_us", "dx", "dy"} <= set(a):
        rec = build_recording(a["t_us"], a["dx"], a["dy"], a.get("buttons"), a.get("event_type"), a.get("cx"), a.get("cy"),
                              meta={"capture_mode": "imported"}, rebase=True)
        return rec, notes
    if "raw_dxdy" in a and a["raw_dxdy"].ndim == 2 and a["raw_dxdy"].shape[1] == 2:
        raw = a["raw_dxdy"]
        notes.append("1 kHz per-millisecond ticks (ABCurves-style raw_dxdy): timestamps were generated at 1 ms steps.")
        rec = build_recording(np.arange(raw.shape[0]) * 1000.0, raw[:, 0], raw[:, 1], meta={"capture_mode": "imported"},
                              rebase=True)
        return rec, notes
    raise ProfileError("The NPZ needs t_us, dx, dy arrays (or an ABCurves-style raw_dxdy array).")


def import_file(path: str) -> ImportResult:
    """Read a profile package (.json), a standalone .npz or a .csv. Raises ``ProfileError`` with a readable message."""
    if not os.path.isfile(path):
        raise ProfileError("The file does not exist.")
    ext = os.path.splitext(path)[1].lower()
    base = os.path.splitext(os.path.basename(path))[0]
    if ext == ".json":
        rec = load_package(path)
        return ImportResult(rec, [], base)
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise ProfileError("The file is larger than 50 MB.")
    if ext == ".npz":
        rec, notes = parse_npz(path)
    elif ext == ".csv":
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
                text = f.read()
        except OSError as e:
            raise ProfileError(f"Cannot read the file: {e.strerror or e}")
        rec, notes = parse_csv(text)
    else:
        raise ProfileError("Choose a .json, .npz or .csv file.")
    rec.meta.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
    rec.name = sanitize_name(base)
    return ImportResult(rec, notes, base)
