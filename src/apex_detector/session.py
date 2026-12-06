"""Sequential replay analysis with checkpoint/resume and JSON + CSV export."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .analyzer import Analyzer
from .config import DetectorConfig
from .fusion import Observation
from .history import ChangeEvent, History
from .tracker import State, Tracker
from .video.source import open_source

CHECKPOINT = "progress.json"


class CheckpointMismatch(RuntimeError):
    """A checkpoint exists but belongs to a different recording or configuration."""


@dataclass
class SessionResult:
    history: History
    state: State
    frames_analyzed: int
    last_ts_s: float
    done: bool                       # False if interrupted
    resumed_from_frame: Optional[int] = None
    json_path: str = ""
    csv_path: str = ""


def _atomic_write(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def read_checkpoint(out_dir: str) -> Optional[dict]:
    path = os.path.join(out_dir, CHECKPOINT)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("version") == 1 else None


def _check_checkpoint(cp: dict, fingerprint: str, cfg: DetectorConfig) -> None:
    if cp.get("fingerprint") != fingerprint:
        raise CheckpointMismatch("checkpoint is for a different recording (use --restart to start over)")
    if cp.get("config_digest") != cfg.digest():
        raise CheckpointMismatch("checkpoint was made with different detector settings (use --restart)")


def run_analysis(spec: str, cfg: DetectorConfig, analyzer: Analyzer, out_dir: str, restart: bool = False,
                 on_update: Optional[Callable[[Observation, State, list[ChangeEvent]], None]] = None,
                 should_stop: Optional[Callable[[], bool]] = None) -> SessionResult:
    """Analyse ``spec`` (file path or ``udp://host:port``) and write ``detections.json/.csv`` to ``out_dir``.

    A valid checkpoint is resumed automatically (files only); ``restart=True`` discards it.
    """
    os.makedirs(out_dir, exist_ok=True)
    is_stream = spec.lower().startswith("udp://")
    cp_path = os.path.join(out_dir, CHECKPOINT)
    cp = None if (restart or is_stream) else read_checkpoint(out_dir)
    if restart and os.path.exists(cp_path):
        os.remove(cp_path)

    source = open_source(spec, cfg, start_frame=0)
    fingerprint = source.fingerprint()
    tracker, history = Tracker(cfg), History()
    frames, last_ts, last_idx, resumed = 0, 0.0, -1, None

    if cp is not None:
        try:
            _check_checkpoint(cp, fingerprint, cfg)
        except CheckpointMismatch:
            source.close()
            raise
        tracker.load(cp.get("tracker", {}))
        history = History([ChangeEvent.from_dict(e) for e in cp.get("events", [])])
        frames, last_ts, last_idx = int(cp.get("frames", 0)), float(cp.get("last_ts_s", 0.0)), int(cp.get("last_idx", -1))
        if cp.get("done"):
            source.close()
            return _finish(history, tracker, cfg, out_dir, spec, frames, last_ts, True, last_idx, fingerprint)
        resumed = last_idx + 1
        source.close()
        source = open_source(spec, cfg, start_frame=resumed)

    last_cp = last_ts
    done = True
    try:
        for fr in source:
            if should_stop is not None and should_stop():
                done = False
                break
            obs = analyzer.analyze(fr.image, fr.ts_s, fr.index)
            events = tracker.update(obs)
            history.extend(events)
            frames, last_ts, last_idx = frames + 1, fr.ts_s, fr.index
            if on_update is not None:
                on_update(obs, tracker.state(), events)
            if fr.ts_s - last_cp >= cfg.checkpoint_every_s and not is_stream:
                _write_checkpoint(cp_path, fingerprint, cfg, tracker, history, frames, last_ts, last_idx, False)
                last_cp = fr.ts_s
    except KeyboardInterrupt:
        done = False
    finally:
        source.close()

    if done:
        history.extend(tracker.finish())
    result = _finish(history, tracker, cfg, out_dir, spec, frames, last_ts, done, last_idx, fingerprint, resumed)
    if not is_stream:
        _write_checkpoint(cp_path, fingerprint, cfg, tracker, history, frames, last_ts, last_idx, done)
    return result


def _write_checkpoint(path, fingerprint, cfg, tracker, history, frames, last_ts, last_idx, done) -> None:
    _atomic_write(path, json.dumps({
        "version": 1, "fingerprint": fingerprint, "config_digest": cfg.digest(), "done": done,
        "frames": frames, "last_ts_s": last_ts, "last_idx": last_idx,
        "tracker": tracker.to_dict(), "events": [e.row() for e in history.events],
    }))


def _finish(history, tracker, cfg, out_dir, spec, frames, last_ts, done, last_idx, fingerprint,
            resumed=None) -> SessionResult:
    meta = {"source": spec, "fingerprint": fingerprint, "frames_analyzed": frames,
            "duration_analyzed_s": round(last_ts, 3), "complete": done, "config": cfg.to_dict(),
            "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    jp, cp = history.export(out_dir, meta, end_ts=last_ts)
    return SessionResult(history, tracker.state(), frames, last_ts, done, resumed, jp, cp)
