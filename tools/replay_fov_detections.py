"""Replay recorded detections through the FOV / lock code of one checkout and report tracking quality.

Synthetic traces (``tools/bench_fov_modes.py``) only model Gaussian detector noise.  This tool takes the detections
a real model produced on your own gameplay recording and runs the *real* ``compute_effective_fov()`` / FOV filter /
``select_target()`` / ``TargetTracker`` over them, in the order ``ai_loop.py`` uses them, with your preset.  Two
checkouts (``--src``) see identical input, so a before/after is a like-for-like comparison.

    # 1. record detections once (any gameplay clip; uses onnxruntime on the CPU and the app's own decode helpers)
    python tools/replay_fov_detections.py record --video clip.mp4 --model Model/your.onnx --out det.json

    # 2. replay them with a preset (user/presets/NAME.json or a full config), per checkout
    python tools/replay_fov_detections.py replay --detections det.json --preset TEST1.json --json new.json
    python tools/replay_fov_detections.py replay --detections det.json --preset TEST1.json \
        --src /path/to/older/worktree/src --json old.json
    #    same detections, another FOV mode (adaptive / dynamic / fixed / off):
    python tools/replay_fov_detections.py replay --detections det.json --preset TEST1.json --mode fixed

    # 3. side by side
    python tools/replay_fov_detections.py compare old.json new.json

The replay is open loop: the crosshair stays at the recorded frame centre (the camera movement is already in the
recorded boxes), so the numbers describe candidate inclusion, lock continuity and FOV radius, not the PID or the
predictor.  Metrics: ``fov_w_*`` (radius), ``fov_w_reversals`` (direction changes of the radius), ``inclusion_flips``
(a detection that is tracked frame to frame entering/leaving the candidate list), ``lock_ids`` / ``lock_losses``
(locks created / locked-to-nothing transitions), ``selected_jumps`` (the selected box moving by more than its own
width between consecutive frames: a different target or a box that jumped), ``selected_none`` (frames with
detections but no selection).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
IOU_TRACK = 0.3


# ── record ────────────────────────────────────────────────────────────────────────────────────

def record(args) -> int:
    import cv2
    import numpy as np  # noqa: F401  (cv2 needs it)
    import onnxruntime as ort
    sys.path.insert(0, os.path.abspath(args.src))
    from core.inference import (detect_end2end_output, non_max_suppression, postprocess_outputs,
                                preprocess_image)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("cannot open video", args.video)
        return 2
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.0
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = int(args.input_size or (inp.shape[2] if isinstance(inp.shape[2], int) else 640))
    e2e = detect_end2end_output(sess)
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and idx >= args.max_frames):
            break
        h, w = frame.shape[:2]
        side = int(args.crop or min(w, h))
        left, top = max(0, (w - side) // 2), max(0, (h - side) // 2)
        region = frame[top:top + side, left:left + side]
        bgra = cv2.cvtColor(region, cv2.COLOR_BGR2BGRA)
        tensor, scale, pad_x, pad_y = preprocess_image(bgra, size, fast_resize=region.shape[0] == region.shape[1])
        out = sess.run(None, {inp.name: tensor})
        boxes, confs, cls = postprocess_outputs(out, side, side, size, args.min_conf, left, top,
                                                letterbox_scale=scale, letterbox_pad_x=pad_x,
                                                letterbox_pad_y=pad_y, is_end2end=e2e)
        boxes, confs, cls = non_max_suppression(boxes, confs, class_ids=cls)
        frames.append({"t": idx / fps, "boxes": [[round(float(v), 2) for v in b] for b in boxes],
                       "conf": [round(float(c), 4) for c in confs], "cls": [int(c) for c in cls]})
        idx += 1
    json.dump({"fps": fps, "crosshair": [w / 2.0, h / 2.0], "frame_size": [w, h], "model": os.path.basename(args.model),
               "frames": frames}, open(args.out, "w"))
    print(f"recorded {len(frames)} frames, {sum(1 for f in frames if f['boxes'])} with detections -> {args.out}")
    return 0


# ── replay ────────────────────────────────────────────────────────────────────────────────────

def _iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def build_config(core_config, preset_path, mode, screen, dynamic_variant=None, radius_control=None):
    """A ``Config`` from a preset / config file (any layout ``from_dict`` reads), optionally with another FOV mode."""
    with mock.patch.object(core_config, "_get_screen_size", return_value=screen):
        cfg = core_config.Config()
    data = json.load(open(preset_path)) if preset_path else {}
    cfg.from_dict(data.get("settings", data) if isinstance(data, dict) else {})
    if mode:
        from core import fov_mode
        fov_mode.apply_mode(cfg, mode)
    if radius_control is not None:
        cfg.fov_radius_control_enabled = bool(radius_control)   # Adaptive/Dynamic only; an older checkout ignores it
    if dynamic_variant:
        cfg.fov_dynamic_variant = dynamic_variant      # only read in Dynamic; an older checkout simply ignores it
    return cfg


def replay(args) -> int:
    sys.path.insert(0, os.path.abspath(args.src))
    from core import ai_loop_utils as U
    from core import config as core_config
    from core import target_tracking as T
    from core.ai_loop_state import LoopState
    det = json.load(open(args.detections))
    cx, cy = det.get("crosshair", [320.0, 320.0])
    fs = det.get("frame_size") or [int(cx * 2), int(cy * 2)]
    cfg = build_config(core_config, args.preset, args.mode, (int(fs[0]), int(fs[1])), getattr(args, "dynamic_variant", None),
                       {"on": True, "off": False}.get(getattr(args, "radius_control", None)))
    hyst = getattr(U, "filter_boxes_with_hysteresis", None)
    use_hyst = hyst is not None and getattr(U, "boundary_hysteresis_active", lambda c: False)(cfg)
    st = LoopState()
    st.tracker = T.TargetTracker()
    t0 = det["frames"][0]["t"] if det["frames"] else 0.0
    base = 1000.0
    widths, prev_raw, prev_in = [], [], []
    flips = lock_losses = jumps = none_sel = frames_with_det = 0
    was_locked, prev_sel, max_lock = False, None, 0
    sticky = bool(getattr(cfg, "sticky_lock_enabled", False))
    for fr in det["frames"]:
        now = base + fr["t"] - t0
        boxes, confs = [list(map(float, b)) for b in fr["boxes"]], list(map(float, fr["conf"]))
        w, h = U.compute_effective_fov(cfg, st, now)
        cfg.fov_effective_size, cfg.fov_effective_height = w, h
        widths.append(w)
        if use_hyst:
            kb, kc = hyst(boxes, confs, cx, cy, w, cfg, h, st, now)
        else:
            kb, kc = U.filter_boxes_by_fov(boxes, confs, cx, cy, w, cfg, fov_height=h)
        kept = [any(b is k or b == k for k in kb) for b in boxes]
        # inclusion flips of detections that exist in two consecutive frames
        for i, b in enumerate(boxes):
            best, bi = 0.0, -1
            for j, p in enumerate(prev_raw):
                v = _iou(b, p)
                if v > best:
                    best, bi = v, j
            if bi >= 0 and best >= IOU_TRACK and prev_in[bi] != kept[i]:
                flips += 1
        prev_raw, prev_in = boxes, kept
        if boxes:
            frames_with_det += 1
        sel = None
        if kb:
            valid = []
            for b, c in zip(kb, kc):
                tx, ty = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                valid.append(((tx - cx) ** 2 + (ty - cy) ** 2, c, tx, ty, b))
            mode = str(getattr(cfg, "target_priority_mode", "distance"))
            wgt = float(getattr(cfg, "target_priority_confidence_weight", 0.5))
            if mode == "confidence":
                valid.sort(key=lambda x: -x[1])
            elif mode == "composite":
                valid.sort(key=lambda x: x[0] * (1.0 - x[1] * wgt))
            else:
                valid.sort(key=lambda x: x[0])
            if sticky:
                st.tracker.expire(now, T.lost_timeout_s(cfg))
                pick, cont = T.select_target(valid, locked_box=st.locked_box, tracker=st.tracker, config=cfg, now=now,
                                             iou_thresh=0.3, norm=max(float(cfg.fov_size), 1.0) * 0.5)
            else:
                pick, cont = valid[0], False
            if pick is not None:
                prev_box = st.locked_box
                same = cont or (prev_box is not None and T.box_iou(prev_box, pick[4]) >= 0.3)
                st.tracker.on_match(now, pick[4], pick[1], same_target=same, edge_ratio=T.edge_ratio(
                    pick[4], cx, cy, w, h, bool(getattr(cfg, "fov_circle_filter_enabled", False))))
                st.locked_box = pick[4]
                sel = pick[4]
        if sel is None:
            if kb:
                none_sel += 1
            if sticky:
                T.hold_lock_on_miss(st.tracker, cfg, now, st.locked_box is not None)
                if st.tracker.lost_duration(now) >= T.persistence_s(cfg):
                    st.locked_box = None
            else:
                st.tracker.release(now)
                st.locked_box = None
        if was_locked and sel is None:
            lock_losses += 1
        if sel is not None and prev_sel is not None:
            width = max(1.0, sel[2] - sel[0])
            if math.hypot((sel[0] + sel[2]) / 2 - (prev_sel[0] + prev_sel[2]) / 2,
                          (sel[1] + sel[3]) / 2 - (prev_sel[1] + prev_sel[3]) / 2) > width:
                jumps += 1
        was_locked, prev_sel = sel is not None, sel
        max_lock = max(max_lock, st.tracker.lock_id)
    rev, last = 0, 0
    for a, b in zip(widths, widths[1:]):
        if a != b:
            s = 1 if b > a else -1
            rev += 1 if last and s != last else 0
            last = s
    n = max(1, len(widths))
    res = {"frames": len(widths), "frames_with_detections": frames_with_det, "mode": str(getattr(cfg, "fov_shrink_mode", "?"))
           if getattr(cfg, "fov_reduce_on_target_enabled", False) else "off", "hysteresis": bool(use_hyst),
           "fov_w_min": min(widths, default=0), "fov_w_max": max(widths, default=0),
           "fov_w_mean": round(sum(widths) / n, 2),
           "fov_w_step_mean": round(sum(abs(a - b) for a, b in zip(widths, widths[1:])) / max(1, n - 1), 3),
           "fov_w_reversals": rev, "inclusion_flips": flips, "lock_ids": max_lock, "lock_losses": lock_losses,
           "selected_jumps": jumps, "selected_none": none_sel}
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    for k, v in res.items():
        print(f"  {k:24s} {v}")
    return 0


def compare(args) -> int:
    a, b = json.load(open(args.before)), json.load(open(args.after))
    print(f"{'metric':24s} {'before':>10s} {'after':>10s}")
    for k in a:
        if k in b and isinstance(a[k], (int, float)) and not isinstance(a[k], bool):
            tag = "" if a[k] == b[k] else ("  (lower)" if b[k] < a[k] else "  (higher)")
            print(f"{k:24s} {a[k]:>10} {b[k]:>10}{tag}")
        elif k in b and a[k] != b[k]:
            print(f"{k:24s} {a[k]!s:>10} {b[k]!s:>10}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_src = os.path.join(HERE, "..", "src")
    r = sub.add_parser("record")
    r.add_argument("--video", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--src", default=default_src)
    r.add_argument("--crop", type=int, help="centre square crop side in px (default: the shorter frame side)")
    r.add_argument("--input-size", type=int)
    r.add_argument("--min-conf", type=float, default=0.3)
    r.add_argument("--max-frames", type=int, default=0)
    p = sub.add_parser("replay")
    p.add_argument("--detections", required=True)
    p.add_argument("--preset", help="preset or config JSON (default: built-in defaults)")
    p.add_argument("--mode", choices=("off", "fixed", "adaptive", "dynamic"), help="override the FOV mode")
    p.add_argument("--radius-control", choices=("on", "off"), help="FOV Radius switch (Adaptive/Dynamic only; off = full-size FOV)")
    p.add_argument("--dynamic-variant", choices=("new", "old"), help="Dynamic Signals override (Dynamic mode only)")
    p.add_argument("--src", default=default_src, help="src directory of the checkout to replay with")
    p.add_argument("--json")
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    args = ap.parse_args()
    return {"record": record, "replay": replay, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
