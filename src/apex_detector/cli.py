"""Command line: calibrate | analyze | build-templates | validate."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from .config import DetectorConfig
from .history import ChangeEvent, format_ts


def _cfg(args) -> DetectorConfig:
    cfg = DetectorConfig.load(getattr(args, "config", "") or "")
    for attr, key in (("sample_fps", "sample_fps"), ("every_n", "sample_every_n"),
                      ("templates", "template_dir"), ("catalog", "catalog_path"), ("profile", "profile_path")):
        v = getattr(args, attr, None)
        if v is not None:
            setattr(cfg, key, v)
    return cfg.validate()


def _load_profile(path: str):
    from .hud import default_profile, load_or_default
    if not os.path.isfile(path):
        print(f"note: no HUD profile at {path}; using the built-in default region guesses "
              f"(run 'calibrate' first for real results)", file=sys.stderr)
        return default_profile()
    return load_or_default(path)


def cmd_calibrate(args) -> int:
    from .hud import calibrate, default_profile, read_frame_at
    cfg = _cfg(args)
    frame = read_frame_at(args.video, args.at)
    base = None
    if os.path.isfile(cfg.profile_path):
        base = _load_profile(cfg.profile_path)
    prof = calibrate(frame, base=base or default_profile(), only=args.only or None)
    prof.save(cfg.profile_path)
    print(f"saved HUD profile -> {cfg.profile_path} (calibrated={prof.calibrated})")
    if prof.missing_required():
        print("missing required regions: " + ", ".join(prof.missing_required()), file=sys.stderr)
        return 1
    return 0


def _line(ev: ChangeEvent) -> str:
    optic = ev.optic if ev.optic_state == "known" else f"<{ev.optic_state}>"
    return (f"{format_ts(ev.ts_s)}  {ev.reason:<14} {ev.slot:<9} {ev.weapon or '-':<20} {optic:<30} "
            f"w={ev.weapon_conf:.2f} o={ev.optic_conf:.2f}")


def _install_mode(args) -> str:
    if getattr(args, "install_ocr", False):
        return "always"
    return "never" if getattr(args, "no_auto_install", False) else "ask"


def cmd_analyze(args) -> int:
    from .analyzer import Analyzer
    from .session import CheckpointMismatch, run_analysis
    cfg = _cfg(args)
    prof = _load_profile(cfg.profile_path)
    analyzer = Analyzer.from_config(cfg, prof, use_ocr=not args.no_ocr, ocr_install=_install_mode(args))
    print(analyzer.describe())
    if analyzer.ocr is None and not len(analyzer.weapon_templates):
        print("warning: no OCR and no weapon templates - nothing can be recognised", file=sys.stderr)

    count = {"n": 0}

    def on_update(obs, state, events):
        count["n"] += 1
        for ev in events:
            print("\r" + " " * 100 + "\r" + _line(ev))
        if sys.stdout.isatty() and count["n"] % 5 == 0:
            opt = state.optic if state.optic_state == "known" else f"<{state.optic_state}>"
            print(f"\r[{format_ts(obs.ts_s)}] {state.weapon or '-'} | {opt} | w={state.weapon_conf:.2f}   ",
                  end="", flush=True)

    out = args.out or "apex_out"
    try:
        res = run_analysis(args.source, cfg, analyzer, out, restart=args.restart, on_update=on_update)
    except CheckpointMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if res.resumed_from_frame is not None:
        print(f"(resumed from frame {res.resumed_from_frame})")
    print(f"\n{'finished' if res.done else 'interrupted'}: {res.frames_analyzed} frames, "
          f"{len(res.history)} change events, final: {res.state.weapon or '-'} / "
          f"{res.state.optic if res.state.optic_state == 'known' else res.state.optic_state}")
    print(f"wrote {res.json_path}\nwrote {res.csv_path}")
    return 0 if res.done else 130


def cmd_build_templates(args) -> int:
    from .analyzer import Analyzer
    from .hud import read_frame_at
    from .recognition.builder import auto_weapon_templates, save_region_sample
    from .recognition.templates import NONE_LABEL
    cfg = _cfg(args)
    analyzer = Analyzer.from_config(cfg, _load_profile(cfg.profile_path), use_ocr=args.auto_weapons,
                                    ocr_install=_install_mode(args))
    if args.auto_weapons:
        saved = auto_weapon_templates(args.video, analyzer, cfg.template_dir, args.max_per_label)
        for name, n in sorted(saved.items()):
            print(f"{name}: {n} sample(s)")
        print(f"{sum(saved.values())} weapon template(s) saved under {cfg.template_dir}/weapons")
        return 0
    if args.at is None or not args.label:
        print("error: give --auto-weapons, or --at <seconds> with --kind and --label", file=sys.stderr)
        return 2
    frame = read_frame_at(args.video, args.at)
    kind = "weapons" if args.kind == "weapon" else "optics"
    label = NONE_LABEL if args.label.lower() in ("none", "empty") and kind == "optics" else args.label
    path = save_region_sample(frame, analyzer, kind, label, cfg.template_dir)
    if path is None:
        print(f"error: the profile has no {'weapon_icon' if kind == 'weapons' else 'optic_icon'} region", file=sys.stderr)
        return 1
    print(f"saved {path}")
    return 0


def cmd_validate(args) -> int:
    from .history import History
    from .validate import evaluate, load_truth
    hist = History.from_json_file(args.events)
    truth = load_truth(args.truth)
    end = max([e.ts_s for e in hist.events] + [t.ts_s for t in truth] + [0.0]) + 5.0
    if args.end is not None:
        end = args.end
    print(evaluate(hist.events, truth, end, args.tolerance).text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="apex_detector",
                                description="Retrospective Apex Legends weapon & optic detection from video.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, video_name="video"):
        sp.add_argument("--config", help="detector config JSON")
        sp.add_argument("--profile", help="HUD profile JSON (default hud_profile.json)")
        sp.add_argument("--templates", help="template directory (default templates)")
        sp.add_argument("--catalog", help="weapon/optic catalogue JSON")

    def ocr_install_args(sp):
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--install-ocr", action="store_true",
                       help="if PaddleOCR is missing, run 'Install PaddleOCR.bat' without asking (Windows)")
        g.add_argument("--no-auto-install", action="store_true",
                       help="never offer to run 'Install PaddleOCR.bat'")

    c = sub.add_parser("calibrate", help="interactively select and save the HUD regions")
    c.add_argument("video")
    c.add_argument("--at", type=float, default=10.0, help="video time (s) of the frame to calibrate on")
    c.add_argument("--only", nargs="*", help="only these regions (weapon_name optic_icon weapon_icon ...)")
    common(c)
    c.set_defaults(fn=cmd_calibrate)

    a = sub.add_parser("analyze", help="analyse a recording (or udp://host:port) and export JSON + CSV")
    a.add_argument("source")
    a.add_argument("--out", help="output directory (default apex_out)")
    a.add_argument("--restart", action="store_true", help="ignore any checkpoint and start over")
    a.add_argument("--no-ocr", action="store_true", help="template matching only")
    ocr_install_args(a)
    a.add_argument("--sample-fps", type=float, default=None, help="analysed frames per video second (0 = all)")
    a.add_argument("--every-n", type=int, default=None, help="analyse every Nth frame (overrides --sample-fps)")
    common(a)
    a.set_defaults(fn=cmd_analyze)

    b = sub.add_parser("build-templates", help="create template images from a recording")
    b.add_argument("video")
    b.add_argument("--auto-weapons", action="store_true", help="save weapon icons wherever OCR is confident")
    b.add_argument("--max-per-label", type=int, default=3)
    ocr_install_args(b)
    b.add_argument("--at", type=float, help="video time (s) of the frame to take one sample from")
    b.add_argument("--kind", choices=["weapon", "optic"], default="optic")
    b.add_argument("--label", help="catalogue name of what is shown ('none' = empty optic slot)")
    common(b)
    b.set_defaults(fn=cmd_build_templates)

    v = sub.add_parser("validate", help="compare a detections.json with a labelled truth CSV")
    v.add_argument("events", help="detections.json written by analyze")
    v.add_argument("truth", help="ground-truth CSV: ts_s,slot,weapon,optic")
    v.add_argument("--tolerance", type=float, default=2.0, help="seconds allowed between true and detected change")
    v.add_argument("--end", type=float, default=None, help="end of the scored range (s)")
    v.set_defaults(fn=cmd_validate)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
