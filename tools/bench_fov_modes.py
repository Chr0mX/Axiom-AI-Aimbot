"""FOV modes benchmark: Fixed / Adaptive / Dynamic / Anchor on the same synthetic traces.

    python tools/bench_fov_modes.py                         # human-readable report for this checkout
    python tools/bench_fov_modes.py --json out.json         # also write the numbers
    python tools/bench_fov_modes.py --src /path/to/other/src --json before.json
    python tools/bench_fov_modes.py --compare before.json   # this checkout vs a recorded run (before/after)

The traces come from ``tests/fov_sim.py`` (deterministic seeds, the real ``compute_effective_fov()`` /
``update_anchor_fov()`` / ``TargetTracker`` in the order ``ai_loop.py`` runs them).  ``--src`` points the
same harness at another checkout's ``src`` (e.g. a ``git worktree`` of an older commit) so a before/after
comparison uses identical inputs.  The boundary rows count how often a detection sitting on the FOV edge enters or
leaves the candidate list (older checkouts without the hysteresis band report the plain filter).  ``--trace FILE`` additionally writes one Anchor stationary trace as CSV
(true position, final FOV centre, width) for plotting.  Pure Python, no GPU/Qt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(HERE, "..", "src"), help="src directory to benchmark")
    ap.add_argument("--json", help="write the metrics to this file")
    ap.add_argument("--compare", help="a --json file recorded earlier: print before/after")
    ap.add_argument("--trace", help="write an Anchor stationary trace as CSV")
    return ap.parse_args()


def run_all(fs):
    out = {}
    all_modes = tuple(fs.MODES) + ("anchor_smart",)       # Anchor with Smart Centre Tracking on

    def sim(mode, *a, **kw):
        if mode == "anchor_smart":
            kw["cfg"] = fs.make_cfg("anchor", afov_smart_tracking=True)
            mode = "anchor"
        return fs.simulate(mode, *a, **kw)

    def put(scenario, mode, **metrics):
        out.setdefault(scenario, {})[mode] = {k: (round(v, 3) if isinstance(v, float) and math.isfinite(v) else v)
                                              for k, v in metrics.items()}

    # 1. stationary target, white detector noise, three frame rates, a centred and a mid-FOV target
    for fps in (30, 60, 144):
        for name, x in (("dx10", 330.0), ("dx50", 370.0)):
            for mode in all_modes:
                m = fs.still_metrics(sim(mode, fs.still(x, 320.0), fps=fps, secs=8))
                put(f"still_white_{fps}fps_{name}", mode, width_range=m["w_range"], width_mean=(m["w_min"] + m["w_max"]) / 2,
                    c_std=max(m["cx_std"], m["cy_std"]), c_step=m["c_step"])
    # 2. other noise shapes (centre jitter of Anchor is dominated by correlated noise)
    for kind in ("ar1", "bimodal", "quant"):
        for mode in all_modes:
            m = fs.still_metrics(sim(mode, fs.still(370.0, 320.0), noise=(kind, 1.5)))
            put(f"still_{kind}_60fps_dx50", mode, width_range=m["w_range"], c_std=max(m["cx_std"], m["cy_std"]),
                c_step=m["c_step"])
    # 3. Dynamic / Adaptive must not read detector noise as motion (frame-rate independence)
    for sigma in (1.0, 2.0, 3.0):
        for fps in (30, 60, 144):
            for mode in ("adaptive", "dynamic"):
                m = fs.still_metrics(fs.simulate(mode, fs.still(330.0, 320.0), fps=fps, secs=8, noise=("white", sigma)))
                put(f"noise_sigma{sigma:g}_{fps}fps_dx10", mode, width_min=m["w_min"], width_max=m["w_max"])
    # 4. genuine movement must still be followed / reacted to
    sweep = lambda el: (320.0 + 60.0 * math.sin(2 * math.pi * 0.8 * el), 320.0)  # noqa: E731
    for mode in fs.MODES:
        tr = fs.simulate(mode, sweep, secs=8)
        w = tr.w[tr.idx(3.0):]
        put("sweep_0.8Hz_60px", mode, width_min=min(w), width_max=max(w), width_mean=sum(w) / len(w))
    for mode in ("adaptive", "dynamic", "anchor"):
        m = fs.still_metrics(fs.simulate(mode, fs.still(405.0, 320.0), secs=6))
        put("edge_approach_dx85", mode, width_mean=(m["w_min"] + m["w_max"]) / 2)
    # 5. Anchor centre: lag, reversal, switch, irregular frame times
    for label, v in (("slow_20px_s", 20.0), ("sustained_250px_s", 250.0)):
        for smart in (False, True):
            c = fs.make_cfg("anchor", afov_smart_tracking=smart)
            tr = fs.simulate("anchor", fs.constant_velocity(v, x0=150.0), secs=2.4, cfg=c, noise=("white", 1.0))
            put(f"anchor_{label}", "smart" if smart else "default", lag_px=fs.steady_lag(tr, 1.6, 2.2),
                max_step=fs.max_step(tr, 0.5))
    for v in (10.0, 20.0, 50.0):          # slow motion starting from rest: the noise gate holds until the move is clear
        tr = fs.simulate("anchor", lambda el, v=v: (300.0 + max(0.0, el - 3.0) * v, 300.0), secs=6.0,
                         noise=("white", 1.5))
        put(f"anchor_onset_from_rest_{v:g}px_s", "default",
            worst_lag_px=max(tr.tx[i] - tr.cx[i] for i in range(tr.idx(3.0), tr.idx(4.5))))
    rev = fs.reversal(250.0, x0=250.0, t_turn=1.2)
    for smart in (False, True):
        c = fs.make_cfg("anchor", afov_smart_tracking=smart)
        tr = fs.simulate("anchor", rev, secs=3.0, cfg=c, noise=("white", 1.0))
        put("anchor_reversal_250px_s", "smart" if smart else "default",
            turn_latency_s=fs.turn_latency(tr, 1.2), peak_err_px=fs.peak_error(tr, 1.2, 2.2),
            max_step=fs.max_step(tr, 0.5))
    for smart in (False, True):
        c = fs.make_cfg("anchor", afov_smart_tracking=smart)
        p2 = fs.still(470.0, 300.0)
        tr = fs.simulate("anchor", fs.still(300.0, 300.0), secs=3.0, cfg=c, noise=("white", 1.0), switch=(1.0, p2))
        put("anchor_switch_170px", "smart" if smart else "default",
            settle_s=fs.settle_time(tr, 1.0, lambda el: 470.0, tol=8.0), max_step=fs.max_step(tr, 0.5))
    tr = fs.simulate("anchor", fs.constant_velocity(150.0, x0=150.0), secs=4.0, dt_jitter=0.4,
                     stalls={90: 0.12, 150: 0.12}, noise=("white", 1.0))
    put("anchor_irregular_dt", "default", lag_px=fs.steady_lag(tr, 2.0, 3.8), max_step=fs.max_step(tr, 0.5))
    # 6. boundary flicker: a rival detection whose near edge sits at the *current* FOV boundary (+ offset) with white
    #    detector jitter, next to a locked target (so the radius really shrinks).  flips/s = how often it enters or
    #    leaves the candidate list.  Runs the filter the way ai_loop.py does: Adaptive / Dynamic through the hysteresis
    #    band when this checkout has it, every other mode (and older checkouts) through the plain filter.
    import random
    from core import ai_loop_utils as alu
    from core.ai_loop_state import LoopState
    from core.target_tracking import TargetTracker
    gate = getattr(alu, "boundary_hysteresis_active", None)
    hyst = getattr(alu, "filter_boxes_with_hysteresis", None)
    secs, fps, sigma = 8.0, 60.0, 1.5
    for offset in (-1.0, 0.0, 1.0, 2.0):
        for mode in ("fixed", "adaptive", "dynamic"):
            cfg = fs.make_cfg(mode)
            st = LoopState()
            st.tracker = TargetTracker()
            rnd = random.Random(4)
            seq = []
            for i in range(int(secs * fps)):
                t = fs.T0 + i / fps
                w, h = alu.compute_effective_fov(cfg, st, t)
                lx, ly = rnd.gauss(0.0, sigma), rnd.gauss(0.0, sigma)
                lock = [fs.CROSS[0] - 20 + lx, fs.CROSS[1] - 40 + ly, fs.CROSS[0] + 20 + lx, fs.CROSS[1] + 40 + ly]
                st.tracker.on_match(t, lock, 0.9, edge_ratio=0.0, same_target=st.locked_box is not None)
                st.locked_box = lock
                e = fs.CROSS[0] + w / 2.0 + offset + rnd.gauss(0.0, sigma)
                rival = [e, fs.CROSS[1] - 40, e + 40, fs.CROSS[1] + 40]
                args = ([lock, rival], [0.9, 0.9], fs.CROSS[0], fs.CROSS[1], w, cfg)
                if gate is not None and hyst is not None and gate(cfg):
                    boxes, _ = hyst(*args, h, st, t)
                else:
                    boxes, _ = alu.filter_boxes_by_fov(*args, fov_height=h)
                seq.append(any(b is rival for b in boxes))
            seq = seq[int(2.0 * fps):]
            flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
            put(f"boundary_edge{offset:+g}px_sigma1.5", mode, flips_per_s=flips / (len(seq) / fps),
                kept_frac=sum(seq) / len(seq))
    return out


def _fmt(v):
    return "inf" if v == float("inf") else (f"{v:.2f}" if isinstance(v, float) else str(v))


def report(res, base=None):
    for scen, modes in res.items():
        print(f"\n== {scen}")
        for mode, m in modes.items():
            cells = []
            for k, v in m.items():
                if base is not None and scen in base and mode in base[scen] and k in base[scen][mode]:
                    b = base[scen][mode][k]
                    cells.append(f"{k}={_fmt(b)} -> {_fmt(v)}" if b != v else f"{k}={_fmt(v)} (same)")
                else:
                    cells.append(f"{k}={_fmt(v)}")
            print(f"  {mode:9s} " + "  ".join(cells))


def main():
    args = _parse()
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "tests")))
    sys.path.insert(0, os.path.abspath(args.src))
    import fov_sim as fs  # noqa: E402  (tests/fov_sim.py; imports core.* from --src)

    res = run_all(fs)
    base = None
    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as fh:
            base = json.load(fh)
    report(res, base)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    if args.trace:
        tr = fs.simulate("anchor", fs.still(370.0, 320.0), secs=6.0)
        with open(args.trace, "w", encoding="utf-8") as fh:
            fh.write("t,true_x,true_y,centre_x,centre_y,width\n")
            for i in range(len(tr.t)):
                fh.write(f"{tr.t[i] - fs.T0:.4f},{tr.tx[i]:.2f},{tr.ty[i]:.2f},{tr.cx[i]:.3f},{tr.cy[i]:.3f},{tr.w[i]}\n")


if __name__ == "__main__":
    main()
