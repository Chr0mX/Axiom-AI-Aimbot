"""MAKCU V4 `km.getpos()` probe: can the pointer estimate stand in for a movement stream?

MAKCU V4 has no movement stream (only buttons). `km.getpos()` (V4.026+) answers with the firmware's estimate of the
pointer position, "from every mouse report the PC accepted, clamped to the screen". Polling it and differencing the
answers would give movement at the poll rate, but only if (a) the poll rate is high enough, (b) the estimate is raw counts
and not accelerated, and (c) clamping does not eat the movement. This script measures (a) and shows what (b) looks like;
it only reads, apart from one `km.screen(w, h)` (enlarge the virtual screen so nothing clamps, restored afterwards).

    python tools/makcu_getpos_probe.py [--port COM5] [--seconds 10]

Move the mouse plugged into the MAKCU normally while it runs, including one long sweep to the right and back. Paste the
printed report. Nothing is written to disk and no mouse movement or click is sent.
"""
import argparse
import os
import re
import statistics
import sys
import time

_src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(_src, "python", "dependencies"))
sys.path.insert(0, _src)

_POS = re.compile(r"km\.getpos\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
_SCREEN = re.compile(r"km\.screen\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def parse_getpos(text):
    """``(x, y)`` from a ``km.getpos(x,y)`` reply, or None."""
    m = _POS.search(text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_screen(text):
    m = _SCREEN.search(text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def ask(ser, command, timeout=0.2, clock=time.perf_counter):
    """Send one ASCII command and read until the ``>>>`` prompt (or the timeout). Returns (reply, seconds)."""
    ser.reset_input_buffer()
    t0 = clock()
    ser.write((command + "\r\n").encode("ascii"))
    buf = b""
    while clock() - t0 < timeout:
        n = getattr(ser, "in_waiting", 0)
        if n:
            buf += ser.read(n)
            if b">>>" in buf:
                break
        else:
            time.sleep(0.0002)
    return buf.decode("ascii", errors="ignore"), clock() - t0


def summarize(samples, failures=0):
    """``samples`` = [(t_s, x, y, round_trip_s)]. Returns a dict of what the poll rate and the estimate look like."""
    out = {"polls": len(samples), "failed": int(failures)}
    if len(samples) < 2:
        return out
    t = [s[0] for s in samples]
    dt = [b - a for a, b in zip(t, t[1:]) if b > a]
    rt = sorted(s[3] for s in samples)
    xs, ys = [s[1] for s in samples], [s[2] for s in samples]
    dxs = [b - a for a, b in zip(xs, xs[1:])]
    dys = [b - a for a, b in zip(ys, ys[1:])]
    moving = [1 for a, b in zip(dxs, dys) if a or b]
    span = t[-1] - t[0]
    out.update({
        "seconds": round(span, 2), "poll_hz": round(len(samples) / span, 1) if span > 0 else 0.0,
        "gap_median_ms": round(statistics.median(dt) * 1000, 3) if dt else None,
        "gap_p95_ms": round(sorted(dt)[int(len(dt) * 0.95)] * 1000, 3) if dt else None,
        "round_trip_median_ms": round(statistics.median(rt) * 1000, 3),
        "round_trip_p95_ms": round(rt[int(len(rt) * 0.95)] * 1000, 3),
        "polls_with_movement": len(moving), "net_dx": xs[-1] - xs[0], "net_dy": ys[-1] - ys[0],
        "path_dx": sum(abs(v) for v in dxs), "path_dy": sum(abs(v) for v in dys),
        "max_step": max([abs(v) for v in dxs + dys] or [0]),
        "x_range": (min(xs), max(xs)), "y_range": (min(ys), max(ys)),
    })
    return out


def run_probe(ser, seconds=10.0, screen=32767, clock=time.perf_counter, log=print):
    """Poll ``km.getpos()`` for ``seconds``. Restores the virtual screen size afterwards. Returns (samples, failures, info)."""
    info = {}
    ver, _ = ask(ser, "km.version()")
    info["version_reply"] = ver.strip()[:80]
    old, _ = ask(ser, "km.screen()")
    old_size = parse_screen(old)
    info["screen_before"] = old_size
    if screen:
        ask(ser, f"km.screen({screen},{screen})")
    samples, failures, raw = [], 0, []
    t_start = clock()
    while clock() - t_start < seconds:
        reply, rt = ask(ser, "km.getpos()", timeout=0.05, clock=clock)
        pos = parse_getpos(reply)
        if pos is None:
            failures += 1
            if len(raw) < 5:
                raw.append(reply.strip()[:80])
            continue
        samples.append((clock() - t_start, pos[0], pos[1], rt))
    if old_size:
        ask(ser, f"km.screen({old_size[0]},{old_size[1]})")
    info["unparsed_examples"] = raw
    return samples, failures, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="COM port (default: the highest-numbered one)")
    ap.add_argument("--baud", type=int, default=4_000_000)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--screen", type=int, default=32767, help="virtual screen size to set while probing (0 = leave)")
    args = ap.parse_args(argv)
    import serial
    from serial.tools import list_ports
    port = args.port
    if not port:
        ports = sorted(list_ports.comports(), key=lambda p: int(re.search(r"(\d+)$", p.device).group(1)) if re.search(r"(\d+)$", p.device) else 0,
                       reverse=True)
        if not ports:
            print("No COM ports found.")
            return 1
        port = ports[0].device
    print(f"Opening {port} at {args.baud} baud. Move the mouse for {args.seconds:g} s, including a long sweep right and back.")
    ser = serial.Serial(port, args.baud, timeout=0.05)
    try:
        samples, failures, info = run_probe(ser, args.seconds, args.screen)
    finally:
        ser.close()
    report = summarize(samples, failures)
    print("\n=== km.getpos probe report ===")
    for k, v in {**info, **report}.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
