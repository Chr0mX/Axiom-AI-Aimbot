"""Scripted 'player' for the Mouse Profile tests: drives a RecorderSession through a FakeInputSource.

The player moves the virtual cursor to each target along a minimum-jerk path in whole counts (1 count = 1 px at
``px_per_count`` 1.0), clicks, and repeats until the session ends. Deterministic for a given seed.
"""
import math

from core.mouse_recorder import FakeInputSource, RecorderSession, FINISHED

NS_MS = 1_000_000


def simulate_session(theme="range_grid", seconds=8.0, seed=5, width=1280, height=720, px_per_count=1.0, countdown_s=0.0):
    now = [10_000_000_000]                         # arbitrary clock origin (ns)
    sess = RecorderSession(theme=theme, duration_s=seconds, px_per_count=px_per_count, width=width, height=height,
                           seed=seed, countdown_s=countdown_s, clock=lambda: now[0],
                           wall_clock=lambda: 1_700_000_000_000_000_000, capacity=400_000)
    src = FakeInputSource()
    src.start(sess.buffer)
    sess.start()
    if countdown_s > 0:
        now[0] += int(countdown_s * 1e9) + NS_MS
        sess.tick()

    def step(dx=0, dy=0, flags=0):
        now[0] += NS_MS
        if dx or dy or flags:
            src.feed(now[0], dx, dy, flags)
        sess.tick()

    while sess.state != FINISHED:
        sess.field.update(0.0)
        if not sess.field.targets:
            break
        tg = min(sess.field.targets, key=lambda t: math.hypot(t.x - sess.cursor[0], t.y - sess.cursor[1]))
        x0, y0 = sess.cursor
        vx, vy = (tg.x - x0) / px_per_count, (tg.y - y0) / px_per_count
        dist = math.hypot(vx, vy)
        n = int(200 + dist * 0.35)
        px = py = 0
        for k in range(1, n + 1):
            tau = k / n
            s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            ix, iy = round(vx * s), round(vy * s)
            step(ix - px, iy - py)
            px, py = ix, iy
            if sess.state == FINISHED:
                break
        if sess.state == FINISHED:
            break
        for _ in range(60):
            step()
        step(0, 0, 0x1)                              # left down
        for _ in range(50):
            step()
        step(0, 0, 0x2)                              # left up
        for _ in range(80):
            step()
    if sess.state != FINISHED:
        sess.stop("timer")
    return sess
