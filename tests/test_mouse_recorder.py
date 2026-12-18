"""Mouse Profile recorder: raw-input parsing, buffer, cursor release, session (core/mouse_recorder.py)."""
import struct

import pytest

from core.mouse_profile import BTN_LEFT, EVENT_DOWN, EVENT_MOVE, EVENT_UP, EVENT_WHEEL
from core.mouse_recorder import (COUNTDOWN, FINISHED, RECORDING, ButtonTracker, EventBuffer, FakeCursorGrab,
                                 FakeInputSource, GrabGuard, RecorderSession, parse_raw_mouse, push_report, RawMouse,
                                 header_size)


def raw_buf(dx, dy, bflags=0, bdata=0, flags=0, hdr=24, dtype=0):
    """A RAWINPUT buffer: RAWINPUTHEADER (hdr bytes) + RAWMOUSE."""
    head = struct.pack("<II", dtype, hdr + 24) + b"\0" * (hdr - 8)
    mouse = struct.pack("<HHHhIiiI", flags, 0, bflags, bdata, 0, dx, dy, 0)
    return head + mouse


class TestParse:
    @pytest.mark.parametrize("hdr", [16, 24])
    def test_relative_move(self, hdr):
        rm = parse_raw_mouse(raw_buf(-7, 12, hdr=hdr), hdr)
        assert (rm.dx, rm.dy, rm.absolute, rm.button_flags) == (-7, 12, False, 0)

    def test_absolute_is_flagged(self):
        assert parse_raw_mouse(raw_buf(100, 100, flags=1), 24).absolute

    def test_buttons_and_wheel(self):
        rm = parse_raw_mouse(raw_buf(0, 0, bflags=0x0401, bdata=-120), 24)
        assert rm.button_flags == 0x0401 and rm.button_data == -120

    def test_not_a_mouse_or_too_short(self):
        assert parse_raw_mouse(raw_buf(1, 1, dtype=1), 24) is None
        assert parse_raw_mouse(b"\0" * 10, 24) is None

    def test_header_size_matches_the_platform(self):
        assert header_size() == (24 if struct.calcsize("P") == 8 else 16)


class TestButtons:
    def test_down_up_mask(self):
        t = ButtonTracker()
        assert t.update(0x1) == [(EVENT_DOWN, BTN_LEFT)]
        assert t.update(0x4) == [(EVENT_DOWN, BTN_LEFT | 2)]
        assert t.update(0x2) == [(EVENT_UP, 2)]
        assert t.update(0x8) == [(EVENT_UP, 0)]

    def test_wheel(self):
        assert ButtonTracker().update(0x400) == [(EVENT_WHEEL, 0)]


class TestBuffer:
    def test_append_publishes_and_overflow_never_grows(self):
        b = EventBuffer(16)
        for i in range(16):
            assert b.append(i, 1, 2, 0, 0)
        assert b.count == 16 and not b.overflow
        assert b.append(99, 1, 1, 0, 0) is False
        assert b.overflow and b.count == 16 and b.capacity == 16

    def test_push_report_orders_move_then_buttons_and_ignores_absolute(self):
        b, tr = EventBuffer(32), ButtonTracker()
        push_report(b, tr, 5, RawMouse(3, -4, 0x1, 0, False))
        assert [int(x) for x in b.etype[:b.count]] == [EVENT_MOVE, EVENT_DOWN]
        n = b.count
        push_report(b, tr, 6, RawMouse(50, 50, 0, 0, True))
        assert b.count == n


class TestGrabGuard:
    def test_release_is_idempotent_and_acquire_clips(self):
        g = FakeCursorGrab()
        guard = GrabGuard(g)
        guard.acquire((0, 0, 100, 100))
        guard.acquire((0, 0, 100, 100))                # second acquire is a no-op
        assert g.grabs == [(0, 0, 100, 100)] and guard.held
        guard.release()
        guard.release()
        assert g.releases == 1 and not guard.held

    def test_release_without_acquire_does_nothing(self):
        g = FakeCursorGrab()
        GrabGuard(g).release()
        assert g.releases == 0

    def test_released_after_an_exception(self):
        g = FakeCursorGrab()
        guard = GrabGuard(g)
        with pytest.raises(RuntimeError):
            try:
                guard.acquire((0, 0, 10, 10))
                raise RuntimeError("boom")
            finally:
                guard.release()
        assert g.releases == 1 and not g.held

    def test_a_failing_release_is_swallowed_and_state_cleared(self):
        class Bad(FakeCursorGrab):
            def release(self):
                raise OSError("x")
        guard = GrabGuard(Bad())
        guard.acquire((0, 0, 1, 1))
        guard.release()
        assert not guard.held


def make(clock, **kw):
    args = dict(theme="range_grid", duration_s=1.0, px_per_count=1.0, width=1280, height=720, seed=1, countdown_s=0.0,
                clock=lambda: clock[0], wall_clock=lambda: 123, capacity=5000)
    args.update(kw)
    return RecorderSession(**args)


class TestSession:
    def test_countdown_then_recording_then_timer_end(self):
        now = [1_000_000_000]
        s = make(now, countdown_s=2.0)
        s.start()
        assert s.state == COUNTDOWN and s.remaining_s == pytest.approx(2.0)
        now[0] += 2_100_000_000
        assert s.tick() == RECORDING
        now[0] += 1_100_000_000
        assert s.tick() == FINISHED and s.reason == "timer"

    def test_countdown_reports_are_not_part_of_the_recording(self):
        now = [1_000_000_000]
        s = make(now, countdown_s=1.0)
        src = FakeInputSource()
        src.start(s.buffer)
        s.start()
        for _ in range(50):
            now[0] += 1_000_000
            src.feed(now[0], 5, 5)
        now[0] += 1_000_000_000
        s.tick()
        for _ in range(100):
            now[0] += 1_000_000
            src.feed(now[0], 1, 0)
            s.tick()
        s.stop("esc")
        rec = s.result()
        assert len(rec) == 100 and int(rec.dx.sum()) == 100

    def test_virtual_cursor_integrates_counts_and_clamps(self):
        now = [0]
        s = make(now, px_per_count=2.0, width=400, height=300)
        src = FakeInputSource()
        src.start(s.buffer)
        s.start()
        now[0] += 1_000_000
        src.feed(now[0], 10, 0)
        s.tick()
        assert s.cursor == (200.0 + 20.0, 150.0)
        now[0] += 1_000_000
        src.feed(now[0], 5000, -5000)
        s.tick()
        assert s.cursor == (399.0, 0.0)

    def test_click_hits_a_target_and_records_it(self):
        now = [0]
        s = make(now)
        src = FakeInputSource()
        src.start(s.buffer)
        s.start()
        t = s.field.targets[0]
        s.cursor = (t.x, t.y)
        for _ in range(40):                          # enough moves for a usable rate
            now[0] += 1_000_000
            src.feed(now[0], 0, 0 if _ % 2 else 1)
        s.tick()
        s.cursor = (t.x, t.y)                        # the toggling above moved it by a pixel or two: re-centre on the target
        now[0] += 5_000_000
        src.feed(now[0], 0, 0, 0x1)
        click_us = (now[0] - 0) // 1000
        now[0] += 5_000_000
        src.feed(now[0], 0, 0, 0x2)
        s.tick()
        assert s.hits == 1 and s.clicks == 1
        rec = s.result()
        assert any(r["hit_t_us"] == click_us for r in rec.targets)

    def test_a_held_button_is_one_click(self):
        now = [0]
        s = make(now)
        src = FakeInputSource()
        src.start(s.buffer)
        s.start()
        for flags in (0x1, 0x4, 0x8):              # left down, right down (left still held), right up
            now[0] += 1_000_000
            src.feed(now[0], 1, 0, flags)
        s.tick()
        assert s.clicks == 1

    def test_overflow_stops_the_session(self):
        now = [0]
        s = make(now, capacity=16)
        src = FakeInputSource()
        src.start(s.buffer)
        s.start()
        for _ in range(40):
            now[0] += 1_000_000
            src.feed(now[0], 1, 1)
        s.tick()
        assert s.state == FINISHED and s.reason == "overflow"

    def test_stop_early_keeps_what_was_recorded(self):
        now = [0]
        s = make(now, duration_s=30.0)
        src = FakeInputSource()
        src.start(s.buffer)
        s.start()
        for _ in range(300):
            now[0] += 1_000_000
            src.feed(now[0], 2, 1)
            s.tick()
        s.stop("esc")
        assert s.state == FINISHED and s.reason == "esc"
        rec = s.result()
        assert len(rec) == 300 and rec.meta["stop_reason"] == "esc"
        assert rec.meta["capture_mode"] == "raw_input" and rec.meta["canvas"]["w"] == 1280

    def test_result_with_nothing_recorded_is_an_error(self):
        from core.mouse_profile import ProfileError
        s = make([0])
        s.start()
        s.stop("esc")
        with pytest.raises(ProfileError):
            s.result()

    def test_live_rate_is_measured_from_timestamps(self):
        now = [0]
        s = make(now)
        src = FakeInputSource()
        src.start(s.buffer)
        s.start()
        for _ in range(200):
            now[0] += 2_000_000                     # 500 Hz
            src.feed(now[0], 1, 0)
        s.tick()
        assert s.live_hz == pytest.approx(500.0, rel=0.01)
