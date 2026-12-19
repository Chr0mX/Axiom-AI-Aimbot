"""core/makcu_motion.py (km.getpos movement source) and the recorder's MAKCU input mode, against a fake MAKCU."""
import random
import struct
import threading
import time
from types import SimpleNamespace

import pytest

from core import makcu_motion as mm
from core import remote_recorder as rr
from core.mouse_recorder import EventBuffer

CENTRE = mm.VIRTUAL_SCREEN // 2


def btn_frame(bit, state):
    return b"\xde\xad" + struct.pack("<HB", 3, 0x53) + bytes([1, bit, state])


def pos_reply(x, y):
    return f"km.getpos({x},{y})\r\n>>> ".encode()


class TestMixedParser:
    def test_ascii_replies(self):
        p = mm.MixedParser()
        assert p.feed(pos_reply(12, -7)) == [("pos", 12, -7)]
        assert p.feed(b"km.screen(1920,1080)\r\n>>> ") == [("screen", 1920, 1080)]

    def test_button_frames_and_the_raw_bytes_are_kept(self):
        p = mm.MixedParser()
        ev = p.feed(btn_frame(0, 1) + btn_frame(0, 0))
        assert [e[:3] for e in ev] == [("btn", 0, 1), ("btn", 0, 0)]
        assert ev[0][3] == btn_frame(0, 1)

    def test_other_frames_and_text_are_ignored(self):
        p = mm.MixedParser()
        other = b"\xde\xad" + struct.pack("<HB", 2, 0x10) + b"\x01\x02"
        assert p.feed(b"km.version()\r\nkm.MAKCU\r\n>>> " + other + b"noise") == []

    def test_a_km_text_reply_is_never_read_as_a_button_frame(self):
        """The reason the capture takes the port from the stream reader: `km.` + a byte looks like a button frame there."""
        assert mm.MixedParser().feed(b"km.getpos(1,2)\r\n>>> ") == [("pos", 1, 2)]

    def test_chunking_never_matters(self):
        stream = (pos_reply(5, 6) + btn_frame(1, 1) + b"junk" + pos_reply(-9, 100000 % 40000) + btn_frame(1, 0)
                  + b"km.screen(32767,32767)\r\n>>> " + pos_reply(0, 0))
        whole = mm.MixedParser().feed(stream)
        assert len(whole) == 6
        rng = random.Random(3)
        for _ in range(30):
            p, out, i = mm.MixedParser(), [], 0
            while i < len(stream):
                n = rng.randint(1, 9)
                out += p.feed(stream[i:i + n])
                i += n
            assert out == whole

    def test_an_implausible_length_is_skipped_not_waited_for(self):
        p = mm.MixedParser()
        bad = b"\xde\xad" + struct.pack("<HB", 60000, 0x53) + b"\x00" * 10
        assert p.feed(bad + pos_reply(1, 1)) == [("pos", 1, 1)]

    def test_a_long_unknown_km_prefix_does_not_wedge_the_buffer(self):
        p = mm.MixedParser()
        assert p.feed(b"km." + b"x" * 100) == []
        assert p.feed(pos_reply(3, 4)) == [("pos", 3, 4)]


class TestPosTracker:
    def test_first_estimate_is_a_baseline_then_deltas(self):
        t = mm.PosTracker()
        assert t.update(100, 100) is None
        assert t.update(103, 99) == (3, -1)
        assert t.update(103, 99) is None

    def test_rebase_and_recentre_rule(self):
        t = mm.PosTracker()
        t.update(CENTRE, CENTRE)
        assert not t.needs_recentre()
        t.update(CENTRE + 12001, CENTRE)
        assert t.needs_recentre()
        t.rebase()
        assert not t.needs_recentre() and t.update(5, 5) is None


class FakeMouse:
    """The parts of MakcuMouse the exclusive link touches."""

    def __init__(self, connected=True, mak_api=True, streaming=True):
        self._connected, self._mak_api = connected, mak_api
        self._serial = SimpleNamespace(is_open=True, writes=[], rx=b"", in_waiting=0)
        self._serial.write = self._serial.writes.append
        self._serial.read = lambda n: b""
        self._lock = threading.RLock()
        self._stream_read_pause = threading.Event()
        self._stream_carry = bytearray()
        self._stream_carry_lock = threading.Lock()
        self._stream_thread = threading.Thread(target=lambda: time.sleep(5), daemon=True) if streaming else None
        if self._stream_thread:
            self._stream_thread.start()


class TestExclusiveLink:
    def test_refuses_when_not_usable(self):
        assert "not connected" in mm.ExclusiveSerialLink(FakeMouse(connected=False)).check()
        assert "V4" in mm.ExclusiveSerialLink(FakeMouse(mak_api=False)).check()
        link = mm.ExclusiveSerialLink(FakeMouse(mak_api=False))
        assert link.open() is False and link.error

    def test_pauses_the_stream_reader_and_hands_button_frames_back(self):
        mouse = FakeMouse()
        link = mm.ExclusiveSerialLink(mouse)
        assert link.open() and mouse._stream_read_pause.is_set()
        link.close(btn_frame(0, 1))
        assert not mouse._stream_read_pause.is_set()
        assert bytes(mouse._stream_carry) == btn_frame(0, 1)

    def test_no_pause_when_no_reader_is_running(self):
        mouse = FakeMouse(streaming=False)
        link = mm.ExclusiveSerialLink(mouse)
        assert link.open() and not mouse._stream_read_pause.is_set()
        link.close()

    def test_close_is_idempotent_and_never_leaves_the_reader_paused(self):
        mouse = FakeMouse()
        link = mm.ExclusiveSerialLink(mouse)
        link.open()
        link.close()
        link.close(btn_frame(1, 1))                      # second close does nothing
        assert not mouse._stream_read_pause.is_set() and not mouse._stream_carry


class FakeDevice:
    """A MAKCU that answers km.getpos() / km.screen() and can push button frames."""

    def __init__(self, moves, orig_screen=(1920, 1080), buttons=None, answer=True):
        self.moves = list(moves)
        self.buttons = dict(buttons or {})              # poll index -> frame bytes to push with that reply
        self.screen = orig_screen
        self.x = self.y = CENTRE
        self.answer = answer
        self.rx = bytearray()
        self.polls = 0
        self.last_reply = (CENTRE, CENTRE)
        self.first_reply = None
        self.opened = self.closed = False
        self.closed_with = b""
        self.writes = []
        self.error = ""

    def open(self):
        self.opened = True
        return True

    def close(self, frames=b""):
        self.closed = True
        self.closed_with = frames

    def write(self, data):
        cmd = data.decode().strip()
        self.writes.append(cmd)
        if cmd == "km.screen()":
            self.rx += f"km.screen({self.screen[0]},{self.screen[1]})\r\n>>> ".encode()
        elif cmd.startswith("km.screen("):
            w, h = cmd[10:-1].split(",")
            self.screen, self.x, self.y = (int(w), int(h)), int(w) // 2, int(h) // 2
        elif cmd == "km.getpos()" and self.answer:
            dx, dy = self.moves[self.polls % len(self.moves)] if self.moves else (0, 0)
            self.polls += 1
            self.x, self.y = self.x + dx, self.y + dy
            self.last_reply = (self.x, self.y)
            self.first_reply = self.first_reply or self.last_reply
            self.rx += self.buttons.get(self.polls, b"") + pos_reply(self.x, self.y)

    def read(self):
        data, self.rx = bytes(self.rx), bytearray()
        return data


def run_source(dev, seconds=0.15, **kw):
    buf = EventBuffer(100_000)
    src = mm.MakcuMotionSource(dev, **kw)
    assert src.start(buf), src.error
    time.sleep(seconds)
    src.stop()
    return src, buf


class TestMotionSource:
    def test_movement_is_differenced_and_the_screen_is_enlarged_then_restored(self):
        dev = FakeDevice([(3, 1), (0, 0), (-3, -1), (2, 2), (-2, -2)])   # a closed loop: stays far from any edge
        src, buf = run_source(dev)
        n = buf.count
        assert n > 20
        dx = sum(int(buf.dx[i]) for i in range(n))
        dy = sum(int(buf.dy[i]) for i in range(n))
        assert (dx, dy) == (src._tracker.x - dev.first_reply[0], src._tracker.y - dev.first_reply[1])          # the first answer is the baseline; the events add up to the last answer it consumed
        assert "km.screen(32767,32767)" in dev.writes
        assert dev.screen == (1920, 1080)                            # restored
        assert dev.closed and src.stats()["estimate"] is True and src.capture_mode == "makcu_getpos"

    def test_event_times_do_not_go_backwards_and_stationary_polls_make_no_event(self):
        dev = FakeDevice([(1, 0), (0, 0), (0, 0)])
        _, buf = run_source(dev)
        ts = [int(buf.t_ns[i]) for i in range(buf.count)]
        assert ts == sorted(ts)
        assert buf.count < dev.polls                                 # zero-movement polls were skipped

    def test_buttons_become_down_up_events_with_the_mask(self):
        from core.mouse_profile import EVENT_DOWN, EVENT_MOVE, EVENT_UP
        dev = FakeDevice([(1, 0)], buttons={10: btn_frame(0, 1), 20: btn_frame(0, 0)})
        src, buf = run_source(dev)
        types = [int(buf.etype[i]) for i in range(buf.count)]
        assert types.count(EVENT_DOWN) == 1 and types.count(EVENT_UP) == 1 and EVENT_MOVE in types
        i = types.index(EVENT_DOWN)
        assert int(buf.buttons[i]) == 1 and types.index(EVENT_UP) > i
        later = [int(buf.buttons[j]) for j in range(i + 1, types.index(EVENT_UP)) if types[j] == EVENT_MOVE]
        assert later and all(m == 1 for m in later)                  # moves while held carry the mask
        assert dev.closed_with == btn_frame(0, 1) + btn_frame(0, 0)  # handed back to the stream reader

    def test_the_pointer_is_recentred_before_it_reaches_an_edge(self):
        dev = FakeDevice([(500, 0)])
        src, buf = run_source(dev, seconds=0.3)
        st = src.stats()
        assert st["recentres"] >= 1
        assert max(int(buf.dx[i]) for i in range(buf.count)) <= 500
        assert dev.writes.count("km.screen(32767,32767)") >= 2       # initial set + at least one re-centre

    def test_no_answer_to_getpos_fails_start_and_still_restores_everything(self):
        dev = FakeDevice([(1, 0)], answer=False)
        src = mm.MakcuMotionSource(dev)
        assert src.start(EventBuffer(100)) is False
        assert "km.getpos" in src.error and dev.closed and dev.screen == (1920, 1080)

    def test_a_link_that_cannot_open_fails_with_its_reason(self):
        class Closed(FakeDevice):
            def open(self):
                self.error = "The MAKCU is not connected."
                return False
        src = mm.MakcuMotionSource(Closed([]))
        assert src.start(EventBuffer(100)) is False and "not connected" in src.error

    def test_a_device_that_goes_silent_stops_the_source_with_an_error(self):
        dev = FakeDevice([(1, 0)])
        buf = EventBuffer(1000)
        src = mm.MakcuMotionSource(dev, poll_timeout_s=0.001, max_consecutive_failures=5)
        assert src.start(buf)
        dev.answer = False
        for _ in range(200):
            if not src.alive():
                break
            time.sleep(0.005)
        assert not src.alive() and "stopped answering" in src.error
        src.stop()
        assert dev.closed

    def test_stop_twice_is_harmless(self):
        src, _ = run_source(FakeDevice([(1, 1)]), seconds=0.02)
        src.stop()


class TestResolveInput:
    @pytest.mark.parametrize("choice,ready,expect", [("auto", True, "makcu"), ("auto", False, "browser"),
                                                     ("browser", True, "browser"), ("makcu", False, "makcu"),
                                                     ("junk", True, "makcu")])
    def test_rules(self, choice, ready, expect):
        assert rr.resolve_input(SimpleNamespace(mouse_profile_input=choice), ready) == expect

    def test_config_field_default_and_clamp(self):
        from core.config import Config, validate_config
        c = Config()
        assert c.mouse_profile_input == "auto"
        c.mouse_profile_input = "MAKCU"
        validate_config(c)
        assert c.mouse_profile_input == "makcu"
        c.mouse_profile_input = "x"
        validate_config(c)
        assert c.mouse_profile_input == "auto"
        d = c.to_dict()
        assert d["mouse_profile"]["input"] == "auto"


class FakeMotion:
    """Stands in for MakcuMotionSource: appends scripted events straight into the session buffer."""
    capture_mode = "makcu_getpos"

    def __init__(self, ok=True):
        self.ok, self.error, self.started, self.stopped, self._alive = ok, "" if ok else "no answer", False, False, True
        self.buf = None

    def start(self, buf):
        self.buf, self.started = buf, self.ok
        return self.ok

    def stop(self):
        self.stopped = True

    def alive(self):
        return self._alive and not self.stopped

    def stats(self):
        return {"polls": 100, "poll_hz": 1480.0, "round_trip_ms_median": 0.65, "recentres": 1, "estimate": True}


class TestRemoteRecorderMakcuMode:
    def make(self, motion, countdown=0.5, duration=1.0):
        clock = [1_000_000_000]
        rec = rr.RemoteRecorder(theme="range_grid", duration_s=duration, px_per_count=1.0, countdown_s=countdown,
                                input_source="makcu", motion_factory=lambda c: motion, perf=lambda: clock[0])
        return rec, clock

    def join(self, rec):
        return rec.join("10.0.0.2", {"w": 1280, "h": 720, "dpr": 1.0})

    def test_without_a_factory_it_falls_back_to_the_browser(self):
        rec = rr.RemoteRecorder(theme="range_grid", duration_s=5, px_per_count=1.0, input_source="makcu")
        assert rec.input_source == "browser"

    def test_join_starts_the_source_into_the_session_buffer(self):
        m = FakeMotion()
        rec, _ = self.make(m)
        res = self.join(rec)
        assert res["ok"] and res["input"] == "makcu" and m.started
        assert m.buf is rec.session.buffer and rec.session.capture_mode == "makcu_getpos"

    def test_a_source_that_cannot_start_is_reported_and_the_session_stays_waiting(self):
        rec, _ = self.make(FakeMotion(ok=False))
        res = self.join(rec)
        assert res == {"ok": False, "reason": "input_failed", "detail": "no answer"}
        assert rec.state == rr.WAITING and rec.session is None and rec.status()["error"] == "no answer"

    def test_the_announcement_says_where_the_movement_comes_from(self):
        rec, _ = self.make(FakeMotion())
        assert rec.public_state()["input"] == "makcu"
        assert rr.RemoteRecorder(theme="range_grid", duration_s=5, px_per_count=1.0).public_state()["input"] == "browser"

    def test_the_source_is_given_the_sessions_clock(self):
        seen = []
        m = FakeMotion()
        rec = rr.RemoteRecorder(theme="range_grid", duration_s=5, px_per_count=1.0, input_source="makcu",
                                motion_factory=lambda c: (seen.append(c), m)[1], perf=lambda: 7_000_000_000)
        rec.join("10.0.0.2", {"w": 1280, "h": 720})
        assert seen and seen[0]() == 0                            # session time starts at the join, not at the perf origin

    def test_the_clock_is_axioms_and_browser_events_are_ignored(self):
        m = FakeMotion()
        rec, clock = self.make(m)
        res = self.join(rec)
        clock[0] += 600_000_000                                   # 0.6 s later: the countdown (0.5 s) is over
        snap = rec.post("10.0.0.2", {"k": res["k"], "now": 5, "ev": [[1, 9, 9, 0, 0]] * 5})
        assert snap["ok"] and snap["ph"] == "recording"
        assert rec.session.buffer.count == 0                       # the page's events were not used

    def test_a_full_run_ends_on_the_timer_stops_the_source_and_records_the_meta(self):
        from core.mouse_profile import EVENT_MOVE
        m = FakeMotion()
        rec, clock = self.make(m, countdown=0.5, duration=1.0)
        res = self.join(rec)
        clock[0] += 600_000_000
        rec.post("10.0.0.2", {"k": res["k"], "now": 1})
        for i in range(60):                                       # movement from the "MAKCU thread": 1 kHz
            m.buf.append(rec._clock_ns() + i * 1_000_000, 1, 0, 0, EVENT_MOVE)
        clock[0] += 70_000_000
        rec.post("10.0.0.2", {"k": res["k"], "now": 2})
        clock[0] += 2_000_000_000
        snap = rec.post("10.0.0.2", {"k": res["k"], "now": 3})
        assert snap["ph"] == "finished" and rec.state == rr.DONE and m.stopped
        out = rec.result_session().result()
        assert out.meta["capture_mode"] == "makcu_getpos" and out.meta["remote"]["input"] == "makcu"
        assert out.meta["remote"]["makcu"]["poll_hz"] == 1480.0
        assert int(out.dx.sum()) > 0

    def test_poll_notices_a_dead_source(self):
        m = FakeMotion()
        rec, clock = self.make(m)
        self.join(rec)
        rec._last_post = rec._mono()
        m._alive = False
        assert rec.poll() == rr.DONE
        assert rec.result_session().reason == "input_lost" and m.stopped

    def test_cancel_and_stop_release_the_source_once(self):
        m = FakeMotion()
        rec, _ = self.make(m)
        res = self.join(rec)
        rec.stop("10.0.0.2", res["k"], "esc")
        assert m.stopped and rec.state == rr.DONE
        rec.cancel()                                              # already finished: no second release


class TestExtractAsciiReplies:
    def test_takes_replies_out_and_leaves_binary_frames(self):
        buf = bytearray(btn_frame(0, 1) + pos_reply(5, 6) + btn_frame(0, 0) + b"km.screen(10,20)\r\n>>> ")
        ev = mm.extract_ascii_replies(buf)
        assert ev == [("pos", 5, 6), ("screen", 10, 20)]
        assert btn_frame(0, 1) in buf and btn_frame(0, 0) in buf
        assert b"km." not in buf

    def test_a_half_reply_is_left_for_the_next_read(self):
        buf = bytearray(b"km.getpos(12")
        assert mm.extract_ascii_replies(buf) == [] and bytes(buf) == b"km.getpos(12"
        buf += b",34)\r\n>>> "
        assert mm.extract_ascii_replies(buf) == [("pos", 12, 34)]


class FakeReaderMouse(FakeMouse):
    """MakcuMouse with the stream reader running: a button mask the aim code keeps, and the reply sink hook."""

    def __init__(self):
        super().__init__(streaming=True)
        self._btn_mask = 0
        self._sink = None
        self.x = self.y = CENTRE
        self.screen = (1920, 1080)
        self.polls = 0
        self.press_at = {}                                       # poll number -> new mask

        def write(data):
            cmd = data.decode().strip()
            if cmd == "km.screen()":
                self._sink(("screen", *self.screen))
            elif cmd.startswith("km.screen("):
                w, h = cmd[10:-1].split(",")
                self.screen, self.x, self.y = (int(w), int(h)), int(w) // 2, int(h) // 2
            elif cmd == "km.getpos()":
                self.polls += 1
                self.x += 1
                if self.polls in self.press_at:
                    self._btn_mask = self.press_at[self.polls]
                self._sink(("pos", self.x, self.y))
        self._serial.write = write

    def set_reply_sink(self, sink):
        self._sink = sink


class TestSharedReader:
    def test_link_leaves_the_reader_running_and_routes_replies(self):
        mouse = FakeReaderMouse()
        link = mm.SharedReaderLink(mouse)
        assert link.open() and not mouse._stream_read_pause.is_set() and mouse._sink is not None
        mouse._sink(("pos", 1, 2))
        assert link.read_events() == [("pos", 1, 2)] and link.read_events() == []
        link.close()
        assert mouse._sink is None

    def test_make_link_prefers_the_shared_reader(self):
        assert isinstance(mm.make_link(FakeReaderMouse()), mm.SharedReaderLink)
        mouse = FakeMouse(streaming=False)
        assert isinstance(mm.make_link(mouse), mm.ExclusiveSerialLink)

    def test_it_will_not_open_without_a_running_reader(self):
        link = mm.SharedReaderLink(FakeMouse(streaming=False))
        assert link.open() is False and "stream" in link.error

    def test_clicks_come_from_the_aim_codes_own_button_mask(self):
        from core.mouse_profile import EVENT_DOWN, EVENT_UP
        mouse = FakeReaderMouse()
        mouse.press_at = {10: 0x01, 25: 0x00}                    # left down at poll 10, up at poll 25
        buf = EventBuffer(100_000)
        src = mm.MakcuMotionSource(mm.SharedReaderLink(mouse))
        assert src.start(buf), src.error
        time.sleep(0.15)
        src.stop()
        types = [int(buf.etype[i]) for i in range(buf.count)]
        assert types.count(EVENT_DOWN) == 1 and types.count(EVENT_UP) == 1
        assert types.index(EVENT_DOWN) < types.index(EVENT_UP)
        assert mouse.screen == (1920, 1080) and mouse._sink is None

    def test_a_button_already_held_at_the_start_is_not_a_click(self):
        from core.mouse_profile import EVENT_DOWN
        mouse = FakeReaderMouse()
        mouse._btn_mask = 0x01
        buf = EventBuffer(100_000)
        src = mm.MakcuMotionSource(mm.SharedReaderLink(mouse))
        assert src.start(buf)
        time.sleep(0.05)
        src.stop()
        assert EVENT_DOWN not in [int(buf.etype[i]) for i in range(buf.count)]
