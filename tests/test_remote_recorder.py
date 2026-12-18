"""Browser-hosted Mouse Profile recorder (core/remote_recorder.py + the Web ESP routes in core/esp_server.py)."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from core import esp_server, remote_recorder as rr
from core.mouse_recorder import FINISHED, RecorderSession

IP = "192.168.1.50"


def make(duration=2.0, countdown=0.5, **kw):
    now = [0.0]
    rec = rr.RemoteRecorder(theme="range_grid", duration_s=duration, px_per_count=1.0, countdown_s=countdown,
                            mono=lambda: now[0], **kw)
    return rec, now


def join(rec, w=1280, h=720, **extra):
    return rec.join(IP, {"w": w, "h": h, "dpr": 1.0, "raw": True, "unadjusted": True, **extra})


def post(rec, now_us, ev=(), key=None, ip=IP, **extra):
    return rec.post(ip, {"k": key if key is not None else rec._key, "now": now_us, "ev": [list(e) for e in ev], **extra})


@pytest.fixture(autouse=True)
def _clean_registry():
    rr._current = None
    yield
    rr._current = None


class TestDestination:
    def test_makcu_or_a_capture_card_means_web(self):
        assert rr.default_destination(SimpleNamespace(mouse_move_method="makcu", screenshot_method="dxcam")) == "web"
        for m in ("udp", "ndi", "uvc"):
            assert rr.default_destination(SimpleNamespace(mouse_move_method="sendinput", screenshot_method=m)) == "web"
        assert rr.default_destination(SimpleNamespace(mouse_move_method="sendinput", screenshot_method="dxcam")) == "local"
        assert rr.default_destination(SimpleNamespace()) == "local"

    def test_explicit_choice_wins_over_auto(self):
        cfg = SimpleNamespace(mouse_move_method="makcu", screenshot_method="udp", mouse_profile_target="local")
        assert rr.resolve_destination(cfg) == "local"
        cfg.mouse_profile_target = "web"
        assert rr.resolve_destination(cfg) == "web"
        cfg.mouse_profile_target = "auto"
        assert rr.resolve_destination(cfg) == "web"
        cfg.mouse_profile_target = "junk"
        assert rr.resolve_destination(cfg) == "web"


class TestJoin:
    def test_join_returns_the_session_settings_and_a_key(self):
        rec, _ = make()
        res = join(rec)
        assert res["ok"] and len(res["k"]) == 16
        assert res["theme"]["key"] == "range_grid" and res["countdown_s"] == 0.5 and res["w"] == 1280
        assert rec.state == rr.ACTIVE and rec.client_ip == IP

    def test_only_the_first_page_joins(self):
        rec, _ = make()
        join(rec)
        assert join(rec) == {"ok": False, "reason": "busy"}

    @pytest.mark.parametrize("w,h", [(100, 700), (1280, 50), (99999, 700), ("x", 700), (None, None), (True, 700),
                                     (float("nan"), 700)])
    def test_bad_canvas_is_refused(self, w, h):
        rec, _ = make()
        assert rec.join(IP, {"w": w, "h": h}) == {"ok": False, "reason": "bad_canvas"}
        assert rec.state == rr.WAITING

    def test_a_canvas_too_small_for_the_theme_is_refused(self):
        rec, _ = make()
        assert rec.join(IP, {"w": 480, "h": 320, "dpr": 1})["ok"] in (True, False)   # may fit; must never raise
        rec2, _ = make()
        rec2.theme_key = "flick_arena"
        res = rec2.join(IP, {"w": 480, "h": 160 + 0, "dpr": 1})
        assert res["ok"] is False

    def test_waiting_announces_without_secrets(self):
        rec, _ = make()
        pub = rec.public_state()
        assert pub["state"] == "waiting" and pub["theme"]["key"] == "range_grid"
        join(rec)
        pub = rec.public_state()
        assert "k" not in pub and rec._key not in json.dumps(pub) and rec.client_ip not in json.dumps(pub)


class TestPosting:
    def test_requires_the_key_and_the_same_address(self):
        rec, _ = make()
        join(rec)
        assert post(rec, 1000, key="nope")["reason"] == "forbidden"
        assert post(rec, 1000, ip="10.0.0.9")["reason"] == "forbidden"
        assert post(rec, 1000, key="")["reason"] == "forbidden"
        assert post(rec, 1000)["ok"]

    def test_before_joining_posts_are_refused(self):
        rec, _ = make()
        assert rec.post(IP, {"k": "x", "now": 1})["reason"] == "waiting"

    def test_a_run_with_movement_and_a_hit_is_recorded_on_the_browsers_clock(self):
        rec, _ = make(duration=1.0, countdown=0.5)
        join(rec)
        post(rec, 400_000)                                          # still counting down
        snap = post(rec, 600_000)
        assert snap["ph"] == "recording" and snap["tg"]
        # ~1 kHz of small moves so the recording has a real rate, then one move onto the target and a click
        t = 610_000
        ev = [[t + i * 1000, 1, 0, 0, 0] for i in range(40)]
        snap = post(rec, t + 40_000, ev)
        tx, ty = snap["tg"][0][1], snap["tg"][0][2]
        dx, dy = round(tx - snap["cur"][0]), round(ty - snap["cur"][1])
        t2 = t + 41_000
        ev2 = [[t2, dx, dy, 0, 0], [t2 + 5000, 0, 0, 1, 1], [t2 + 60000, 0, 0, 0, 2]]
        snap = post(rec, t2 + 70_000, ev2)
        assert snap["hits"] == 1 and snap["clicks"] == 1
        post(rec, 1_600_000)                                        # past the end
        assert rec.state == rr.DONE
        res = rec.result_session().result()
        assert res.meta["capture_mode"] == "browser_pointer_lock"
        assert res.meta["remote"]["unadjusted"] is True and res.meta["remote"]["raw_update"] is True
        assert int(res.t_us[0]) >= 0 and (res.t_us[1:] >= res.t_us[:-1]).all()
        assert len(res.targets) >= 2                                # the hit respawned a target

    def test_events_in_a_late_batch_are_not_lost_at_the_start(self):
        """A batch posted well after the countdown ended still keeps the events inside the recording window."""
        rec, _ = make(duration=2.0, countdown=0.5)
        join(rec)
        ev = [[300_000, 5, 0, 0, 0],            # countdown: dropped
              [510_000, 3, 0, 0, 0],            # 10 ms into the recording
              [530_000, 4, 0, 0, 0]]
        post(rec, 560_000, ev)                  # the first tick happens 60 ms after the countdown ended
        post(rec, 700_000, [[690_000, 2, 0, 0, 0]])
        res = rec.session.result()
        assert [int(v) for v in res.dx[:3]] == [3, 4, 2]
        assert int(res.t_us[0]) == 10_000

    def test_bad_events_are_dropped_and_counted(self):
        rec, _ = make()
        join(rec)
        bad = [[1], "x", [0, 99999, 0, 0, 0], [0, 0, 0, 0, 7], [0, 0, 0, 99, 0], [0, 0, 0, 0, 3], [True, 0, 0, 0, 0],
               [0, float("nan"), 0, 0, 0], [600_000, 1, 1, 0, 0]]
        post(rec, 700_000, bad)
        assert rec._bad == len(bad) - 1
        assert rec.session.buffer.count == 1

    def test_event_times_never_go_backwards_or_into_the_future(self):
        rec, _ = make()
        join(rec)
        post(rec, 900_000, [[800_000, 1, 0, 0, 0], [700_000, 1, 0, 0, 0], [5_000_000, 1, 0, 0, 0]])
        b = rec.session.buffer
        ts = [int(b.t_ns[i]) for i in range(b.count)]
        assert ts == sorted(ts) and max(ts) <= 900_000 * 1000

    def test_the_clock_cannot_jump_far_ahead(self):
        rec, _ = make(duration=30.0)
        join(rec)
        post(rec, 10 ** 11)
        assert rec._now_us <= rr.MAX_CLOCK_JUMP_US

    def test_bad_clock_is_refused(self):
        rec, _ = make()
        join(rec)
        assert post(rec, -5)["reason"] == "bad_clock"
        assert rec.post(IP, {"k": rec._key, "now": "x"})["reason"] == "bad_clock"

    def test_too_many_events_in_one_post_are_capped(self):
        rec, _ = make(duration=30.0)
        join(rec)
        ev = [[600_000 + i, 1, 0, 0, 0] for i in range(rr.MAX_EVENTS_PER_POST + 500)]
        post(rec, 700_000, ev)
        assert rec.session.buffer.count == rr.MAX_EVENTS_PER_POST

    def test_snapshot_carries_what_the_page_draws(self):
        rec, _ = make()
        join(rec)
        snap = post(rec, 600_000)
        for key in ("st", "ph", "rem", "hits", "clicks", "hz", "cur", "ts", "tg", "reason"):
            assert key in snap
        assert all(len(t) == 6 for t in snap["tg"])
        json.dumps(snap)


class TestEnding:
    def test_the_page_can_stop_early(self):
        rec, _ = make()
        k = join(rec)["k"]
        post(rec, 600_000, [[550_000, 1, 0, 0, 0]])
        res = rec.stop(IP, k, "esc")
        assert res["ph"] == FINISHED and res["reason"] == "esc"
        assert rec.state == rr.DONE and rec.result_session().reason == "esc"

    def test_an_unknown_stop_reason_becomes_abort_and_a_wrong_key_does_nothing(self):
        rec, _ = make()
        k = join(rec)["k"]
        assert rec.stop(IP, "bad", "esc")["reason"] == "forbidden"
        assert rec.state == rr.ACTIVE
        rec.stop(IP, k, "whatever")
        assert rec.result_session().reason == "abort"

    def test_a_silent_page_ends_the_run(self):
        rec, now = make(silence_s=2.5)
        join(rec)
        post(rec, 600_000, [[550_000, 1, 0, 0, 0]])
        now[0] += 2.0
        assert rec.poll() == rr.ACTIVE
        now[0] += 1.0
        assert rec.poll() == rr.DONE
        assert rec.result_session().reason == "disconnected"

    def test_waiting_times_out(self):
        rec, now = make(wait_timeout_s=60.0)
        now[0] += 61
        assert rec.poll() == rr.CANCELLED and rec.error == "timeout"
        assert rec.public_state() is None
        assert rec.result_session() is None

    def test_axiom_cancel_while_waiting_and_while_recording(self):
        rec, _ = make()
        rec.cancel()
        assert rec.state == rr.CANCELLED and rec.result_session() is None
        rec2, _ = make()
        join(rec2)
        post(rec2, 600_000, [[550_000, 1, 0, 0, 0]])
        rec2.cancel()
        assert rec2.state == rr.DONE and rec2.result_session().reason == "abort"
        rec2.cancel()                                   # idempotent
        assert rec2.state == rr.DONE

    def test_after_it_ends_posts_are_refused_and_nothing_is_announced(self):
        rec, _ = make()
        k = join(rec)["k"]
        rec.stop(IP, k, "esc")
        assert post(rec, 700_000, key=k)["reason"] == rr.DONE
        assert rec.public_state() is None

    def test_status_for_the_dialog(self):
        rec, _ = make()
        assert rec.status()["state"] == "waiting"
        join(rec)
        post(rec, 700_000, [[600_000, 1, 0, 0, 0]])
        st = rec.status()
        assert st["state"] == "active" and st["client_ip"] == IP and st["phase"] == "recording"


class TestExactStart:
    def test_local_sessions_are_unchanged(self):
        now = [0]
        s = RecorderSession(theme="range_grid", duration_s=1.0, px_per_count=1.0, width=800, height=600, countdown_s=0.5,
                            clock=lambda: now[0], capacity=1000)
        s.start()
        s.buffer.append(400_000_000, 1, 0, 0, 0)
        now[0] = 600_000_000
        s.tick()
        assert s._start_ns == 600_000_000                 # the first tick after the countdown, as before

    def test_exact_start_begins_at_the_countdown_end(self):
        now = [0]
        s = RecorderSession(theme="range_grid", duration_s=1.0, px_per_count=1.0, width=800, height=600, countdown_s=0.5,
                            clock=lambda: now[0], capacity=1000, exact_start=True)
        s.start()
        now[0] = 600_000_000
        s.tick()
        assert s._start_ns == 500_000_000


class TestRegistry:
    def test_one_live_session_at_a_time(self):
        a, _ = make()
        b, _ = make()
        assert rr.register(a) and not rr.register(b)
        assert rr.public_state()["state"] == "waiting"
        a.cancel()
        assert rr.register(b)
        rr.unregister(a)                                # not the current one: no effect
        assert rr.current() is b
        rr.unregister(b)
        assert rr.current() is None and rr.public_state() is None


class TestHttpRouting:
    def test_routes(self):
        rec, _ = make()
        rr.register(rec)
        code, body = rr.handle_http("GET", "/api/rec/state", b"", IP)
        assert code == 200 and body["rec"]["state"] == "waiting"
        code, body = rr.handle_http("POST", "/api/rec/join", json.dumps({"w": 1280, "h": 720}).encode(), IP)
        assert code == 200 and body["ok"]
        k = body["k"]
        code, body = rr.handle_http("POST", "/api/rec/events", json.dumps({"k": k, "now": 600000, "ev": []}).encode(), IP)
        assert code == 200 and body["ok"] and body["ph"] == "recording"
        code, body = rr.handle_http("POST", "/api/rec/stop", json.dumps({"k": k, "reason": "esc"}).encode(), IP)
        assert body["reason"] == "esc"

    def test_refusals(self):
        assert rr.handle_http("POST", "/api/rec/join", b"{}", IP) == (200, {"ok": False, "reason": "no_session"})
        assert rr.handle_http("GET", "/api/rec/state", b"", IP) == (200, {"ok": True, "rec": None})
        rec, _ = make()
        rr.register(rec)
        assert rr.handle_http("POST", "/api/rec/join", b"not json", IP)[0] == 400
        assert rr.handle_http("POST", "/api/rec/join", b"[1]", IP)[0] == 400
        assert rr.handle_http("POST", "/api/rec/join", b"x" * (rr.MAX_BODY_BYTES + 1), IP)[0] == 413
        assert rr.handle_http("POST", "/api/rec/nope", b"{}", IP)[0] == 404
        assert rr.handle_http("PUT", "/api/rec/join", b"{}", IP)[0] == 405


class TestOverRealHttp:
    """The real esp_server handler on a loopback port."""

    @pytest.fixture()
    def server(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), esp_server._Handler)
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()
        yield f"http://127.0.0.1:{srv.server_address[1]}"
        srv.shutdown()
        srv.server_close()

    @staticmethod
    def call(base, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, method="POST" if body is not None else "GET",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_a_whole_run_over_http(self, server):
        rec, _ = make(duration=1.0, countdown=0.2)
        rr.register(rec)
        assert self.call(server, "/api/rec/state")[1]["rec"]["state"] == "waiting"
        code, j = self.call(server, "/api/rec/join", {"w": 1280, "h": 720, "dpr": 1, "raw": True, "unadjusted": True})
        assert code == 200 and j["ok"]
        code, s = self.call(server, "/api/rec/events", {"k": j["k"], "now": 300000, "ev": [[250000, 2, 1, 0, 0]], "rtt": 4.2})
        assert code == 200 and s["ok"] and s["ph"] == "recording"
        code, s = self.call(server, "/api/rec/events", {"k": j["k"], "now": 1_300_000, "ev": []})
        assert s["ph"] == "finished" and s["reason"] == "timer"

    def test_only_recorder_paths_accept_a_post(self, server):
        assert self.call(server, "/anything", {"a": 1})[0] == 404
        assert self.call(server, "/api/config", {"a": 1})[0] == 404

    def test_an_oversized_body_is_refused_before_it_is_read(self, server):
        req = urllib.request.Request(server + "/api/rec/join", data=b"x", method="POST",
                                     headers={"Content-Length": str(rr.MAX_BODY_BYTES + 1)})
        with pytest.raises((urllib.error.HTTPError, urllib.error.URLError, ConnectionError)):
            urllib.request.urlopen(req, timeout=3)

    def test_the_client_files_are_served(self, server):
        for name in ("recorder.js", "app.js", "index.html"):
            with urllib.request.urlopen(f"{server}/{name}", timeout=5) as r:
                assert r.status == 200 and len(r.read()) > 500


class TestSnapshotAnnouncement:
    def test_snapshot_carries_the_waiting_session_and_nothing_else_when_idle(self):
        from tests.test_esp_server import _FakeConfig
        esp_server._config = _FakeConfig()
        assert esp_server._build_snapshot()["rec"] is None
        rec, _ = make()
        rr.register(rec)
        snap = json.loads(json.dumps(esp_server._build_snapshot()))
        assert snap["rec"]["state"] == "waiting" and snap["rec"]["theme"]["name"] == "Range Grid"
        assert "k" not in snap["rec"]
