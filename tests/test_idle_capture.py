"""core/idle_capture.py: the capture source stays alive (and says why) while the AI loop is not running."""
import socket
import struct
import threading
import time
import types

import pytest

from core import idle_capture as ic


def cfg(method="udp", running=False):
    return types.SimpleNamespace(Running=running, screenshot_method=method, ai_idle_reason="")


class TestRule:
    def test_held_when_stopped_with_a_preview_method(self):
        for m in ("uvc", "ndi", "udp", "UDP"):
            assert ic.wants_idle_capture(cfg(m), False)

    def test_not_held_for_desktop_capture(self):
        assert not ic.wants_idle_capture(cfg("mss"), False)
        assert not ic.wants_idle_capture(cfg("dxcam"), False)

    def test_not_held_while_running_or_suspended(self):
        assert not ic.wants_idle_capture(cfg("udp", running=True), False)
        assert not ic.wants_idle_capture(cfg("udp"), True)


class TestLifecycle:
    @pytest.fixture
    def idle(self, monkeypatch):
        calls = {"started": 0, "stopped": 0}

        def fake_run(self, config, stop):
            calls["started"] += 1
            stop.wait(5)
            calls["stopped"] += 1

        monkeypatch.setattr(ic.IdleCapture, "_run", fake_run)
        return ic.IdleCapture(), calls

    def test_tick_starts_once_and_stops_when_the_loop_runs(self, idle):
        obj, calls = idle
        c = cfg()
        obj.tick(c)
        obj.tick(c)
        assert obj.running
        c.Running = True
        obj.tick(c)
        assert not obj.running and calls["started"] == 1 and calls["stopped"] == 1

    def test_suspend_releases_and_blocks_until_resume(self, idle):
        obj, calls = idle
        c = cfg()
        obj.tick(c)
        obj.suspend()                       # start_ai_threads is about to open the source itself
        assert not obj.running
        obj.tick(c)
        assert not obj.running              # the starting loop owns the source
        obj.resume()
        obj.tick(c)
        assert obj.running
        obj.stop()

    def test_switching_to_desktop_capture_releases_the_source(self, idle):
        obj, _ = idle
        c = cfg("udp")
        obj.tick(c)
        c.screenshot_method = "mss"
        obj.tick(c)
        assert not obj.running


def test_reason_banner_is_drawn_only_while_not_running():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    sc = pytest.importorskip("core.screen_capture")
    frame = np.zeros((200, 640, 3), np.uint8)
    c = types.SimpleNamespace(ai_idle_reason="AI off: no model installed", Running=False)
    out = frame.copy()
    sc._draw_reason_banner(out, c.ai_idle_reason, False)
    assert out[:20].any() and not out[100:].any()       # strip along the top only
    assert cv2 is not None


def test_idle_capture_receives_a_udp_stream_without_a_model():
    """The reported bug: no model => no AI loop => the UDP stream was never received."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    pytest.importorskip("mss")
    from core.config import Config
    from core.udp_receiver import HEADER_FORMAT, HEADER_SIZE
    from core import screen_capture as sc

    with socket.socket() as probe:                      # a free UDP port
        probe.bind(("127.0.0.1", 0))
    s_probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s_probe.bind(("127.0.0.1", 0))
    port = s_probe.getsockname()[1]
    s_probe.close()

    config = Config()
    config.screenshot_method = "udp"
    config.udp_bind_ip = "127.0.0.1"
    config.udp_bind_port = port
    config.Running = False
    config.ai_idle_reason = "AI off: no model installed"

    stop = threading.Event()

    def sender():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ok, buf = cv2.imencode(".jpg", np.random.randint(0, 255, (320, 320, 3), np.uint8))
        data, fid, payload = buf.tobytes(), 0, 1400 - HEADER_SIZE
        while not stop.is_set():
            n = (len(data) + payload - 1) // payload
            for i in range(n):
                chunk = data[i * payload:(i + 1) * payload]
                sock.sendto(struct.pack(HEADER_FORMAT, fid, len(data), i, n, len(chunk)) + chunk, ("127.0.0.1", port))
            fid += 1
            time.sleep(1 / 60)

    threading.Thread(target=sender, daemon=True).start()
    idle = ic.IdleCapture()
    try:
        idle.tick(config)
        got = None
        deadline = time.time() + 4
        while time.time() < deadline and got is None:
            got = sc.get_preview_frame()                # what the side panel / Web Control read
            time.sleep(0.05)
        assert idle.running
        assert got is not None, "no preview frame although a UDP stream is being sent"
        deadline = time.time() + 4
        while time.time() < deadline and getattr(config, "udp_recv_fps", 0) <= 5:     # the stat refreshes about once a second
            time.sleep(0.1)
        assert getattr(config, "udp_recv_fps", 0) > 5
    finally:
        stop.set()
        idle.stop()
