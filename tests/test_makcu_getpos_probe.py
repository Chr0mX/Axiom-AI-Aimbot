"""tools/makcu_getpos_probe.py against a fake MAKCU serial port (no hardware)."""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "makcu_getpos_probe", os.path.join(os.path.dirname(__file__), "..", "tools", "makcu_getpos_probe.py"))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class FakeMakcu:
    """Answers the commands the probe sends; the pointer moves 3 counts right per poll."""

    def __init__(self):
        self.x, self.y, self.screen = 960, 540, (1920, 1080)
        self.out = b""
        self.log = []

    def reset_input_buffer(self):
        self.out = b""

    @property
    def in_waiting(self):
        return len(self.out)

    def read(self, n):
        data, self.out = self.out[:n], self.out[n:]
        return data

    def write(self, data):
        cmd = data.decode().strip()
        self.log.append(cmd)
        if cmd == "km.version()":
            self.out = b"km.MAKCU\r\n>>> "
        elif cmd == "km.screen()":
            self.out = f"km.screen({self.screen[0]},{self.screen[1]})\r\n>>> ".encode()
        elif cmd.startswith("km.screen("):
            w, h = cmd[len("km.screen("):-1].split(",")
            self.screen, self.x, self.y = (int(w), int(h)), int(w) // 2, int(h) // 2
        elif cmd == "km.getpos()":
            self.x += 3
            self.out = f"km.getpos({self.x},{self.y})\r\n>>> ".encode()


def test_parsers():
    assert probe.parse_getpos("km.getpos(12,-7)\r\n>>> ") == (12, -7)
    assert probe.parse_getpos("garbage") is None and probe.parse_getpos("") is None
    assert probe.parse_screen("km.screen(1920,1080)") == (1920, 1080)


def test_probe_enlarges_the_screen_polls_and_restores_it():
    ser = FakeMakcu()
    samples, failures, info = probe.run_probe(ser, seconds=0.05, screen=32767)
    assert failures == 0 and len(samples) > 5
    assert "km.screen(32767,32767)" in ser.log
    assert ser.screen == (1920, 1080)                       # restored
    assert info["screen_before"] == (1920, 1080)


def test_summary_numbers():
    samples = [(i * 0.001, 100 + 3 * i, 50, 0.0004) for i in range(101)]
    s = probe.summarize(samples)
    assert s["polls"] == 101 and s["net_dx"] == 300 and s["net_dy"] == 0
    assert s["polls_with_movement"] == 100 and s["max_step"] == 3
    assert abs(s["poll_hz"] - 1010) < 15 and s["gap_median_ms"] == 1.0


def test_summary_of_too_few_samples_does_not_raise():
    assert probe.summarize([], failures=3) == {"polls": 0, "failed": 3}
    assert probe.summarize([(0.0, 1, 1, 0.001)])["polls"] == 1


def test_unparsable_replies_are_counted():
    class Mute(FakeMakcu):
        def write(self, data):
            self.log.append(data.decode().strip())
    samples, failures, info = probe.run_probe(Mute(), seconds=0.05, screen=0)
    assert samples == [] and failures > 0
