from core.config_rev import RevisionTracker


class Box:
    def __init__(self):
        self.v = 0


def make(**kw):
    clock = [0.0]
    t = RevisionTracker(lambda b: f"v={b.v}", clock=lambda: clock[0], **kw)
    return t, clock


def test_revision_moves_only_when_the_settings_change():
    t, clock = make()
    box = Box()
    first = t.current(box)
    clock[0] += 1
    assert t.current(box) == first
    box.v = 5
    clock[0] += 1
    assert t.current(box) == first + 1
    clock[0] += 1
    assert t.current(box) == first + 1


def test_looks_are_rate_limited_however_many_clients_ask():
    calls = []
    clock = [0.0]
    t = RevisionTracker(lambda b: calls.append(1) or "same", clock=lambda: clock[0], min_interval_s=0.5)
    box = Box()
    for _ in range(100):
        t.current(box)
        clock[0] += 0.001
    assert len(calls) == 1
    clock[0] += 1
    t.current(box)
    assert len(calls) == 2


def test_a_change_inside_the_interval_is_seen_at_the_next_look():
    t, clock = make()
    box = Box()
    r0 = t.current(box)
    box.v = 1
    clock[0] += 0.1
    assert t.current(box) == r0                      # too soon: the cached revision
    clock[0] += 0.6
    assert t.current(box) == r0 + 1


def test_a_failing_fingerprint_keeps_the_revision():
    clock = [0.0]

    def boom(_):
        raise RuntimeError("dictionary changed size during iteration")
    t = RevisionTracker(boom, clock=lambda: clock[0])
    assert t.current(Box()) == 1


def test_real_config_runtime_values_do_not_move_it():
    from unittest.mock import patch
    from core.config import Config
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        cfg = Config()
    clock = [0.0]
    t = RevisionTracker(clock=lambda: clock[0])
    r0 = t.current(cfg)
    cfg.detection_seq = 99
    cfg.latest_boxes = [1, 2, 3]
    cfg.fov_effective_size = 77
    clock[0] += 1
    assert t.current(cfg) == r0
    cfg.fov_size = cfg.fov_size + 3
    clock[0] += 1
    assert t.current(cfg) == r0 + 1
