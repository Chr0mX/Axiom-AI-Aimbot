"""Autosave: settled changes reach disk, idle sessions never write, failures back off."""
import json
import time
from unittest.mock import patch

import pytest

from core import autosave
from core.autosave import AutoSaver, AutoSaveThread


class Box:
    """A stand-in config: the fingerprint is just its value."""
    def __init__(self, value=0):
        self.value = value


def _fp(box):
    return f"v={box.value}"


def make(box=None, save=None, **kw):
    box = box or Box()
    log = []

    def default_save(cfg, quiet=False):
        log.append((cfg.value, quiet))
        return True
    return box, log, AutoSaver(box, save or default_save, fingerprint_fn=_fp, **kw)


class TestSettleRule:
    def test_first_look_is_only_the_baseline(self):
        box, log, a = make()
        assert a.tick(0) is False and log == []

    def test_unchanged_never_writes(self):
        box, log, a = make()
        for t in range(50):
            a.tick(t)
        assert log == [] and a.saves == 0

    def test_a_change_is_saved_on_the_second_matching_look(self):
        box, log, a = make()
        a.tick(0)
        box.value = 5
        assert a.tick(3) is False          # seen once
        assert a.tick(6) is True           # still the same: write
        assert log == [(5, True)]
        assert a.tick(9) is False          # nothing more to write
        assert a.saves == 1

    def test_a_drag_is_one_write_after_it_stopped(self):
        box, log, a = make()
        a.tick(0)
        for i, t in enumerate(range(3, 30, 3)):       # the value keeps moving at every look
            box.value = 100 + i
            assert a.tick(t) is False
        assert log == []
        assert a.tick(30) is True                              # it stopped: the second look at the final value writes
        assert log == [(box.value, True)]
        assert a.tick(33) is False                             # and only once

    def test_changing_back_before_the_second_look_writes_nothing(self):
        box, log, a = make()
        a.tick(0)
        box.value = 9
        a.tick(3)
        box.value = 0
        a.tick(6)
        a.tick(9)
        assert log == [] and a.saves == 0

    def test_a_crash_within_one_interval_leaves_the_old_file(self):
        """The reason for the second look: a setting that kills the app right after it is applied is not written."""
        box, log, a = make()
        a.tick(0)
        box.value = 666
        a.tick(3)                          # the process dies here
        assert log == []


class TestFailureHandling:
    def test_failed_save_backs_off_then_retries(self):
        results = iter([False, True])
        calls = []

        def flaky(cfg, quiet=False):
            calls.append(1)
            return next(results)
        box, _, a = make(save=flaky, retry_after_s=30.0)
        a.tick(0)
        box.value = 1
        a.tick(3)
        assert a.tick(6) is False and len(calls) == 1 and a.failures == 1
        assert a.tick(20) is False and len(calls) == 1          # still backing off
        assert a.tick(40) is True and len(calls) == 2           # retried, and now written

    def test_exception_in_save_is_a_failure_not_a_crash(self):
        def boom(cfg, quiet=False):
            raise OSError("disk full")
        box, _, a = make(save=boom)
        a.tick(0)
        box.value = 1
        a.tick(3)
        assert a.tick(6) is False and a.failures == 1

    def test_save_without_quiet_option_still_works(self):
        seen = []

        def plain(cfg):
            seen.append(cfg.value)
            return True
        box, _, a = make(save=plain)
        a.tick(0)
        box.value = 4
        a.tick(3)
        assert a.tick(6) is True and seen == [4]

    def test_fingerprint_error_skips_the_look(self):
        box = Box()

        def bad(_):
            raise RuntimeError("dictionary changed size during iteration")
        a = AutoSaver(box, lambda c, quiet=False: True, fingerprint_fn=bad)
        assert a.tick(0) is False


def test_note_saved_prevents_a_second_write():
    box, log, a = make()
    a.tick(0)
    box.value = 2
    a.tick(3)
    a.note_saved()                         # an explicit save just wrote exactly this state
    assert a.tick(6) is False and log == []


class TestRealConfig:
    @pytest.fixture
    def cfg(self):
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_a_changed_setting_reaches_config_json(self, cfg, tmp_path):
        saver = AutoSaver(cfg)
        saver.tick(0)
        cfg.fov_size = 321
        saver.tick(3)
        assert saver.tick(6) is True
        data = json.loads((tmp_path / "user" / "config.json").read_text(encoding="utf-8")) \
            if (tmp_path / "user" / "config.json").exists() else None
        if data is None:                                         # AXIOM_USER_DIR is the tmp dir itself
            data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert data["aim"]["fov_size"] == 321

    def test_state_fields_count_too(self, cfg):
        saver = AutoSaver(cfg)
        saver.tick(0)
        cfg.preset_slots = ["a", "", "", "", ""]
        saver.tick(3)
        assert saver.tick(6) is True

    def test_runtime_only_values_never_trigger_a_write(self, cfg):
        saver = AutoSaver(cfg)
        saver.tick(0)
        for i in range(10):
            cfg.fov_effective_size = 100 + i
            cfg.latest_boxes = [i]
            cfg.detection_seq = i
            saver.tick(3 + i)
        assert saver.saves == 0

    def test_no_temp_files_are_left_behind(self, cfg, tmp_path):
        saver = AutoSaver(cfg)
        saver.tick(0)
        cfg.fov_size = 222
        saver.tick(3)
        saver.tick(6)
        leftovers = [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]
        assert leftovers == []

    def test_fingerprint_is_stable_for_an_unchanged_config(self, cfg):
        assert autosave.fingerprint(cfg) == autosave.fingerprint(cfg)


def test_thread_ticks_and_stops_promptly():
    ticks = []

    class Probe:
        def tick(self):
            ticks.append(1)
    t = AutoSaveThread(Probe(), interval_s=0.5)
    t.start()
    time.sleep(1.3)
    start = time.monotonic()
    t.stop(join_timeout_s=2.0)
    assert time.monotonic() - start < 0.4 and not t.is_alive()
    assert 1 <= len(ticks) <= 3


def test_thread_survives_a_failing_tick():
    class Probe:
        n = 0

        def tick(self):
            Probe.n += 1
            raise RuntimeError("tick failed")
    t = AutoSaveThread(Probe(), interval_s=0.5)
    t.start()
    time.sleep(1.2)
    alive = t.is_alive()
    t.stop()
    assert alive and Probe.n >= 1
