"""core/data_collection.py: when a frame is saved, where it goes, and that the loop is never blocked."""
import os
import types
from datetime import datetime

import numpy as np
import pytest

from core import data_collection as dc


def cfg(**kw):
    base = dict(
        data_collection_enabled=True, data_collection_name="", data_collection_interval_ms=1000,
        data_collection_start_delay_s=0.0, data_collection_skip_unchanged=True, data_collection_change_pct=2.0,
        data_collection_min_confidence=0, data_collection_only_while_aiming=True, data_collection_format="png",
        data_collection_jpg_quality=90, data_collection_max_images=0, data_collection_min_free_gb=0.0,
        data_collection_count=0, data_collection_status="", data_collection_folder="")
    base.update(kw)
    return types.SimpleNamespace(**base)


def frame(value=100, size=64, alpha=True):
    f = np.full((size, size, 4 if alpha else 3), value, np.uint8)
    return f


def sig_of(f):
    return lambda: dc.frame_signature(f)


# ── names and paths ─────────────────────────────────────────────────────────────────────────────

class TestNames:
    @pytest.mark.parametrize("raw,expected", [
        ("My Run 1", "My_Run_1"), ("../../etc/passwd", "etcpasswd"), ("a/b\\c:d", "abcd"),
        ("  ", ""), ("", ""), (None, ""), ("---__", ""), ("naïve-ünï", "nave-n"), ("x" * 100, "x" * 40),
    ])
    def test_sanitize(self, raw, expected):
        assert dc.sanitize_name(raw) == expected

    @pytest.mark.parametrize("raw", ["con", "NUL", "com1", "LPT9", "Aux"])
    def test_windows_device_names_are_not_used_as_is(self, raw):
        assert dc.sanitize_name(raw).startswith("_")

    def test_random_name_is_short_hex_and_varies(self):
        a, b = dc.random_name(), dc.random_name()
        assert len(a) == 6 and int(a, 16) >= 0 and a != b


class TestTargetPath:
    when = datetime(2026, 12, 17, 9, 5, 7)

    def test_layout_is_date_folder_then_name_and_time(self, tmp_path):
        p = dc.target_path(str(tmp_path), self.when, "run", "png")
        assert p == os.path.join(str(tmp_path), "17-12-26", "run_09-05-07.png")

    def test_same_second_gets_a_suffix(self):
        taken = {os.path.join("b", "17-12-26", "run_09-05-07.png"), os.path.join("b", "17-12-26", "run_09-05-07_2.png")}
        p = dc.target_path("b", self.when, "run", "png", exists=lambda x: x in taken)
        assert p.endswith("run_09-05-07_3.png")

    def test_jpg_extension(self):
        assert dc.target_path("b", self.when, "r", "jpg").endswith(".jpg")


# ── change detection ────────────────────────────────────────────────────────────────────────────

class TestSignature:
    def test_identical_frames_have_zero_change(self):
        assert dc.changed_pct(dc.frame_signature(frame(100)), dc.frame_signature(frame(100))) == 0.0

    def test_brightness_change_is_measured_in_percent_of_the_range(self):
        pct = dc.changed_pct(dc.frame_signature(frame(0)), dc.frame_signature(frame(255)))
        assert pct == pytest.approx(100.0)
        small = dc.changed_pct(dc.frame_signature(frame(100)), dc.frame_signature(frame(105)))
        assert small == pytest.approx(5 / 255 * 100, abs=0.01)

    def test_works_for_bgr_gray_and_small_frames(self):
        assert dc.frame_signature(frame(1, alpha=False)).shape == (24, 24)
        assert dc.frame_signature(np.zeros((40, 40), np.uint8)).shape == (24, 24)
        assert dc.frame_signature(np.zeros((3, 3, 4), np.uint8)).shape == (24, 24)

    @pytest.mark.parametrize("bad", [None, np.zeros((1, 1, 4), np.uint8), np.zeros(5)])
    def test_unusable_frames_give_none(self, bad):
        assert dc.frame_signature(bad) is None


# ── policy ──────────────────────────────────────────────────────────────────────────────────────

class TestPolicy:
    def decide(self, p, c, now=100.0, aiming=True, since=50.0, conf=0.9, n=1, f=None):
        return p.decide(c, now, aiming, since, conf, n, sig_of(f if f is not None else frame()))

    def test_off(self):
        d = self.decide(dc.Policy(), cfg(data_collection_enabled=False))
        assert (d.save, d.reason) == (False, "off")

    def test_saves_when_aiming(self):
        assert self.decide(dc.Policy(), cfg()).save

    def test_not_aiming_is_skipped_unless_allowed(self):
        assert self.decide(dc.Policy(), cfg(), aiming=False).reason == "not aiming"
        assert self.decide(dc.Policy(), cfg(data_collection_only_while_aiming=False), aiming=False).save

    def test_start_delay_counts_from_the_press_and_restarts_each_time(self):
        p, c = dc.Policy(), cfg(data_collection_start_delay_s=2.0)
        assert self.decide(p, c, now=101.0, since=100.0).reason == "start delay"
        assert self.decide(p, c, now=102.1, since=100.0).save
        p2 = dc.Policy()
        assert self.decide(p2, c, now=300.5, since=300.0).reason == "start delay"      # a new press

    def test_start_delay_does_not_apply_when_collecting_without_aiming(self):
        c = cfg(data_collection_start_delay_s=5.0, data_collection_only_while_aiming=False)
        assert self.decide(dc.Policy(), c, aiming=False, since=0.0).save

    def test_interval(self):
        p, c = dc.Policy(), cfg(data_collection_interval_ms=1000)
        d = self.decide(p, c, now=100.0)
        p.commit(100.0, d.sig)
        assert self.decide(p, c, now=100.5, f=frame(200)).reason == "interval"
        assert self.decide(p, c, now=101.1, f=frame(200)).save

    def test_minimum_confidence(self):
        c = cfg(data_collection_min_confidence=80)
        assert self.decide(dc.Policy(), c, conf=0.79).reason == "confidence"
        assert self.decide(dc.Policy(), c, conf=0.80).save
        assert self.decide(dc.Policy(), c, conf=0.0, n=0).reason == "confidence"     # nothing detected

    def test_confidence_off_saves_frames_without_detections(self):
        assert self.decide(dc.Policy(), cfg(), conf=0.0, n=0).save

    def test_unchanged_frame_is_skipped_against_the_last_saved_one(self):
        p, c = dc.Policy(), cfg(data_collection_interval_ms=100)
        first = self.decide(p, c, now=100.0, f=frame(100))
        assert first.save
        p.commit(100.0, dc.frame_signature(frame(100)))
        assert self.decide(p, c, now=101.0, f=frame(101)).reason == "unchanged"
        assert self.decide(p, c, now=102.0, f=frame(160)).save

    def test_skip_unchanged_off_saves_identical_frames(self):
        p, c = dc.Policy(), cfg(data_collection_skip_unchanged=False, data_collection_interval_ms=100)
        p.commit(100.0, dc.frame_signature(frame(100)))
        assert self.decide(p, c, now=101.0, f=frame(100)).save

    def test_unreadable_frame_is_not_saved(self):
        p, c = dc.Policy(), cfg()
        p.commit(0.0, dc.frame_signature(frame(1)))
        d = p.decide(c, 100.0, True, 50.0, 0.9, 1, lambda: None)
        assert (d.save, d.reason) == (False, "no frame")

    def test_image_cap_stops_collection(self):
        p, c = dc.Policy(), cfg(data_collection_max_images=2)
        p.commit(1.0, None)
        p.commit(2.0, None)
        d = self.decide(p, c)
        assert not d.save and "limit of 2" in d.stop

    def test_disk_guard_stops_collection_and_is_checked_rarely(self):
        calls = []

        def free():
            calls.append(1)
            return 0.5
        p, c = dc.Policy(free_gb=free), cfg(data_collection_min_free_gb=1.0)
        d = self.decide(p, c, now=100.0)
        assert not d.save and "1 GB" in d.stop and len(calls) == 1

    def test_disk_guard_passes_with_enough_space_and_ignores_probe_errors(self):
        assert self.decide(dc.Policy(free_gb=lambda: 50.0), cfg(data_collection_min_free_gb=1.0)).save

        def broken():
            raise OSError("no such drive")
        assert self.decide(dc.Policy(free_gb=broken), cfg(data_collection_min_free_gb=1.0)).save

    def test_clock_moving_backwards_does_not_block_forever(self):
        p, c = dc.Policy(), cfg()
        p.commit(1000.0, dc.frame_signature(frame(0)))
        assert self.decide(p, c, now=10.0, f=frame(255)).save

    def test_policy_is_not_evaluated_more_than_20_times_a_second(self):
        p, c = dc.Policy(), cfg(data_collection_min_confidence=99)
        self.decide(p, c, now=100.0, conf=0.1)
        d = self.decide(p, c, now=100.01, conf=0.99)
        assert d.reason == "interval"


# ── collector + writer (real cv2) ───────────────────────────────────────────────────────────────

@pytest.fixture
def cv2_ok():
    return pytest.importorskip("cv2")


def files(base):
    return sorted(os.path.join(r, f) for r, _d, fs in os.walk(base) for f in fs)


def run_ticks(col, config, frames, start=1000.0, step=2.0, **kw):
    now = start
    for f in frames:
        col.tick(config, kw.get("aiming", True), kw.get("since", 1.0), kw.get("conf", [0.9]), now,
                 (lambda fn, _f=f: fn(_f)))
        now += step
    return now


class TestCollector:
    def test_saves_png_files_in_the_date_folder_with_the_chosen_name(self, tmp_path, cv2_ok):
        c, col = cfg(data_collection_name="duel"), dc.Collector(base=str(tmp_path))
        run_ticks(col, c, [frame(10), frame(120), frame(240)])
        col.close(c)
        got = files(tmp_path)
        assert len(got) == 3 and all(g.endswith(".png") for g in got)
        for g in got:
            rel = os.path.relpath(g, tmp_path).split(os.sep)
            assert len(rel) == 2 and rel[1].startswith("duel_") and len(rel[0]) == 8 and rel[0].count("-") == 2
        assert c.data_collection_count == 3 and "3 image(s)" in c.data_collection_status

    def test_saved_png_is_bgr_and_matches_the_frame(self, tmp_path, cv2_ok):
        c, col = cfg(), dc.Collector(base=str(tmp_path))
        f = frame(0)
        f[:, :, 0], f[:, :, 1], f[:, :, 2] = 10, 20, 30                       # B, G, R
        run_ticks(col, c, [f])
        col.close(c)
        img = cv2_ok.imdecode(np.fromfile(files(tmp_path)[0], np.uint8), cv2_ok.IMREAD_UNCHANGED)
        assert img.shape == (64, 64, 3) and tuple(img[0, 0]) == (10, 20, 30)

    def test_jpg_format_and_quality(self, tmp_path, cv2_ok):
        c, col = cfg(data_collection_format="jpg", data_collection_jpg_quality=60), dc.Collector(base=str(tmp_path))
        run_ticks(col, c, [frame(50)])
        col.close(c)
        got = files(tmp_path)
        assert len(got) == 1 and got[0].endswith(".jpg")

    def test_no_name_gives_one_random_name_for_the_whole_run(self, tmp_path, cv2_ok):
        c, col = cfg(), dc.Collector(base=str(tmp_path))
        run_ticks(col, c, [frame(10), frame(120)])
        col.close(c)
        prefixes = {os.path.basename(g).rsplit("_", 1)[0] for g in files(tmp_path)}
        assert len(prefixes) == 1 and len(prefixes.pop()) == 6

    def test_same_second_files_do_not_overwrite_each_other(self, tmp_path, cv2_ok):
        c, col = cfg(data_collection_interval_ms=100, data_collection_name="a"), dc.Collector(base=str(tmp_path))
        run_ticks(col, c, [frame(10), frame(120), frame(240)], step=0.2)
        col.close(c)
        assert len(files(tmp_path)) == 3

    def test_unchanged_frames_are_saved_once(self, tmp_path, cv2_ok):
        c, col = cfg(), dc.Collector(base=str(tmp_path))
        run_ticks(col, c, [frame(100)] * 5)
        col.close(c)
        assert len(files(tmp_path)) == 1

    def test_nothing_is_written_while_off_or_not_aiming(self, tmp_path, cv2_ok):
        col = dc.Collector(base=str(tmp_path))
        run_ticks(col, cfg(data_collection_enabled=False), [frame(1), frame(200)])
        c = cfg()
        run_ticks(col, c, [frame(1), frame(200)], aiming=False)
        col.close(c)
        assert files(tmp_path) == []

    def test_image_cap_switches_collection_off_with_a_message(self, tmp_path, cv2_ok):
        c, col = cfg(data_collection_max_images=2), dc.Collector(base=str(tmp_path))
        run_ticks(col, c, [frame(10), frame(100), frame(200), frame(30)])
        col.close(c)
        assert len(files(tmp_path)) == 2
        assert c.data_collection_enabled is False and c.data_collection_status.startswith("Stopped")

    def test_switching_on_again_starts_a_new_run_with_a_reset_counter(self, tmp_path, cv2_ok):
        c, col = cfg(data_collection_name="r"), dc.Collector(base=str(tmp_path))
        t = run_ticks(col, c, [frame(10)])
        c.data_collection_enabled = False
        col.tick(c, True, 1.0, [0.9], t, lambda fn: fn(frame(10)))
        assert "Stopped" in c.data_collection_status
        c.data_collection_enabled = True
        run_ticks(col, c, [frame(200)], start=t + 10)
        col.close(c)
        assert c.data_collection_count == 1

    def test_a_missing_frame_is_skipped_quietly(self, tmp_path, cv2_ok):
        c, col = cfg(), dc.Collector(base=str(tmp_path))
        col.tick(c, True, 1.0, [0.9], 1000.0, lambda fn: None)
        col.close(c)
        assert files(tmp_path) == []

    def test_full_queue_drops_frames_instead_of_blocking(self, tmp_path, cv2_ok, monkeypatch):
        import threading
        gate = threading.Event()
        real = dc._Writer._write

        def slow(self, job):
            gate.wait(5)
            real(self, job)
        monkeypatch.setattr(dc._Writer, "_write", slow)
        c, col = cfg(data_collection_interval_ms=100, data_collection_name="q"), dc.Collector(base=str(tmp_path))
        decisions = []
        now = 1000.0
        for i in range(12):
            decisions.append(col.tick(c, True, 1.0, [0.9], now, (lambda fn, _f=frame(i * 20): fn(_f))))
            now += 0.5
        assert any(d is not None and d.reason == "writer busy" for d in decisions)
        gate.set()
        col.close(c)
        assert 1 <= len(files(tmp_path)) <= 12

    def test_write_failures_stop_collection_and_leave_no_part_files(self, tmp_path, cv2_ok, monkeypatch):
        import time

        def boom(*_a, **_k):
            raise OSError("disk full")
        monkeypatch.setattr(os, "replace", boom)
        c, col = cfg(data_collection_interval_ms=100), dc.Collector(base=str(tmp_path))
        now, i, deadline = 1000.0, 0, time.time() + 5
        while c.data_collection_enabled and time.time() < deadline:      # the writer thread decides when it gives up
            col.tick(c, True, 1.0, [0.9], now, (lambda fn, _f=frame((i * 37) % 256): fn(_f)))
            now += 0.5
            i += 1
            time.sleep(0.01)
        col.tick(c, True, 1.0, [0.9], now, lambda fn: fn(frame()))        # the next tick ends the run
        col.close(c)
        assert c.data_collection_enabled is False and "failing" in c.data_collection_status
        assert [f for f in files(tmp_path) if f.endswith(".part")] == []

    def test_tick_survives_odd_confidence_values(self, tmp_path, cv2_ok):
        c, col = cfg(data_collection_min_confidence=50), dc.Collector(base=str(tmp_path))
        assert col.tick(c, True, 1.0, ["x"], 1000.0, lambda fn: fn(frame())).reason == "confidence"
        assert col.tick(c, True, 1.0, None, 1001.0, lambda fn: fn(frame())).reason == "confidence"
        col.close(c)


def test_encode_image_returns_bytes(cv2_ok):
    assert dc.encode_image(frame(5), "png", 90)[:4] == b"\x89PNG"
    assert dc.encode_image(frame(5), "jpg", 80)[:2] == b"\xff\xd8"


# ── config ──────────────────────────────────────────────────────────────────────────────────────

class TestConfig:
    @pytest.fixture
    def Config(self):
        from core.config import Config
        return Config

    def test_defaults(self, Config):
        c = Config()
        assert c.data_collection_enabled is False and c.data_collection_format == "png"
        assert c.data_collection_interval_ms == 1000 and c.data_collection_only_while_aiming is True

    def test_enabled_is_never_persisted_or_loaded(self, Config):
        from core.config import _FIELD_MAP
        assert "data_collection_enabled" not in _FIELD_MAP
        c = Config()
        c.data_collection_enabled = True
        assert "enabled" not in c.to_dict().get("data_collection", {})
        d = Config()
        d.from_dict({"data_collection": {"enabled": True, "interval_ms": 500}})
        assert d.data_collection_enabled is False and d.data_collection_interval_ms == 500

    def test_settings_round_trip(self, Config):
        c = Config()
        c.data_collection_name = "duel"
        c.data_collection_format = "jpg"
        c.data_collection_min_confidence = 80
        data = c.to_dict()
        d = Config()
        d.from_dict(data)
        assert (d.data_collection_name, d.data_collection_format, d.data_collection_min_confidence) == ("duel", "jpg", 80)

    def test_validation_clamps_and_sanitizes(self, Config):
        from core.config import validate_config
        c = Config()
        c.data_collection_name = "../../evil name"
        c.data_collection_interval_ms = 5
        c.data_collection_start_delay_s = 9999
        c.data_collection_change_pct = float("nan")
        c.data_collection_min_confidence = 500
        c.data_collection_jpg_quality = 3
        c.data_collection_max_images = -4
        c.data_collection_min_free_gb = float("inf")
        c.data_collection_format = "bmp"
        validate_config(c)
        assert c.data_collection_name == "evil_name"
        assert (c.data_collection_interval_ms, c.data_collection_start_delay_s) == (100, 60.0)
        assert c.data_collection_change_pct == 2.0 and c.data_collection_min_confidence == 100
        assert c.data_collection_jpg_quality == 60 and c.data_collection_max_images == 0
        assert c.data_collection_min_free_gb == 2.0 and c.data_collection_format == "png"
