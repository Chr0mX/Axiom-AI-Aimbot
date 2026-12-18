"""Mouse Profile data model, segmentation, package I/O and importers (core/mouse_profile.py)."""
import json
import os

import numpy as np
import pytest

from core import mouse_profile as mp
from core.mouse_profile import ProfileError, build_recording
from mouse_sim import simulate_session


@pytest.fixture(scope="module")
def rec():
    return simulate_session(seconds=8.0, seed=5).result()


def line_motion(n=500, dx=2, dy=1, dt_us=1000):
    t = np.arange(n) * dt_us
    return t, np.full(n, dx), np.full(n, dy)


class TestBuild:
    def test_basic_and_dtypes(self):
        r = build_recording(*line_motion())
        assert r.t_us.dtype == np.int64 and r.dx.dtype == np.int32 and r.cx.dtype == np.float32
        assert len(r) == 500 and r.duration_us == 499_000

    @pytest.mark.parametrize("bad", [
        lambda t, x, y: (t, x, y[:-1]),                       # length mismatch
        lambda t, x, y: (t, np.where(np.arange(len(x)) == 5, np.nan, x), y),
        lambda t, x, y: (t, np.where(np.arange(len(x)) == 5, 40000, x), y),
        lambda t, x, y: (t[::-1], x, y),                       # backwards
        lambda t, x, y: (t[:1], x[:1], y[:1]),                 # too few
        lambda t, x, y: (t * 1_000_000, x, y),                 # > 1 hour
    ])
    def test_rejects_bad_arrays(self, bad):
        with pytest.raises(ProfileError):
            build_recording(*bad(*line_motion()))

    def test_rejects_too_slow_sampling(self):
        with pytest.raises(ProfileError):
            build_recording(*line_motion(n=50, dt_us=100_000))  # 100 ms gaps are pauses -> no moving rate

    def test_rebase_and_negative(self):
        t, x, y = line_motion()
        r = build_recording(t + 5_000_000, x, y, rebase=True)
        assert r.t_us[0] == 0
        with pytest.raises(ProfileError):
            build_recording(t - 10, x, y)

    def test_does_not_rebase_session_times(self):
        t, x, y = line_motion()
        r = build_recording(t + 7000, x, y)
        assert r.t_us[0] == 7000


class TestSummary:
    def test_numbers(self, rec):
        s = mp.summarize(rec)
        assert s["samples"] == len(rec) and s["effective_hz"] == pytest.approx(1000.0, rel=0.02)
        assert s["median_dt_us"] == pytest.approx(1000.0, rel=0.02)
        assert s["hits"] == s["clicks"] and s["accuracy"] == 1.0 and s["targets"] >= s["hits"]
        assert s["flags"] == []

    def test_flags_extreme_delta_and_low_rate(self):
        t, x, y = line_motion(n=400, dx=9000, dy=0, dt_us=15_000)
        s = mp.summarize(build_recording(t, x, y))
        assert "extreme_delta" in s["flags"] and "low_rate" in s["flags"]


class TestSegments:
    def test_one_window_per_hit_with_ordered_phases(self, rec):
        segs, skipped = mp.segment(rec)
        hits = [t for t in rec.targets if t["hit_t_us"] >= 0]
        assert len(segs) + len(skipped) == len(hits) and len(segs) >= len(hits) - 1
        for seg in segs:
            ph = seg["phases"]
            assert seg["t_start_us"] <= seg["onset_us"] < seg["t_end_us"] <= seg["click_up_us"]
            a, d, c = ph["approach"], ph["decel"], ph["click_dwell"]
            assert a["t_start_us"] == seg["onset_us"] and a["t_end_us"] <= seg["t_end_us"]
            if d:
                assert d["t_start_us"] >= a["t_end_us"] - 1 and d["t_end_us"] <= c["t_start_us"] + 1
            assert c["t_end_us"] == seg["click_up_us"]
            assert ph["post_click"] and ph["post_click"]["t_start_us"] == seg["click_up_us"]
            for p in ph.values():
                if p:
                    assert 0 <= p["start_idx"] <= p["end_idx"] <= len(rec)

    def test_net_counts_reach_the_target(self, rec):
        segs, _ = mp.segment(rec)
        by_id = {t["target_id"]: t for t in rec.targets}
        px = rec.meta["px_per_count"]
        for seg in segs[1:]:                              # first window starts from the canvas centre
            tg = by_id[seg["target_id"]]
            i0 = int(np.searchsorted(rec.t_us, seg["onset_us"]))
            cx, cy = float(rec.cx[i0]), float(rec.cy[i0])
            assert seg["net_counts"][0] * px == pytest.approx(tg["tx"] - cx, abs=6)
            assert seg["net_counts"][1] * px == pytest.approx(tg["ty"] - cy, abs=6)

    def test_speed_only_fallback_finds_gestures(self):
        n = 3000
        dx = np.zeros(n)
        for start in (200, 1200, 2200):
            tau = np.linspace(0, 1, 300)
            v = 30 * np.gradient(10 * tau**3 - 15 * tau**4 + 6 * tau**5) * 300 / 30
            dx[start:start + 300] = np.round(v)
        r = build_recording(np.arange(n) * 1000, dx, np.zeros(n))
        segs, _ = mp.segment(r)
        assert len(segs) == 3 and all(s["target_id"] is None for s in segs)
        assert all(s["phases"]["approach"] and s["net_counts"][0] > 15 for s in segs)

    def test_raw_data_is_untouched_by_segmentation(self, rec):
        before = (rec.t_us.copy(), rec.dx.copy(), rec.dy.copy())
        mp.segment(rec)
        assert all(np.array_equal(a, b) for a, b in zip(before, (rec.t_us, rec.dx, rec.dy)))


class TestPackage:
    def test_round_trip(self, rec, tmp_path):
        name = mp.save_package(rec, "My Run!", folder=str(tmp_path))
        assert name == "My_Run"
        assert (tmp_path / "My_Run.json").exists() and (tmp_path / "My_Run.npz").exists()
        back = mp.load_package(name, folder=str(tmp_path))
        for a in ("t_us", "dx", "dy", "buttons", "event_type", "cx", "cy"):
            assert np.array_equal(getattr(back, a), getattr(rec, a), equal_nan=True), a
        assert back.targets == rec.targets and back.segments == rec.segments
        assert back.meta["theme"] == "range_grid" and back.meta["capture_mode"] == "raw_input"
        doc = json.loads((tmp_path / "My_Run.json").read_text())
        assert doc["kind"] == "mouse_profile" and doc["schema_version"] == 1
        assert doc["summary"]["samples"] == len(rec) and doc["data"]["sha256"]

    def test_never_overwrites(self, rec, tmp_path):
        a = mp.save_package(rec, "run", folder=str(tmp_path))
        b = mp.save_package(rec, "run", folder=str(tmp_path))
        assert (a, b) == ("run", "run_2")

    def test_checksum_mismatch_is_refused(self, rec, tmp_path):
        mp.save_package(rec, "x", folder=str(tmp_path))
        npz = tmp_path / "x.npz"
        npz.write_bytes(npz.read_bytes() + b"tamper")
        with pytest.raises(ProfileError, match="checksum"):
            mp.load_package("x", folder=str(tmp_path))

    def test_missing_data_corrupt_json_and_wrong_kind(self, rec, tmp_path):
        mp.save_package(rec, "x", folder=str(tmp_path))
        os.remove(tmp_path / "x.npz")
        with pytest.raises(ProfileError, match="missing"):
            mp.load_package("x", folder=str(tmp_path))
        (tmp_path / "bad.json").write_text("{not json")
        with pytest.raises(ProfileError):
            mp.load_package("bad", folder=str(tmp_path))
        (tmp_path / "other.json").write_text('{"kind": "preset"}')
        with pytest.raises(ProfileError, match="not a Mouse Profile"):
            mp.load_package("other", folder=str(tmp_path))

    def test_newer_schema_is_refused(self, rec, tmp_path):
        mp.save_package(rec, "x", folder=str(tmp_path))
        doc = json.loads((tmp_path / "x.json").read_text())
        doc["schema_version"] = 99
        (tmp_path / "x.json").write_text(json.dumps(doc))
        with pytest.raises(ProfileError, match="newer"):
            mp.load_package("x", folder=str(tmp_path))

    def test_listing_skips_broken_and_half_written(self, rec, tmp_path):
        mp.save_package(rec, "good", folder=str(tmp_path))
        (tmp_path / "junk.json").write_text("nope")
        (tmp_path / "half.json").write_text(json.dumps({"kind": "mouse_profile", "data": {"file": "half.npz"}}))
        assert [r["name"] for r in mp.list_profiles(str(tmp_path))] == ["good"]

    def test_delete(self, rec, tmp_path):
        mp.save_package(rec, "gone", folder=str(tmp_path))
        assert mp.delete_profile("gone", folder=str(tmp_path)) and mp.list_profiles(str(tmp_path)) == []
        assert not mp.delete_profile("gone", folder=str(tmp_path))

    @pytest.mark.parametrize("raw,expected", [("a b", "a_b"), ("../../etc", "etc"), ("con", "profile"), ("", "profile"),
                                              ("é", "profile"), ("x" * 100, "x" * 40)])
    def test_names_are_sanitized(self, raw, expected):
        assert mp.sanitize_name(raw) == expected

    def test_uses_the_user_folder_by_default(self, rec, tmp_path, monkeypatch):
        monkeypatch.setenv("AXIOM_USER_DIR", str(tmp_path))
        name = mp.save_package(rec, "viauser")
        assert (tmp_path / "mouse_profiles" / (name + ".json")).exists()
        assert [r["name"] for r in mp.list_profiles()] == [name]


class TestImport:
    def test_csv_with_header_in_ms(self, tmp_path):
        p = tmp_path / "a.csv"
        p.write_text("t_ms,dx,dy,buttons\n" + "\n".join(f"{i},{i % 3},{1},0" for i in range(600)))
        res = mp.import_file(str(p))
        assert len(res.recording) == 600 and res.recording.duration_us == 599_000 and res.recording.meta["capture_mode"] == "imported"

    @pytest.mark.parametrize("col,scale", [("t_us", 1000), ("t_ms", 1), ("t_s", 0.001)])
    def test_time_units(self, tmp_path, col, scale):
        p = tmp_path / "u.csv"
        p.write_text(f"{col},dx,dy\n" + "\n".join(f"{i * scale},1,1" for i in range(400)))
        assert mp.import_file(str(p)).recording.duration_us == pytest.approx(399_000, abs=2)

    def test_headerless_three_and_two_columns(self, tmp_path):
        p3, p2 = tmp_path / "3.csv", tmp_path / "2.csv"
        p3.write_text("\n".join(f"{i},1,2" for i in range(300)))
        p2.write_text("\n".join("1,2" for _ in range(300)))
        r3, r2 = mp.import_file(str(p3)), mp.import_file(str(p2))
        assert r3.recording.duration_us == 299_000 and r3.notes
        assert r2.recording.duration_us == 299_000 and "1000" in r2.notes[0]

    def test_event_names_and_float_deltas_noted(self, tmp_path):
        p = tmp_path / "e.csv"
        p.write_text("t_us,dx,dy,event_type,buttons\n" + "\n".join(
            f"{i * 1000},{i % 3 + 0.4},1,{'down' if i == 10 else 'up' if i == 20 else 'move'},{1 if 10 <= i < 20 else 0}"
            for i in range(300)))
        res = mp.import_file(str(p))
        assert (res.recording.event_type == mp.EVENT_DOWN).sum() == 1 and any("rounded" in n for n in res.notes)

    def test_unreadable_rows_are_skipped_but_too_many_fail(self, tmp_path):
        ok = tmp_path / "ok.csv"
        rows = [f"{i},1,1" for i in range(1000)]
        rows[500] = "x,y,z"
        ok.write_text("t_ms,dx,dy\n" + "\n".join(rows))
        res = mp.import_file(str(ok))
        assert len(res.recording) == 999 and any("skipped" in n for n in res.notes)
        bad = tmp_path / "bad.csv"
        bad.write_text("t_ms,dx,dy\n" + "\n".join("a,b,c" if i % 2 else f"{i},1,1" for i in range(400)))
        with pytest.raises(ProfileError):
            mp.import_file(str(bad))

    def test_csv_without_dx_dy_or_wrong_width(self, tmp_path):
        p = tmp_path / "n.csv"
        p.write_text("t_ms,foo,bar\n1,2,3\n2,3,4\n3,4,5\n")
        with pytest.raises(ProfileError, match="dx and dy"):
            mp.import_file(str(p))
        q = tmp_path / "w.csv"
        q.write_text("1,2,3,4\n2,3,4,5\n3,4,5,6\n")
        with pytest.raises(ProfileError, match="columns"):
            mp.import_file(str(q))

    def test_npz_standalone_and_abcurves_style(self, tmp_path):
        t, x, y = line_motion()
        np.savez(tmp_path / "s.npz", t_us=t, dx=x, dy=y)
        assert len(mp.import_file(str(tmp_path / "s.npz")).recording) == 500
        np.savez(tmp_path / "a.npz", raw_dxdy=np.stack([x, y], 1).astype(np.int16))
        res = mp.import_file(str(tmp_path / "a.npz"))
        assert res.recording.duration_us == 499_000 and res.notes
        np.savez(tmp_path / "x.npz", foo=np.zeros(3))
        with pytest.raises(ProfileError):
            mp.import_file(str(tmp_path / "x.npz"))

    def test_pickled_npz_is_not_loaded(self, tmp_path):
        np.savez(tmp_path / "p.npz", t_us=np.array([object(), object()], dtype=object), dx=np.zeros(2), dy=np.zeros(2))
        with pytest.raises(ProfileError):
            mp.import_file(str(tmp_path / "p.npz"))

    def test_json_package_import_and_errors(self, rec, tmp_path):
        mp.save_package(rec, "pkg", folder=str(tmp_path))
        res = mp.import_file(str(tmp_path / "pkg.json"))
        assert len(res.recording) == len(rec)
        with pytest.raises(ProfileError):
            mp.import_file(str(tmp_path / "nope.csv"))
        (tmp_path / "t.txt").write_text("x")
        with pytest.raises(ProfileError, match=".json, .npz or .csv"):
            mp.import_file(str(tmp_path / "t.txt"))

    def test_oversized_file_is_refused_without_reading(self, tmp_path, monkeypatch):
        p = tmp_path / "big.csv"
        p.write_text("1,2,3\n" * 5)
        monkeypatch.setattr(mp, "MAX_FILE_BYTES", 10)
        with pytest.raises(ProfileError, match="50 MB"):
            mp.import_file(str(p))


class TestConfig:
    def _cfg(self):
        from core.config import Config
        return Config()

    def test_defaults(self):
        c = self._cfg()
        assert (c.mouse_profile_active, c.mouse_profile_theme, c.mouse_profile_duration_s, c.mouse_profile_cursor_scale) == \
            ("", "range_grid", 30, 1.0)

    def test_round_trip_and_clamps(self):
        from core.config import validate_config
        c = self._cfg()
        c.mouse_profile_active, c.mouse_profile_theme = "../x y", "nope"
        c.mouse_profile_duration_s, c.mouse_profile_cursor_scale = 99999, 100.0
        validate_config(c)
        assert (c.mouse_profile_active, c.mouse_profile_theme, c.mouse_profile_duration_s, c.mouse_profile_cursor_scale) == \
            ("x_y", "range_grid", 600, 4.0)
        c.mouse_profile_theme, c.mouse_profile_duration_s = "track_lab", 2
        d = c.to_dict()
        assert d["mouse_profile"]["theme"] == "track_lab"
        c2 = self._cfg()
        c2.from_dict(d)
        validate_config(c2)
        assert (c2.mouse_profile_theme, c2.mouse_profile_active) == ("track_lab", "x_y") and c2.mouse_profile_duration_s == 5

    def test_record_target_default_clamp_and_round_trip(self):
        from core.config import validate_config
        c = self._cfg()
        assert c.mouse_profile_target == "auto"
        c.mouse_profile_target = "WEB"
        validate_config(c)
        assert c.mouse_profile_target == "web"
        c.mouse_profile_target = "elsewhere"
        validate_config(c)
        assert c.mouse_profile_target == "auto"
        c.mouse_profile_target = "local"
        d = c.to_dict()
        assert d["mouse_profile"]["target"] == "local"
        c2 = self._cfg()
        c2.from_dict(d)
        assert c2.mouse_profile_target == "local"

    def test_not_in_aim_presets_and_excluded_from_snapshots(self):
        from core.config_manager import _AIM_PRESET_FIELDS, _SNAPSHOT_EXCLUDED_FIELDS
        assert not any(f.startswith("mouse_profile") for f in _AIM_PRESET_FIELDS)
        assert "mouse_profile_active" in _SNAPSHOT_EXCLUDED_FIELDS
