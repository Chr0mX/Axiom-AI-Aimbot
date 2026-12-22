"""config.json durability: atomic saves and no silent loss of unreadable files."""

import glob
import json
import os
from unittest.mock import patch

import pytest


@pytest.fixture
def cfg():
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core.config import Config
        return Config()


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestAtomicSave:
    def test_round_trip(self, cfg, tmp_path):
        from core.config import Config, load_config, save_config

        path = str(tmp_path / "config.json")
        cfg.fov_size = 321
        assert save_config(cfg, path) is True
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            fresh = Config()
        assert load_config(fresh, path) is True
        assert fresh.fov_size == 321

    def test_serialization_failure_keeps_existing_file(self, cfg, tmp_path):
        """The old code opened with 'w' first, so a failure while serializing
        left a 0-byte config.json."""
        from core.config import save_config

        path = str(tmp_path / "config.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"aim": {"fov_size": 123}}')

        with patch.object(type(cfg), "to_dict", side_effect=TypeError("boom")):
            assert save_config(cfg, path) is False

        assert _read(path) == '{"aim": {"fov_size": 123}}'
        assert glob.glob(str(tmp_path / "*.tmp")) == []

    def test_failure_while_swapping_keeps_existing_file_and_cleans_up(self, cfg, tmp_path):
        from core.config import save_config

        path = str(tmp_path / "config.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"original": true}')

        with patch("core.config.os.replace", side_effect=PermissionError("locked")):
            assert save_config(cfg, path) is False

        assert json.loads(_read(path)) == {"original": True}
        assert glob.glob(str(tmp_path / "*.tmp")) == []

    def test_concurrent_writers_never_collide_on_the_temp_file(self, tmp_path):
        """Web Control request threads save next to the GUI thread. All of them used to share one
        ``config.json.tmp``: the second open() truncated the first one's file and its os.replace then raised
        FileNotFoundError (71 failures in 600 racing writes when measured)."""
        import threading

        from core.config import _atomic_write_text

        path = str(tmp_path / "config.json")
        payloads = [json.dumps({"who": i, "pad": chr(97 + i) * 200_000}) for i in range(4)]
        errors = []

        def writer(text):
            for _ in range(60):
                try:
                    _atomic_write_text(path, text)
                except BaseException as exc:          # noqa: BLE001 - the test counts every failure
                    errors.append(type(exc).__name__)

        threads = [threading.Thread(target=writer, args=(p,)) for p in payloads]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert _read(path) in payloads               # one whole payload won, never a mix or a truncation
        assert glob.glob(str(tmp_path / "*.tmp")) == []

    def test_concurrent_save_config_calls_all_succeed(self, cfg, tmp_path):
        import threading

        from core.config import save_config

        path = str(tmp_path / "config.json")
        results = []

        def saver():
            for _ in range(25):
                results.append(save_config(cfg, path))

        threads = [threading.Thread(target=saver) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert results and all(results)
        assert isinstance(json.loads(_read(path)), dict)
        assert glob.glob(str(tmp_path / "*.tmp")) == []

    def test_state_json_is_written_atomically_too(self, cfg, tmp_path):
        from core.config import save_state

        path = str(tmp_path / "state.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"disclaimer_agreed": true}')
        with patch("core.config.os.replace", side_effect=OSError("disk")):
            assert save_state(cfg, path) is False
        assert json.loads(_read(path)) == {"disclaimer_agreed": True}


class TestUnreadableConfigIsPreserved:
    def test_truncated_json_is_moved_aside_not_lost(self, cfg, tmp_path):
        from core.config import load_config, save_config

        path = str(tmp_path / "config.json")
        broken = '{"aim": {"fov_si'
        with open(path, "w", encoding="utf-8") as f:
            f.write(broken)

        assert load_config(cfg, path) is False
        backups = glob.glob(str(tmp_path / "config.json.corrupt-*"))
        assert len(backups) == 1 and _read(backups[0]) == broken
        assert not os.path.exists(path)

        # main.py saves on shutdown: that must not clobber the preserved copy.
        assert save_config(cfg, path) is True
        assert _read(backups[0]) == broken

    def test_non_object_top_level_does_not_crash(self, cfg, tmp_path):
        """A JSON list used to raise AttributeError out of load_config()."""
        from core.config import load_config

        path = str(tmp_path / "config.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("[1, 2, 3]")

        assert load_config(cfg, path) is False
        assert len(glob.glob(str(tmp_path / "config.json.corrupt-*"))) == 1

    def test_empty_file_is_not_quarantined(self, cfg, tmp_path):
        from core.config import load_config

        path = str(tmp_path / "config.json")
        open(path, "w").close()
        assert load_config(cfg, path) is False
        assert glob.glob(str(tmp_path / "config.json.corrupt-*")) == []

    def test_missing_file_still_just_uses_defaults(self, cfg, tmp_path):
        from core.config import load_config

        assert load_config(cfg, str(tmp_path / "nope.json")) is False
        assert os.listdir(tmp_path) == []

    def test_valid_file_is_never_quarantined(self, cfg, tmp_path):
        from core.config import load_config, save_config

        path = str(tmp_path / "config.json")
        save_config(cfg, path)
        assert load_config(cfg, path) is True
        assert glob.glob(str(tmp_path / "*.corrupt-*")) == []


class TestTypedRepairOnLoad:
    """Hand-edited / imported values of the wrong type must not survive into the running config."""

    @pytest.fixture
    def cfg(self):
        from unittest.mock import patch
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            return Config()

    def test_humanization_values_are_coerced_and_clamped(self, cfg):
        cfg.from_dict({"humanization": {
            "intensity": "loud", "enabled": "maybe", "micro_jitter_base": 1e9, "micro_jitter_scale": float("nan"),
            "motion_variation_enabled": "false", "speed_shaping_low_factor": "0.5", "speed_shaping_high": -5}})
        h = cfg.humanization
        assert h.intensity == 0.5                       # not a number: the dataclass default
        assert h.enabled is False                       # not a boolean: the default
        assert h.micro_jitter_base == 2.0               # clamped to what the UI offers
        assert h.micro_jitter_scale == 0.025            # NaN -> default
        assert h.motion_variation_enabled is False      # "false" parsed
        assert h.speed_shaping_low_factor == 0.5        # numeric string accepted
        assert h.speed_shaping_high == 0.0              # clamped from below

    def test_a_bool_is_not_a_number(self, cfg):
        cfg.from_dict({"humanization": {"intensity": True}})
        assert cfg.humanization.intensity == 0.5

    def test_valid_values_are_untouched(self, cfg):
        cfg.from_dict({"humanization": {"enabled": True, "intensity": 0.8, "speed_shaping_high": 30}})
        h = cfg.humanization
        assert (h.enabled, h.intensity, h.speed_shaping_high) == (True, 0.8, 30.0)

    @pytest.mark.parametrize("bad", [None, "oops", 7, {"a": 1}, [None, "x", 3.5]])
    def test_aim_keys_always_three_ints(self, cfg, bad):
        cfg.from_dict({"keys": {"aim_keys": bad}})
        from core.config import validate_config
        validate_config(cfg)
        assert isinstance(cfg.AimKeys, list) and len(cfg.AimKeys) == 3
        assert all(isinstance(k, int) and 0 <= k <= 255 for k in cfg.AimKeys)

    def test_aim_keys_keep_valid_slots_and_repair_the_rest(self, cfg):
        from core.config import validate_config
        cfg.AimKeys = [0x05, "x"]
        validate_config(cfg)
        assert cfg.AimKeys == [0x05, 0x06, 0x02]

    @pytest.mark.parametrize("bad,expected", [
        (None, []), ("1,2", []), ([1, "2", 2.0, True, -4, 99999, None, "x"], [1, 2])])
    def test_target_classes_are_a_clean_list_of_ids(self, cfg, bad, expected):
        from core.config import validate_config
        cfg.aim_target_class_ids = bad
        validate_config(cfg)
        assert cfg.aim_target_class_ids == expected

    def test_round_trip_through_a_saved_file_is_unchanged(self, cfg, tmp_path):
        from core.config import load_config, save_config
        cfg.AimKeys = [1, 5, 6]
        cfg.aim_target_class_ids = [0, 2]
        cfg.humanization.enabled = True
        cfg.humanization.intensity = 0.25
        path = str(tmp_path / "rt.json")
        assert save_config(cfg, path)
        from unittest.mock import patch
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            fresh = Config()
        load_config(fresh, path)
        assert fresh.AimKeys == [1, 5, 6] and fresh.aim_target_class_ids == [0, 2]
        assert fresh.humanization.enabled is True and fresh.humanization.intensity == 0.25


class TestSnapshotCopy:
    def test_retries_a_dictionary_changed_during_the_copy(self, monkeypatch):
        import copy
        from core.config import snapshot_copy
        calls = []
        real = copy.deepcopy

        def flaky(obj):
            calls.append(1)
            if len(calls) < 3:
                raise RuntimeError("dictionary changed size during iteration")
            return real(obj)
        monkeypatch.setattr(copy, "deepcopy", flaky)
        assert snapshot_copy({"a": 1}) == {"a": 1} and len(calls) == 3

    def test_gives_up_after_the_attempts_and_raises(self, monkeypatch):
        import copy
        from core.config import snapshot_copy
        monkeypatch.setattr(copy, "deepcopy", lambda obj: (_ for _ in ()).throw(RuntimeError("still changing")))
        with pytest.raises(RuntimeError):
            snapshot_copy({}, attempts=3)

    def test_other_errors_are_not_retried(self, monkeypatch):
        import copy
        from core.config import snapshot_copy
        calls = []
        monkeypatch.setattr(copy, "deepcopy", lambda obj: calls.append(1) or (_ for _ in ()).throw(TypeError("no lock")))
        with pytest.raises(TypeError):
            snapshot_copy({})
        assert len(calls) == 1
