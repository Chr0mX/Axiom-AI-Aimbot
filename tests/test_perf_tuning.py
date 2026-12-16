import sys

import pytest

from core import perf_tuning as pt


@pytest.fixture(autouse=True)
def _restore_interval():
    before = sys.getswitchinterval()
    yield
    sys.setswitchinterval(before)


class _Cfg:
    def __init__(self, ms=0):
        self.switch_interval_ms = ms


def test_normalize_snaps_to_choices_and_keeps_int_type():
    n = pt.normalize_switch_interval_ms
    assert n(0) == 0 and n(1) == 1 and isinstance(n(1.0), int) and n(0.5) == 0.5 and n(2) == 2
    assert n(0.4) == 0.5 and n(1.2) == 1 and n(7) == 2 and n("1") == 1
    assert n("x") == 0 and n(None) == 0 and n(float("nan")) == 0


def test_seconds_mapping():
    assert pt.switch_interval_seconds(0) is None
    assert pt.switch_interval_seconds(1) == 0.001 and pt.switch_interval_seconds(0.5) == 0.0005


def test_env_overrides_setting_and_invalid_env_is_ignored():
    assert pt.effective_switch_interval(_Cfg(2), {"AXIOM_SWITCH_INTERVAL_MS": "0.5"}) == 0.0005
    assert pt.effective_switch_interval(_Cfg(2), {"AXIOM_SWITCH_INTERVAL_MS": "bogus"}) == 0.002
    assert pt.effective_switch_interval(_Cfg(0), {}) is None


def test_apply_is_live_and_default_restores():
    default = sys.getswitchinterval()
    pt.apply_switch_interval(_Cfg(1), {})
    assert abs(sys.getswitchinterval() - 0.001) < 1e-9
    pt.apply_switch_interval(_Cfg(0), {})
    assert abs(sys.getswitchinterval() - pt._DEFAULT_INTERVAL[0]) < 1e-9
    assert pt._DEFAULT_INTERVAL[0] == pytest.approx(default) or pt._DEFAULT_INTERVAL[0] > 0


def test_config_field_validates_and_round_trips(tmp_path):
    from unittest.mock import patch
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core.config import Config
        cfg = Config()
    assert cfg.switch_interval_ms == 0 and cfg.gpu_preprocess_enabled is False
    d = cfg.to_dict()
    assert d["performance"]["switch_interval_ms"] == 0 and d["performance"]["gpu_preprocess"] is False
    cfg.switch_interval_ms = 0.7
    from core.config import validate_config
    validate_config(cfg)
    assert cfg.switch_interval_ms == 0.5
    cfg2 = Config()
    cfg2.from_dict({"performance": {"switch_interval_ms": 1, "gpu_preprocess": True}})
    assert cfg2.switch_interval_ms == 1 and cfg2.gpu_preprocess_enabled is True


def test_web_schema_roundtrip_applies_live():
    from unittest.mock import patch
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core.config import Config
        cfg = Config()
    from core import web_control_settings as wcs
    r = wcs.apply_tab_settings(cfg, "inference", {"switch_interval_ms": "1", "gpu_preprocess_enabled": True})
    assert r["ok"], r
    assert cfg.switch_interval_ms == 1 and cfg.gpu_preprocess_enabled is True
    assert abs(sys.getswitchinterval() - 0.001) < 1e-9
    got = wcs.get_tab_settings(cfg, "inference")
    assert got["switch_interval_ms"] == 1
    bad = wcs.apply_tab_settings(cfg, "inference", {"switch_interval_ms": "3"})
    assert not bad["ok"] and bad["reason"] == "invalid_choice"
