"""core.roi_utils: "x1,y1,x2,y2" parsing/clamping and the OCR1 config validator."""

import pytest

from core.config import validate_config
from core.roi_utils import OCR_ROI_DEFAULT, clamp_roi, parse_roi


def Config():  # noqa: N802 - mirrors the class name at the call sites
    """Config without calling the Windows-only screen-size query."""
    from unittest.mock import patch

    from core.config import Config as _Config
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        return _Config()


@pytest.mark.parametrize("text,expected", [
    ("1500,954,1869,1057", (1500, 954, 1869, 1057)),
    (" 1 , 2 , 3 , 4 ", (1, 2, 3, 4)),
    ("", None), ("a,b,c,d", None), ("1,2,3", None), ("1,2,3,4,5", None),
    ("10,10,10,20", None), ("10,10,5,20", None), ("-1,0,5,5", None), (None, None), (5, None),
])
def test_parse_roi(text, expected):
    assert parse_roi(text) == expected


def test_clamp_roi():
    assert clamp_roi((1500, 954, 1869, 1057), 1920, 1080) == (1500, 954, 1869, 1057)
    assert clamp_roi((1500, 954, 1869, 1057), 1600, 1000) == (1500, 954, 1600, 1000)
    assert clamp_roi((1500, 954, 1869, 1057), 640, 640) is None


def test_default_matches_spec():
    assert parse_roi(OCR_ROI_DEFAULT) == (1500, 954, 1869, 1057)
    assert Config().ocr_roi_coords == OCR_ROI_DEFAULT


def test_validator_repairs_bad_values():
    c = Config()
    c.ocr_roi_coords = "garbage"
    c.ocr_udp_bind_port = 999999
    c.ocr_udp_bind_ip = " "
    validate_config(c)
    assert c.ocr_roi_coords == OCR_ROI_DEFAULT
    assert c.ocr_udp_bind_port == 65535
    assert c.ocr_udp_bind_ip == "0.0.0.0"


def test_ocr_fields_round_trip_and_old_config_loads():
    c = Config()
    assert (c.ocr_udp_enabled, c.ocr_udp_bind_port) == (False, 5602)
    c.ocr_udp_enabled, c.ocr_udp_bind_port, c.ocr_roi_coords = True, 5700, "1,2,30,40"
    d = c.to_dict()
    assert d["weapon_detection"]["ocr_udp_enabled"] is True
    c2 = Config()
    c2.from_dict(d)
    assert (c2.ocr_udp_enabled, c2.ocr_udp_bind_port, c2.ocr_roi_coords) == (True, 5700, "1,2,30,40")
    # A config written before these fields existed leaves the defaults alone.
    d.pop("weapon_detection")
    c3 = Config()
    c3.from_dict(d)
    assert (c3.ocr_udp_enabled, c3.ocr_udp_bind_port) == (False, 5602)
