"""Right-hand preview panel: which sections show (stream / ROI) for a given config."""
import types

import pytest



@pytest.fixture(scope="module")
def preview_sections():
    from core.preview_sections import preview_sections as fn
    return fn


def _cfg(**kw):
    return types.SimpleNamespace(**kw)


def test_no_config_shows_nothing(preview_sections):
    assert preview_sections(None) == (False, False)


@pytest.mark.parametrize("method,show,mode,expect", [
    ("mss", True, "off", (False, False)),
    ("udp", True, "off", (True, False)),
    ("udp", False, "off", (False, False)),
    ("uvc", True, "v1_ocr", (True, True)),
    ("ndi", True, "v2_onnx", (True, True)),
    ("mss", True, "v1_ocr", (False, True)),      # ROI does not depend on the capture method
    ("dxcam", False, "v2_onnx", (False, True)),
])
def test_sections(preview_sections, method, show, mode, expect):
    assert preview_sections(_cfg(screenshot_method=method, uvc_show_window=show,
                                 second_inference_mode=mode)) == expect
