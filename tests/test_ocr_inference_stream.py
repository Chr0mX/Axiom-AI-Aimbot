"""core.ocr_inference: OCR1 crop from config, dedicated UDP stream, weapon-state hook."""

import socket
import struct
import time

import numpy as np
import pytest

pytest.importorskip("cv2")
import cv2  # noqa: E402

from core import ocr_inference as o  # noqa: E402
from core.udp_receiver import HEADER_FORMAT  # noqa: E402


def Config():  # noqa: N802 - mirrors the class name at the call sites
    """Config without calling the Windows-only screen-size query."""
    from unittest.mock import patch

    from core.config import Config as _Config
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        return _Config()


def test_roi_from_config_default_and_invalid():
    c = Config()
    assert o._roi_from_config(c) == {"left": 1500, "top": 954, "width": 369, "height": 103}
    c.ocr_roi_coords = "nonsense"
    assert o._roi_from_config(c) == {"left": 1500, "top": 954, "width": 369, "height": 103}
    c.ocr_roi_coords = "10,20,110,70"
    assert o._roi_from_config(c) == {"left": 10, "top": 20, "width": 100, "height": 50}


def test_crop_roi_clamps_and_handles_outside():
    frame = np.zeros((1080, 1920, 4), np.uint8)
    roi = {"left": 1500, "top": 954, "width": 369, "height": 103}
    assert o._crop_roi(frame, roi, []).shape[:2] == (103, 369)
    assert o._crop_roi(frame[:1000, :1600], roi, []).shape[:2] == (46, 100)   # clamped
    assert o._crop_roi(np.zeros((320, 320, 3), np.uint8), roi, []) is None     # fully outside


def test_crop_does_not_copy():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    roi = o._crop_roi(frame, {"left": 0, "top": 0, "width": 10, "height": 10}, [])
    assert np.shares_memory(roi, frame)


def test_udp_stream_frame_is_decoded_once():
    c = Config()
    c.ocr_udp_bind_ip, c.ocr_udp_bind_port = "127.0.0.1", 0
    o._ensure_ocr_udp_receiver(c)
    try:
        rx = o._ocr_udp_receiver
        assert rx is not None
        port = rx.sock.getsockname()[1]
        img = np.full((103, 369, 3), 90, np.uint8)
        jpeg = cv2.imencode(".jpg", img)[1].tobytes()
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(struct.pack(HEADER_FORMAT, 1, len(jpeg), 0, 1, len(jpeg)) + jpeg, ("127.0.0.1", port))
        deadline = time.time() + 2
        frame = None
        while frame is None and time.time() < deadline:
            frame = o._get_udp_ocr_frame()
            time.sleep(0.02)
        assert frame is not None and frame.shape == (103, 369, 3)
        assert o._get_udp_ocr_frame() is None           # same frame id: not decoded again
        s.close()
    finally:
        o._kill_ocr_udp_receiver()
    assert o._ocr_udp_receiver is None


def test_weapon_state_published_to_config():
    c = Config()
    o._weapon_tracker.reset()
    o._step_weapon_state(c, ["Weapon 1: 2 , WINGMAN"], False)
    o._step_weapon_state(c, ["Weapon 1: 2 , WINGMAN"], False)
    assert c.weapon_state["weapons"] == {"2": "Wingman"}
    assert o.get_weapon_state()["active"] == "Wingman"
    o._weapon_tracker.reset()


def test_highlight_score_and_line_alignment():
    import numpy as np
    from core import ocr_inference as o
    img = np.zeros((40, 100, 3), np.uint8)
    img[0:10, 0:50] = 230          # bright row (held)
    img[20:30, 0:50] = 90          # dim row
    result = [{"rec_texts": ["2", "ALTERNATOR", "3", "WINGMAN"],
               "rec_boxes": [[0, 0, 10, 10], [10, 0, 50, 10], [0, 20, 10, 30], [10, 20, 50, 30]]}]
    hl = o._line_highlights(result, img)
    assert len(hl) == 2 and hl[0] > hl[1] + 0.3
    assert o._highlight_score(img, None) is None
    assert o._highlight_score(img, (500, 500, 600, 600)) is None


def test_collect_results_accepts_plain_and_tuple(monkeypatch):
    import queue as q
    from core import ocr_inference as o
    rq = q.Queue()
    monkeypatch.setattr(o, "_result_q", rq)
    rq.put((["Weapon 1: 2 , X"], [0.8]))
    assert o._collect_results() == ["Weapon 1: 2 , X"] and o._last_highlights == [0.8]
    rq.put(["Weapon 1: 3 , Y"])
    assert o._collect_results() == ["Weapon 1: 3 , Y"] and o._last_highlights is None


def test_line_cues_carry_text_bar_and_glyph_keys():
    import numpy as np
    from core import ocr_inference as o
    img = np.zeros((40, 100, 3), np.uint8)
    img[0:30, :] = (40, 200, 90)
    img[8:20, 20:80] = 255
    result = [{"rec_texts": ["2", "ALTERNATOR"],
               "rec_boxes": [[0, 8, 18, 20], [20, 8, 80, 20]]}]
    cues = o._line_cues(result, img, None)
    assert len(cues) == 1 and set(cues[0]) == {"text", "bar"}      # no template -> no glyph cue
    assert cues[0]["bar"] > 0.3


def test_build_meta_row_and_colour_cues():
    import numpy as np
    from core import ocr_inference as o
    img = np.zeros((130, 220, 3), np.uint8)
    img[10:95, 10:210] = (40, 40, 200)                    # red panel
    img[100:122, 10:105] = (40, 40, 200)                  # left bar red
    img[100:122, 115:210] = (30, 150, 230)                # right bar amber
    img[106:116, 30:90] = 255
    img[106:116, 135:195] = 255
    result = [{"rec_texts": ["21", "KRABER", "R-301"],
               "rec_boxes": [[150, 30, 190, 70], [30, 106, 90, 116], [135, 106, 195, 116]]}]
    meta = o._build_meta(result, img, None)
    assert [r["text"] for r in meta["row"]] == ["KRABER", "R-301"]
    assert meta["row"][0]["cues"]["colour"] > 0.8 > 0.2 > meta["row"][1]["cues"]["colour"]
