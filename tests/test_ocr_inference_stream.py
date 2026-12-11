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
