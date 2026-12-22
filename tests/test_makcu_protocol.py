"""MAK_API framing helpers — no serial hardware required.

Loaded by file path so importing it does not execute win_utils/__init__.py
(that package imports win32api).
"""

import importlib.util
import socket
import struct
import threading
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "src" / "win_utils" / "makcu_protocol.py"
_spec = importlib.util.spec_from_file_location("makcu_protocol_under_test", _path)
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)


def test_move_frame_clamps_and_round_trips():
    raw = mp.move_frame(40000, -40000)
    assert raw[:2] == mp.SYNC
    assert raw[4] == mp.CMD_MOVE
    dx, dy = struct.unpack_from("<hh", raw, 5)
    assert (dx, dy) == (32767, -32768)


def test_rejection_and_stream_enable():
    assert mp.is_rejection(b"\xff") is True
    assert mp.is_rejection(b"\x01") is False
    mouse = mp.stream_enable_frame(mp.STREAM_KIND_MOUSE, True)
    keys = mp.stream_enable_frame(mp.STREAM_KIND_KEYBOARD, False)
    assert mouse[4] == mp.CMD_BUTTONS and mouse[5] == 1
    assert keys[4] == mp.CMD_KEY_KEYS and keys[5] == 0


def test_parse_km_device_separates_v4_from_v3():
    parsed = mp.parse_km_device(">>> \r\nR:3;M:8uf;K:8uf;C:0uf\r\n>>> ")
    assert parsed["R"] == "3"
    assert parsed["M"] == "8uf"
    assert mp.parse_km_device("mouse\r\n>>> ") is None
    assert mp.parse_km_device("keyboard") is None
    assert mp.usb_period_to_hz("8uf") == 1000.0
    assert mp.usb_period_to_hz("0uf") is None
    assert mp.describe_device_kinds(0x03) == "mouse+keyboard"


def test_settings_reply_ignores_topology_notice():
    assert mp.parse_settings_reply(bytes([mp.TOPOLOGY_NOTICE, 0, 0])) is None
    payload = bytes([mp.SETTINGS_RECORD, mp.SETTINGS_OP_INFO, 0]) + struct.pack(
        "<BBBBBIH", 1, mp.SETTINGS_SECTION_MOUSE, 1, 0, 0, 9, 400)
    op, status, body = mp.parse_settings_reply(payload)
    assert (op, status) == (mp.SETTINGS_OP_INFO, 0)
    info = mp.parse_settings_info(body)
    assert info["revision"] == 9
    assert info["image_bytes"] == 400
    assert info["sections"] & mp.SETTINGS_SECTION_MOUSE


def test_vk_to_hid_covers_letters_and_either_shift():
    assert mp.VK_TO_HID[0x41] == (0x04,)  # A
    assert mp.VK_TO_HID[0x10] == (0xE1, 0xE5)  # generic Shift, either side
    assert mp.MOUSE_VK_TO_BIT[0x04] == 0x04  # middle


def test_udp_adapter_reassembles_datagrams():
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    adapter = mp.UdpSerialAdapter("127.0.0.1", port)
    try:
        adapter.write(b"ping")
        data, addr = server.recvfrom(64)
        assert data == b"ping"
        server.sendto(b"ab", addr)
        server.sendto(b"cd", addr)
        deadline = threading.Event()
        got = b""
        for _ in range(50):
            if adapter.in_waiting >= 4:
                got = adapter.read(4)
                break
            deadline.wait(0.01)
        assert got == b"abcd"
    finally:
        adapter.close()
        server.close()


def test_autorelease_and_heartbeat_frames():
    assert mp.autorelease_frame(5000) == b"\xde\xad\x04\x00\x6e" + struct.pack("<I", 5000)
    assert mp.autorelease_frame(999999)[-4:] == struct.pack("<I", 60000)
    assert mp.autorelease_frame(-1)[-4:] == struct.pack("<I", 0)
    assert mp.heartbeat_frame() == b"\xde\xad\x00\x00\x6f"


def test_parse_policy_cleared_event():
    # DE AD 10 00 53 | 01 FE 02 | 3 x u32 + hat  (V4.131+ "policy cleared", mouse, lease expiry)
    payload = bytes([1, 0xFE, 2]) + bytes(13)
    assert mp.parse_policy_cleared(payload) == (1, 2)
    assert mp.parse_policy_cleared(bytes([2, 0xFE, 1]) + bytes(32)) == (2, 1)
    # a normal button event or a stream overflow is not a policy event
    assert mp.parse_policy_cleared(bytes([1, 0, 1])) is None
    assert mp.parse_policy_cleared(bytes([1, 0xFF, 0xFF])) is None
    assert mp.parse_policy_cleared(b"\x01\xfe") is None
    assert mp.parse_policy_cleared(bytes([9, 0xFE, 1])) is None


def test_api_version_reply():
    assert mp.parse_api_version(bytes([2, 0, 0, 0])) == 2
    assert mp.parse_api_version(bytes([1, 0, 0, 0])) == 1
    assert mp.parse_api_version(b"\xff") is None          # older firmware rejects 0x70
    assert mp.parse_api_version(None) is None and mp.parse_api_version(b"\x01") is None


def _caps_reply(bits, length=16):
    bitmap = bytearray(length)
    for b in bits:
        bitmap[b // 8] |= 1 << (b % 8)
    return b"MAKCU" + bytes([1]) + length.to_bytes(2, "little") + bytes(bitmap)


def test_caps_reply_and_bits():
    caps = mp.parse_caps(_caps_reply([5, 11, 12]))
    assert caps is not None and len(caps) == 16
    assert mp.caps_has(caps, mp.CAPS_BIT_POLICY_EVENTS) and mp.caps_has(caps, mp.CAPS_BIT_LEASE_CLEARS_POLICY)
    assert not mp.caps_has(caps, 0) and not mp.caps_has(caps, 200) and not mp.caps_has(None, 5)
    assert "policy clears emit events" in mp.describe_caps(caps)


def test_caps_accepts_longer_bitmaps_and_ignores_unknown_bits():
    caps = mp.parse_caps(_caps_reply([40], length=24))     # a bit this reader doesn't know
    assert len(caps) == 24 and mp.describe_caps(caps) == "no known bits set"


def test_caps_rejects_other_formats():
    assert mp.parse_caps(b"\xff") is None                     # FF = refused
    assert mp.parse_caps(b"NOPE" + bytes(20)) is None         # not the documented magic
    assert mp.parse_caps(b"MAKCU" + bytes([1]) + (8).to_bytes(2, "little") + bytes(8)) is None   # bitmap < 16 bytes
    assert mp.parse_caps(b"MAKCU" + bytes([1]) + (16).to_bytes(2, "little") + bytes(4)) is None  # truncated
    assert mp.describe_caps(None) == "none reported"


class TestParseIdentity:
    """The device identity out of a km.version() reply. V4.039+ never echoes the query; V27/V29 prepend it, and the
    vendor's guidance is to parse the identity line, not the whole response."""

    def test_current_v4_reply(self):
        assert mp.parse_identity("km.MAKCU\r\n>>> ") == "km.MAKCU"

    def test_echoed_query_line_is_dropped(self):
        assert mp.parse_identity("km.version()\r\nkm.MAKCU\r\n>>> ") == "km.MAKCU"

    def test_makxd_family(self):
        assert mp.parse_identity("km.MAKXD\r\n") == "km.MAKXD"

    def test_other_text_is_not_an_identity(self):
        for text in ("", None, "garbage", "xkm.MAKCUx", "km.version()\r\nERR\r\n>>> "):
            assert mp.parse_identity(text) == ""


def test_caps_names_lists_only_the_known_set_bits():
    bitmap = bytearray(16)
    for bit in (11, 12):
        bitmap[bit // 8] |= 1 << (bit % 8)
    names = mp.caps_names(bytes(bitmap))
    assert names == [mp.CAPS_BIT_NAMES[11], mp.CAPS_BIT_NAMES[12]]
    assert mp.caps_names(None) == [] and mp.caps_names(bytes(16)) == []
    assert mp.describe_caps(bytes(bitmap)) == ", ".join(names)
    assert mp.describe_caps(None) == "none reported" and mp.describe_caps(bytes(16)) == "no known bits set"
