"""MAKCU connect paths: Direct (physical port), Forwarding (a virtual COM port offered by the MAKCU Toolkit),
a physical port the Toolkit holds, COM10+, firmware capability gating and watchdog failover.

A scripted fake device stands in for the serial port (no hardware). ``win_utils`` imports ``win32api``, so the
module binds it against the ``win32_stubs`` fixture (see tests/conftest.py) instead of skipping.
"""
from types import SimpleNamespace as P
from unittest.mock import patch

import pytest
import serial


@pytest.fixture(autouse=True, scope="module")
def _imports(win32_stubs):
    global mm, mp, md
    import importlib
    # `from win_utils import makcu_mouse` would give the singleton instance win_utils re-exports, not the module.
    mm = importlib.import_module("win_utils.makcu_mouse")
    mp = importlib.import_module("win_utils.makcu_protocol")
    md = importlib.import_module("win_utils.makcu_discovery")
    yield


DENIED = "could not open port 'COM5': PermissionError(13, 'Access is denied.', None, 5)"


class Device:
    """What sits behind a port. ``mode``: answers | silent | locked | missing | needs_baud_change."""

    def __init__(self, mode="answers", api_version=2, caps_bits=(11, 12), firmware=131, max_baud=None,
                 echo_query=False, kinds=0x03):
        self.mode = mode
        self.echo_query = echo_query        # V27/V29 style: the queried line comes back in front of the answer
        self.kinds = kinds                  # DEVICE kinds bitmask (0x03 = mouse + keyboard)
        self.max_baud = max_baud            # a driver that rejects a higher baud setting (virtual ports)
        self.api_version = api_version      # None = firmware that rejects 0x70
        self.caps_bits = caps_bits          # None = firmware that rejects 0x76
        self.firmware = firmware
        self.at_4m = mode != "needs_baud_change"
        self.opens = []                     # baud of every open


class FakeSerial:
    def __init__(self, device: Device, port: str, baud: int):
        self.dev, self.port, self.baud = device, port, baud
        self.is_open = True
        self._out = bytearray()
        self.written = []

    # --- pyserial surface used by makcu_mouse ---
    @property
    def in_waiting(self):
        return len(self._out)

    def read(self, n=1):
        chunk = bytes(self._out[:n])
        del self._out[:n]
        return chunk

    def reset_input_buffer(self):
        self._out.clear()

    def flush(self):
        pass

    def close(self):
        self.is_open = False

    def write(self, data):
        data = bytes(data)
        self.written.append(data)
        if data == mm._BAUD_CHANGE_FRAME:
            self.dev.at_4m = True
            return len(data)
        if self.dev.mode == "silent" or (self.baud != mm._OPERATING_BAUD and not self.dev.at_4m) \
                or (self.baud == mm._OPERATING_BAUD and not self.dev.at_4m):
            return len(data)
        if data.startswith(b"km."):
            if data.startswith(b"km.version"):
                self._out += (b"km.version()\r\n" if self.dev.echo_query else b"") + b"km.MAKCU\r\n>>> "
            elif data.startswith(b"km.device"):
                self._out += b"R:MK;M:8uf;K:8uf;C:0uf;\r\n>>> "
            return len(data)
        if data.startswith(mp.SYNC):
            cmd = data[4]
            payload = data[5:]
            if cmd == mp.CMD_FIRMWARE_VERSION:
                self._out += mp.frame(cmd, self.dev.firmware.to_bytes(4, "little"))
            elif cmd == mp.CMD_DEVICE:
                self._out += mp.frame(cmd, bytes([self.dev.kinds]))
            elif cmd == mp.CMD_API_VERSION:
                self._out += mp.frame(cmd, b"\xff" if self.dev.api_version is None
                                      else self.dev.api_version.to_bytes(4, "little"))
            elif cmd == mp.CMD_CAPS:
                if self.dev.caps_bits is None:
                    self._out += mp.frame(cmd, b"\xff")
                else:
                    bitmap = bytearray(16)
                    for b in self.dev.caps_bits:
                        bitmap[b // 8] |= 1 << (b % 8)
                    self._out += mp.frame(cmd, b"MAKCU" + bytes([1]) + (16).to_bytes(2, "little") + bytes(bitmap))
            elif cmd == mp.CMD_AUTORELEASE and not payload:
                self._out += mp.frame(cmd, (0).to_bytes(4, "little"))
        return len(data)


class Bench:
    """A fake machine: ports -> devices, plus the port list pyserial would report."""

    def __init__(self, ports):
        self.devices = {name: dev for name, (_info, dev) in ports.items()}
        self.infos = {name: info for name, (info, _dev) in ports.items()}
        self.opened = []   # (port, baud)

    def comports(self):
        return list(self.infos.values())

    def Serial(self, port, baud=9600, **_kw):
        dev = self.devices.get(port)
        self.opened.append((port, baud))
        if dev is None or dev.mode == "missing":
            raise serial.SerialException(
                f"could not open port '{port}': FileNotFoundError(2, 'The system cannot find the file specified.', None, 2)")
        if dev.mode == "locked":
            raise serial.SerialException(DENIED.replace("COM5", port))
        if dev.max_baud is not None and baud > dev.max_baud:
            raise serial.SerialException(
                "Cannot configure port, something went wrong. Original message: OSError(22, 'A device attached to the system is not functioning.', None, 31)")
        dev.opens.append(baud)
        return FakeSerial(dev, port, baud)


def physical(name="COM5"):
    return P(device=name, vid=0x1A86, pid=0x55D3, description=f"USB-Enhanced-SERIAL CH343 ({name})",
             product="", hwid="USB VID:PID=1A86:55D3")


def virtual(name):
    return P(device=name, vid=None, pid=None, description="Virtual Serial Port", product="", hwid="ROOT\\PORTS\\0000")


def run(bench, fn):
    """Run ``fn(mouse)`` against a fresh MakcuMouse wired to the fake machine; always disconnects."""
    with patch("win_utils.makcu_mouse.serial.Serial", side_effect=bench.Serial), \
            patch("win_utils.makcu_mouse.serial.tools.list_ports.comports", side_effect=bench.comports):
        m = mm.MakcuMouse()
        try:
            return fn(m)
        finally:
            m.disconnect()


# ----------------------------------------------------------------------------------------------------------
class TestDirectAndForwardingAutoConnect:
    def test_direct_mode_uses_the_physical_port(self):
        bench = Bench({"COM5": (physical(), Device())})

        def go(m):
            assert m.connect_auto() is True
            info = m.connection_info()
            assert info["port"] == "COM5" and info["kind"] == md.KIND_PHYSICAL
            assert info["summary"].startswith("Direct - COM5") and info["baud"] == 4_000_000
            return info
        run(bench, go)

    def test_forwarding_mode_physical_port_is_held_so_the_virtual_port_is_used(self):
        bench = Bench({"COM5": (physical(), Device("locked")), "COM12": (virtual("COM12"), Device())})

        def go(m):
            assert m.connect_auto() is True
            info = m.connection_info()
            assert info["port"] == "COM12" and info["kind"] == md.KIND_VIRTUAL
            assert info["summary"] == "Forwarding - virtual COM12 @ 4,000,000 baud"
        run(bench, go)
        # the locked physical port was tried exactly once (no baud-change retry) and the virtual one was never
        # opened at 115200: a baud rate means nothing on a virtual port
        assert [o for o in bench.opened if o[0] == "COM5"] == [("COM5", 4_000_000)]
        assert all(b == 4_000_000 for p, b in bench.opened if p == "COM12")

    def test_virtual_port_at_com10_and_above(self):
        for number in (10, 11, 37, 256):
            name = f"COM{number}"
            bench = Bench({name: (virtual(name), Device())})
            run(bench, lambda m, name=name: (m.connect_auto(), m.connection_info()["port"] == name)[1] or pytest.fail(name))

    def test_virtual_port_is_found_when_no_physical_port_is_present_at_all(self):
        bench = Bench({"COM14": (virtual("COM14"), Device())})
        assert run(bench, lambda m: m.connect_auto()) is True

    def test_preferred_virtual_port_is_tried_before_the_physical_one(self):
        bench = Bench({"COM5": (physical(), Device()), "COM12": (virtual("COM12"), Device())})

        def go(m):
            assert m.connect_auto(preferred="COM12") is True
            assert m.com_port == "COM12"
        run(bench, go)

    def test_unrelated_serial_devices_are_never_opened(self):
        arduino = P(device="COM4", vid=0x2341, pid=0x43, description="Arduino Uno", product="", hwid="USB VID:PID=2341:0043")
        bench = Bench({"COM4": (arduino, Device()), "COM5": (physical(), Device("locked"))})
        run(bench, lambda m: m.connect_auto())
        assert "COM4" not in [p for p, _b in bench.opened]


class TestVirtualPortBaud:
    def test_virtual_driver_that_rejects_4_mbaud_is_probed_at_115200(self):
        dev = Device(max_baud=115200)
        bench = Bench({"COM12": (virtual("COM12"), dev)})

        def go(m):
            assert m.connect_auto() is True
            info = m.connection_info()
            assert info["kind"] == md.KIND_VIRTUAL and info["baud"] == 115200
            assert info["summary"] == "Forwarding - virtual COM12 @ 115,200 baud"
        run(bench, go)
        assert dev.opens == [115200]

    def test_physical_port_does_not_get_that_shortcut(self):
        # a physical CH343 that refuses 4 Mbaud is a real problem, not a virtual driver quirk
        bench = Bench({"COM5": (physical(), Device(max_baud=115200))})
        assert run(bench, lambda m: m.connect_auto()) is False


class TestLockedAndMissingPorts:
    def test_locked_physical_port_alone_gives_an_actionable_error_and_returns_quickly(self):
        import time
        bench = Bench({"COM5": (physical(), Device("locked"))})

        def go(m):
            t0 = time.monotonic()
            assert m.connect_auto() is False
            assert time.monotonic() - t0 < 1.0          # no sleeping retry loop on a port that cannot be opened
            assert "COM5" in m.last_connect_error and "Toolkit" in m.last_connect_error
            assert "virtual COM" in m.last_connect_error
            assert m.is_connected() is False
        run(bench, go)
        assert bench.opened == [("COM5", 4_000_000)]

    def test_direct_connect_to_a_locked_port_reports_it_without_the_baud_change_retry(self):
        bench = Bench({"COM5": (physical(), Device("locked"))})

        def go(m):
            assert m.connect("COM5") is False
            assert "already open in another program" in m.last_connect_error
        run(bench, go)
        assert bench.opened == [("COM5", 4_000_000)]

    def test_missing_port(self):
        bench = Bench({})

        def go(m):
            assert m.connect("COM9") is False
            assert "COM9 does not exist" in m.last_connect_error
        run(bench, go)

    def test_no_candidate_ports(self):
        bench = Bench({})

        def go(m):
            assert m.connect_auto() is False
            assert "USB2" in m.last_connect_error and "Forwarding" in m.last_connect_error
        run(bench, go)

    def test_silent_virtual_port_explains_forwarding_and_never_gets_the_baud_frame(self):
        bench = Bench({"COM10": (virtual("COM10"), Device("silent"))})

        def go(m):
            assert m.connect_auto() is False
            assert "Forwarding" in m.last_connect_error or "COM10" in m.last_connect_error
        run(bench, go)
        assert [o for o in bench.opened if o[1] == 115200] == []

    def test_locked_physical_and_silent_virtual(self):
        bench = Bench({"COM5": (physical(), Device("locked")), "COM10": (virtual("COM10"), Device("silent"))})

        def go(m):
            assert m.connect_auto() is False
            assert "already open" in m.last_connect_error and "did not answer" in m.last_connect_error
        run(bench, go)


class TestDirectFallback:
    def test_physical_port_still_recovers_from_115200_with_the_baud_change_frame(self):
        dev = Device("needs_baud_change")
        bench = Bench({"COM5": (physical(), dev)})

        def go(m):
            assert m.connect("COM5") is True
            assert m.connection_info()["summary"].startswith("Direct - COM5")
        run(bench, go)
        assert 115200 in dev.opens and dev.opens[-1] == 4_000_000

    def test_toolkit_closed_after_forwarding_falls_back_to_direct(self):
        # Forwarding: physical locked, virtual answers. Then the Toolkit goes away / Direct mode:
        # the virtual port vanishes and the physical one opens.
        bench = Bench({"COM5": (physical(), Device("locked")), "COM12": (virtual("COM12"), Device())})

        def go(m):
            assert m.connect_auto() is True and m.com_port == "COM12"
            bench.devices["COM12"].mode = "missing"
            bench.devices["COM5"].mode = "answers"
            del bench.infos["COM12"]
            m.disconnect()
            assert m.connect_auto(preferred="COM12") is True
            assert m.com_port == "COM5" and m.connection_info()["kind"] == md.KIND_PHYSICAL
        run(bench, go)


class TestWatchdogFailover:
    def test_first_failure_retries_the_same_port_second_failure_probes_every_candidate(self):
        bench = Bench({"COM5": (physical(), Device()), "COM12": (virtual("COM12"), Device("missing"))})
        del bench.infos["COM12"]

        def go(m):
            assert m.connect_auto() is True and m.com_port == "COM5"
            # the physical port goes away (Toolkit started in Forwarding mode and grabbed it) ...
            bench.devices["COM5"].mode = "locked"
            bench.devices["COM12"] = Device()
            bench.infos["COM12"] = virtual("COM12")
            m._close_locked()
            assert m.is_connected() is False
            assert m._reconnect_once() is False and m._reconnect_failures == 1     # same-port retry only
            assert m.com_port == "COM5"
            assert m._reconnect_once() is True                                     # now every candidate is probed
            assert m.com_port == "COM12" and m._reconnect_failures == 0
            assert m.connection_info()["kind"] == md.KIND_VIRTUAL
        run(bench, go)


class TestApiVersionGating:
    def _connect(self, **dev):
        bench = Bench({"COM5": (physical(), Device(**dev))})
        out = {}

        def go(m):
            assert m.connect_auto() is True
            out.update(api=m.api_version, policy=m.supports_policy_events(), lease=m.lease_expiry_clears_policies(),
                       armed=m._autorelease_armed, info=m.connection_info())
        run(bench, go)
        return out

    def test_v4_131_reports_api_2_and_caps(self):
        out = self._connect(api_version=2, caps_bits=(11, 12))
        assert out["api"] == 2 and out["policy"] is True and out["lease"] is True and out["armed"] is True
        assert out["info"]["api_version"] == 2

    def test_api_version_alone_gates_when_caps_are_missing(self):
        out = self._connect(api_version=2, caps_bits=None)
        assert out["policy"] is True and out["lease"] is True
        out = self._connect(api_version=1, caps_bits=None)          # V4.105-V4.130
        assert out["api"] == 1 and out["policy"] is False and out["lease"] is False and out["armed"] is True

    def test_caps_bits_win_over_the_version_number(self):
        out = self._connect(api_version=2, caps_bits=(5,))           # firmware says: no policy clears
        assert out["policy"] is False and out["lease"] is False

    def test_firmware_without_api_version_or_caps(self):
        out = self._connect(api_version=None, caps_bits=None)
        assert out["api"] is None and out["policy"] is False and out["lease"] is False
        assert out["info"]["api_version"] is None


# ----------------------------------------------------------------------------------------------------------
class TestHandshakeIdentity:
    def test_the_echoed_query_line_is_not_part_of_the_version_string(self):
        """V27/V29 echo the queried line in front of the answer; only the identity is kept."""
        bench = Bench({"COM5": (physical(), Device(echo_query=True))})

        def go(m):
            assert m.connect_auto() is True
            assert m.version_string == "km.MAKCU"
        run(bench, go)

    def test_current_firmware_gives_the_same_string(self):
        bench = Bench({"COM5": (physical(), Device())})
        run(bench, lambda m: (m.connect_auto(), m.version_string == "km.MAKCU")[1] or pytest.fail(m.version_string))


class TestDiagnostics:
    def test_a_connected_v4_device_over_a_virtual_port(self):
        bench = Bench({"COM12": (virtual("COM12"), Device())})

        def go(m):
            assert m.connect_auto() is True
            d = m.diagnostics()
            assert d["connected"] is True and d["mak_api"] is True
            assert d["summary"] == "Forwarding - virtual COM12 @ 4,000,000 baud" and d["kind"] == md.KIND_VIRTUAL
            assert (d["identity"], d["firmware"], d["api_version"]) == ("km.MAKCU", 131, 2)
            assert d["device_kinds"] == 0x03 and d["device_kinds_text"] == "mouse+keyboard" and d["routes"] == "MK"
            assert d["report_hz"] == {"mouse": 1000.0, "keyboard": 1000.0}      # the controller reports 0uf: none
            assert d["has_caps"] is True and len(d["capabilities"]) == 2
            assert d["autorelease_armed"] is True and d["autorelease_ms"] == mm._AUTORELEASE_MS
            assert d["last_error"] == ""
        run(bench, go)

    def test_firmware_that_predates_the_capability_query(self):
        bench = Bench({"COM5": (physical(), Device(api_version=None, caps_bits=None))})

        def go(m):
            assert m.connect_auto() is True
            d = m.diagnostics()
            assert d["api_version"] is None and d["has_caps"] is False and d["capabilities"] == []
        run(bench, go)

    def test_nothing_connected_is_a_complete_snapshot_not_an_error(self):
        m = mm.MakcuMouse()
        d = m.diagnostics()
        assert d["connected"] is False and d["mak_api"] is False and d["identity"] == ""
        assert d["report_hz"] == {} and d["capabilities"] == [] and d["device_kinds_text"] == ""
        assert d["firmware"] is None and d["api_version"] is None and d["autorelease_armed"] is False

    def test_the_last_connect_error_is_part_of_the_snapshot(self):
        bench = Bench({"COM5": (physical(), Device("locked"))})

        def go(m):
            assert m.connect_auto() is False
            assert m.diagnostics()["last_error"] and "COM5" in m.diagnostics()["last_error"]
        run(bench, go)

    def test_the_module_wrapper_reads_the_shared_instance(self):
        assert isinstance(mm.makcu_diagnostics(), dict) and "connected" in mm.makcu_diagnostics()


class TestRefreshDeviceKinds:
    def test_something_plugged_in_after_connecting_shows_up(self):
        dev = Device()
        bench = Bench({"COM5": (physical(), dev)})

        def go(m):
            assert m.connect_auto() is True
            assert m.diagnostics()["device_kinds_text"] == "mouse+keyboard"
            dev.kinds = 0x07                                           # a HID controller appeared on USB3
            assert m.refresh_device_kinds() is True
            assert m.diagnostics()["device_kinds_text"] == "mouse+keyboard+HID controller"
            assert m.device_info["MODEL"] == "mouse+keyboard+HID controller"
        run(bench, go)

    def test_it_is_a_no_op_when_there_is_nothing_to_ask(self):
        assert mm.MakcuMouse().refresh_device_kinds() is False         # not connected


class TestPortListing:
    def test_every_port_with_its_class_in_natural_order(self):
        bench = Bench({"COM10": (virtual("COM10"), Device()), "COM3": (physical("COM3"), Device()),
                       "COM1": (P(device="COM1", vid=None, pid=None, description="Communications Port (COM1)",
                                  product="", hwid="ACPI\\PNP0501\\0"), Device())})
        with patch("win_utils.makcu_mouse.serial.tools.list_ports.comports", side_effect=bench.comports):
            rows = mm.makcu_list_ports()
        assert [r["device"] for r in rows] == ["COM1", "COM3", "COM10"]
        assert [r["kind"] for r in rows] == [md.KIND_OTHER, md.KIND_PHYSICAL, md.KIND_VIRTUAL]
        assert rows[1]["vid_pid"] == "1A86:55D3" and rows[0]["vid_pid"] == "" and rows[2]["vid_pid"] == ""

    def test_a_failing_enumeration_is_an_empty_list(self):
        with patch("win_utils.makcu_mouse.serial.tools.list_ports.comports", side_effect=OSError("boom")):
            assert mm.makcu_list_ports() == []
