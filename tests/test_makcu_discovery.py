"""Port discovery for the MAKCU in Direct and (MAKCU Toolkit) Forwarding mode — pure, no serial hardware.

Loaded by file path so importing it does not execute win_utils/__init__.py (that package imports win32api).
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as P

_path = Path(__file__).resolve().parents[1] / "src" / "win_utils" / "makcu_discovery.py"
_spec = importlib.util.spec_from_file_location("makcu_discovery_under_test", _path)
md = importlib.util.module_from_spec(_spec)
import sys
sys.modules[_spec.name] = md          # dataclass needs the module registered
_spec.loader.exec_module(md)


def port(device, vid=None, pid=None, desc="", hwid="", product=""):
    return P(device=device, vid=vid, pid=pid, description=desc, hwid=hwid, product=product)


CH343 = dict(vid=0x1A86, pid=0x55D3, desc="USB-Enhanced-SERIAL CH343 (COM5)", hwid="USB VID:PID=1A86:55D3")
VIRTUAL = dict(desc="Virtual Serial Port", hwid="ROOT\\PORTS\\0000")


class TestClassify:
    def test_physical_by_vid_pid(self):
        assert md.classify_port(port("COM5", vid=0x1A86, pid=0x55D3)).kind == md.KIND_PHYSICAL

    def test_physical_by_description_only(self):
        assert md.classify_port(port("COM5", desc="USB-Enhanced-SERIAL CH343 (COM5)")).kind == md.KIND_PHYSICAL

    def test_software_port_without_usb_identity_is_virtual(self):
        assert md.classify_port(port("COM10", **VIRTUAL)).kind == md.KIND_VIRTUAL

    def test_bluetooth_acpi_and_pci_ports_are_never_probed(self):
        assert md.classify_port(port("COM7", hwid="BTHENUM\\{00001101}", desc="Standard Serial over Bluetooth link")).kind == md.KIND_OTHER
        assert md.classify_port(port("COM1", hwid="ACPI\\PNP0501\\0", desc="Communications Port")).kind == md.KIND_OTHER
        assert md.classify_port(port("COM2", hwid="PCI\\VEN_1415", desc="PCI Serial Port")).kind == md.KIND_OTHER
        assert md.classify_port(port("COM8", desc="Bluetooth link")).kind == md.KIND_OTHER

    def test_other_usb_serial_devices_are_not_auto_probed(self):
        assert md.classify_port(port("COM4", vid=0x2341, pid=0x0043, desc="Arduino Uno")).kind == md.KIND_OTHER


class TestOrder:
    def test_physical_first_then_virtual_and_com10_is_a_candidate(self):
        ports = [port("COM10", **VIRTUAL), port("COM5", **CH343), port("COM4", vid=0x2341, pid=1, desc="Arduino")]
        assert [i.device for i in md.order_candidates(ports)] == ["COM5", "COM10"]

    def test_numeric_order_not_lexical(self):
        ports = [port("COM10", **VIRTUAL), port("COM3", **VIRTUAL), port("COM12", **VIRTUAL), port("COM4", **VIRTUAL)]
        assert [i.device for i in md.order_candidates(ports)] == ["COM3", "COM4", "COM10", "COM12"]

    def test_preferred_port_leads_whatever_its_kind(self):
        ports = [port("COM5", **CH343), port("COM10", **VIRTUAL), port("COM4", vid=0x2341, pid=1, desc="Arduino")]
        assert [i.device for i in md.order_candidates(ports, preferred="com10")][0] == "COM10"
        assert md.order_candidates(ports, preferred="COM4")[0].device == "COM4"

    def test_preferred_that_is_gone_is_ignored(self):
        ports = [port("COM5", **CH343)]
        assert [i.device for i in md.order_candidates(ports, preferred="COM11")] == ["COM5"]

    def test_virtual_can_be_switched_off_and_the_pass_is_bounded(self):
        ports = [port("COM5", **CH343)] + [port(f"COM{n}", **VIRTUAL) for n in range(10, 30)]
        assert [i.device for i in md.order_candidates(ports, include_virtual=False)] == ["COM5"]
        assert len(md.order_candidates(ports)) == md.MAX_AUTO_CANDIDATES

    def test_no_ports(self):
        assert md.order_candidates([]) == []


class TestErrors:
    def test_windows_access_denied_means_held_by_another_program(self):
        exc = Exception("could not open port 'COM5': PermissionError(13, 'Access is denied.', None, 5)")
        assert md.classify_open_error(exc) == md.ERR_DENIED

    def test_posix_busy_and_permission(self):
        assert md.classify_open_error(Exception("[Errno 16] Device or resource busy: '/dev/ttyACM0'")) == md.ERR_DENIED
        assert md.classify_open_error(Exception("[Errno 13] could not open port: Permission denied")) == md.ERR_DENIED

    def test_missing_port(self):
        exc = Exception("could not open port 'COM9': FileNotFoundError(2, 'The system cannot find the file specified.', None, 2)")
        assert md.classify_open_error(exc) == md.ERR_MISSING

    def test_anything_else(self):
        assert md.classify_open_error(Exception("OSError(22, 'A device attached to the system is not functioning')")) == md.ERR_OTHER


class TestMessages:
    def test_locked_physical_port_names_the_toolkit_and_the_way_out(self):
        text = md.locked_port_message("COM5")
        assert "COM5" in text and "Toolkit" in text and "virtual COM" in text and "Direct" in text

    def test_summary_when_locked_and_nothing_else_exists(self):
        text = md.summarize_failures([("COM5", md.KIND_PHYSICAL, md.ERR_DENIED)], True)
        assert "already open" in text and "No other candidate" in text

    def test_summary_when_locked_and_virtual_did_not_answer(self):
        text = md.summarize_failures([("COM5", md.KIND_PHYSICAL, md.ERR_DENIED), ("COM10", md.KIND_VIRTUAL, md.ERR_OTHER)], True)
        assert "already open" in text and "did not answer" in text

    def test_summary_with_no_candidates_mentions_both_ways_to_connect(self):
        text = md.summarize_failures([], False)
        assert "USB2" in text and "Forwarding" in text

    def test_plain_no_answer(self):
        assert md.summarize_failures([("COM5", md.KIND_PHYSICAL, md.ERR_OTHER)], True).startswith("No MAKCU answered on COM5")

    def test_virtual_no_answer_text(self):
        assert "Forwarding" in md.no_answer_message("COM10", md.KIND_VIRTUAL)
        assert md.no_answer_message("COM5", md.KIND_PHYSICAL) == "No MAKCU answered on COM5."


class TestDescribeLink:
    def test_modes(self):
        assert md.describe_link("serial", "COM5", md.KIND_PHYSICAL, 4_000_000) == "Direct - COM5 @ 4,000,000 baud"
        assert md.describe_link("serial", "COM10", md.KIND_VIRTUAL) == "Forwarding - virtual COM10"
        assert md.describe_link("serial", "COM12", md.KIND_OTHER) == "COM12"
        assert md.describe_link("udp", "udp://10.0.0.5:8080", "") == "UDP 10.0.0.5:8080"
