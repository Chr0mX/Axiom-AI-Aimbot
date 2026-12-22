"""core/makcu_status.py: the firmware label and official-release marker, MAKCU's COM advice, the text the status
surfaces show and the support report. Pure Python, no hardware."""
import re

from core import makcu_status as ms


def V4(**kw):
    """What MakcuMouse.diagnostics() returns for an official V4.122 device on a direct port."""
    base = {"connected": True, "mak_api": True, "transport": "serial", "port": "COM3", "kind": "physical",
            "baud": 4_000_000, "firmware": 4122, "api_version": 1, "summary": "Direct - COM3 @ 4,000,000 baud",
            "identity": "km.MAKCU", "device_kinds": 3, "device_kinds_text": "mouse+keyboard", "routes": "MK",
            "report_hz": {"mouse": 1000.0, "keyboard": 1000.0}, "has_caps": False, "capabilities": [],
            "autorelease_armed": True, "autorelease_ms": 5000, "last_error": ""}
    base.update(kw)
    return base


class TestDescribeFirmware:
    def test_official_release(self):
        info = ms.describe_firmware(4122)
        assert (info.label, info.kind, info.text) == ("V4.122", ms.KIND_OFFICIAL, "V4.122 · official release")

    def test_a_previous_official_release(self):
        assert ms.describe_firmware(4165).kind == ms.KIND_PREVIOUS
        assert ms.describe_firmware(4108).text == "V4.108 · previous official release"

    def test_test_builds_including_the_internal_lab_ones(self):
        for build in (4024, 4105, 4152, 4180, 4185, 4501, 4502):
            assert ms.describe_firmware(build).kind == ms.KIND_TEST, build

    def test_a_build_newer_than_the_snapshot_says_so_instead_of_claiming_test(self):
        info = ms.describe_firmware(4190)
        assert info.kind == ms.KIND_NEWER and "newer than this app's firmware list" in info.text

    def test_a_bare_minor_number_reads_the_same_way(self):
        """The vendor says only "version:u32"; both readings give the same label, the raw value stays visible."""
        assert ms.describe_firmware(122).label == "V4.122" and ms.describe_firmware(122).kind == ms.KIND_OFFICIAL
        assert ms.describe_firmware(122).raw == 122

    def test_numbers_that_are_not_builds_stay_plain(self):
        for raw in (7, 23, 5000, 262266):
            info = ms.describe_firmware(raw)
            assert (info.kind, info.label, info.text) == (ms.KIND_UNKNOWN, f"build {raw}", f"build {raw}")

    def test_no_value(self):
        for raw in (None, True, -1, "4122", 4122.0):
            info = ms.describe_firmware(raw)
            assert info.raw is None and info.text == "—"

    def test_the_snapshot_is_dated_and_consistent(self):
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", ms.DATA_AS_OF)
        assert ms.OFFICIAL_BUILD not in ms.FORMERLY_OFFICIAL
        assert ms.LATEST_KNOWN_BUILD >= max(ms.FORMERLY_OFFICIAL) and not ms.LAB_BUILDS & ms.FORMERLY_OFFICIAL
        tip = ms.describe_firmware(4180).tooltip
        assert ms.DATA_AS_OF in tip and "V4.122" in tip


class TestComHint:
    def test_only_com10_and_up_is_flagged(self):
        assert ms.com_hint("COM3") == "" and ms.com_hint("COM9") == ""
        assert ms.com_hint("COM10") == ms.COM_HINT and ms.com_hint("COM12") == ms.COM_HINT

    def test_it_finds_the_port_inside_an_error_sentence_and_ignores_case_and_prefixes(self):
        assert ms.com_hint("Tried COM5 (physical), COM12 (virtual): no answer") == ms.COM_HINT
        assert ms.com_hint("could not open port 'com11'") == ms.COM_HINT
        assert ms.com_hint("\\\\.\\COM14") == ms.COM_HINT

    def test_other_texts(self):
        for text in (None, "", "udp://192.168.1.5:8080", "/dev/ttyUSB10", "COM", "COMMAND10"):
            assert ms.com_hint(text) == "", text

    def test_any_of_several_texts(self):
        assert ms.com_hint("nothing here", None, "COM20") == ms.COM_HINT

    def test_the_advice_is_makcus_not_a_prohibition(self):
        assert "below 10" in ms.COM_HINT and "Axiom can open COM10 and above" in ms.COM_HINT


class TestLinks:
    def test_every_link_is_https_on_makcu_com_and_unique(self):
        keys = [k for k, _l, _u in ms.HELP_LINKS]
        assert len(keys) == len(set(keys))
        for _k, label, url in ms.HELP_LINKS:
            assert label and re.fullmatch(r"https://makcu\.com/[A-Za-z0-9/_-]*", url), url
        assert ms.SETUP_URL == "https://makcu.com/en/setup/"


class TestTextHelpers:
    def test_an_official_v4_device(self):
        d = V4()
        assert ms.identity_name(d) == "MAKCU"
        assert ms.firmware_text(d) == "V4.122 · official release"
        assert ms.api_text(d) == "1"
        assert ms.kinds_text(d) == "mouse + keyboard"
        assert ms.rates_text(d) == "mouse 1,000 Hz · keyboard 1,000 Hz"
        assert ms.lease_text(d).startswith("armed") and "5 s" in ms.lease_text(d)
        assert ms.capabilities_summary(d) == ("", "")          # official V4.122 has no capability bitmap

    def test_capabilities_from_a_test_build(self):
        value, tip = ms.capabilities_summary(V4(has_caps=True, capabilities=["a", "b"]))
        assert value == "2 reported" and tip == "a\nb"
        assert ms.capabilities_summary(V4(has_caps=True, capabilities=[])) == ("none of the known ones", "")

    def test_api_version_not_reported_on_older_v4(self):
        assert ms.api_text(V4(api_version=None)) == "not reported"

    def test_not_armed_lease(self):
        assert ms.lease_text(V4(autorelease_armed=False, autorelease_ms=None)).startswith("not armed")

    def test_a_legacy_device_gets_a_pointer_not_rows(self):
        d = V4(mak_api=False, firmware=None, api_version=None)
        assert "legacy (V3)" in ms.firmware_text(d) and "Setup guide" in ms.firmware_text(d)
        assert ms.api_text(d) == "" and ms.lease_text(d) == ""

    def test_nothing_is_shown_while_disconnected(self):
        d = {"connected": False, "last_error": ""}
        for fn in (ms.identity_name, ms.firmware_text, ms.api_text, ms.kinds_text, ms.rates_text, ms.lease_text):
            assert fn(d) == "", fn.__name__
        assert ms.capabilities_summary(d) == ("", "")
        assert ms.identity_name({}) == "" and ms.rates_text({}) == ""

    def test_report_rates_skip_missing_kinds(self):
        assert ms.rates_text(V4(report_hz={"mouse": 8000.0})) == "mouse 8,000 Hz"
        assert ms.rates_text(V4(report_hz={})) == ""

    def test_last_problem_adds_the_com_advice_only_when_it_applies(self):
        down = {"connected": False, "last_error": "Could not open COM12."}
        assert ms.last_problem_text(down) == "Could not open COM12. " + ms.COM_HINT
        assert ms.last_problem_text({"connected": False, "last_error": "No MAKCU found."}, "COM3") == "No MAKCU found."
        assert ms.last_problem_text({"connected": False, "last_error": "No MAKCU found."}, "COM11").endswith(ms.COM_HINT)
        assert ms.last_problem_text({"connected": False, "last_error": ""}) == ""
        assert ms.last_problem_text(V4(last_error="stale error")) == ""        # connected: nothing to report


PORTS = [
    {"device": "COM3", "kind": "physical", "description": "USB-Enhanced-SERIAL CH343 (COM3)", "vid_pid": "1A86:55D3"},
    {"device": "COM7", "kind": "virtual", "description": "Virtual Serial Port", "vid_pid": ""},
    {"device": "COM1", "kind": "other", "description": "Communications Port (COM1)", "vid_pid": ""},
]
SAVED = {"mouse_move_method": "makcu", "makcu_com_port": "COM3", "makcu_connection": "serial"}


class TestReport:
    def test_a_connected_official_device(self):
        text = ms.build_report("6.8", V4(), PORTS, SAVED, generated="2026-12-22 21:00:00")
        assert text.startswith("Axiom 6.8 - MAKCU diagnostics (2026-12-22 21:00:00)")
        for expected in ("Status:             connected", "Direct - COM3 @ 4,000,000 baud", "km.MAKCU",
                         "V4.122 - official release (raw 4122)", "API version:        1", "mouse + keyboard",
                         "mouse 1,000 Hz · keyboard 1,000 Hz", "Mouse move method:  makcu", "Saved COM port:     COM3"):
            assert expected in text, expected
        assert "COM3    physical  USB-Enhanced-SERIAL CH343 (COM3) [1A86:55D3]" in text
        assert "COM7    virtual   Virtual Serial Port" in text
        assert text.rstrip().endswith("(official release V4.122)")

    def test_a_disconnected_device_reports_the_problem_and_the_ports(self):
        snap = {"connected": False, "last_error": "COM5 is in use by another program (MAKCU Toolkit).", "mak_api": False}
        text = ms.build_report("6.8", snap, PORTS, {"makcu_com_port": "COM12"})
        assert "Status:             disconnected" in text
        assert "Last problem:       COM5 is in use by another program" in text
        assert ms.COM_HINT in text                       # the saved port is COM12
        assert "COM7    virtual" in text

    def test_missing_pieces_never_break_it_and_never_print_none(self):
        for snap in ({}, {"connected": True}, V4(firmware=None, api_version=None, report_hz=None, capabilities=None)):
            text = ms.build_report("6.8", snap, None, None)
            assert "None" not in text and "(none found)" in text and text.count("\n") > 10

    def test_a_legacy_device(self):
        text = ms.build_report("6.8", V4(mak_api=False, firmware=None, api_version=None), [], SAVED)
        assert "legacy (V3)" in text

    def test_an_unrecognised_raw_value_is_shown_as_such(self):
        text = ms.build_report("6.8", V4(firmware=262266), [], SAVED)
        assert "build 262266" in text
