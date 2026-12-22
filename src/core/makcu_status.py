"""What the MAKCU status surfaces say, as plain text. Pure Python: no Qt, no serial port, no win32.

One set of rules for the Others page, the Web Control status line and the "Copy diagnostics" report:

* ``describe_firmware`` - the firmware build as ``V4.122`` and whether it is the official release,
* ``com_hint`` - MAKCU's own advice about COM numbers, only when it applies,
* the small ``*_text`` helpers that turn ``MakcuMouse.diagnostics()`` into the strings shown,
* ``build_report`` - the text the support report puts on the clipboard,
* ``HELP_LINKS`` - the official pages worth linking.

The firmware list below is a **snapshot** of MAKCU's own catalogue (MCP ``firmware_versions`` and
makcu.com/api/versions, taken 2026-12-22). It goes stale: a build newer than the snapshot is reported as such and a
number that does not look like a build is shown as a plain number. How the ``FIRMWARE_VERSION`` reply (a u32) maps
to ``V4.xxx`` is not spelled out in the vendor's documents (it says only "version:u32"). The catalogue numbers V4.122 as
4122, so a reply in 4000-4999 is read that way; a bare 24-999 is read as the minor number (V4.024 is the first build);
anything else stays a plain number. The support report always prints the raw value, so a real device settles which
reading is right.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

DATA_AS_OF = "2026-12-22"

# MAKCU's catalogue (firmware_versions): the one official release, the builds that were official once and have been
# superseded, the newest customer test build, and the two internal lab builds that carry odd numbers.
OFFICIAL_BUILD = 4122
FORMERLY_OFFICIAL = frozenset({4073, 4076, 4078, 4085, 4094, 4095, 4097, 4099, 4102, 4108, 4165})
LATEST_KNOWN_BUILD = 4185
LAB_BUILDS = frozenset({4501, 4502})

KIND_OFFICIAL = "official"
KIND_PREVIOUS = "previous_official"
KIND_TEST = "test"
KIND_NEWER = "newer"
KIND_UNKNOWN = "unknown"

_KIND_TEXT = {
    KIND_OFFICIAL: "official release",
    KIND_PREVIOUS: "previous official release",
    KIND_TEST: "test build",
    KIND_NEWER: "newer than this app's firmware list",
}


@dataclass(frozen=True)
class FirmwareInfo:
    raw: Optional[int]
    label: str          # "V4.122"; "build 42" for a number that is not a build; "" for none
    kind: str

    @property
    def text(self) -> str:
        if self.raw is None:
            return "—"
        note = _KIND_TEXT.get(self.kind)
        return f"{self.label} · {note}" if note else self.label

    @property
    def tooltip(self) -> str:
        return (f"Official release when this list was last updated ({DATA_AS_OF}): "
                f"V{OFFICIAL_BUILD // 1000}.{OFFICIAL_BUILD % 1000:03d}. MAKCU Toolkit shows the current one.")


def describe_firmware(build) -> FirmwareInfo:
    """``FIRMWARE_VERSION`` reply -> label and release kind (see the module docstring for the mapping)."""
    if isinstance(build, bool) or not isinstance(build, int) or build < 0:
        return FirmwareInfo(None, "", KIND_UNKNOWN)
    if 4000 <= build < 5000:
        number = build
    elif 24 <= build < 1000:
        number = 4000 + build
    else:
        return FirmwareInfo(build, f"build {build}", KIND_UNKNOWN)
    label = f"V4.{number % 1000:03d}"
    if number == OFFICIAL_BUILD:
        return FirmwareInfo(build, label, KIND_OFFICIAL)
    if number in FORMERLY_OFFICIAL:
        return FirmwareInfo(build, label, KIND_PREVIOUS)
    if number > LATEST_KNOWN_BUILD and number not in LAB_BUILDS:
        return FirmwareInfo(build, label, KIND_NEWER)
    return FirmwareInfo(build, label, KIND_TEST)


# --------------------------------------------------------------------------------------------------- COM numbers

_COM = re.compile(r"\bCOM(\d+)\b", re.IGNORECASE)

COM_HINT = ("MAKCU advises a COM number below 10 for USB2. Axiom can open COM10 and above, but moving the port to a "
            "lower number (Device Manager > Ports > Port Settings > Advanced) is the first thing to try if connecting "
            "keeps failing.")


def com_hint(*texts) -> str:
    """MAKCU's advice about COM numbers - only when a text names COM10 or higher (a port, or an error sentence that
    names the ports it tried). Shown after a failed connect, never as a standing warning."""
    for text in texts:
        for match in _COM.finditer(str(text or "")):
            if int(match.group(1)) >= 10:
                return COM_HINT
    return ""


# ---------------------------------------------------------------------------------------------------- the links

# (key, label, url) - pages on makcu.com, read from its navigation on 2026-12-22.
HELP_LINKS = (
    ("setup", "Setup guide", "https://makcu.com/en/setup/"),
    ("troubleshooting", "Troubleshooting", "https://makcu.com/en/troubleshooting/"),
    ("information", "Hardware and baud rates", "https://makcu.com/en/information/"),
    ("downloads", "Downloads (Toolkit, drivers)", "https://makcu.com/en/downloads/"),
    ("toolkit", "MAKCU Toolkit", "https://makcu.com/toolkit/"),
    ("api", "API reference", "https://makcu.com/en/api/"),
    ("mice", "Verified mice", "https://makcu.com/en/mice/"),
    ("discord", "Discord", "https://makcu.com/discord"),
)
SETUP_URL = HELP_LINKS[0][2]


# -------------------------------------------------------------------------------- text from MakcuMouse.diagnostics()

def _connected(snapshot: dict) -> bool:
    return bool(snapshot.get("connected"))


def identity_name(snapshot: dict) -> str:
    """``km.MAKCU`` -> ``MAKCU`` (``MAKXD`` for that family); "" when not connected."""
    if not _connected(snapshot):
        return ""
    ident = str(snapshot.get("identity") or "")
    return ident[3:] if ident.startswith("km.") else ident


def firmware_text(snapshot: dict) -> str:
    if not _connected(snapshot):
        return ""
    if not snapshot.get("mak_api"):
        return "legacy (V3) firmware - see the Setup guide to update"
    return describe_firmware(snapshot.get("firmware")).text


def api_text(snapshot: dict) -> str:
    if not _connected(snapshot) or not snapshot.get("mak_api"):
        return ""
    api = snapshot.get("api_version")
    return str(api) if api is not None else "not reported"


def capabilities_summary(snapshot: dict) -> tuple:
    """(value, tooltip); value is "" when the firmware reported no capability bitmap (official V4.122 does not)."""
    names = list(snapshot.get("capabilities") or [])
    if not _connected(snapshot) or not snapshot.get("has_caps"):
        return "", ""
    if not names:
        return "none of the known ones", ""
    return (f"{len(names)} reported", "\n".join(names))


def kinds_text(snapshot: dict) -> str:
    text = str(snapshot.get("device_kinds_text") or "")
    return text.replace("+", " + ") if _connected(snapshot) and text else ""


def rates_text(snapshot: dict) -> str:
    if not _connected(snapshot):
        return ""
    hz = snapshot.get("report_hz") or {}
    parts = [f"{kind} {int(round(hz[kind])):,} Hz" for kind in ("mouse", "keyboard", "controller") if hz.get(kind)]
    return " · ".join(parts)


def lease_text(snapshot: dict) -> str:
    if not _connected(snapshot) or not snapshot.get("mak_api"):
        return ""
    ms = snapshot.get("autorelease_ms")
    if snapshot.get("autorelease_armed") and ms:
        return f"armed - injected buttons are released after {ms / 1000:g} s without a command"
    return "not armed (the firmware may be older than V4.103)"


def last_problem_text(snapshot: dict, saved_port: str = "") -> str:
    """The last connect failure as a sentence, with MAKCU's COM advice appended when it applies. "" when connected
    or when nothing failed."""
    if _connected(snapshot):
        return ""
    error = str(snapshot.get("last_error") or "").strip()
    if not error:
        return ""
    hint = com_hint(error, saved_port)
    return f"{error} {hint}" if hint else error


# -------------------------------------------------------------------------------------------- the support report

def _line(label: str, value, width: int = 20) -> str:
    return f"  {label + ':':<{width}}{value if value not in (None, '') else '-'}"


def build_report(axiom_version: str, snapshot: dict, ports: Iterable[dict], saved: Optional[dict] = None,
                 generated: str = "") -> str:
    """The text "Copy diagnostics" puts on the clipboard. Plain ASCII-friendly lines a person can paste into a ticket.
    Nothing here is secret: link, firmware, the ports Windows lists and three saved settings."""
    snapshot = snapshot or {}
    saved = saved or {}
    connected = _connected(snapshot)
    firmware = describe_firmware(snapshot.get("firmware")) if snapshot.get("mak_api") else None
    caps_value, _ = capabilities_summary(snapshot)
    caps_names = list(snapshot.get("capabilities") or [])
    lines = [f"Axiom {axiom_version} - MAKCU diagnostics" + (f" ({generated})" if generated else ""), "", "Connection"]
    lines += [
        _line("Status", "connected" if connected else "disconnected"),
        _line("Link", snapshot.get("summary") if connected else ""),
        _line("Transport", snapshot.get("transport") if connected else ""),
    ]
    problem = last_problem_text(snapshot, str(saved.get("makcu_com_port") or ""))
    if problem:
        lines.append(_line("Last problem", problem))
    lines += ["", "Device"]
    lines += [
        _line("Identity", snapshot.get("identity") if connected else ""),
        _line("Firmware", ((f"{firmware.label} - {_KIND_TEXT.get(firmware.kind, 'unrecognised')}"
                            f" (raw {firmware.raw})") if firmware and firmware.raw is not None else
                           ("legacy (V3)" if connected and not snapshot.get("mak_api") else ""))),
        _line("API version", api_text(snapshot)),
        _line("Capabilities", ", ".join(caps_names) if caps_names else (caps_value or ("none reported" if connected and snapshot.get("mak_api") else ""))),
        _line("Connected devices", kinds_text(snapshot)),
        _line("Routes", snapshot.get("routes") if connected else ""),
        _line("USB report rate", rates_text(snapshot)),
        _line("Auto-release", lease_text(snapshot)),
    ]
    lines += ["", "Axiom settings"]
    lines += [
        _line("Mouse move method", saved.get("mouse_move_method")),
        _line("Saved COM port", saved.get("makcu_com_port")),
        _line("Connection type", saved.get("makcu_connection")),
    ]
    lines += ["", "Serial ports Windows lists"]
    rows = list(ports or [])
    if not rows:
        lines.append("  (none found)")
    for port in rows:
        ident = f" [{port['vid_pid']}]" if port.get("vid_pid") else ""
        lines.append(f"  {str(port.get('device', '')):<8}{str(port.get('kind', '')):<10}{port.get('description', '')}{ident}")
    lines += ["", f"Firmware list snapshot: {DATA_AS_OF} (official release V{OFFICIAL_BUILD // 1000}.{OFFICIAL_BUILD % 1000:03d})"]
    return "\n".join(lines)
