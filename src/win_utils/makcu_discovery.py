# makcu_discovery.py - which serial ports to try for a MAKCU, in what order, and why one failed
"""
Pure helpers (no serial I/O, no Qt) for finding a MAKCU when the MAKCU Toolkit is in the way.

Background. The MAKCU Toolkit can hold the physical USB2 (CH343) port itself and offer the device to other programs
through a *virtual* COM port ("Forwarding"). Axiom therefore has to cope with two situations:

* **Direct** - the physical CH343 port is free; Axiom opens it.
* **Forwarding** - the physical port is held by the Toolkit (opening it fails with "Access is denied"), and the
  device is reachable on some other, software-created COM port.

What is *not* known here (the MAKCU MCP documents neither the Toolkit's Forwarding mode nor its virtual port):
the virtual port's name, number or USB identity. So nothing in this module hardcodes any of that. A candidate is
accepted only because it **answers the MAKCU handshake** (`km.version()` -> `km.MAKCU`, done by the caller); the
classification below only decides which ports are *worth probing* and in which order:

1. the port the user picked / the last one that worked (``preferred``),
2. physical MAKCU ports (USB VID:PID 1A86:55D3, or a CH343 description),
3. software-created ports: no USB identity and not a Bluetooth/ACPI/PCI port. Other real USB serial devices
   (an Arduino, a GPS) are never probed automatically - they can still be chosen by hand.

COM numbers are not limited: ``COM10`` and above are ordinary candidates (they sort numerically, so COM10 comes after
COM3, not before COM4).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

MAKCU_VID = 0x1A86
MAKCU_PID = 0x55D3
PHYSICAL_DESC_KEYWORDS = ("USB-Enhanced-SERIAL CH343", "USB Single Serial")

KIND_PHYSICAL = "physical"
KIND_VIRTUAL = "virtual"
KIND_OTHER = "other"

# A port that is held by another program, a port that no longer exists, anything else.
ERR_DENIED = "denied"
ERR_MISSING = "missing"
ERR_OTHER = "other"

# Most candidates probed in one automatic pass: each costs up to ~0.7 s, and the pass must never hang the UI.
MAX_AUTO_CANDIDATES = 6

_NOT_SOFTWARE_PREFIXES = ("ACPI\\", "PCI\\", "BTHENUM", "BTH\\")


@dataclass(frozen=True)
class PortInfo:
    device: str
    kind: str            # KIND_PHYSICAL / KIND_VIRTUAL / KIND_OTHER
    description: str = ""
    hwid: str = ""
    vid: Optional[int] = None
    pid: Optional[int] = None


def _text(value) -> str:
    return str(value) if value else ""


def classify_port(port) -> PortInfo:
    """Classify one ``serial.tools.list_ports.ListPortInfo``-like object (needs ``device``; ``vid``, ``pid``,
    ``description``, ``product`` and ``hwid`` are read with ``getattr``)."""
    device = _text(getattr(port, "device", ""))
    vid = getattr(port, "vid", None)
    pid = getattr(port, "pid", None)
    desc = _text(getattr(port, "description", ""))
    product = _text(getattr(port, "product", ""))
    hwid = _text(getattr(port, "hwid", ""))
    text = f"{desc} {product}"
    if (vid == MAKCU_VID and pid == MAKCU_PID) or any(k in text for k in PHYSICAL_DESC_KEYWORDS):
        kind = KIND_PHYSICAL
    elif vid is None and not hwid.upper().startswith(_NOT_SOFTWARE_PREFIXES) \
            and "bluetooth" not in text.lower():
        kind = KIND_VIRTUAL
    else:
        kind = KIND_OTHER
    return PortInfo(device, kind, desc, hwid, vid, pid)


def natural_key(device: str):
    """Sort key that puts COM3 before COM10 (and /dev/ttyS2 before /dev/ttyS10)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", device or "")]


def order_candidates(ports: Iterable, preferred: str = "", include_virtual: bool = True,
                     limit: int = MAX_AUTO_CANDIDATES) -> List[PortInfo]:
    """The ports to probe, best first. ``preferred`` (the user's choice / last working port) leads whatever its
    kind; then physical MAKCU ports; then software-created ports. Duplicates are dropped."""
    infos = sorted((classify_port(p) for p in ports), key=lambda i: natural_key(i.device))
    out: List[PortInfo] = []
    seen = set()

    def add(info: PortInfo) -> None:
        key = info.device.upper()
        if info.device and key not in seen:
            seen.add(key)
            out.append(info)

    want = (preferred or "").strip().upper()
    if want:
        for info in infos:
            if info.device.upper() == want:
                add(info)
    for info in infos:
        if info.kind == KIND_PHYSICAL:
            add(info)
    if include_virtual:
        for info in infos:
            if info.kind == KIND_VIRTUAL:
                add(info)
    return out[:max(1, int(limit))]


def classify_open_error(exc: BaseException) -> str:
    """Why did opening a serial port fail?  pyserial wraps the OS error in a SerialException, so the text is
    what is available. Windows: ``PermissionError(13, 'Access is denied.')`` = already open in another program
    (the Toolkit does this to the physical port in Forwarding mode). POSIX: Errno 13 / 16."""
    text = f"{exc!r} {exc}".lower()
    if any(k in text for k in ("access is denied", "permissionerror", "permission denied", "errno 13",
                               "errno 16", "resource busy", "device or resource busy", "being used by another")):
        return ERR_DENIED
    if any(k in text for k in ("filenotfounderror", "cannot find the file", "no such file", "errno 2",
                               "could not find", "does not exist")):
        return ERR_MISSING
    return ERR_OTHER


def locked_port_message(port: str) -> str:
    return (f"{port} is already open in another program. If the MAKCU Toolkit is running in Forwarding mode, "
            "it holds this physical port: connect to the Toolkit's virtual COM port instead, "
            "or switch the Toolkit to Direct mode (or close it).")


def no_answer_message(port: str, kind: str) -> str:
    if kind == KIND_VIRTUAL:
        return (f"{port} opened, but no MAKCU answered on it. Check that the MAKCU Toolkit is running in Forwarding "
                "mode and offers this port, and that no other program is using it (a virtual COM port "
                "usually allows one client).")
    return f"No MAKCU answered on {port}."


def summarize_failures(attempts: Sequence[tuple], found_any_candidate: bool) -> str:
    """One actionable sentence after every candidate failed. ``attempts`` = (port, kind, error_class)."""
    if not found_any_candidate:
        return ("No MAKCU serial port was found. Plug the MAKCU into the USB2 (CH343) port, or, if the MAKCU "
                "Toolkit is in Forwarding mode, start the Toolkit so it offers its virtual COM port.")
    denied = [p for p, k, e in attempts if e == ERR_DENIED]
    if denied and not any(k == KIND_VIRTUAL for _p, k, _e in attempts):
        return locked_port_message(denied[0]) + " No other candidate port was found to try."
    if denied:
        return locked_port_message(denied[0]) + " The other candidate ports did not answer as a MAKCU."
    return "No MAKCU answered on " + ", ".join(p for p, _k, _e in attempts) + "."


def describe_link(transport: str, port: str, kind: str, baud: Optional[int] = None) -> str:
    """Status text for the GUI and the log: which path the connection takes."""
    if transport == "udp":
        return f"UDP {port.replace('udp://', '')}"
    suffix = f" @ {baud:,} baud" if baud else ""
    if kind == KIND_VIRTUAL:
        return f"Forwarding - virtual {port}{suffix}"
    if kind == KIND_PHYSICAL:
        return f"Direct - {port}{suffix}"
    return f"{port}{suffix}"
