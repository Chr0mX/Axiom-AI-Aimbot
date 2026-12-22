"""Is something already listening on a TCP port? A cross-platform "address in use" check.

Trying to bind is not a reliable test on Windows: uvicorn and ``http.server`` set ``SO_REUSEADDR``, and on Windows that
option lets a second socket bind a port another program is *already listening on*, without an error — a second Axiom (or
any other service) then shares the port with undefined routing instead of failing loudly. A connect probe sees the
listener whatever options it was bound with, and needs nothing but the standard library, so the Web Control and Web
ESP servers ask it before they bind.

Best effort by design: a listener bound only to one non-loopback address is not seen, and two programs probing at the
same instant can both pass. It exists to turn the common "the port is taken" case into a clear message.
"""
from __future__ import annotations

import socket


def port_in_use(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    """True when a TCP listener accepts a connection on ``host:port`` (a refused or unanswered connect is False)."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except (OSError, ValueError, TypeError, OverflowError):
        return False


def describe_port_conflict(port: int, what: str) -> str:
    """The sentence the GUI and the web client show when ``what`` ("Web Control", "Web ESP") cannot use ``port``."""
    return (f"Port {int(port)} is already in use by another program (or another Axiom window), so {what} cannot "
            f"listen on it. Close that program or choose a different port.")
