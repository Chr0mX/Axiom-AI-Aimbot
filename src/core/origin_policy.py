"""Which web pages may talk to Web ESP's WebSocket and recorder endpoints. Pure Python.

Web ESP is unauthenticated by design (a read-only overlay that other devices on the LAN open). Without a check,
*any* web page open in *any* browser on the LAN could still open ``ws://<pc>:8765`` (a browser sends the page's
Origin but the server never looked at it) or POST to the recorder endpoints - cross-site WebSocket hijacking. The
rules:

* A request without an ``Origin`` header is not from a browser page (OBS plugins, scripts): allowed.
* ``Origin: null`` (a sandboxed frame, a file:// page): refused.
* The Origin's host must be the host the request was addressed to (the page was served by this very server, on
  another port), and the host itself must look like a local address - an IP, ``localhost``, a single-label name,
  ``*.local``/``*.lan``/..., this computer's own name, or a name in ``AXIOM_ALLOWED_HOSTS``. The last part stops DNS
  rebinding: a page on ``evil.example`` whose name has been pointed at the PC's LAN address has Origin host ==
  Host, but ``evil.example`` is not a local name.
"""
from __future__ import annotations

import ipaddress
import os
import socket
from typing import Iterable, Optional, Tuple
from urllib.parse import urlparse

LOCAL_SUFFIXES = (".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain", ".localhost")
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
ENV_ALLOWED_HOSTS = "AXIOM_ALLOWED_HOSTS"


def hostname_of(value: Optional[str]) -> str:
    """The lowercase host of a Host header ("PC:8765", "[::1]:80") or an Origin ("http://pc:8080"), else ''."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if "://" in text:
        try:
            return (urlparse(text).hostname or "").strip(".")
        except ValueError:
            return ""
    if text.startswith("["):                                   # [v6]:port
        end = text.find("]")
        return text[1:end] if end > 0 else ""
    if text.count(":") == 1:                                   # name:port
        text = text.rsplit(":", 1)[0]
    return text.strip(".")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def own_names() -> Tuple[str, ...]:
    names = set()
    for getter in (socket.gethostname, socket.getfqdn):
        try:
            name = (getter() or "").strip().lower()
        except OSError:
            name = ""
        if name:
            names.add(name)
    return tuple(names)


def extra_allowed_hosts(environ=None) -> Tuple[str, ...]:
    env = os.environ if environ is None else environ
    return tuple(h.strip().lower() for h in str(env.get(ENV_ALLOWED_HOSTS, "")).split(",") if h.strip())


def is_local_name(host: str, own: Iterable[str] = (), extra: Iterable[str] = ()) -> bool:
    if not host:
        return False
    if _is_ip(host) or host in _LOOPBACK or "." not in host:
        return True
    return host.endswith(LOCAL_SUFFIXES) or host in set(own) or host in set(extra)


def check(origin: Optional[str], host_header: Optional[str], own: Iterable[str] = (),
          extra: Iterable[str] = ()) -> Tuple[bool, str]:
    """``(allowed, reason)`` for a request carrying ``Origin`` and ``Host`` headers (reason is '' when allowed)."""
    host = hostname_of(host_header)
    if host and not is_local_name(host, own, extra):
        return False, f"the request was addressed to {host!r}, which is not a local address"
    if origin is None or str(origin).strip() == "":
        return True, ""                                         # not a browser page (or a same-origin GET)
    if str(origin).strip().lower() == "null":
        return False, "Origin 'null' (a sandboxed page) is not allowed"
    if not host:
        return False, "a page request without a Host header"
    origin_host = hostname_of(origin)
    if origin_host == host or (origin_host in _LOOPBACK and host in _LOOPBACK):
        return True, ""
    return False, f"the page at {str(origin)[:80]!r} was not served by this server"
