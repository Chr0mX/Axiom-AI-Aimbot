"""Brute-force damping and short-lived tickets for the Web Control server. Pure Python, clock injectable.

* :class:`AuthThrottle` - a client address that sends too many wrong tokens is answered "429 try later" for a
  while. Unlimited guessing ran at about 525 guesses a second on a LAN. The access token has 192 random bits, so
  this is damping rather than the lock; the limits are generous so that a browser that merely has a stale token
  (it polls with it, and a page load fires a handful of requests at once) is never locked out of its own server.
  Loopback is exempt: whoever is on the machine can read the token from the app anyway.
* :class:`TicketBook` - an ``<img src>`` cannot send a header, so the live-preview stream used to carry the real
  access token in its URL, where it ends up in browser history, proxy logs and referrers. The page now asks for a
  ticket with its token (a normal authenticated request) and puts only the ticket in the URL: random, single use,
  valid for 30 seconds.
"""
from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict, deque
from typing import Callable, Deque, Dict

LOOPBACK = ("127.0.0.1", "::1", "localhost")


class AuthThrottle:
    def __init__(self, max_failures: int = 30, window_s: float = 60.0, block_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, max_clients: int = 512):
        self._max = max_failures
        self._window = window_s
        self._block = block_s
        self._clock = clock
        self._max_clients = max_clients
        self._failures: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._blocked_until: Dict[str, float] = {}
        self._lock = threading.Lock()

    def blocked_for(self, client: str) -> float:
        """Seconds until ``client`` may try again (0 when it is not blocked)."""
        if not client or client in LOOPBACK:
            return 0.0
        with self._lock:
            until = self._blocked_until.get(client, 0.0)
            now = self._clock()
            if until <= now:
                self._blocked_until.pop(client, None)
                return 0.0
            return until - now

    def failure(self, client: str) -> None:
        if not client or client in LOOPBACK:
            return
        with self._lock:
            now = self._clock()
            recent = self._failures.setdefault(client, deque())
            self._failures.move_to_end(client)
            recent.append(now)
            while recent and now - recent[0] > self._window:
                recent.popleft()
            if len(recent) >= self._max:
                self._blocked_until[client] = now + self._block
                recent.clear()
            while len(self._failures) > self._max_clients:       # an address-spraying client must not grow this
                evicted, _ = self._failures.popitem(last=False)
                self._blocked_until.pop(evicted, None)

    def success(self, client: str) -> None:
        with self._lock:
            self._failures.pop(client, None)
            self._blocked_until.pop(client, None)


class TicketBook:
    def __init__(self, ttl_s: float = 30.0, max_open: int = 64, clock: Callable[[], float] = time.monotonic):
        self._ttl = ttl_s
        self._max_open = max_open
        self._clock = clock
        self._open: "OrderedDict[str, float]" = OrderedDict()
        self._lock = threading.Lock()

    def issue(self) -> str:
        ticket = secrets.token_urlsafe(18)
        with self._lock:
            now = self._clock()
            self._drop_expired(now)
            self._open[ticket] = now + self._ttl
            while len(self._open) > self._max_open:
                self._open.popitem(last=False)
        return ticket

    def redeem(self, ticket: str) -> bool:
        """True once for a ticket that was issued and has not expired; the ticket is spent either way."""
        if not ticket:
            return False
        with self._lock:
            expires = self._open.pop(str(ticket), None)
            return expires is not None and expires > self._clock()

    def _drop_expired(self, now: float) -> None:
        for key in [k for k, exp in self._open.items() if exp <= now]:
            del self._open[key]

    @property
    def ttl_s(self) -> float:
        return self._ttl
