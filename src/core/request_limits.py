"""Request-body size limit for the Web Control API — a plain ASGI middleware.

Nothing used to bound a request body: a 25 MB JSON note and a 20 MB preset import were accepted and written to disk
(measured), and everything the API takes is a handful of settings or one saved preset. The limits below are far above
any real request. This module imports neither fastapi nor starlette, so it is testable anywhere.

* a request that *declares* a larger Content-Length is refused with 413 before the app sees a byte;
* one that streams more than the limit without declaring it (chunked) is cut off the same way: the app is told the client
  went away, whatever it answers is dropped, and the 413 goes out instead.

Every 413 carries ``Connection: close`` so the server does not wait for the rest of the oversized body.
"""
from __future__ import annotations

import json
from typing import Dict, Optional

DEFAULT_LIMIT_BYTES = 1 * 1024 * 1024           # settings, notes, names: a few hundred bytes in practice
IMPORT_LIMIT_BYTES = 5 * 1024 * 1024            # a whole saved preset / full config file (tens of KB in practice)

# path -> limit in bytes; None = no limit here because the route enforces its own (the LAN speed test upload is
# deliberately large and capped by core/speedtest.UPLOAD_CAP_BYTES).
LIMITS: Dict[str, Optional[int]] = {
    "/api/configs/import": IMPORT_LIMIT_BYTES,
    "/api/full_configs/import": IMPORT_LIMIT_BYTES,
    "/api/speedtest/upload": None,
}

_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def limit_for(path: str) -> Optional[int]:
    """The body limit for ``path`` in bytes, or None when the route has its own rule."""
    return LIMITS.get(path, DEFAULT_LIMIT_BYTES)


def _declared_length(scope) -> Optional[int]:
    for name, value in scope.get("headers") or ():
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


async def _reject(send, limit: int) -> None:
    body = json.dumps({"detail": f"request body too large (limit {limit} bytes)"}).encode("utf-8")
    await send({"type": "http.response.start", "status": 413, "headers": [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"connection", b"close"),
    ]})
    await send({"type": "http.response.body", "body": body})


class BodyLimitMiddleware:
    """ASGI middleware enforcing :func:`limit_for` on every request that can carry a body."""

    def __init__(self, app, limit_for=limit_for):
        self.app = app
        self._limit_for = limit_for

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method", "GET") not in _BODY_METHODS:
            await self.app(scope, receive, send)
            return
        limit = self._limit_for(scope.get("path", ""))
        if limit is None:
            await self.app(scope, receive, send)
            return
        declared = _declared_length(scope)
        if declared is not None and declared > limit:
            await _reject(send, limit)
            return

        received = 0
        too_big = False

        async def limited_receive():
            nonlocal received, too_big
            if too_big:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body") or b"")
                if received > limit:
                    too_big = True
                    return {"type": "http.disconnect"}      # the app stops reading, as if the client had left
            return message

        async def guarded_send(message):
            if not too_big:                                  # after the cut-off the app's own answer is dropped
                await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not too_big:
                raise                                        # a genuine error, not the cut-off we caused
        if too_big:
            await _reject(send, limit)
