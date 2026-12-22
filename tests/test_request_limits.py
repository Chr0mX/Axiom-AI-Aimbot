"""core/request_limits.py: the request-body size guard in front of the Web Control API (pure ASGI, no fastapi needed)."""
import asyncio
import json

import pytest

from core import request_limits as rl


def _scope(path="/api/settings/aim", method="POST", content_length=None, kind="http"):
    headers = []
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode()))
    return {"type": kind, "method": method, "path": path, "headers": headers}


class _Client:
    """Feeds a request body to the app in chunks and records everything the app/middleware sends back."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sent = []
        self.reads = 0

    async def receive(self):
        self.reads += 1
        if self.chunks:
            chunk = self.chunks.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(self.chunks)}
        return {"type": "http.disconnect"}

    async def send(self, message):
        self.sent.append(message)

    @property
    def status(self):
        return next((m["status"] for m in self.sent if m["type"] == "http.response.start"), None)

    @property
    def body(self):
        return b"".join(m.get("body", b"") for m in self.sent if m["type"] == "http.response.body")

    @property
    def headers(self):
        start = next((m for m in self.sent if m["type"] == "http.response.start"), {"headers": []})
        return {k: v for k, v in start["headers"]}


class _EchoApp:
    """Reads the whole body like a JSON route would, then answers with the byte count."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, scope, receive, send):
        self.calls += 1
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                raise ConnectionError("client disconnected")      # what Starlette raises while reading a body
            total += len(message.get("body", b""))
            if not message.get("more_body"):
                break
        payload = json.dumps({"bytes": total}).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": payload})


def _run(scope, chunks, app=None):
    app = app or _EchoApp()
    client = _Client(chunks)
    asyncio.run(rl.BodyLimitMiddleware(app)(scope, client.receive, client.send))
    return client, app


class TestLimitFor:
    def test_default_import_and_exempt_paths(self):
        assert rl.limit_for("/api/settings/aim") == rl.DEFAULT_LIMIT_BYTES == 1024 * 1024
        assert rl.limit_for("/api/model_notes") == rl.DEFAULT_LIMIT_BYTES
        assert rl.limit_for("/api/configs/import") == rl.IMPORT_LIMIT_BYTES == 5 * 1024 * 1024
        assert rl.limit_for("/api/full_configs/import") == rl.IMPORT_LIMIT_BYTES
        assert rl.limit_for("/api/speedtest/upload") is None      # capped by core/speedtest itself

    def test_imports_get_more_room_than_ordinary_requests(self):
        assert rl.IMPORT_LIMIT_BYTES > rl.DEFAULT_LIMIT_BYTES


class TestMiddleware:
    def test_a_normal_request_passes_through(self):
        client, app = _run(_scope(content_length=11), [b"hello ", b"world"])
        assert client.status == 200
        assert json.loads(client.body) == {"bytes": 11}
        assert app.calls == 1

    def test_declared_length_over_the_limit_is_refused_before_the_app_runs(self):
        client, app = _run(_scope(content_length=rl.DEFAULT_LIMIT_BYTES + 1), [b"x" * 10])
        assert client.status == 413
        assert client.headers[b"connection"] == b"close"          # do not wait for the rest of the body
        assert b"too large" in client.body
        assert app.calls == 0 and client.reads == 0               # no byte was read

    def test_exactly_at_the_limit_is_allowed(self):
        client, _ = _run(_scope(content_length=rl.DEFAULT_LIMIT_BYTES), [b"x" * rl.DEFAULT_LIMIT_BYTES])
        assert client.status == 200

    def test_a_chunked_body_that_grows_past_the_limit_is_cut_off_with_413(self):
        """No Content-Length (chunked): counted while it streams, the app is told the client left, and the app's own
        answer to that is dropped in favour of the 413."""
        chunk = b"x" * (256 * 1024)
        client, app = _run(_scope(content_length=None), [chunk] * 6)           # 1.5 MiB > 1 MiB
        assert client.status == 413
        assert len([m for m in client.sent if m["type"] == "http.response.start"]) == 1       # one answer, ours
        assert client.reads < 6 + 1                                            # it stopped reading, not drained 1.5 MiB
        assert app.calls == 1

    def test_an_app_that_answers_400_to_the_cut_off_is_still_answered_with_413(self):
        class _Answers400(_EchoApp):
            async def __call__(self, scope, receive, send):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        break
                    if not message.get("more_body"):
                        break
                await send({"type": "http.response.start", "status": 400, "headers": []})
                await send({"type": "http.response.body", "body": b'{"detail":"There was an error parsing the body"}'})

        chunk = b"x" * (600 * 1024)
        client, _ = _run(_scope(content_length=None), [chunk, chunk, chunk], app=_Answers400())
        assert client.status == 413
        assert b"There was an error parsing" not in client.body

    def test_an_error_the_cut_off_did_not_cause_still_propagates(self):
        class _Boom:
            async def __call__(self, scope, receive, send):
                raise RuntimeError("genuine failure")

        with pytest.raises(RuntimeError):
            _run(_scope(content_length=3), [b"abc"], app=_Boom())

    def test_the_import_routes_accept_what_other_routes_refuse(self):
        size = rl.DEFAULT_LIMIT_BYTES + 1024
        client, _ = _run(_scope(path="/api/configs/import", content_length=size), [b"x" * size])
        assert client.status == 200
        client, _ = _run(_scope(path="/api/configs/import", content_length=rl.IMPORT_LIMIT_BYTES + 1), [b"x"])
        assert client.status == 413

    def test_exempt_route_is_not_limited_here(self):
        size = rl.IMPORT_LIMIT_BYTES * 3
        client, app = _run(_scope(path="/api/speedtest/upload", content_length=size), [b"x" * 1024])
        assert app.calls == 1 and client.status == 200

    @pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS"])
    def test_methods_without_a_body_are_untouched(self, method):
        client, app = _run(_scope(method=method, content_length=rl.IMPORT_LIMIT_BYTES * 10), [b""])
        assert app.calls == 1 and client.status == 200

    def test_non_http_scopes_pass_straight_through(self):
        seen = []

        async def app(scope, receive, send):
            seen.append(scope["type"])

        asyncio.run(rl.BodyLimitMiddleware(app)({"type": "lifespan"}, None, None))
        asyncio.run(rl.BodyLimitMiddleware(app)({"type": "websocket", "path": "/x", "headers": []}, None, None))
        assert seen == ["lifespan", "websocket"]

    def test_garbage_content_length_does_not_crash_it(self):
        scope = _scope()
        scope["headers"] = [(b"content-length", b"not-a-number")]
        client, _ = _run(scope, [b"abc"])
        assert client.status == 200


class TestPageAndServerAgree:
    def test_the_pages_import_file_limit_leaves_room_for_json_escaping(self):
        """app.js refuses a larger file before sending it (a browser reports the server's 413 on a big upload as a
        dropped connection). The file travels as a JSON string, whose quotes and newlines grow when escaped, so the
        page's number must stay below the server's by a margin."""
        import os
        import re
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "src", "web_control_client", "app.js"), encoding="utf-8") as f:
            js = f.read()
        match = re.search(r"var IMPORT_MAX_BYTES = (\d+) \* 1024 \* 1024;", js)
        assert match, "IMPORT_MAX_BYTES not found in app.js"
        client_limit = int(match.group(1)) * 1024 * 1024
        assert client_limit * 1.25 <= rl.IMPORT_LIMIT_BYTES
