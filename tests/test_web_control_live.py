"""The real Web Control server (real FastAPI + uvicorn) answering real HTTP.

The repo's own copy of those packages is a Windows build that cannot be imported on Linux, so this file runs only
where ``fastapi`` and ``uvicorn`` are installed (CI installs them from requirements-dev.txt; a developer machine
may not) and is skipped otherwise. The fake-FastAPI tests in test_web_control_server.py keep covering route
registration everywhere.

What only a live server can show: the middleware order (body limits before the app reads anything), the real
status codes and headers, the real dependency injection of the auth check.
"""
import http.client
import json
import socket
import sys
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

TOKEN = "live-test-token-0123456789abcdef"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def live():
    from unittest.mock import patch
    stub = types.ModuleType("core.screen_capture")
    stub.get_preview_frame = lambda: None
    saved = sys.modules.get("core.screen_capture")
    sys.modules["core.screen_capture"] = stub
    try:
        from core import web_control_server as wcs
        from core.config import Config
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            cfg = Config()
        port = _free_port()
        cfg.web_control_port = port
        cfg.web_control_token = TOKEN
        if not wcs.start(cfg):
            pytest.skip(f"the live server could not start here: {wcs.last_error()}")
        try:
            yield wcs, cfg, port
        finally:
            wcs.stop()
    finally:
        if saved is None:
            sys.modules.pop("core.screen_capture", None)
        else:
            sys.modules["core.screen_capture"] = saved


def _request(port, method, path, body=None, headers=None, raw=False):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    h = dict(headers or {})
    if body is not None and not raw:
        body = json.dumps(body)
        h.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=body, headers=h)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


AUTH = {"X-Axiom-Token": TOKEN}


class TestAuth:
    def test_a_missing_or_wrong_token_is_401_and_the_right_one_is_200(self, live):
        _, _, port = live
        assert _request(port, "GET", "/api/status")[0] == 401
        assert _request(port, "GET", "/api/status", headers={"X-Axiom-Token": "nope"})[0] == 401
        status, _, body = _request(port, "GET", "/api/status", headers=AUTH)
        assert status == 200 and "config_rev" in json.loads(body)

    def test_the_ping_route_is_open(self, live):
        _, _, port = live
        assert _request(port, "GET", "/api/ping")[0] == 200


class TestNoCors:
    def test_a_preflight_from_another_site_is_not_approved(self, live):
        _, _, port = live
        status, headers, _ = _request(port, "OPTIONS", "/api/control/ai_stop", headers={
            "Origin": "http://evil.example", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-axiom-token,content-type"})
        assert not any(k.startswith("access-control-") for k in headers)
        assert status in (400, 404, 405)


class TestBodyLimits:
    def test_a_large_declared_body_is_refused_before_it_is_read(self, live):
        _, _, port = live
        status, headers, _ = _request(port, "POST", "/api/model_notes",
                                      body={"model": "m.onnx", "text": "A" * (2 * 1024 * 1024)}, headers=AUTH)
        assert status == 413 and headers.get("connection", "").lower() == "close"

    def test_a_small_body_still_works(self, live):
        _, _, port = live
        assert _request(port, "POST", "/api/model_notes", body={"model": "m.onnx", "text": "note"}, headers=AUTH)[0] == 200

    def test_the_import_routes_allow_more_but_not_unlimited(self, live):
        _, _, port = live
        content = json.dumps({"name": "ok", "config": {"fov_size": 3}, "pad": "B" * (3 * 1024 * 1024)})
        status, _, body = _request(port, "POST", "/api/configs/import", body={"content": content}, headers=AUTH)
        assert status == 200 and json.loads(body)["ok"] is True
        too_big = json.dumps({"content": "C" * (6 * 1024 * 1024)})
        try:
            status, _, _ = _request(port, "POST", "/api/configs/import", body=too_big, headers=AUTH, raw=True)
        except (ConnectionError, OSError):
            status = 413                      # the server closes while the client is still sending
        assert status == 413
        assert _request(port, "GET", "/api/ping")[0] == 200       # and it is still serving


class TestPreviewTicket:
    def test_a_ticket_replaces_the_token_in_the_stream_url(self, live):
        _, _, port = live
        assert _request(port, "GET", f"/api/preview_stream?preview_token={TOKEN}")[0] == 401
        assert _request(port, "GET", "/api/preview_stream?ticket=guess")[0] == 401
        assert _request(port, "POST", "/api/preview_ticket")[0] == 401                       # asking needs the token
        status, _, body = _request(port, "POST", "/api/preview_ticket", headers=AUTH)
        ticket = json.loads(body)["ticket"]
        assert status == 200 and len(ticket) >= 20


class TestModelPathConfinement:
    def test_a_path_outside_model_is_refused_over_http(self, live):
        _, _, port = live
        for bad in ("../outside.onnx", "/etc/passwd.onnx", "\\\\attacker\\share\\m.onnx"):
            status, _, body = _request(port, "POST", "/api/control/convert",
                                       body={"model_path": bad, "fp16": True, "workspace_mb": 2048}, headers=AUTH)
            assert status == 200 and json.loads(body) == {"ok": False, "reason": "outside_model_folder"}
        status, _, body = _request(port, "GET", "/api/model_info?model=" + "../x.onnx", headers=AUTH)
        assert json.loads(body)["reason"] == "outside_model_folder"


class TestSettingsEcho:
    def test_a_value_is_clamped_and_the_echo_says_so(self, live):
        _, cfg, port = live
        status, _, body = _request(port, "POST", "/api/settings/inference", body={"fov_size": 99999}, headers=AUTH)
        data = json.loads(body)
        assert status == 200 and data["ok"] is True and data["applied"]["fov_size"] == 500 and cfg.fov_size == 500


def test_a_second_server_on_a_taken_port_reports_it(live):
    wcs, cfg, port = live
    from unittest.mock import patch
    from core.config import Config
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    taken = blocker.getsockname()[1]
    try:
        with patch("core.config._get_screen_size", return_value=(1920, 1080)):
            other = Config()
        other.web_control_port = taken
        other.web_control_token = TOKEN
        wcs.stop()
        assert wcs.start(other) is False
        assert str(taken) in wcs.last_error() and "already in use" in wcs.last_error()
    finally:
        blocker.close()
        cfg.web_control_port = port
        assert wcs.start(cfg) is True
