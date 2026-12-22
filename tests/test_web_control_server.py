"""Regression test for core/web_control_server.py's route registration.

The real fastapi/pydantic/uvicorn packages vendored under
src/python/dependencies/ ship a Windows-only compiled pydantic_core
extension (_pydantic_core.cp311-win_amd64.pyd), so they can't actually be
imported in this sandbox — that's why web_control_server.py has had no
tests of its own until now (see CLAUDE.md's Web Control API section).

This file fakes just enough of that surface (via sys.modules) to call the
REAL web_control_server.start() and inspect its REAL registered route
handlers. That's deliberate: the bug this test guards against lives at
route-*registration* time — inside start(), when each @app.post(...)
decorator runs — not inside any handler's body, so a test that only
called the (fully mocked) handler functions directly would never see it.
"""

import asyncio
import pathlib
import inspect
import sys
import time
import types

import pytest


class _FakeBaseModel:
    """Stand-in for pydantic.BaseModel. Real field validation isn't the
    point here — only that FastAPI's route registration sees a genuine
    class for each body parameter's annotation, not an unresolved string
    or ForwardRef (see web_control_server.py's module docstring)."""

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _RecordingFastAPI:
    """Fakes just the FastAPI surface web_control_server.start() touches:
    route-decorator registration, add_middleware(), and mount(). Records
    every (method, path, handler) triple so the test can inspect the real
    handler functions' real parameter annotations afterward — app itself
    is a local variable inside start(), never returned, so instances are
    tracked on the class for the test to reach.
    """

    instances: list["_RecordingFastAPI"] = []

    def __init__(self, *args, **kwargs):
        self.routes = []
        self.route_deps = {}          # (method, path) -> the dependencies= list (fake Depends = the callable)
        _RecordingFastAPI.instances.append(self)

    def add_middleware(self, *args, **kwargs):
        pass

    def _register(self, method, path, **kwargs):
        def decorator(func):
            self.routes.append((method, path, func))
            self.route_deps[(method, path)] = kwargs.get("dependencies")
            return func
        return decorator

    def get(self, path, **kwargs):
        return self._register("GET", path, **kwargs)

    def post(self, path, **kwargs):
        return self._register("POST", path, **kwargs)

    def mount(self, *args, **kwargs):
        pass


class _FakeUvicornServer:
    """Fakes uvicorn.Server — just enough for _ThreadServer(uvicorn.Server)
    to run on its background thread and report started=True promptly,
    matching start()'s own poll loop, then exit cleanly on stop()'s
    should_exit=True."""

    def __init__(self, config):
        self.config = config
        self.should_exit = False
        self.started = False

    def run(self):
        self.started = True
        while not self.should_exit:
            time.sleep(0.01)


def _install_fake_fastapi_stack(monkeypatch):
    _RecordingFastAPI.instances = []

    fastapi_mod = types.ModuleType("fastapi")
    fastapi_mod.FastAPI = _RecordingFastAPI
    fastapi_mod.Depends = lambda dependency=None: dependency
    fastapi_mod.Header = lambda default=None, **kwargs: default

    class _HTTPException(Exception):
        def __init__(self, status_code=500, detail="", headers=None):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail
            self.headers = headers

    fastapi_mod.HTTPException = _HTTPException
    fastapi_mod.Request = type("Request", (), {})

    middleware_mod = types.ModuleType("fastapi.middleware")
    cors_mod = types.ModuleType("fastapi.middleware.cors")
    cors_mod.CORSMiddleware = object()
    middleware_mod.cors = cors_mod
    fastapi_mod.middleware = middleware_mod

    staticfiles_mod = types.ModuleType("fastapi.staticfiles")

    class _StaticFiles:
        def __init__(self, *args, **kwargs):
            pass

    staticfiles_mod.StaticFiles = _StaticFiles
    fastapi_mod.staticfiles = staticfiles_mod

    responses_mod = types.ModuleType("fastapi.responses")

    class _FakeStreamingResponse:
        def __init__(self, content, media_type=None, **kwargs):
            self.content = content
            self.media_type = media_type

    responses_mod.StreamingResponse = _FakeStreamingResponse
    fastapi_mod.responses = responses_mod

    pydantic_mod = types.ModuleType("pydantic")
    pydantic_mod.BaseModel = _FakeBaseModel

    uvicorn_mod = types.ModuleType("uvicorn")
    uvicorn_mod.Server = _FakeUvicornServer
    uvicorn_mod.Config = lambda app, **kwargs: types.SimpleNamespace(app=app, **kwargs)

    monkeypatch.setitem(sys.modules, "fastapi", fastapi_mod)
    monkeypatch.setitem(sys.modules, "fastapi.middleware", middleware_mod)
    monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", cors_mod)
    monkeypatch.setitem(sys.modules, "fastapi.staticfiles", staticfiles_mod)
    monkeypatch.setitem(sys.modules, "fastapi.responses", responses_mod)
    monkeypatch.setitem(sys.modules, "pydantic", pydantic_mod)
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn_mod)


@pytest.fixture
def started_server(monkeypatch):
    """Starts the real web_control_server against the faked fastapi/
    pydantic/uvicorn stack, yields (module, app), and always stops it."""
    _install_fake_fastapi_stack(monkeypatch)

    import importlib
    import core.web_control_server as wcserver
    importlib.reload(wcserver)  # re-run start()'s deferred imports against the fakes

    config = types.SimpleNamespace(
        web_control_token="test-token",
        web_control_port=0,
        model_path="",
        inference_backend="auto",
    )

    assert wcserver.start(config) is True
    assert _RecordingFastAPI.instances, "start() never constructed a FastAPI() app"
    app = _RecordingFastAPI.instances[-1]
    try:
        yield wcserver, app
    finally:
        wcserver.stop()


class _Req:
    """What a dependency reads from the request: the client's address."""
    def __init__(self, host="192.168.1.50"):
        self.client = types.SimpleNamespace(host=host)


def _routes_by_path(app):
    return {path: func for (_, path, func) in app.routes}


class TestBodyModelAnnotationsResolveToRealClasses:
    """Each of these routes takes a Pydantic BaseModel body parameter that
    is defined *locally* inside start() (since `from pydantic import
    BaseModel` is itself deferred to inside start()). Before this fix,
    `from __future__ import annotations` made every one of these
    annotations an unresolvable string, which FastAPI silently
    reinterpreted as a required query parameter named "body" — every POST
    with a real JSON body then 422'd with `{"loc": ["query", "body"],
    "msg": "Field required"}` no matter what was sent.
    """

    @pytest.mark.parametrize(
        "path,model_name",
        [
            ("/api/control/always_aim", "AlwaysAimBody"),
            ("/api/control/model", "ModelChangeBody"),
            ("/api/model_notes", "ModelNotesBody"),
            ("/api/control/web_esp_enabled", "WebEspEnabledBody"),
            ("/api/configs/save", "ConfigNameBody"),
            ("/api/configs/rename", "ConfigRenameBody"),
            ("/api/configs/import", "ConfigImportBody"),
            ("/api/control/convert", "ConvertBody"),
            ("/api/control/model_download", "ModelDownloadBody"),
            ("/api/preset_slots", "PresetSlotBody"),
            ("/api/full_configs/save", "ConfigNameBody"),
            ("/api/full_configs/rename", "ConfigRenameBody"),
            ("/api/full_configs/import", "ConfigImportBody"),
        ],
    )
    def test_body_param_is_a_real_class_not_a_string(self, started_server, path, model_name):
        _wcserver, app = started_server
        handler = _routes_by_path(app)[path]
        annotation = inspect.signature(handler).parameters["body"].annotation

        # The core assertion: a real class object, never a bare string —
        # `isinstance(x, str)` is exactly the failure mode this regresses
        # against (an unresolved forward-reference annotation).
        assert not isinstance(annotation, str), (
            f"{path}'s body parameter annotation is still a string "
            f"({annotation!r}) — from __future__ import annotations would "
            f"make FastAPI treat it as a required query parameter instead "
            f"of the request body."
        )
        assert isinstance(annotation, type)
        assert issubclass(annotation, _FakeBaseModel)
        assert annotation.__name__ == model_name

    def test_generic_settings_body_is_still_a_plain_dict(self, started_server):
        """POST /api/settings/{tab} takes `body: dict` — dict is a builtin,
        always resolvable regardless of postponed evaluation, so this one
        was never actually broken. Included for contrast/documentation."""
        _wcserver, app = started_server
        handler = _routes_by_path(app)["/api/settings/{tab}"]
        annotation = inspect.signature(handler).parameters["body"].annotation
        assert annotation is dict


class TestPreviewStreamRoute:
    """GET /api/preview_stream — the MJPEG capture-preview stream for the
    "1PC remote-config" case (see CLAUDE.md's Web Control API section).
    The actual JPEG-encoding generator body (_preview_jpeg_frames()) needs
    cv2, which isn't importable in this sandbox (see this file's own
    module docstring) — but a generator function's body never runs until
    it's iterated, and just calling the route handler only *constructs*
    the generator without ever pulling a value from it, so registration
    and response shape are still directly testable without cv2 at all.
    """

    def test_registered_as_get_route(self, started_server):
        _wcserver, app = started_server
        assert "/api/preview_stream" in _routes_by_path(app)

    def test_handler_returns_multipart_streaming_response(self, started_server):
        _wcserver, app = started_server
        handler = _routes_by_path(app)["/api/preview_stream"]
        response = handler()
        assert response.media_type == "multipart/x-mixed-replace; boundary=frame"
        # Lazy by construction — calling the handler builds the generator
        # but never advances it, so this never touches cv2/screen_capture.
        assert inspect.isgenerator(response.content)


def _route_by_method_and_path(app, method, path):
    """_routes_by_path() keys a dict by path alone, so a GET and a POST
    sharing the same path (e.g. /api/preset_slots) collide — this looks up
    a specific (method, path) pair straight from app.routes instead."""
    for registered_method, registered_path, func in app.routes:
        if registered_method == method and registered_path == path:
            return func
    raise KeyError((method, path))


class TestPresetSlotRoutes:
    """GET/POST /api/preset_slots — the Quick Presets sidebar's 5 assignable
    shortcut slots (see CLAUDE.md's Web Control API section). Both routes
    share one path distinguished only by HTTP method, so
    _route_by_method_and_path() above is used instead of _routes_by_path()."""

    def test_get_route_registered_and_delegates_to_get_preset_slots(self, started_server, monkeypatch):
        _wcserver, app = started_server
        calls = []
        monkeypatch.setattr(
            "core.web_control_settings.get_preset_slots",
            lambda config: calls.append(config) or ["a", "", "", "", ""],
        )
        handler = _route_by_method_and_path(app, "GET", "/api/preset_slots")
        assert handler() == {"slots": ["a", "", "", "", ""]}
        assert len(calls) == 1

    def test_post_route_registered_and_delegates_to_set_preset_slot(self, started_server, monkeypatch):
        _wcserver, app = started_server
        calls = []
        monkeypatch.setattr(
            "core.web_control_settings.set_preset_slot",
            lambda config, index, name: calls.append((index, name)) or {"ok": True},
        )
        handler = _route_by_method_and_path(app, "POST", "/api/preset_slots")
        # PresetSlotBody is a local class defined inside start() (not a
        # module global), so it's only reachable via the handler's own
        # resolved parameter annotation — same technique
        # TestBodyModelAnnotationsResolveToRealClasses uses above.
        body_cls = inspect.signature(handler).parameters["body"].annotation
        body = body_cls(index=3, name="my_preset")
        assert handler(body) == {"ok": True}
        assert calls == [(3, "my_preset")]


class TestStartFailureReporting:
    """start() says *why* it did not start (a taken port, a missing fastapi), so the Qt switch and the web client can
    tell the user instead of showing "on" with nothing listening."""

    @staticmethod
    def _fresh_module(monkeypatch):
        _install_fake_fastapi_stack(monkeypatch)
        import importlib
        import core.web_control_server as wcserver
        importlib.reload(wcserver)
        return wcserver

    @staticmethod
    def _config(port):
        return types.SimpleNamespace(web_control_token="t" * 24, web_control_port=port, model_path="",
                                     inference_backend="auto")

    def test_a_taken_port_is_refused_with_a_reason_and_nothing_is_started(self, monkeypatch):
        import socket
        wc = self._fresh_module(monkeypatch)
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        try:
            assert wc.start(self._config(port)) is False
            assert wc.is_running() is False
            assert str(port) in wc.last_error() and "already in use" in wc.last_error()
            assert wc._server is None and wc._thread is None
        finally:
            blocker.close()
            wc.stop()

    def test_missing_fastapi_is_reported(self, monkeypatch):
        wc = self._fresh_module(monkeypatch)
        monkeypatch.setitem(sys.modules, "uvicorn", None)         # makes `import uvicorn` raise ImportError
        assert wc.start(self._config(0)) is False
        assert "fastapi" in wc.last_error()

    def test_a_later_good_start_clears_the_error(self, monkeypatch):
        import socket
        wc = self._fresh_module(monkeypatch)
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        try:
            assert wc.start(self._config(port)) is False and wc.last_error()
            blocker.close()
            assert wc.start(self._config(port)) is True
            assert wc.last_error() == ""
        finally:
            blocker.close()
            wc.stop()

    def test_overlapping_starts_build_one_server(self, monkeypatch):
        """main.py's start-up thread and the Other page's switch (which turns the server on when it loads a saved
        "enabled") can both call start(); two servers on one port must never be built."""
        import threading as th
        wc = self._fresh_module(monkeypatch)
        config = self._config(0)
        results = []
        threads = [th.Thread(target=lambda: results.append(wc.start(config))) for _ in range(3)]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            assert results == [True, True, True]
            assert len(_RecordingFastAPI.instances) == 1
        finally:
            wc.stop()


class TestWebEspRoutesReportAFailedStart:
    def test_enable_refused_with_the_reason_when_the_server_did_not_come_up(self, started_server, monkeypatch):
        _wcserver, app = started_server
        monkeypatch.setattr("core.app_controller.set_web_esp_enabled", lambda config, enabled: False)
        monkeypatch.setattr("core.app_controller.web_esp_last_error", lambda: "Port 8080 is already in use")
        handler = _routes_by_path(app)["/api/control/web_esp_enabled"]
        body_cls = inspect.signature(handler).parameters["body"].annotation
        assert handler(body_cls(enabled=True)) == {
            "ok": False, "running": False, "reason": "start_failed", "detail": "Port 8080 is already in use"}

    def test_enable_and_disable_still_answer_ok(self, started_server, monkeypatch):
        _wcserver, app = started_server
        monkeypatch.setattr("core.app_controller.set_web_esp_enabled", lambda config, enabled: bool(enabled))
        handler = _routes_by_path(app)["/api/control/web_esp_enabled"]
        body_cls = inspect.signature(handler).parameters["body"].annotation
        assert handler(body_cls(enabled=True)) == {"ok": True, "running": True}
        assert handler(body_cls(enabled=False)) == {"ok": True, "running": False}

    def test_restart_that_cannot_rebind_is_refused_with_the_reason(self, started_server, monkeypatch):
        _wcserver, app = started_server
        state = {"running": True}
        monkeypatch.setattr("core.esp_server.is_running", lambda: state["running"])

        def _restart(config):
            state["running"] = False                      # stop() worked, start() on the new port did not
            return False

        monkeypatch.setattr("core.app_controller.restart_web_esp_if_running", _restart)
        monkeypatch.setattr("core.app_controller.web_esp_last_error", lambda: "no free WebSocket port")
        handler = _routes_by_path(app)["/api/control/web_esp_restart"]
        assert handler() == {"ok": False, "running": False, "reason": "start_failed", "detail": "no free WebSocket port"}

    def test_restart_when_nothing_was_running_stays_ok(self, started_server, monkeypatch):
        _wcserver, app = started_server
        monkeypatch.setattr("core.esp_server.is_running", lambda: False)
        monkeypatch.setattr("core.app_controller.restart_web_esp_if_running", lambda config: False)
        handler = _routes_by_path(app)["/api/control/web_esp_restart"]
        assert handler() == {"ok": True, "running": False}


class TestFullConfigRoutes:
    """GET/POST /api/full_configs/* — the full-config-snapshot counterpart
    to /api/configs/* (see CLAUDE.md's Web Control API section and
    configs_page.py's two-_ManagerBox split). None of these paths collide
    with their /api/configs/* siblings, so plain _routes_by_path() is
    sufficient (unlike /api/preset_slots, which shares one path across
    GET/POST)."""

    def test_list_route_delegates_to_list_full_configs(self, started_server, monkeypatch):
        _wcserver, app = started_server
        monkeypatch.setattr("core.web_control_settings.list_full_configs", lambda: ["a", "b"])
        handler = _routes_by_path(app)["/api/full_configs"]
        assert handler() == {"presets": ["a", "b"]}

    def test_save_route_delegates_to_save_full_config(self, started_server, monkeypatch):
        _wcserver, app = started_server
        calls = []
        monkeypatch.setattr(
            "core.web_control_settings.save_full_config",
            lambda config, name: calls.append(name) or {"ok": True},
        )
        handler = _routes_by_path(app)["/api/full_configs/save"]
        body_cls = inspect.signature(handler).parameters["body"].annotation
        assert handler(body_cls(name="my_config")) == {"ok": True}
        assert calls == ["my_config"]

    def test_open_folder_route_delegates_to_open_full_configs_folder(self, started_server, monkeypatch):
        _wcserver, app = started_server
        monkeypatch.setattr("core.web_control_settings.open_full_configs_folder", lambda: True)
        handler = _routes_by_path(app)["/api/control/open_full_configs_folder"]
        assert handler() == {"ok": True}


class TestModelCatalogRoutes:
    """/api/model_catalog + the model download routes (core/model_catalog.py via app_controller).
    Every route is token-gated, takes a catalogue *file name* only, and delegates without logic."""

    ROUTES = [
        ("GET", "/api/model_catalog"),
        ("POST", "/api/control/model_catalog_refresh"),
        ("POST", "/api/control/model_download"),
        ("GET", "/api/model_download/status"),
        ("POST", "/api/control/model_download_cancel"),
    ]

    @pytest.mark.parametrize("method,path", ROUTES)
    def test_registered_and_token_gated(self, started_server, method, path):
        _wcserver, app = started_server
        _route_by_method_and_path(app, method, path)
        # the same auth dependency that already gates /api/status (a one-element list, i.e. the token check)
        assert app.route_deps[(method, path)] == app.route_deps[("GET", "/api/status")]
        assert len(app.route_deps[(method, path)]) == 1

    def test_catalog_route_never_refreshes_unless_asked(self, started_server, monkeypatch):
        _wcserver, app = started_server
        seen = []
        monkeypatch.setattr("core.app_controller.get_model_catalog",
                            lambda auto_refresh=False: seen.append(auto_refresh) or {"entries": []})
        handler = _route_by_method_and_path(app, "GET", "/api/model_catalog")
        assert handler() == {"entries": []}
        assert handler(refresh=1) == {"entries": []}
        assert seen == [False, True]

    def test_refresh_route_delegates(self, started_server, monkeypatch):
        _wcserver, app = started_server
        monkeypatch.setattr("core.app_controller.refresh_model_catalog", lambda: {"ok": True, "started": True})
        assert _route_by_method_and_path(app, "POST", "/api/control/model_catalog_refresh")() == {
            "ok": True, "started": True}

    def test_download_route_passes_only_the_file_name(self, started_server, monkeypatch):
        _wcserver, app = started_server
        calls = []
        monkeypatch.setattr("core.app_controller.start_model_download",
                            lambda name: calls.append(name) or {"ok": True})
        handler = _route_by_method_and_path(app, "POST", "/api/control/model_download")
        body_cls = inspect.signature(handler).parameters["body"].annotation
        assert body_cls.__annotations__ == {"file": str}      # a name only: no url / path field to abuse
        assert handler(body_cls(file="Apex_16k.onnx")) == {"ok": True}
        assert calls == ["Apex_16k.onnx"]

    def test_status_and_cancel_routes_delegate(self, started_server, monkeypatch):
        _wcserver, app = started_server
        monkeypatch.setattr("core.app_controller.get_model_download_status", lambda: {"running": False})
        monkeypatch.setattr("core.app_controller.cancel_model_download", lambda: {"ok": False})
        assert _route_by_method_and_path(app, "GET", "/api/model_download/status")() == {"running": False}
        assert _route_by_method_and_path(app, "POST", "/api/control/model_download_cancel")() == {"ok": False}


class TestBuildStatus:
    """_build_status() is a plain module-level function — no FastAPI/
    pydantic involved at all — so it's directly testable without any of
    the fake-stack machinery above."""

    def _config(self, **kwargs):
        return types.SimpleNamespace(**kwargs)

    def test_selected_backend_tracks_config_field_not_current_provider(self):
        """Regression test: the Model panel's Backend <select> must sync
        from config.inference_backend (what model_page.py's own
        _loadFromConfig() uses), not from the live ONNX EP string exposed
        via the "inference_backend" field below — that string (e.g.
        "TensorrtExecutionProvider") never matches any of the select's
        four option values and was leaving the dropdown stuck on "Auto"
        even while TensorRT was genuinely active.
        """
        import core.web_control_server as wcserver

        config = self._config(
            inference_backend="tensorrt",
            current_provider="TensorrtExecutionProvider",
        )
        status = wcserver._build_status(config)
        assert status["selected_backend"] == "tensorrt"
        # The plain-text status readout is untouched — it still prefers
        # the live provider string, which is correct for *that* field.
        assert status["inference_backend"] == "TensorrtExecutionProvider"

    def _makcu_modules(self, monkeypatch, connected, summary="Forwarding - virtual COM7 @ 4,000,000 baud"):
        import sys
        utils = types.ModuleType("win_utils")
        utils.is_makcu_connected = lambda: connected
        mouse = types.ModuleType("win_utils.makcu_mouse")
        mouse.makcu_connection_info = lambda: {"summary": summary}
        monkeypatch.setitem(sys.modules, "win_utils", utils)
        monkeypatch.setitem(sys.modules, "win_utils.makcu_mouse", mouse)
        return mouse

    def test_makcu_link_is_the_connection_summary_while_connected(self, monkeypatch):
        import core.web_control_server as wcserver
        self._makcu_modules(monkeypatch, connected=True)
        status = wcserver._build_status(self._config())
        assert status["makcu_connected"] is True
        assert status["makcu_link"] == "Forwarding - virtual COM7 @ 4,000,000 baud"

    def test_makcu_link_is_empty_while_disconnected(self, monkeypatch):
        import core.web_control_server as wcserver
        self._makcu_modules(monkeypatch, connected=False)
        status = wcserver._build_status(self._config())
        assert status["makcu_connected"] is False and status["makcu_link"] == ""

    def test_an_unreadable_link_never_breaks_the_status(self, monkeypatch):
        import core.web_control_server as wcserver
        mouse = self._makcu_modules(monkeypatch, connected=True)

        def boom():
            raise RuntimeError("link is gone")
        mouse.makcu_connection_info = boom
        status = wcserver._build_status(self._config())
        assert status["makcu_connected"] is True and status["makcu_link"] == ""

    def test_selected_backend_defaults_to_auto(self):
        import core.web_control_server as wcserver

        status = wcserver._build_status(self._config())
        assert status["selected_backend"] == "auto"

    def test_selected_backend_unaffected_by_missing_current_provider(self):
        import core.web_control_server as wcserver

        config = self._config(inference_backend="cpu")
        status = wcserver._build_status(config)
        assert status["selected_backend"] == "cpu"
        assert status["inference_backend"] == "cpu"

    def test_makcu_com_port_no_longer_in_response(self):
        """The sidebar's standalone MAKCU Port stat was removed (dropped in
        favor of the Keys & HW tab's own COM Port field, which already
        shows this) — makcu_com_port is now dead weight in the response,
        confirmed gone rather than just unused."""
        import core.web_control_server as wcserver

        config = self._config(makcu_com_port="COM5")
        status = wcserver._build_status(config)
        assert "makcu_com_port" not in status
        # makcu_connected stays — the Keys & HW tab's MAKCU toggle still
        # syncs from it (see app.js's applyStatus()).
        assert "makcu_connected" in status

    def test_stream_fps_fields_reflect_config(self):
        """screenshot_method/source_fps/udp_recv_fps/udp_dropped_fps —
        added so the web client can show a "Stream FPS" stat for
        uvc/ndi/udp, mirroring status_panel.py's own source_fps_row."""
        import core.web_control_server as wcserver

        config = self._config(
            screenshot_method="udp",
            source_nominal_fps=30.0,
            udp_recv_fps=59.6,
            udp_dropped_fps=2.3,
        )
        status = wcserver._build_status(config)
        assert status["screenshot_method"] == "udp"
        assert status["source_fps"] == 30.0
        assert status["udp_recv_fps"] == 59.6
        assert status["udp_dropped_fps"] == 2.3

    def test_stream_fps_fields_default_when_missing(self):
        import core.web_control_server as wcserver

        status = wcserver._build_status(self._config())
        assert status["screenshot_method"] == "mss"
        assert status["source_fps"] == 0.0
        assert status["udp_recv_fps"] == 0.0
        assert status["udp_dropped_fps"] == 0.0

    def test_active_preset_and_config_names(self):
        import core.web_control_server as wcserver

        status = wcserver._build_status(
            self._config(active_preset_name="Legit", active_config_name=None)
        )
        assert status["active_preset_name"] == "Legit"
        assert status["active_config_name"] == ""


class TestTokenComparison:
    """_tokens_match() backs both the X-Axiom-Token header check and the
    preview_stream ?preview_token= check."""

    def test_matching_token(self):
        from core.web_control_server import _tokens_match
        assert _tokens_match("s3cret-token_AZ09", "s3cret-token_AZ09") is True

    def test_wrong_or_partial_token(self):
        from core.web_control_server import _tokens_match
        assert _tokens_match("s3cret", "s3cret-token") is False
        assert _tokens_match("s3cret-token-extra", "s3cret-token") is False
        assert _tokens_match("S3CRET-TOKEN", "s3cret-token") is False

    def test_empty_expected_token_never_matches(self):
        """An unconfigured server must stay closed, even to an empty header."""
        from core.web_control_server import _tokens_match
        assert _tokens_match("", "") is False
        assert _tokens_match("anything", "") is False

    def test_missing_supplied_token(self):
        from core.web_control_server import _tokens_match
        assert _tokens_match("", "real") is False
        assert _tokens_match(None, "real") is False

    def test_non_ascii_does_not_raise(self):
        from core.web_control_server import _tokens_match
        assert _tokens_match("tökén", "token") is False
        assert _tokens_match("tökén", "tökén") is True

    def test_uses_constant_time_primitive(self):
        import inspect
        from core import web_control_server
        src = inspect.getsource(web_control_server._tokens_match)
        assert "hmac.compare_digest" in src


class TestSpeedtestRoutes:
    """/api/speedtest/* are registered, token-gated and annotated with real classes."""

    PATHS = [("GET", "/api/speedtest/ping"), ("GET", "/api/speedtest/download"), ("POST", "/api/speedtest/upload")]

    def test_routes_registered_with_expected_methods(self, started_server):
        _, app = started_server
        have = {(m, p) for (m, p, _) in app.routes}
        for entry in self.PATHS:
            assert entry in have, entry

    def test_upload_takes_a_real_request_class_not_a_string(self, started_server):
        _, app = started_server
        func = _routes_by_path(app)["/api/speedtest/upload"]
        ann = inspect.signature(func).parameters["request"].annotation
        assert isinstance(ann, type), "annotation must be a class (see the module docstring)"
        assert inspect.iscoroutinefunction(func)

    def test_download_size_is_a_plain_int_query_param(self, started_server):
        _, app = started_server
        func = _routes_by_path(app)["/api/speedtest/download"]
        param = inspect.signature(func).parameters["mb"]
        assert param.annotation is int

    def test_download_streams_exactly_the_clamped_size(self, started_server):
        _, app = started_server
        func = _routes_by_path(app)["/api/speedtest/download"]
        for asked, mib in ((2, 2), (0, 1), (9999, 64)):
            resp = func(mb=asked)
            assert sum(len(c) for c in resp.content) == mib * 1024 * 1024

    def test_upload_counts_bytes_and_enforces_the_cap(self, started_server):
        import asyncio
        from core import speedtest as st
        wcserver, app = started_server
        func = _routes_by_path(app)["/api/speedtest/upload"]

        class _Req:
            def __init__(self, sizes):
                self.sizes = sizes

            async def stream(self):
                for n in self.sizes:
                    yield b"x" * n

        out = asyncio.run(func(_Req([1000, 2000, 3])))
        assert out["bytes"] == 3003 and out["server_ms"] >= 0
        with pytest.raises(Exception) as exc:
            asyncio.run(func(_Req([st.UPLOAD_CAP_BYTES, 1])))
        assert getattr(exc.value, "status_code", None) == 413

    def test_ping_returns_a_monotonic_timestamp(self, started_server):
        _, app = started_server
        func = _routes_by_path(app)["/api/speedtest/ping"]
        a = asyncio.run(func())["t"]
        time.sleep(0.01)
        assert asyncio.run(func())["t"] >= a


class TestLatencyProbeIsCheap:
    """The ping must not hop through the anyio threadpool (two GIL hand-offs against the AI loop
    inflated a LAN ping to ~47 ms): coroutine handler + coroutine auth dependency."""

    def test_speedtest_ping_is_a_coroutine_with_proc_ms(self, started_server):
        import asyncio
        _wcserver, app = started_server
        handler = _route_by_method_and_path(app, "GET", "/api/speedtest/ping")
        assert inspect.iscoroutinefunction(handler)
        body = asyncio.run(handler())
        assert isinstance(body["t"], int) and body["proc_ms"] >= 0.0

    def test_unauthenticated_ping_is_a_coroutine(self, started_server):
        _wcserver, app = started_server
        assert inspect.iscoroutinefunction(_route_by_method_and_path(app, "GET", "/api/ping"))

    def test_ping_auth_dependency_is_async_and_checks_the_token(self, started_server):
        import asyncio
        _wcserver, app = started_server
        (dep,) = app.route_deps[("GET", "/api/speedtest/ping")]
        assert inspect.iscoroutinefunction(dep)
        asyncio.run(dep(_Req("192.168.1.9"), "test-token"))            # ok: no exception
        for bad in ("", "nope"):
            with pytest.raises(Exception) as exc:
                asyncio.run(dep(_Req("192.168.1.9"), bad))
            assert getattr(exc.value, "status_code", None) == 401

    def test_other_routes_keep_the_sync_dependency(self, started_server):
        _wcserver, app = started_server
        (dep,) = app.route_deps[("GET", "/api/status")]
        assert not inspect.iscoroutinefunction(dep)

    def test_timer_resolution_is_balanced(self, monkeypatch):
        import core.web_control_server as wcserver
        import core.esp_server as esp
        calls = []
        monkeypatch.setattr(esp, "_timer_resolution", lambda e: calls.append(e))
        wcserver._timer_held = False
        wcserver._set_timer_resolution(True)
        wcserver._set_timer_resolution(True)      # idempotent: no second Begin
        wcserver._set_timer_resolution(False)
        wcserver._set_timer_resolution(False)     # no stray End
        assert calls == [True, False]


class TestUdpStatsInStatus:
    def _cfg(self, **kw):
        base = dict(screenshot_method="udp", udp_stats={"active": True, "jitter_ms": 1.0}, udp_stats_t=None)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_fresh_stats_are_reported_only_for_udp(self):
        import core.web_control_server as wcserver
        cfg = self._cfg(udp_stats_t=time.perf_counter())
        assert wcserver._build_status(cfg)["udp_stats"]["jitter_ms"] == 1.0
        cfg.screenshot_method = "mss"
        assert "udp_stats" not in wcserver._build_status(cfg)

    def test_stale_stats_read_as_inactive(self):
        import core.web_control_server as wcserver
        cfg = self._cfg(udp_stats_t=time.perf_counter() - 10.0)
        assert wcserver._build_status(cfg)["udp_stats"] == {"active": False}


class TestAuthDamping:
    """Wrong tokens from one address are answered 429 after a while; others (and loopback) are unaffected."""

    def _dep(self, app):
        (dep,) = app.route_deps[("GET", "/api/status")]
        return dep

    def test_thirty_wrong_tokens_in_a_minute_block_that_client(self, started_server):
        _wcserver, app = started_server
        dep = self._dep(app)
        for _ in range(30):
            with pytest.raises(Exception) as exc:
                dep(_Req("10.0.0.9"), "wrong")
            assert exc.value.status_code == 401
        with pytest.raises(Exception) as blocked:
            dep(_Req("10.0.0.9"), "test-token")                 # even the right token waits: that is the point
        assert blocked.value.status_code == 429 and int(blocked.value.headers["Retry-After"]) >= 1
        dep(_Req("10.0.0.10"), "test-token")                    # another client is fine

    def test_a_correct_token_clears_the_count(self, started_server):
        _wcserver, app = started_server
        dep = self._dep(app)
        for _ in range(20):
            with pytest.raises(Exception):
                dep(_Req("10.0.0.9"), "wrong")
        dep(_Req("10.0.0.9"), "test-token")
        for _ in range(20):
            with pytest.raises(Exception) as exc:
                dep(_Req("10.0.0.9"), "wrong")
            assert exc.value.status_code == 401                 # not 429: the count started over

    def test_loopback_is_never_blocked(self, started_server):
        _wcserver, app = started_server
        dep = self._dep(app)
        for _ in range(100):
            with pytest.raises(Exception) as exc:
                dep(_Req("127.0.0.1"), "wrong")
            assert exc.value.status_code == 401


class TestPreviewTicket:
    def test_a_ticket_opens_the_stream_once_and_the_token_does_not(self, started_server):
        _wcserver, app = started_server
        issue = _route_by_method_and_path(app, "POST", "/api/preview_ticket")
        (token_dep,) = app.route_deps[("POST", "/api/preview_ticket")]
        token_dep(_Req(), "test-token")                         # issuing needs the real token
        with pytest.raises(Exception) as exc:
            token_dep(_Req(), "")
        assert exc.value.status_code == 401
        result = issue()
        assert result["ok"] is True and result["expires_in"] == 30 and len(result["ticket"]) >= 20

        (stream_dep,) = app.route_deps[("GET", "/api/preview_stream")]
        stream_dep(_Req(), result["ticket"])                    # works once
        with pytest.raises(Exception) as again:
            stream_dep(_Req(), result["ticket"])
        assert again.value.status_code == 401
        with pytest.raises(Exception) as raw:
            stream_dep(_Req(), "test-token")                    # the access token itself is no longer accepted
        assert raw.value.status_code == 401

    def test_bad_tickets_count_towards_the_throttle(self, started_server):
        _wcserver, app = started_server
        (stream_dep,) = app.route_deps[("GET", "/api/preview_stream")]
        for _ in range(30):
            with pytest.raises(Exception):
                stream_dep(_Req("10.0.0.5"), "guess")
        with pytest.raises(Exception) as blocked:
            stream_dep(_Req("10.0.0.5"), "guess")
        assert blocked.value.status_code == 429


def test_a_generated_token_is_never_written_to_the_log(monkeypatch, caplog):
    import importlib
    import logging
    _install_fake_fastapi_stack(monkeypatch)
    import core.web_control_server as wcserver
    importlib.reload(wcserver)
    config = types.SimpleNamespace(web_control_token="", web_control_port=0, model_path="", inference_backend="auto")
    with caplog.at_level(logging.DEBUG):
        assert wcserver.start(config) is True
    try:
        assert config.web_control_token and len(config.web_control_token) >= 20
        assert all(config.web_control_token not in record.getMessage() for record in caplog.records)
    finally:
        wcserver.stop()


class TestConfigRevInStatus:
    """/api/status tells the page when a saved setting changed, so it re-reads the visible tab at once."""

    def _cfg(self):
        return types.SimpleNamespace(fov_size=300, to_dict=lambda: {"aim": {"fov_size": 300}})

    def test_status_carries_a_revision_that_moves_with_the_settings(self, monkeypatch):
        import core.web_control_server as wcserver
        from core.config_rev import RevisionTracker
        clock = [0.0]
        cfg = types.SimpleNamespace(box=1)
        cfg.to_dict = lambda: {"box": cfg.box}
        monkeypatch.setattr(wcserver, "_CONFIG_REV", RevisionTracker(clock=lambda: clock[0]))
        first = wcserver._build_status(cfg)["config_rev"]
        clock[0] += 1
        assert wcserver._build_status(cfg)["config_rev"] == first
        cfg.box = 2
        clock[0] += 1
        assert wcserver._build_status(cfg)["config_rev"] == first + 1

    def test_a_config_that_cannot_be_fingerprinted_never_breaks_the_status(self):
        import core.web_control_server as wcserver
        cfg = types.SimpleNamespace()                       # no to_dict()
        status = wcserver._build_status(cfg)
        assert isinstance(status["config_rev"], int)

    def test_the_idle_reason_is_in_the_status_and_the_page_shows_it(self):
        import core.web_control_server as wcserver
        status = wcserver._build_status(types.SimpleNamespace(Running=False, ai_idle_reason="AI off: no model selected"))
        assert status["ai_idle_reason"] == "AI off: no model selected"
        js = (pathlib.Path(__file__).resolve().parents[1] / "src/web_control_client/app.js").read_text(encoding="utf-8")
        assert "s.ai_idle_reason" in js and "config_rev" in js
