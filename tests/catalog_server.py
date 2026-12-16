"""A tiny local HTTP server for model-catalogue tests.

Serves canned bodies and can misbehave on purpose: a wrong Content-Length, a body cut short, no length
at all, a slow stream (so a download can be cancelled mid-way), a redirect. Bound to 127.0.0.1 on a free
port; use it as a context manager, which also sets ``AXIOM_MODEL_CATALOG_URL`` for the duration.
"""

import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep test output quiet
        pass

    def do_GET(self):
        route = self.server.routes.get(self.path.split("?")[0])
        self.server.hits.append(self.path)
        if route is None:
            self._reply(404, b"not found")
            return
        if route.get("redirect"):
            self.send_response(302)
            self.send_header("Location", route["redirect"])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = route["body"]
        self.send_response(route.get("status", 200))
        declared = route.get("declared_length")
        if declared != -1:                       # -1 = send no Content-Length at all
            self.send_header("Content-Length", str(len(body) if declared is None else declared))
        self.send_header("Connection", "close")
        self.end_headers()
        send = body[: route["truncate_to"]] if route.get("truncate_to") is not None else body
        delay = route.get("delay", 0.0)
        try:
            for start in range(0, len(send), 64 * 1024):
                self.wfile.write(send[start:start + 64 * 1024])
                self.wfile.flush()
                if delay:
                    time.sleep(delay)
        except (BrokenPipeError, ConnectionResetError):
            pass                                  # the client gave up (cancel test)
        self.close_connection = True

    def _reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


class CatalogServer:
    def __init__(self):
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.routes = {}
        self._httpd.hits = []
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._saved_env = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    @property
    def hits(self):
        return self._httpd.hits

    def add(self, path, body=b"", **options):
        self._httpd.routes["/" + path.lstrip("/")] = {"body": body, **options}

    def add_model(self, file_name, data, asset=None, kind="model", **entry_overrides):
        """Serve ``data`` as an asset and return the matching manifest entry (a dict)."""
        asset = asset or file_name.replace(" ", ".")
        self.add(asset, data)
        entry = {"file": file_name, "asset": asset, "kind": kind, "size": len(data),
                 "sha256": hashlib.sha256(data).hexdigest(), "game": "Test", "input": "640", "precision": "FP16"}
        entry.update(entry_overrides)
        return entry

    def add_manifest(self, entries, **options):
        self.add("manifest.json", json.dumps({"schema": 1, "models": entries}).encode(), **options)

    def __enter__(self):
        self._thread.start()
        self._saved_env = os.environ.get("AXIOM_MODEL_CATALOG_URL")
        os.environ["AXIOM_MODEL_CATALOG_URL"] = self.url
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._saved_env is None:
            os.environ.pop("AXIOM_MODEL_CATALOG_URL", None)
        else:
            os.environ["AXIOM_MODEL_CATALOG_URL"] = self._saved_env
