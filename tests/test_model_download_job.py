"""The shared catalogue/download job as the UIs use it (app_controller wrappers over core.model_catalog):
refresh -> status -> start -> poll -> downloaded, plus cancel, failure and every refusal reason."""

import os
import time

import pytest

from catalog_server import CatalogServer
from core import app_controller as ac
from core import model_catalog as mc


@pytest.fixture(autouse=True)
def _clean_state(tmp_path, monkeypatch):
    mc.reset_state()
    monkeypatch.setattr(mc, "model_dir", lambda: str(tmp_path / "Model"))
    monkeypatch.setattr(mc, "hud_model_dir", lambda: str(tmp_path / "Model_Hud"))
    yield
    mc.cancel_download()
    deadline = time.time() + 5
    while mc.download_status()["running"] and time.time() < deadline:
        time.sleep(0.02)
    mc.reset_state()


def _wait(predicate, seconds=10.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _published(srv, **models):
    """Serve ``{file: bytes}`` plus a manifest for them; return the manifest entries."""
    entries = [srv.add_model(name, data) for name, data in models.items()]
    srv.add_manifest(entries)
    return entries


def _statuses():
    return {e["file"]: e["status"] for e in ac.get_model_catalog()["entries"]}


class TestLifecycle:
    def test_refresh_download_and_status_flip(self, tmp_path):
        data = os.urandom(400_000)
        with CatalogServer() as srv:
            _published(srv, **{"Apex_16k.onnx": data})
            assert ac.refresh_model_catalog() == {"ok": True, "started": True}
            assert _wait(lambda: ac.get_model_catalog()["entries"])
            assert _statuses() == {"Apex_16k.onnx": "available"}

            assert ac.start_model_download("Apex_16k.onnx") == {"ok": True}
            assert _wait(lambda: ac.get_model_download_status()["done"])
        status = ac.get_model_download_status()
        assert status["success"] is True and status["file"] == "Apex_16k.onnx" and status["run_id"] == 1
        assert (status["bytes"], status["total"]) == (len(data), len(data))
        assert (tmp_path / "Model" / "Apex_16k.onnx").read_bytes() == data
        assert _statuses() == {"Apex_16k.onnx": "downloaded"}

    def test_get_model_catalog_includes_the_download_state(self):
        snapshot = ac.get_model_catalog()
        assert {"entries", "error", "fetched_at", "loading", "download"} <= set(snapshot)
        assert snapshot["download"]["running"] is False

    def test_status_is_downloading_while_the_job_runs(self):
        data = os.urandom(1_500_000)
        with CatalogServer() as srv:
            entries = _published(srv, **{"Apex_16k.onnx": data})
            srv.add(entries[0]["asset"], data, delay=0.05)
            mc.refresh_catalog(blocking=True)
            assert ac.start_model_download("Apex_16k.onnx") == {"ok": True}
            assert _wait(lambda: _statuses().get("Apex_16k.onnx") == "downloading")
            assert ac.get_model_download_status()["running"] is True
            ac.cancel_model_download()
            assert _wait(lambda: ac.get_model_download_status()["done"])

    def test_a_hud_model_goes_to_the_hud_folder(self, tmp_path):
        with CatalogServer() as srv:
            srv.add_manifest([srv.add_model("best.onnx", b"h" * 2000, kind="hud")])
            mc.refresh_catalog(blocking=True)
            assert ac.start_model_download("best.onnx") == {"ok": True}
            assert _wait(lambda: ac.get_model_download_status()["done"])
        assert (tmp_path / "Model_Hud" / "best.onnx").exists()


class TestRefusals:
    def test_unknown_file_and_traversal_names_are_not_found(self):
        with CatalogServer() as srv:
            _published(srv, **{"Apex_16k.onnx": b"a" * 100})
            mc.refresh_catalog(blocking=True)
            for name in ("Nope.onnx", "../Apex_16k.onnx", "Model/Apex_16k.onnx", "", None):
                assert ac.start_model_download(name) == {"ok": False, "reason": "not_found"}, name
            assert ac.get_model_download_status()["running"] is False

    def test_already_downloaded(self, tmp_path):
        with CatalogServer() as srv:
            _published(srv, **{"Apex_16k.onnx": b"a" * 100})
            mc.refresh_catalog(blocking=True)
            (tmp_path / "Model").mkdir()
            (tmp_path / "Model" / "Apex_16k.onnx").write_bytes(b"a" * 100)
            assert ac.start_model_download("Apex_16k.onnx") == {"ok": False, "reason": "already_downloaded"}
            assert srv.hits == ["/manifest.json"]

    def test_a_file_with_the_same_name_but_other_size_is_a_name_conflict(self, tmp_path):
        with CatalogServer() as srv:
            _published(srv, **{"Apex_16k.onnx": b"a" * 100})
            mc.refresh_catalog(blocking=True)
            (tmp_path / "Model").mkdir()
            (tmp_path / "Model" / "Apex_16k.onnx").write_bytes(b"mine")
            assert _statuses() == {"Apex_16k.onnx": "differs"}
            assert ac.start_model_download("Apex_16k.onnx") == {"ok": False, "reason": "name_conflict"}
        assert (tmp_path / "Model" / "Apex_16k.onnx").read_bytes() == b"mine"

    def test_needs_newer_app(self):
        with CatalogServer() as srv:
            srv.add_manifest([srv.add_model("Future.onnx", b"a" * 100, min_app_version="99.0")])
            mc.refresh_catalog(blocking=True)
            assert [e["compatible"] for e in ac.get_model_catalog()["entries"]] == [False]
            assert ac.start_model_download("Future.onnx") == {"ok": False, "reason": "needs_newer_app"}

    def test_only_one_download_at_a_time(self):
        data = os.urandom(1_500_000)
        with CatalogServer() as srv:
            entries = _published(srv, **{"A.onnx": data, "B.onnx": data})
            for e in entries:
                srv.add(e["asset"], data, delay=0.05)
            mc.refresh_catalog(blocking=True)
            assert ac.start_model_download("A.onnx") == {"ok": True}
            assert ac.start_model_download("B.onnx") == {"ok": False, "reason": "already_running"}
            ac.cancel_model_download()
            assert _wait(lambda: ac.get_model_download_status()["done"])


class TestCancelAndFailure:
    def test_cancel_stops_the_job_cleans_up_and_allows_a_new_start(self, tmp_path):
        data = os.urandom(2_000_000)
        with CatalogServer() as srv:
            entries = _published(srv, **{"Apex_16k.onnx": data})
            srv.add(entries[0]["asset"], data, delay=0.05)
            mc.refresh_catalog(blocking=True)
            assert ac.start_model_download("Apex_16k.onnx") == {"ok": True}
            assert _wait(lambda: ac.get_model_download_status()["bytes"] > 0)
            assert ac.cancel_model_download() == {"ok": True}
            assert _wait(lambda: ac.get_model_download_status()["done"])
            status = ac.get_model_download_status()
            assert status["success"] is False and status["message"] == "cancelled"
            assert not (tmp_path / "Model" / "Apex_16k.onnx").exists()
            assert [n for n in os.listdir(tmp_path / "Model") if n.endswith(".part")] == []
            assert _statuses() == {"Apex_16k.onnx": "available"}

            srv.add(entries[0]["asset"], data)                         # fast this time
            assert ac.start_model_download("Apex_16k.onnx") == {"ok": True}
            assert _wait(lambda: ac.get_model_download_status()["done"])
        assert ac.get_model_download_status()["success"] is True
        assert ac.get_model_download_status()["run_id"] == 2

    def test_cancel_with_nothing_running(self):
        assert ac.cancel_model_download() == {"ok": False}

    def test_a_checksum_failure_is_reported_and_leaves_the_entry_available(self):
        with CatalogServer() as srv:
            srv.add_manifest([srv.add_model("Apex_16k.onnx", b"a" * 500, sha256="c" * 64)])
            mc.refresh_catalog(blocking=True)
            assert ac.start_model_download("Apex_16k.onnx") == {"ok": True}
            assert _wait(lambda: ac.get_model_download_status()["done"])
        status = ac.get_model_download_status()
        assert status["success"] is False and "checksum" in status["message"]
        assert _statuses() == {"Apex_16k.onnx": "available"}


class TestAutoRefresh:
    def test_page_open_refreshes_a_stale_catalogue_once(self):
        with CatalogServer() as srv:
            _published(srv, **{"Apex_16k.onnx": b"a" * 100})
            ac.get_model_catalog(auto_refresh=True)                     # nothing cached -> stale -> refresh
            assert _wait(lambda: srv.hits and not mc.catalog_snapshot()["loading"] and mc.catalog_snapshot()["entries"])
            before = len(srv.hits)
            ac.get_model_catalog(auto_refresh=True)                     # fresh now -> no request
            time.sleep(0.2)
            assert len(srv.hits) == before

    def test_a_failed_attempt_is_not_retried_by_page_opens_within_the_back_off(self):
        srv = CatalogServer()
        with srv:
            pass                                                        # port closed: every refresh fails
        os.environ["AXIOM_MODEL_CATALOG_URL"] = srv.url
        try:
            assert mc.should_auto_refresh() is True                     # nothing cached yet
            ac.get_model_catalog(auto_refresh=True)
            assert _wait(lambda: mc.catalog_snapshot()["error"])
            assert mc.catalog_snapshot()["loading"] is False
            assert mc.should_auto_refresh() is False                    # failed just now: wait
            mc._catalog["last_attempt"] -= mc.RETRY_AFTER_S + 1         # ...until the back-off has passed
            assert mc.should_auto_refresh() is True
        finally:
            os.environ.pop("AXIOM_MODEL_CATALOG_URL", None)

    def test_a_plain_read_never_touches_the_network(self):
        with CatalogServer() as srv:
            _published(srv, **{"Apex_16k.onnx": b"a" * 100})
            for _ in range(5):
                ac.get_model_catalog()
            time.sleep(0.2)
            assert srv.hits == []
