"""core/model_catalog.py: manifest validation, URL allow-listing, local status, download and cache.

The download tests talk to a real local HTTP server (tests/catalog_server.py), so streaming, the
Content-Length check, hash verification, cancel and redirect handling are exercised for real.
"""

import hashlib
import os
import threading

import pytest

from catalog_server import CatalogServer
from core import model_catalog as mc

GOOD_SHA = "a" * 64


def _entry(**over):
    raw = {"file": "Apex_16k.onnx", "asset": "Apex_16k.onnx", "kind": "model", "size": 10, "sha256": GOOD_SHA}
    raw.update(over)
    return raw


@pytest.fixture(autouse=True)
def _clean_state():
    mc.reset_state()
    yield
    mc.reset_state()


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """Point Model/ and Model_Hud/ at temp folders so no test touches the real ones."""
    model, hud = tmp_path / "Model", tmp_path / "Model_Hud"
    monkeypatch.setattr(mc, "model_dir", lambda: str(model))
    monkeypatch.setattr(mc, "hud_model_dir", lambda: str(hud))
    return model, hud


def _to_entry(raw):
    entries, warnings = mc.parse_manifest({"schema": 1, "models": [raw]})
    assert not warnings, warnings
    return entries[0]


# --------------------------------------------------------------------------------------
# names and manifest
# --------------------------------------------------------------------------------------

class TestFileNames:
    @pytest.mark.parametrize("name", [
        "Apex_16k_640_Y26s.onnx", "Delta Force Hawk 640 300 epoch.onnx", "Valorant[PURPLE]_8s.onnx",
        "Apex_16.5k_ep100_Y26_640.ONNX",
    ])
    def test_accepts_real_model_names(self, name):
        assert mc.is_safe_file_name(name)

    @pytest.mark.parametrize("name", [
        "../evil.onnx", "..\\evil.onnx", "sub/evil.onnx", "C:\\evil.onnx", "C:evil.onnx", "a\x00b.onnx",
        "evil.exe", "evil.onnx.exe", "model", "", " lead.onnx", "trail.onnx ", ".hidden.onnx", "dot..",
        "CON.onnx", "nul.onnx", "COM1.onnx", "lpt9.onnx", "x" * 200 + ".onnx", "a|b.onnx", "a*b.onnx", None, 5,
    ])
    def test_rejects_unsafe_names(self, name):
        assert not mc.is_safe_file_name(name)


class TestParseManifest:
    def test_valid_entry_round_trips_and_lowercases_sha(self):
        entries, warnings = mc.parse_manifest({"schema": 1, "models": [
            _entry(sha256=GOOD_SHA.upper(), game="Apex", input=640, precision="FP16", classes=2,
                   min_app_version="6.4")]})
        assert warnings == []
        e = entries[0]
        assert (e.file, e.kind, e.size, e.sha256) == ("Apex_16k.onnx", "model", 10, GOOD_SHA)
        assert (e.game, e.input, e.precision, e.classes, e.min_app_version) == ("Apex", "640", "FP16", 2, "6.4")

    def test_default_asset_name_replaces_unsafe_characters(self):
        raw = _entry(file="Delta Force Hawk.onnx")
        del raw["asset"]
        assert _to_entry(raw).asset == "Delta.Force.Hawk.onnx"

    @pytest.mark.parametrize("bad", [
        _entry(file="../x.onnx"), _entry(file="x.dll"), _entry(sha256="zz"), _entry(sha256=GOOD_SHA[:-1]),
        _entry(size=0), _entry(size=-5), _entry(size=True), _entry(size="10"), _entry(size=3 << 30),
        _entry(kind="weights"), _entry(asset="../x"), _entry(asset="a b"), "not a dict", 7, None,
    ])
    def test_bad_entries_are_skipped_with_a_warning(self, bad):
        entries, warnings = mc.parse_manifest({"schema": 1, "models": [bad, _entry(file="ok.onnx")]})
        assert [e.file for e in entries] == ["ok.onnx"]
        assert len(warnings) == 1

    def test_duplicates_are_dropped_per_kind_case_insensitively(self):
        entries, warnings = mc.parse_manifest({"schema": 1, "models": [
            _entry(file="A.onnx"), _entry(file="a.ONNX"), _entry(file="A.onnx", kind="hud")]})
        assert [(e.kind, e.file) for e in entries] == [("model", "A.onnx"), ("hud", "A.onnx")]
        assert len(warnings) == 1

    @pytest.mark.parametrize("data", [[], "x", None, {"schema": 2, "models": []}, {"models": []},
                                      {"schema": 1}, {"schema": 1, "models": {}}])
    def test_unusable_manifest_raises(self, data):
        with pytest.raises(mc.CatalogError):
            mc.parse_manifest(data)

    def test_hostile_text_fields_are_truncated(self):
        e = _to_entry(_entry(description="d" * 5000, game="g" * 500))
        assert len(e.description) <= 300 and len(e.game) <= 60


# --------------------------------------------------------------------------------------
# urls
# --------------------------------------------------------------------------------------

class TestUrls:
    def test_default_source_is_the_models_repo(self, monkeypatch):
        monkeypatch.delenv(mc.ENV_BASE_URL, raising=False)
        assert mc.manifest_url() == "https://github.com/Chr0mX/axiom-models/releases/download/models/manifest.json"
        assert mc.asset_url(_to_entry(_entry(asset="A_b-1.onnx"))).endswith("/models/A_b-1.onnx")

    @pytest.mark.parametrize("url", [
        "https://github.com/x/y/releases/download/t/a.onnx",
        "https://objects.githubusercontent.com/abc?sig=1",
        "https://release-assets.githubusercontent.com/abc",
    ])
    def test_allows_github_hosts(self, url, monkeypatch):
        monkeypatch.delenv(mc.ENV_BASE_URL, raising=False)
        mc.check_url(url)

    @pytest.mark.parametrize("url", [
        "http://github.com/x", "https://evil.example/x", "https://github.com.evil.example/x",
        "https://user:pw@github.com/x", "ftp://github.com/x", "file:///etc/passwd", "https://127.0.0.1/x", "",
    ])
    def test_refuses_everything_else(self, url, monkeypatch):
        monkeypatch.delenv(mc.ENV_BASE_URL, raising=False)
        with pytest.raises(mc.CatalogError):
            mc.check_url(url)

    def test_override_is_ignored_unless_loopback(self, monkeypatch):
        monkeypatch.setenv(mc.ENV_BASE_URL, "https://evil.example/models")
        assert mc.base_url().startswith("https://github.com/")
        with pytest.raises(mc.CatalogError):
            mc.check_url("https://evil.example/models/manifest.json")

    def test_override_allows_loopback_only(self, monkeypatch):
        monkeypatch.setenv(mc.ENV_BASE_URL, "http://127.0.0.1:9/m/")
        assert mc.base_url() == "http://127.0.0.1:9/m"
        mc.check_url("http://127.0.0.1:9/m/manifest.json")
        with pytest.raises(mc.CatalogError):
            mc.check_url("http://evil.example/m/manifest.json")


# --------------------------------------------------------------------------------------
# local status
# --------------------------------------------------------------------------------------

class TestEntryStatus:
    def test_available_downloaded_differs(self, dirs):
        model, hud = dirs
        entry = _to_entry(_entry(size=5))
        assert mc.entry_status(entry) == mc.STATUS_AVAILABLE
        model.mkdir()
        (model / "Apex_16k.onnx").write_bytes(b"12345")
        assert mc.entry_status(entry) == mc.STATUS_DOWNLOADED
        (model / "Apex_16k.onnx").write_bytes(b"123")
        assert mc.entry_status(entry) == mc.STATUS_DIFFERS

    def test_hud_entries_use_the_hud_folder(self, dirs):
        model, hud = dirs
        hud.mkdir()
        (hud / "best.onnx").write_bytes(b"1234")
        assert mc.entry_status(_to_entry(_entry(file="best.onnx", kind="hud", size=4))) == mc.STATUS_DOWNLOADED
        assert mc.entry_status(_to_entry(_entry(file="best.onnx", kind="model", size=4))) == mc.STATUS_AVAILABLE

    def test_a_directory_with_that_name_is_not_a_download(self, dirs):
        model, _ = dirs
        (model / "Apex_16k.onnx").mkdir(parents=True)
        assert mc.entry_status(_to_entry(_entry())) == mc.STATUS_AVAILABLE

    @pytest.mark.parametrize("needs, app, ok", [("", "6.4", True), ("6.4", "6.4", True), ("6.5", "6.4", False),
                                               ("7", "6.4.9", False), ("6.4.1", "main-6.4.2", True)])
    def test_min_app_version(self, needs, app, ok):
        assert mc.is_compatible(_to_entry(_entry(min_app_version=needs)), app) is ok


# --------------------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------------------

def _no_leftovers(folder):
    return [n for n in os.listdir(folder) if n.endswith(".part")] == []


class TestDownload:
    def test_success_is_atomic_and_verified(self, dirs):
        model, _ = dirs
        data = os.urandom(700_000)
        with CatalogServer() as srv:
            entry = _to_entry(srv.add_model("Apex_16k.onnx", data))
            seen = []
            path = mc.download_entry(entry, progress=lambda done, total: seen.append((done, total)))
        assert path == str(model / "Apex_16k.onnx")
        assert (model / "Apex_16k.onnx").read_bytes() == data
        assert _no_leftovers(model)
        assert seen and seen[-1] == (len(data), len(data))

    def test_asset_name_with_spaces_is_url_quoted(self, dirs):
        model, _ = dirs
        data = b"x" * 1000
        with CatalogServer() as srv:
            raw = srv.add_model("Delta Force.onnx", data, asset="Delta.Force.onnx")
            mc.download_entry(_to_entry(raw))
        assert (model / "Delta Force.onnx").read_bytes() == data

    def test_hud_entry_lands_in_the_hud_folder(self, dirs):
        _, hud = dirs
        with CatalogServer() as srv:
            mc.download_entry(_to_entry(srv.add_model("best.onnx", b"h" * 500, kind="hud")))
        assert (hud / "best.onnx").exists()

    def test_checksum_mismatch_leaves_nothing_behind(self, dirs):
        model, _ = dirs
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", b"a" * 1000, sha256="b" * 64)
            with pytest.raises(mc.CatalogError, match="checksum"):
                mc.download_entry(_to_entry(raw))
        assert not (model / "Apex_16k.onnx").exists() and _no_leftovers(model)

    def test_body_cut_short_is_reported(self, dirs):
        model, _ = dirs
        data = b"a" * 5000
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", data)
            srv.add(raw["asset"], data, truncate_to=1000)
            with pytest.raises(mc.CatalogError, match="incomplete|failed"):
                mc.download_entry(_to_entry(raw))
        assert not (model / "Apex_16k.onnx").exists() and _no_leftovers(model)

    def test_server_sending_more_than_listed_is_refused(self, dirs):
        model, _ = dirs
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", b"a" * 1000)
            srv.add(raw["asset"], b"a" * 4000, declared_length=-1)     # no Content-Length, too much data
            with pytest.raises(mc.CatalogError, match="more data"):
                mc.download_entry(_to_entry(raw))
        assert not (model / "Apex_16k.onnx").exists() and _no_leftovers(model)

    def test_content_length_that_disagrees_is_refused_before_writing(self, dirs):
        model, _ = dirs
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", b"a" * 1000)
            srv.add(raw["asset"], b"a" * 1000, declared_length=999)
            with pytest.raises(mc.CatalogError):
                mc.download_entry(_to_entry(raw))
        assert not model.exists() or os.listdir(model) == []

    def test_http_error(self, dirs):
        model, _ = dirs
        with CatalogServer():
            raw = _entry(file="Missing.onnx", asset="Missing.onnx")            # no route -> 404
            with pytest.raises(mc.CatalogError, match="404"):
                mc.download_entry(_to_entry(raw))
        assert not model.exists() or os.listdir(model) == []

    def test_cancel_mid_download_removes_the_partial_file(self, dirs):
        model, _ = dirs
        data = os.urandom(2_000_000)
        cancel = threading.Event()
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", data)
            srv.add(raw["asset"], data, delay=0.01)
            with pytest.raises(mc.DownloadCancelled):
                mc.download_entry(_to_entry(raw), progress=lambda d, t: cancel.set(), cancel=cancel)
        assert not (model / "Apex_16k.onnx").exists() and _no_leftovers(model)

    def test_low_disk_space_is_refused_before_any_request(self, dirs, monkeypatch):
        class _Usage:
            free = 1000
        monkeypatch.setattr(mc.shutil, "disk_usage", lambda p: _Usage())
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", b"a" * 1000)
            with pytest.raises(mc.CatalogError, match="disk space"):
                mc.download_entry(_to_entry(raw))
            assert srv.hits == []

    def test_existing_identical_file_is_left_alone_without_a_request(self, dirs):
        model, _ = dirs
        model.mkdir()
        (model / "Apex_16k.onnx").write_bytes(b"1234567890")
        with CatalogServer() as srv:
            path = mc.download_entry(_to_entry(_entry(size=10)))
            assert srv.hits == []
        assert path.endswith("Apex_16k.onnx")

    def test_a_different_existing_file_is_never_overwritten(self, dirs):
        model, _ = dirs
        model.mkdir()
        (model / "Apex_16k.onnx").write_bytes(b"mine")
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", b"a" * 1000)
            with pytest.raises(mc.CatalogError, match="already exists"):
                mc.download_entry(_to_entry(raw))
            assert srv.hits == []
        assert (model / "Apex_16k.onnx").read_bytes() == b"mine"

    def test_redirect_to_a_foreign_host_is_refused(self, dirs):
        model, _ = dirs
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", b"a" * 1000)
            srv.add(raw["asset"], redirect="http://evil.example/steal.onnx")
            with pytest.raises(mc.CatalogError, match="refused"):
                mc.download_entry(_to_entry(raw))
        assert not model.exists() or os.listdir(model) == []

    def test_redirect_within_allowed_hosts_is_followed(self, dirs):
        model, _ = dirs
        data = b"z" * 3000
        with CatalogServer() as srv:
            raw = srv.add_model("Apex_16k.onnx", data)
            srv.add("cdn/blob", data)
            srv.add(raw["asset"], redirect=f"{srv.url}/cdn/blob")      # loopback, allowed by the override
            mc.download_entry(_to_entry(raw))
        assert (model / "Apex_16k.onnx").read_bytes() == data


# --------------------------------------------------------------------------------------
# fetch, cache, refresh
# --------------------------------------------------------------------------------------

class TestManifestFetch:
    def test_fetches_and_validates(self):
        with CatalogServer() as srv:
            srv.add_manifest([_entry(), _entry(file="../bad.onnx")])
            entries, warnings = mc.fetch_manifest()
        assert [e.file for e in entries] == ["Apex_16k.onnx"] and len(warnings) == 1

    @pytest.mark.parametrize("route, match", [
        ({"body": b"nope", "status": 500}, "HTTP 500"),
        ({"body": b"{not json"}, "valid JSON"),
        ({"body": b"[]"}, "not a JSON object"),
        ({"body": b"x" * (mc.MAX_MANIFEST_BYTES + 10)}, "too large"),
    ])
    def test_bad_responses_raise_readable_errors(self, route, match):
        with CatalogServer() as srv:
            srv.add("manifest.json", **route)
            with pytest.raises(mc.CatalogError, match=match):
                mc.fetch_manifest()

    def test_unreachable_server_raises(self):
        srv = CatalogServer()
        with srv:
            pass                                                         # started and stopped: port is closed
        os.environ["AXIOM_MODEL_CATALOG_URL"] = srv.url
        try:
            with pytest.raises(mc.CatalogError, match="could not reach"):
                mc.fetch_manifest(timeout=2)
        finally:
            os.environ.pop("AXIOM_MODEL_CATALOG_URL", None)


class TestRefreshAndCache:
    def test_refresh_fills_the_snapshot_and_writes_the_cache(self, dirs):
        model, _ = dirs
        model.mkdir()
        (model / "Have.onnx").write_bytes(b"1234")
        with CatalogServer() as srv:
            srv.add_manifest([_entry(file="Have.onnx", size=4), _entry(file="Need.onnx")])
            assert mc.catalog_is_stale() is True
            assert mc.refresh_catalog(blocking=True) is True
        snap = mc.catalog_snapshot()
        assert snap["error"] == "" and snap["loading"] is False and snap["fetched_at"] > 0
        assert {e["file"]: e["status"] for e in snap["entries"]} == {"Have.onnx": "downloaded", "Need.onnx": "available"}
        assert mc.catalog_is_stale() is False
        assert os.path.isfile(mc._cache_path())

    def test_offline_refresh_keeps_the_cached_list_and_reports_the_error(self, dirs):
        with CatalogServer() as srv:
            srv.add_manifest([_entry(file="Need.onnx")])
            mc.refresh_catalog(blocking=True)
            url = srv.url
        mc.reset_state()                                                 # a new session: only the cache is left
        os.environ["AXIOM_MODEL_CATALOG_URL"] = url                      # server is gone now
        try:
            mc.refresh_catalog(blocking=True)
        finally:
            os.environ.pop("AXIOM_MODEL_CATALOG_URL", None)
        snap = mc.catalog_snapshot()
        assert [e["file"] for e in snap["entries"]] == ["Need.onnx"]
        assert "could not reach" in snap["error"]

    def test_cache_is_revalidated_on_load(self):
        import json
        with open(mc._cache_path(), "w", encoding="utf-8") as f:
            json.dump({"schema": 1, "fetched_at": 5, "models": [_entry(file="../../evil.onnx"), _entry(file="ok.onnx")]}, f)
        entries, fetched_at, _ = mc.load_cache()
        assert [e.file for e in entries] == ["ok.onnx"] and fetched_at == 5.0

    def test_corrupt_cache_means_empty_not_a_crash(self):
        with open(mc._cache_path(), "w", encoding="utf-8") as f:
            f.write("{garbage")
        assert mc.load_cache() == ([], 0.0, "")

    def test_a_second_refresh_while_one_runs_is_refused(self):
        mc._catalog["loading"] = True
        assert mc.refresh_catalog(blocking=True) is False


def test_sha256_helper_matches_server_data():
    data = b"abc"
    assert hashlib.sha256(data).hexdigest() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
