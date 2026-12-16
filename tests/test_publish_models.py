"""tools/publish_models.py against a fake ``gh``: no network, but it behaves the way the real one matters here
(an empty repository cannot get a release, a failed upload can leave a partial asset, an existing asset needs
--clobber)."""

import hashlib
import importlib.util
import json
import os
import pathlib
from types import SimpleNamespace

import pytest

from core import model_catalog as mc

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "publish_models.py"
REPO, TAG = "Someone/axiom-models", "models"


@pytest.fixture(scope="module")
def pm():
    spec = importlib.util.spec_from_file_location("publish_models", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeGh:
    """Stands in for ``subprocess.run`` of the gh CLI; keeps the remote state in plain attributes."""

    def __init__(self):
        self.installed = True
        self.authed = True
        self.push = True
        self.reachable = True
        self.repo_empty = False
        self.release = None                    # None or {"isDraft": bool}
        self.assets = {}                       # name -> {"size", "digest", "state"}
        self.with_digest = True
        self.fail_uploads = 0                  # the next N upload calls fail (leaving a partial asset)
        self.fail_always = False
        self.drop_after_upload = None          # an asset name that vanishes after the upload (verify test)
        self.shrink_after_upload = None        # an asset whose size is wrong on GitHub after the upload
        self.rot_after_upload = None           # an asset whose checksum is wrong on GitHub after the upload
        self.unfinished_after_upload = None    # an asset GitHub still reports as not fully uploaded
        self.auth_status_calls = 0
        self.calls = []                        # every command, as a list of args (without "gh")
        self.uploaded_order = []               # asset names in the order they were uploaded
        self.manifest_seen = None              # manifest.json content at upload time

    @staticmethod
    def _r(code=0, out="", err=""):
        return SimpleNamespace(returncode=code, stdout=out, stderr=err)

    def __call__(self, cmd, capture_output=True, text=True):
        if not self.installed:
            raise FileNotFoundError("gh")
        args = cmd[1:]
        self.calls.append(args)
        head = args[0]
        if head == "--version":
            return self._r(out="gh version test")
        if head == "auth":                     # the script must not depend on this command
            self.auth_status_calls += 1
            return self._r(1, err="The token in GH_TOKEN is invalid.")
        if head == "api":
            return self._api(args)
        if head == "release":
            return self._release(args)
        return self._r(1, err="unexpected command")

    def _api(self, args):
        if args[1] == f"repos/{REPO}":
            if not self.authed:
                return self._r(1, err="To get started with GitHub CLI, please run:  gh auth login")
            if not self.reachable:
                return self._r(1, err="HTTP 404 Not Found")
            return self._r(out="null\n" if self.push is None else "true\n" if self.push else "false\n")
        if args[1].startswith(f"repos/{REPO}/commits"):
            return self._r(1, err="Git Repository is empty. (HTTP 409)") if self.repo_empty else self._r(out="[{}]")
        if args[1] == "-X" or "contents/README.md" in " ".join(args):
            self.repo_empty = False
            return self._r(out="{}")
        return self._r(1, err="unexpected api call")

    def _release(self, args):
        sub = args[1]
        if sub == "view":
            has_json = "--json" in args
            fields = args[args.index("--json") + 1] if has_json else ""
            if self.release is None:
                return self._r(1, err="release not found")
            if not has_json:
                return self._r(out="title: Models")
            if fields == "assets":
                return self._r(out=json.dumps({"assets": [{"name": n, **a} for n, a in self.assets.items()]}))
            return self._r(out=json.dumps({"tagName": TAG, **self.release}))
        if sub == "create":
            if self.repo_empty:
                return self._r(1, err="Repository is empty (nothing to tag)")
            self.release = {"isDraft": False}
            return self._r(out="https://github.com/x/y/releases/tag/models")
        if sub == "upload":
            return self._upload(args)
        return self._r(1, err="unexpected release command")

    def _upload(self, args):
        clobber = "--clobber" in args
        paths = [a for a in args[3:] if not a.startswith("-") and a != REPO and os.path.exists(a)]
        if self.fail_always or self.fail_uploads > 0:
            if self.fail_uploads > 0:
                self.fail_uploads -= 1
            if paths:
                name = os.path.basename(paths[0])
                self.assets[name] = {"size": 1, "digest": "", "state": "starter"}      # a half-finished asset
            return self._r(1, err="connection reset")
        for path in paths:
            name = os.path.basename(path)
            if name in self.assets and not clobber:
                return self._r(1, err=f"asset under the same name already exists: {name}")
        for path in paths:
            name = os.path.basename(path)
            with open(path, "rb") as handle:
                data = handle.read()
            self.assets[name] = {"size": len(data), "state": "uploaded",
                                 "digest": "sha256:" + hashlib.sha256(data).hexdigest() if self.with_digest else ""}
            self.uploaded_order.append(name)
            if name == mc.MANIFEST_NAME:
                self.manifest_seen = data.decode("utf-8")
            if name == self.drop_after_upload:
                del self.assets[name]
            elif name == self.shrink_after_upload:
                self.assets[name]["size"] -= 1
            elif name == self.rot_after_upload:
                self.assets[name]["digest"] = sha(b"not the same bytes")
            elif name == self.unfinished_after_upload:
                self.assets[name]["state"] = "open"
        return self._r()

    # convenience for assertions
    def commands(self, *prefix):
        return [c for c in self.calls if tuple(c[:len(prefix)]) == prefix]

    def writes(self):
        return [c for c in self.calls if c[:2] in (["release", "create"], ["release", "upload"])
                or (c[0] == "api" and "-X" in c)]


@pytest.fixture
def models(tmp_path):
    (tmp_path / "Model").mkdir()
    (tmp_path / "Model_Hud").mkdir()
    (tmp_path / "Model" / "Apex_16k.onnx").write_bytes(b"apex" * 500)
    (tmp_path / "Model" / "Delta Force Hawk.onnx").write_bytes(b"delta" * 400)
    (tmp_path / "Model" / "Pubg_8n.onnx").write_bytes(b"pubg" * 300)
    (tmp_path / "Model" / "Pubg-640x640.onnx").write_bytes(b"pubg" * 300)           # identical content
    (tmp_path / "Model_Hud" / "best.onnx").write_bytes(b"hud" * 700)
    return tmp_path


def run(pm, models, gh, *extra, public_check=None):
    return pm.main(["--repo", REPO, "--tag", TAG, "--root", str(models), *extra],
                   runner=gh, public_check=public_check, sleep=lambda s: None)


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def public_listing(pm, models):
    entries, _ = pm.mmm.build_entries([str(models / "Model"), str(models / "Model_Hud")])
    return lambda: [SimpleNamespace(file=e["file"]) for e in entries]


EXPECTED_ASSETS = {"Apex_16k.onnx", "Delta.Force.Hawk.onnx", "Pubg_8n.onnx", "best.onnx"}


class TestFreshPublish:
    def test_empty_repo_gets_a_readme_then_release_then_assets_then_manifest_last(self, pm, models, capsys):
        gh = FakeGh()
        gh.repo_empty = True
        assert run(pm, models, gh, public_check=public_listing(pm, models)) == 0
        assert gh.repo_empty is False and gh.release == {"isDraft": False}
        assert set(gh.assets) == EXPECTED_ASSETS | {mc.MANIFEST_NAME}
        assert gh.uploaded_order[-1] == mc.MANIFEST_NAME and set(gh.uploaded_order[:-1]) == EXPECTED_ASSETS
        kinds = [c[:2] for c in gh.calls if c[:2] in (["api", "-X"], ["release", "create"], ["release", "upload"])]
        assert kinds[0] == ["api", "-X"] and kinds[1] == ["release", "create"]            # README before the release
        out = capsys.readouterr().out
        assert "identical to Pubg_8n.onnx" in out and "verified: 4 assets" in out

    def test_release_is_not_marked_latest(self, pm, models):
        gh = FakeGh()
        run(pm, models, gh)
        (create,) = gh.commands("release", "create")
        assert "--latest=false" in create and create[2] == TAG

    def test_the_uploaded_manifest_is_accepted_by_the_apps_own_parser(self, pm, models):
        gh = FakeGh()
        run(pm, models, gh)
        entries, warnings = mc.parse_manifest(json.loads(gh.manifest_seen))
        assert warnings == [] and {e.file for e in entries} == {
            "Apex_16k.onnx", "Delta Force Hawk.onnx", "Pubg_8n.onnx", "best.onnx"}
        by_file = {e.file: e for e in entries}
        assert by_file["Delta Force Hawk.onnx"].asset == "Delta.Force.Hawk.onnx"
        assert by_file["best.onnx"].kind == "hud"

    def test_every_uploaded_asset_matches_its_manifest_entry(self, pm, models):
        gh = FakeGh()
        run(pm, models, gh)
        for entry in json.loads(gh.manifest_seen)["models"]:
            assert gh.assets[entry["asset"]]["size"] == entry["size"]
            assert gh.assets[entry["asset"]]["digest"] == f"sha256:{entry['sha256']}"

    def test_the_manifest_is_never_uploaded_before_an_asset(self, pm, models):
        gh = FakeGh()
        run(pm, models, gh)
        assert gh.uploaded_order.index(mc.MANIFEST_NAME) == len(gh.uploaded_order) - 1


class TestResume:
    def _published(self, pm, models):
        gh = FakeGh()
        run(pm, models, gh)
        gh.calls.clear()
        gh.uploaded_order.clear()
        return gh

    def test_a_second_run_uploads_only_the_manifest(self, pm, models):
        gh = self._published(pm, models)
        assert run(pm, models, gh, public_check=public_listing(pm, models)) == 0
        assert gh.uploaded_order == [mc.MANIFEST_NAME]
        assert gh.commands("release", "create") == []

    def test_a_missing_asset_is_uploaded_without_clobber(self, pm, models):
        gh = self._published(pm, models)
        del gh.assets["Apex_16k.onnx"]
        assert run(pm, models, gh) == 0
        (upload,) = [c for c in gh.commands("release", "upload") if any("Apex_16k" in a for a in c)]
        assert "--clobber" not in upload
        assert gh.uploaded_order == ["Apex_16k.onnx", mc.MANIFEST_NAME]

    def test_a_wrong_size_asset_is_replaced_with_clobber(self, pm, models):
        gh = self._published(pm, models)
        gh.assets["best.onnx"]["size"] = 5
        assert run(pm, models, gh) == 0
        (upload,) = [c for c in gh.commands("release", "upload") if any("best.onnx" in a for a in c)]
        assert "--clobber" in upload and gh.assets["best.onnx"]["size"] == len(b"hud" * 700)

    def test_a_checksum_mismatch_is_replaced_even_when_the_size_matches(self, pm, models):
        gh = self._published(pm, models)
        gh.assets["Pubg_8n.onnx"]["digest"] = sha(b"something else entirely")
        assert run(pm, models, gh) == 0
        assert "Pubg_8n.onnx" in gh.uploaded_order
        assert gh.assets["Pubg_8n.onnx"]["digest"] == sha(b"pubg" * 300)

    def test_without_digests_the_size_alone_decides(self, pm, models):
        gh = self._published(pm, models)
        for asset in gh.assets.values():
            asset["digest"] = ""
        assert run(pm, models, gh) == 0
        assert gh.uploaded_order == [mc.MANIFEST_NAME]

    def test_an_unfinished_asset_from_an_earlier_run_is_replaced(self, pm, models):
        gh = self._published(pm, models)
        gh.assets["Apex_16k.onnx"] = {"size": len(b"apex" * 500), "digest": "", "state": "starter"}
        assert run(pm, models, gh) == 0
        assert gh.assets["Apex_16k.onnx"]["state"] == "uploaded"


class TestRetries:
    def test_a_failed_attempt_is_retried_with_clobber_and_then_succeeds(self, pm, models):
        gh = FakeGh()
        gh.fail_uploads = 1
        assert run(pm, models, gh) == 0
        uploads = gh.commands("release", "upload")
        assert "--clobber" not in uploads[0] and "--clobber" in uploads[1]
        assert set(gh.assets) == EXPECTED_ASSETS | {mc.MANIFEST_NAME}
        assert all(a["state"] == "uploaded" for a in gh.assets.values())

    def test_when_every_attempt_fails_the_manifest_is_not_uploaded(self, pm, models, capsys):
        gh = FakeGh()
        gh.fail_always = True
        assert run(pm, models, gh) == 1
        assert mc.MANIFEST_NAME not in gh.assets and gh.manifest_seen is None
        assert "upload failed after 3 attempts" in capsys.readouterr().err


class TestPreflight:
    def test_gh_not_installed(self, pm, models, capsys):
        gh = FakeGh()
        gh.installed = False
        assert run(pm, models, gh) == 1
        assert "winget install GitHub.cli" in capsys.readouterr().err

    def test_not_logged_in(self, pm, models, capsys):
        gh = FakeGh()
        gh.authed = False
        assert run(pm, models, gh) == 1
        assert "gh auth login" in capsys.readouterr().err and gh.writes() == []

    def test_access_that_works_is_enough_even_if_gh_auth_status_disagrees(self, pm, models):
        """The sandbox's GH_TOKEN is 'invalid' for `gh auth status` while `gh api` works through a proxy."""
        gh = FakeGh()
        assert run(pm, models, gh) == 0
        assert gh.auth_status_calls == 0

    def test_no_write_access(self, pm, models, capsys, monkeypatch):
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)     # this suite also runs inside GitHub Actions
        gh = FakeGh()
        gh.push = False
        assert run(pm, models, gh) == 1
        assert "no write access" in capsys.readouterr().err and gh.writes() == []

    def test_a_token_that_does_not_report_permissions_is_tried(self, pm, models):
        """A workflow's GITHUB_TOKEN may answer `null`; the real writes then decide."""
        gh = FakeGh()
        gh.push = None
        assert run(pm, models, gh) == 0
        assert gh.commands("release", "upload")

    def test_inside_github_actions_the_probe_does_not_decide(self, pm, models, monkeypatch):
        """GITHUB_TOKEN answers permissions.push=false although `contents: write` lets it upload."""
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        gh = FakeGh()
        gh.push = False
        assert run(pm, models, gh) == 0
        assert gh.commands("release", "upload")

    def test_repository_not_reachable(self, pm, models, capsys):
        gh = FakeGh()
        gh.reachable = False
        assert run(pm, models, gh) == 1
        assert "Cannot reach" in capsys.readouterr().err and gh.writes() == []

    def test_a_draft_release_is_refused(self, pm, models, capsys):
        gh = FakeGh()
        gh.release = {"isDraft": True}
        assert run(pm, models, gh) == 1
        assert "draft" in capsys.readouterr().err and gh.commands("release", "upload") == []

    def test_no_models_found(self, pm, tmp_path, capsys):
        (tmp_path / "Model").mkdir()
        (tmp_path / "Model_Hud").mkdir()
        gh = FakeGh()
        assert run(pm, tmp_path, gh) == 1
        assert "no models found" in capsys.readouterr().err and gh.calls == []


class TestDryRun:
    def test_changes_nothing_and_lists_the_plan(self, pm, models, capsys):
        gh = FakeGh()
        gh.repo_empty = True
        assert run(pm, models, gh, "--dry-run") == 0
        assert gh.writes() == [] and gh.repo_empty is True and gh.release is None
        out = capsys.readouterr().out
        assert "to upload: 4" in out and "dry run: nothing was changed" in out and "release exists: no" in out

    def test_works_without_a_usable_gh(self, pm, models, capsys):
        gh = FakeGh()
        gh.installed = False
        assert run(pm, models, gh, "--dry-run") == 0
        out = capsys.readouterr().out
        assert "could not check GitHub" in out and "to upload: 4" in out and "release exists: unknown" in out

    def test_shows_what_is_already_current(self, pm, models, capsys):
        gh = FakeGh()
        run(pm, models, gh)
        capsys.readouterr()
        gh.calls.clear()
        assert run(pm, models, gh, "--dry-run") == 0
        assert "to upload: 0   already current: 4" in capsys.readouterr().out and gh.writes() == []


class TestVerification:
    def test_an_asset_that_vanished_fails_verification_with_exit_2(self, pm, models, capsys):
        gh = FakeGh()
        gh.drop_after_upload = "best.onnx"
        assert run(pm, models, gh) == 2
        assert "best.onnx: missing from the release" in capsys.readouterr().err

    def test_a_wrong_size_on_github_fails_verification(self, pm, models, capsys):
        gh = FakeGh()
        gh.shrink_after_upload = "Apex_16k.onnx"
        assert run(pm, models, gh) == 2
        assert "Apex_16k.onnx: size" in capsys.readouterr().err

    def test_a_wrong_checksum_on_github_fails_verification(self, pm, models, capsys):
        gh = FakeGh()
        gh.rot_after_upload = "Pubg_8n.onnx"
        assert run(pm, models, gh) == 2
        assert "Pubg_8n.onnx: checksum differs" in capsys.readouterr().err

    def test_an_unfinished_upload_fails_verification(self, pm, models, capsys):
        gh = FakeGh()
        gh.unfinished_after_upload = "best.onnx"
        assert run(pm, models, gh) == 2
        assert "best.onnx: upload not finished" in capsys.readouterr().err

    def test_a_missing_manifest_fails_verification(self, pm, models, capsys):
        gh = FakeGh()
        gh.drop_after_upload = mc.MANIFEST_NAME
        assert run(pm, models, gh) == 2
        assert "manifest.json: missing" in capsys.readouterr().err

    def test_a_public_manifest_that_the_app_cannot_read_fails_with_exit_2(self, pm, models, capsys):
        def broken():
            raise mc.CatalogError("catalogue not available (HTTP 404)")
        assert run(pm, models, FakeGh(), public_check=broken) == 2
        assert "could not be read by the app's own parser" in capsys.readouterr().err

    def test_a_public_manifest_listing_other_files_fails(self, pm, models, capsys):
        assert run(pm, models, FakeGh(), public_check=lambda: [SimpleNamespace(file="other.onnx")]) == 2
        assert "different files" in capsys.readouterr().err

    def test_skip_public_check_says_so(self, pm, models, capsys):
        assert run(pm, models, FakeGh(), "--skip-public-check") == 0
        assert "public manifest not checked" in capsys.readouterr().out


class TestHelpers:
    def _entry(self, name, size, digest="a" * 64):
        return {"asset": name, "file": name, "size": size, "sha256": digest}

    def test_batches_respect_file_and_size_limits_and_keep_replace_uniform(self, pm):
        mb = 1024 * 1024
        items = [(self._entry(f"a{i}.onnx", 10 * mb), False) for i in range(9)]
        items += [(self._entry("big1.onnx", 150 * mb), False), (self._entry("big2.onnx", 150 * mb), False)]
        items += [(self._entry("r1.onnx", mb), True), (self._entry("r2.onnx", mb), True)]
        batches = pm.make_batches(items)
        assert all(len(b) <= pm.BATCH_MAX_FILES and sum(e["size"] for e, _ in b) <= pm.BATCH_MAX_BYTES
                   or len(b) == 1 for b in batches)
        assert all(len({replace for _, replace in b}) == 1 for b in batches)
        assert sorted(e["asset"] for b in batches for e, _ in b) == sorted(e["asset"] for e, _ in items)

    def test_a_single_file_bigger_than_the_batch_limit_still_gets_its_own_batch(self, pm):
        huge = (self._entry("huge.onnx", pm.BATCH_MAX_BYTES + 1), False)
        assert pm.make_batches([huge]) == [[huge]]

    def test_is_current(self, pm):
        entry = self._entry("a.onnx", 10)
        assert pm.is_current(entry, {"size": 10, "digest": "", "state": "uploaded"})
        assert pm.is_current(entry, {"size": 10, "digest": "sha256:" + "a" * 64, "state": "uploaded"})
        assert not pm.is_current(entry, {"size": 11, "digest": "", "state": "uploaded"})
        assert not pm.is_current(entry, {"size": 10, "digest": "sha256:" + "b" * 64, "state": "uploaded"})
        assert not pm.is_current(entry, {"size": 10, "digest": "", "state": "starter"})
        assert not pm.is_current(entry, None)

    def test_public_check_only_for_the_repository_the_app_is_hardcoded_to(self, pm):
        assert pm.default_public_check("Someone/else", mc.CATALOG_TAG) is None
        assert pm.default_public_check(mc.CATALOG_REPO, "other-tag") is None
        assert callable(pm.default_public_check(mc.CATALOG_REPO, mc.CATALOG_TAG))

    def test_the_staging_folder_is_removed_unless_asked_to_keep(self, pm, models, tmp_path):
        before = {p for p in pathlib.Path(__import__("tempfile").gettempdir()).glob("axiom_models_*")}
        run(pm, models, FakeGh())
        after = {p for p in pathlib.Path(__import__("tempfile").gettempdir()).glob("axiom_models_*")}
        assert after == before
        keep = tmp_path / "kept"
        run(pm, models, FakeGh(), "--stage", str(keep))
        assert (keep / mc.MANIFEST_NAME).exists() and (keep / "Delta.Force.Hawk.onnx").exists()
