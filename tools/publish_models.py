"""Publish the model catalogue to the models repository (GitHub release assets + manifest.json).

    python tools/publish_models.py                    # Model/ and Model_Hud/ -> Chr0mX/axiom-models, release "models"
    python tools/publish_models.py --dry-run          # show what would happen, change nothing
    python tools/publish_models.py --repo OWNER/REPO --tag models --folders Model Model_Hud

Needs the GitHub CLI (``gh``), logged in with write access to the repository (Windows: ``winget install
GitHub.cli``, then ``gh auth login``). What it does:

  1. builds the manifest and a staging folder of release-asset names (tools/make_model_manifest.py);
  2. checks ``gh``, the login and push access; creates a first commit (README.md) if the repository is empty,
     because a release needs a commit to tag;
  3. creates the release if it is missing;
  4. uploads only the assets that are missing or whose size/checksum differs, in small batches, retrying a failed
     batch. Safe to run again after an interruption: finished files are skipped;
  5. uploads manifest.json LAST, so the app never sees a manifest that lists files that are not there yet;
  6. verifies every asset (size, and the SHA-256 digest when GitHub reports one) and, for the default repository,
     that the app's own parser accepts the public manifest.

Exit status: 0 published and verified, 1 could not start (missing gh, not logged in, no access, ...),
2 uploaded but verification failed.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

import make_model_manifest as mmm  # noqa: E402
from core import model_catalog as mc  # noqa: E402

DEFAULT_FOLDERS = ("Model", "Model_Hud")
BATCH_MAX_FILES = 4
BATCH_MAX_BYTES = 200 * 1024 * 1024
UPLOAD_RETRIES = 2
RETRY_PAUSE_S = 3.0

README_TEXT = """# Axiom models

Detection models for [Axiom](https://github.com/Chr0mX/Axiom-AI-Aimbot), published as assets of the
`models` release together with `manifest.json`. Axiom's **Model Library** lists them and downloads the ones
you pick; there is nothing to clone here.

The manifest format and how to publish are described in Axiom's `docs/MODEL_CATALOG.md`.
A file name is never reused for different weights (Axiom's TensorRT cache is keyed by the name).
"""

RELEASE_NOTES = ("Axiom model catalogue. The assets and manifest.json are managed by "
                 "tools/publish_models.py in the Axiom repository; do not edit them by hand.")


class PublishError(RuntimeError):
    """Something that stops the publish, worded for the person running the script."""


class Gh:
    """Runs ``gh`` through an injectable runner, so tests never touch the network."""

    def __init__(self, repo: str, runner=subprocess.run, exe: str = "gh"):
        self.repo, self.runner, self.exe = repo, runner, exe

    def run(self, *args: str, check: bool = True):
        cmd = [self.exe, *args]
        try:
            proc = self.runner(cmd, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise PublishError("The GitHub CLI (gh) is not installed. Windows: winget install GitHub.cli "
                               "(then: gh auth login). Other systems: https://cli.github.com") from exc
        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            raise PublishError(f"`gh {' '.join(args[:3])} ...` failed: {detail[-1] if detail else 'no output'}")
        return proc

    def json(self, *args: str):
        out = (self.run(*args).stdout or "").strip()
        try:
            return json.loads(out) if out else None
        except ValueError as exc:
            raise PublishError(f"gh returned something that is not JSON for `{' '.join(args[:3])}`") from exc


# --------------------------------------------------------------------------------------
# repository and release
# --------------------------------------------------------------------------------------

_LOGIN_HINTS = ("auth login", "authentication", "bad credentials", "not logged", "http 401", "requires authentication")


def preflight(gh: Gh) -> None:
    """gh is installed and can write to the repository. The repository probe itself is the test: `gh auth status`
    is not used, because access can work (a token in the environment, a proxy) while that command disagrees."""
    gh.run("--version")
    probe = gh.run("api", f"repos/{gh.repo}", "--jq", ".permissions.push", check=False)
    if probe.returncode != 0:
        text = ((probe.stderr or "") + (probe.stdout or "")).strip()
        if any(hint in text.lower() for hint in _LOGIN_HINTS):
            raise PublishError("gh is not logged in (or its token is invalid). Run: gh auth login")
        raise PublishError(f"Cannot reach {gh.repo}: {text[:160]}")
    # Only an explicit "false" is a refusal, and not inside GitHub Actions: there the token is the workflow's
    # GITHUB_TOKEN, which acts as a bot with no role on the repository, so `permissions.push` reads false/null even
    # when the workflow's `contents: write` lets it upload. The first real write fails clearly if it cannot.
    if (probe.stdout or "").strip().lower() == "false" and os.environ.get("GITHUB_ACTIONS") != "true":
        raise PublishError(f"Your gh login has no write access to {gh.repo}")


def repo_is_empty(gh: Gh) -> bool:
    """A repository with no commit cannot get a release (there is nothing to tag)."""
    proc = gh.run("api", f"repos/{gh.repo}/commits?per_page=1", check=False)
    if proc.returncode == 0:
        return False
    text = ((proc.stderr or "") + (proc.stdout or "")).lower()
    if "empty" in text or "409" in text:
        return True
    raise PublishError(f"Could not read the commits of {gh.repo}: {text.strip()[:160]}")


def create_first_commit(gh: Gh) -> None:
    content = base64.b64encode(README_TEXT.encode("utf-8")).decode("ascii")
    gh.run("api", "-X", "PUT", f"repos/{gh.repo}/contents/README.md",
           "-f", "message=Add README", "-f", f"content={content}")


def ensure_release(gh: Gh, tag: str) -> bool:
    """Make sure a published release ``tag`` exists. Returns True when it was created now."""
    proc = gh.run("release", "view", tag, "-R", gh.repo, "--json", "tagName,isDraft", check=False)
    if proc.returncode == 0:
        try:
            info = json.loads(proc.stdout or "{}")
        except ValueError:
            info = {}
        if info.get("isDraft"):
            raise PublishError(f"Release '{tag}' is a draft. Publish it (or delete it) and run again: "
                               "assets of a draft are not downloadable.")
        return False
    gh.run("release", "create", tag, "-R", gh.repo, "--title", "Models", "--notes", RELEASE_NOTES, "--latest=false")
    return True


def release_exists(gh: Gh, tag: str) -> bool:
    return gh.run("release", "view", tag, "-R", gh.repo, check=False).returncode == 0


def remote_assets(gh: Gh, tag: str) -> dict:
    """{asset name: {size, digest, state}} of the release (empty when it does not exist yet)."""
    proc = gh.run("release", "view", tag, "-R", gh.repo, "--json", "assets", check=False)
    if proc.returncode != 0:
        return {}
    try:
        assets = (json.loads(proc.stdout or "{}") or {}).get("assets") or []
    except ValueError:
        return {}
    return {a.get("name"): {"size": a.get("size"), "digest": (a.get("digest") or "").lower(),
                            "state": a.get("state", "uploaded")} for a in assets if a.get("name")}


# --------------------------------------------------------------------------------------
# planning and uploading
# --------------------------------------------------------------------------------------

def is_current(entry: dict, remote: dict | None) -> bool:
    """True when the release already holds this exact asset."""
    if not remote or remote.get("state", "uploaded") != "uploaded" or remote.get("size") != entry["size"]:
        return False
    digest = remote.get("digest", "")
    return not digest or digest == f"sha256:{entry['sha256']}"


def plan_uploads(entries: list[dict], remote: dict) -> tuple[list[tuple[dict, bool]], list[dict]]:
    """([(entry, replace)], [entries already current]). ``replace`` = an asset of that name exists but differs."""
    todo, current = [], []
    for entry in entries:
        existing = remote.get(entry["asset"])
        if is_current(entry, existing):
            current.append(entry)
        else:
            todo.append((entry, existing is not None))
    return todo, current


def make_batches(items: list[tuple[dict, bool]]) -> list[list[tuple[dict, bool]]]:
    """Group uploads into small batches (a failed batch is cheap to retry); keep each batch's ``replace`` uniform."""
    batches: list[list[tuple[dict, bool]]] = []
    for replace in (False, True):
        group = [item for item in items if item[1] is replace]
        batch, size = [], 0
        for item in group:
            if batch and (len(batch) >= BATCH_MAX_FILES or size + item[0]["size"] > BATCH_MAX_BYTES):
                batches.append(batch)
                batch, size = [], 0
            batch.append(item)
            size += item[0]["size"]
        if batch:
            batches.append(batch)
    return batches


def upload_files(gh: Gh, tag: str, paths: list[str], clobber: bool, log=print, sleep=time.sleep) -> None:
    """One ``gh release upload``; a failed attempt is retried with --clobber (it may have left a partial asset)."""
    last: PublishError | None = None
    for attempt in range(UPLOAD_RETRIES + 1):
        try:
            gh.run("release", "upload", tag, *paths, "-R", gh.repo, *(["--clobber"] if clobber or attempt else []))
            return
        except PublishError as exc:
            last = exc
            log(f"  upload attempt {attempt + 1} failed: {exc}")
            if attempt < UPLOAD_RETRIES:
                sleep(RETRY_PAUSE_S * (attempt + 1))
    raise PublishError(f"upload failed after {UPLOAD_RETRIES + 1} attempts: {last}")


def verify(gh: Gh, tag: str, entries: list[dict], public_check=None) -> list[str]:
    """Problems found in the published release (empty list = all good)."""
    remote = remote_assets(gh, tag)
    problems = []
    for entry in entries:
        asset = remote.get(entry["asset"])
        if asset is None:
            problems.append(f"{entry['asset']}: missing from the release")
        elif asset.get("state", "uploaded") != "uploaded":
            problems.append(f"{entry['asset']}: upload not finished ({asset.get('state')})")
        elif asset.get("size") != entry["size"]:
            problems.append(f"{entry['asset']}: size {asset.get('size')} on GitHub, {entry['size']} expected")
        elif asset.get("digest") and asset["digest"] != f"sha256:{entry['sha256']}":
            problems.append(f"{entry['asset']}: checksum differs from the manifest")
    if mc.MANIFEST_NAME not in remote:
        problems.append(f"{mc.MANIFEST_NAME}: missing from the release")
    if public_check is not None:
        try:
            public_files = {e.file for e in public_check()}
            expected = {e["file"] for e in entries}
            if public_files != expected:
                problems.append("the public manifest lists different files than were uploaded "
                                f"({len(public_files)} listed, {len(expected)} expected)")
        except Exception as exc:  # the public URL is the real test; report whatever went wrong
            problems.append(f"the public manifest could not be read by the app's own parser: {exc}")
    return problems


def default_public_check(repo: str, tag: str):
    """A check against the real URL, only for the repository/tag the app itself is hardcoded to."""
    if repo != mc.CATALOG_REPO or tag != mc.CATALOG_TAG:
        return None

    def check():
        last = None
        for attempt in range(3):                     # a just-uploaded asset can take a moment to resolve
            try:
                return mc.fetch_manifest()[0]
            except mc.CatalogError as exc:
                last = exc
                time.sleep(2 * (attempt + 1))
        raise last
    return check


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def _size_text(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def main(argv: list[str] | None = None, runner=subprocess.run, public_check="auto", sleep=time.sleep) -> int:
    parser = argparse.ArgumentParser(description="Publish Axiom's model catalogue to GitHub release assets.")
    parser.add_argument("--repo", default=mc.CATALOG_REPO, help=f"OWNER/REPO (default {mc.CATALOG_REPO})")
    parser.add_argument("--tag", default=mc.CATALOG_TAG, help=f"release tag (default {mc.CATALOG_TAG})")
    parser.add_argument("--folders", nargs="+", default=list(DEFAULT_FOLDERS), help="folders with .onnx files")
    parser.add_argument("--root", default=os.path.join(_HERE, ".."), help="folder the --folders are relative to")
    parser.add_argument("--stage", metavar="DIR", help="keep the staged upload folder here (default: a temp folder)")
    parser.add_argument("--dry-run", action="store_true", help="show the plan; upload and create nothing")
    parser.add_argument("--skip-public-check", action="store_true", help="do not fetch the public manifest at the end")
    args = parser.parse_args(argv)

    folders = [f if os.path.isabs(f) else os.path.join(args.root, f) for f in args.folders]
    entries, warnings = mmm.build_entries(folders)
    for message in warnings:
        print(f"note: {message}")
    if not entries:
        print("error: no models found in " + ", ".join(folders), file=sys.stderr)
        return 1
    manifest = {"schema": mc.SCHEMA_VERSION, "models": [{k: v for k, v in e.items() if k != "_path"} for e in entries]}
    parsed, problems = mc.parse_manifest(manifest)
    if problems or len(parsed) != len(entries):
        print("error: the manifest does not pass the app's own validation: " + "; ".join(problems), file=sys.stderr)
        return 1
    total = sum(e["size"] for e in entries)
    print(f"{len(entries)} models, {_size_text(total)} -> {args.repo} release '{args.tag}'")

    gh = Gh(args.repo, runner)
    try:
        remote: dict = {}
        exists = None                                   # None = could not tell (dry run without a working gh)
        try:
            preflight(gh)
            remote = remote_assets(gh, args.tag)
            exists = release_exists(gh, args.tag)
        except PublishError as exc:
            if not args.dry_run:
                raise
            print(f"(dry run: could not check GitHub: {exc})")

        todo, current = plan_uploads(entries, remote)
        manifest_current = mc.MANIFEST_NAME in remote
        print(f"to upload: {len(todo)}   already current: {len(current)}   release exists: "
              f"{'unknown' if exists is None else 'yes' if exists else 'no'}")
        for entry, replace in todo:
            print(f"  {'replace' if replace else 'upload '}  {_size_text(entry['size']):>9s}  {entry['asset']}")
        if args.dry_run:
            print(f"  manifest  {mc.MANIFEST_NAME} ({'replace' if manifest_current else 'upload'}, last)")
            print("dry run: nothing was changed")
            return 0

        if repo_is_empty(gh):
            print(f"{args.repo} has no commits yet: adding a README so the release has something to tag")
            create_first_commit(gh)
        if ensure_release(gh, args.tag):
            print(f"created release '{args.tag}'")

        stage = args.stage or tempfile.mkdtemp(prefix="axiom_models_")
        os.makedirs(stage, exist_ok=True)
        try:
            paths = {}
            for entry in entries:
                dest = os.path.join(stage, entry["asset"])
                mmm.stage_file(entry["_path"], dest)
                paths[entry["asset"]] = dest
            manifest_path = os.path.join(stage, mc.MANIFEST_NAME)
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2)
                handle.write("\n")

            batches = make_batches(todo)
            for number, batch in enumerate(batches, 1):
                names = ", ".join(e["asset"] for e, _ in batch)
                print(f"[{number}/{len(batches)}] {_size_text(sum(e['size'] for e, _ in batch))}: {names}")
                upload_files(gh, args.tag, [paths[e["asset"]] for e, _ in batch], clobber=batch[0][1], sleep=sleep)
            print("uploading manifest.json (last)")
            upload_files(gh, args.tag, [manifest_path], clobber=True, sleep=sleep)
        finally:
            if not args.stage:
                shutil.rmtree(stage, ignore_errors=True)

        check = None if args.skip_public_check else (
            default_public_check(args.repo, args.tag) if public_check == "auto" else public_check)
        found = verify(gh, args.tag, entries, check)
    except PublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if found:
        print("VERIFY FAILED:", file=sys.stderr)
        for message in found:
            print(f"  - {message}", file=sys.stderr)
        return 2
    print(f"verified: {len(entries)} assets + {mc.MANIFEST_NAME} are on the release"
          + ("" if check else " (public manifest not checked)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
