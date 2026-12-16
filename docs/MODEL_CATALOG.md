# Model catalogue

Axiom can list and download detection models from a separate repository, so they do not have to ship inside
every release. The Model page (and the Web Control Model tab) has a **Model Library** that shows each
catalogue model as **Downloaded** (the file is already in `Model/` or `Model_Hud/`) or with a **Download**
button.

Code: `src/core/model_catalog.py` (logic, no Qt), `src/core/app_controller.py` (`get_model_catalog()` and
friends), `src/gui/fluent_app/pages/model_page.py` (`_ModelLibraryCard`), `src/core/web_control_server.py`
(`/api/model_catalog`, `/api/control/model_download`, …). Tests: `tests/test_model_catalog.py`,
`tests/test_model_download_job.py`, `tests/test_make_model_manifest.py`.

## Where the models live

`https://github.com/Chr0mX/axiom-models`, as **assets of one rolling release tagged `models`**, next to a
`manifest.json`. The repository itself only needs a README. Do not commit the `.onnx` files to git (that just
moves the weight) and do not use Git LFS (it has bandwidth quotas and release downloads do not).

The app reads `https://github.com/Chr0mX/axiom-models/releases/download/models/manifest.json` and downloads
`…/releases/download/models/<asset>`. The owner, repository and tag are constants in `model_catalog.py`.

## Manifest (`schema` 1)

```json
{
  "schema": 1,
  "models": [
    {
      "file": "Apex_16k_640_Y26s.onnx",
      "asset": "Apex_16k_640_Y26s.onnx",
      "kind": "model",
      "size": 19187712,
      "sha256": "…64 hex characters…",
      "game": "Apex Legends",
      "input": "640",
      "precision": "FP16",
      "classes": 2,
      "description": "optional, shown as a tooltip",
      "min_app_version": "6.4"
    }
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `file` | yes | Local file name. A bare `*.onnx` name: no path, no `:`/`*`/`?`…, not a Windows device name (`CON`, `NUL`, …), at most 128 characters. |
| `asset` | no | Release asset name. Defaults to `file` with every character outside `A-Za-z0-9._-` replaced by `.`. GitHub rewrites spaces in asset names, so the tool writes it explicitly. |
| `kind` | no | `model` (default, goes to `Model/`) or `hud` (goes to `Model_Hud/`). |
| `size` | yes | Bytes, 1 to 2 GiB. A download whose length differs is rejected. |
| `sha256` | yes | Lower-case hex. The download is rejected unless it matches. |
| `game`, `input`, `precision`, `classes`, `description` | no | Shown in the library row. |
| `min_app_version` | no | The entry shows "Needs Axiom X" instead of a button on older versions. |

An entry that does not validate is skipped with a log line; it never breaks the rest of the list.

## Publishing

One command, from the Axiom folder on a machine that has the models (Windows: `winget install GitHub.cli`, then
`gh auth login` once, with an account that can write to the models repository):

```
python tools/publish_models.py --dry-run     # show the plan, change nothing
python tools/publish_models.py               # publish
```

It builds the manifest, creates a first commit (a README) if the repository is still empty (a release needs a
commit to tag), creates the `models` release if it is missing, uploads only the assets that are missing or
differ (so it is safe to run again after an interruption), uploads `manifest.json` **last** (the app never sees
a manifest that lists files that are not there yet), and then checks every asset's size and SHA-256 and that the
app's own parser accepts the public manifest. Exit status 0 = published and verified, 1 = could not start,
2 = uploaded but verification failed. Files with identical content under two names are listed once (the shortest
name wins).

**Without the GitHub CLI:** run `python tools/make_model_manifest.py Model Model_Hud --stage release_assets`,
create a release tagged `models` on the repository's page (Releases, Draft a new release), drag the contents of
`release_assets/` and `manifest.json` into it (about 44 files, well under GitHub's limit of 1000 per release),
and publish it. A draft release is not downloadable, so it must be published.

`make_model_manifest.py` reads input size, precision and class count with the `onnx` package when it is installed, guesses the
game from the file name, refuses unsafe names and colliding asset names, and checks its own output with the same
parser the app uses.

**Never change the weights behind an existing file name.** Axiom's TensorRT engine cache is keyed by the model's
file name, so a re-uploaded file under the same name would silently reuse a stale engine. A new version gets a
new name (and the old one can stay or be removed).

### Automatic publishing (GitHub Action)

`Chr0mX/axiom-models` keeps the files in `Model/` and `Model_Hud/` and runs `.github/workflows/publish-models.yml`:
on a push to `main` that touches those folders (or **Actions → Publish models → Run workflow**, with a *dry run* option)
it checks out the publish tools from this repository (`app_ref`, currently the `models-revamp` branch; switch the two
`models-revamp` defaults in the workflow to `main` once the tools are merged), and runs
`publish_models.py --root $GITHUB_WORKSPACE --repo $GITHUB_REPOSITORY` with the workflow's `GITHUB_TOKEN`
(`contents: write`). Same behaviour as the local run: only missing or changed assets are uploaded, the manifest goes up
last, then every asset and the public manifest are verified. To add a model: commit the `.onnx` to the models
repository and push.

## Safety rules the app enforces

A model is loaded by onnxruntime, so it is treated as untrusted input.

* The source is hardcoded. The only override is the `AXIOM_MODEL_CATALOG_URL` environment variable, and it is
  honoured for loopback addresses only (tests and local development). It is not a setting.
* Every URL, including each redirect hop, must be `https` on `github.com`, `objects.githubusercontent.com` or
  `release-assets.githubusercontent.com`.
* Downloads go to `.<file>.part`, are checked against `size` and `sha256`, and only then renamed. A failed or
  cancelled download leaves nothing behind. An existing file is never overwritten: a file with the same name but
  another size is shown as "A different file has this name" and has no button.
* Callers (the Qt page, the Web Control routes) pass a catalogue **file name**, never a URL or a path.

## Behaviour

* The list is cached in `user/model_catalog.json`, so it still shows offline.
* A page open refreshes a missing or older-than-6-hours list in the background; after a failed attempt it does
  not try again for 5 minutes. The per-second page sync never touches the network. **Refresh** always fetches.
* One download at a time. The model list picks up the new file when it finishes; the selection is left alone,
  because selecting a model can start a TensorRT build.

## Trying it locally

```
python tools/make_model_manifest.py Model --out /tmp/cat/manifest.json --stage /tmp/cat
cd /tmp/cat && python -m http.server 8099 --bind 127.0.0.1
AXIOM_MODEL_CATALOG_URL=http://127.0.0.1:8099 python src/main.py
```
