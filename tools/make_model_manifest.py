"""Build the models-repository manifest for Axiom's Model Library.

    python tools/make_model_manifest.py Model Model_Hud --out manifest.json --stage release_assets

Scans the folders for ``*.onnx`` files (``Model_Hud`` is the HUD kind, everything else a detection model;
``--kind`` overrides that for all folders) and writes ``manifest.json`` with each file's size and SHA-256.
The input size, precision and class count are read from the model when the ``onnx`` package is installed
and left out otherwise. The game is guessed from the file name; edit the JSON to correct it.

``--stage DIR`` copies every file into DIR under its release-asset name, so DIR plus the manifest is
exactly what to upload to the ``models`` release (see docs/MODEL_CATALOG.md).

Files with identical content under different names are listed once (the shortest name wins) and the
skipped name is reported, so the same weights are not uploaded twice.

The app validates the manifest with the same code this tool uses (core/model_catalog.py), so anything
written here parses on the other side. To publish, use tools/publish_models.py.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from core import model_catalog as mc  # noqa: E402

# (file-name prefix, lower-case) -> game shown in the library
_GAME_HINTS = (
    ("apex", "Apex Legends"), ("valorant", "Valorant"), ("cs2", "Counter-Strike 2"),
    ("fornite", "Fortnite"), ("fortnite", "Fortnite"), ("pubg", "PUBG"), ("roblox", "Roblox"),
    ("delta", "Delta Force"),
)


def guess_game(file_name: str) -> str:
    lower = file_name.lower()
    for prefix, game in _GAME_HINTS:
        if lower.startswith(prefix):
            return game
    return ""


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_model_facts(path: str) -> dict:
    """{input, precision, classes} from the ONNX file when the ``onnx`` package is available; else {}."""
    try:
        import onnx
        from onnx import TensorProto, numpy_helper
        model = onnx.load(path, load_external_data=False)
    except Exception:
        return {}
    facts: dict = {}
    try:
        dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
        if len(dims) == 4 and all(dims[2:]):
            facts["input"] = str(dims[2]) if dims[2] == dims[3] else f"{dims[3]}x{dims[2]}"
        sizes: dict = {}
        for tensor in model.graph.initializer:
            name = TensorProto.DataType.Name(tensor.data_type)
            sizes[name] = sizes.get(name, 0) + numpy_helper.to_array(tensor).nbytes
        floats = {k: v for k, v in sizes.items() if k in ("FLOAT", "FLOAT16")}
        if floats:
            facts["precision"] = "FP16" if max(floats, key=floats.get) == "FLOAT16" else "FP32"
        names = {p.key: p.value for p in model.metadata_props}.get("names")
        if names:
            parsed = ast.literal_eval(names)
            if isinstance(parsed, dict):
                facts["classes"] = len(parsed)
    except Exception:
        pass
    return facts


def stage_file(src: str, dst: str) -> None:
    """Put ``src`` at ``dst`` without copying when possible (a hard link; same volume), else copy."""
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def drop_duplicates(entries: list[dict]) -> tuple[list[dict], list[str]]:
    """Keep one entry per (kind, sha256): the shortest file name, ties broken alphabetically."""
    groups: dict = {}
    for entry in entries:
        groups.setdefault((entry["kind"], entry["sha256"]), []).append(entry)
    keep_ids, warnings = set(), []
    for group in groups.values():
        winner = min(group, key=lambda e: (len(e["file"]), e["file"]))
        keep_ids.add(id(winner))
        for other in group:
            if other is not winner:
                warnings.append(f"{other['_path']}: identical to {winner['file']}, skipped (listed once)")
    return [e for e in entries if id(e) in keep_ids], warnings


def build_entries(folders: list[str], kind: str | None = None) -> tuple[list[dict], list[str]]:
    """(manifest entries, warnings). Unsafe file names and asset-name collisions are reported, not written."""
    entries: list[dict] = []
    warnings: list[str] = []
    seen_assets: dict = {}
    for folder in folders:
        folder_kind = kind or ("hud" if os.path.basename(os.path.normpath(folder)).lower() == "model_hud" else "model")
        try:
            names = sorted(os.listdir(folder))
        except OSError as exc:
            warnings.append(f"{folder}: {exc}")
            continue
        for name in names:
            path = os.path.join(folder, name)
            if not name.lower().endswith(".onnx") or not os.path.isfile(path):
                continue
            if not mc.is_safe_file_name(name):
                warnings.append(f"{path}: not a safe file name for the catalogue, skipped")
                continue
            size = os.path.getsize(path)
            if not 0 < size <= mc.MAX_MODEL_BYTES:
                warnings.append(f"{path}: size {size} is outside what the catalogue accepts, skipped")
                continue
            asset = mc.default_asset_name(name)
            if asset in seen_assets:
                warnings.append(f"{path}: asset name {asset} is already used by {seen_assets[asset]}, skipped")
                continue
            seen_assets[asset] = path
            entry = {"file": name, "asset": asset, "kind": folder_kind, "size": size, "sha256": sha256_of(path)}
            game = guess_game(name)
            if game:
                entry["game"] = game
            entry.update(read_model_facts(path))
            entry["_path"] = path          # stripped before writing; used by --stage
            entries.append(entry)
    entries, duplicate_warnings = drop_duplicates(entries)
    return entries, warnings + duplicate_warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build manifest.json for the Axiom models repository.")
    parser.add_argument("folders", nargs="+", help="folders with .onnx files (e.g. Model Model_Hud)")
    parser.add_argument("--out", default="manifest.json", help="manifest file to write (default: manifest.json)")
    parser.add_argument("--kind", choices=mc.KINDS, help="force the kind for every folder")
    parser.add_argument("--stage", metavar="DIR", help="also copy each file here under its release-asset name")
    args = parser.parse_args(argv)

    entries, warnings = build_entries(args.folders, args.kind)
    for message in warnings:
        print(f"warning: {message}", file=sys.stderr)
    if not entries:
        print("error: no models found", file=sys.stderr)
        return 1

    paths = {e["file"] + "|" + e["kind"]: e.pop("_path") for e in entries}
    manifest = {"schema": mc.SCHEMA_VERSION, "models": entries}

    # What we wrote must be what the app accepts.
    parsed, problems = mc.parse_manifest(manifest)
    if problems or len(parsed) != len(entries):
        for message in problems:
            print(f"error: {message}", file=sys.stderr)
        return 1

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    if args.stage:
        os.makedirs(args.stage, exist_ok=True)
        for entry in entries:
            stage_file(paths[entry["file"] + "|" + entry["kind"]], os.path.join(args.stage, entry["asset"]))

    total = sum(e["size"] for e in entries)
    print(f"{len(entries)} models, {total / 1048576:.1f} MB -> {args.out}")
    for entry in entries:
        print(f"  {entry['kind']:5s} {entry['size'] / 1048576:7.1f} MB  {entry['file']}")
    print("\nTo publish (create the release, upload, verify): python tools/publish_models.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
