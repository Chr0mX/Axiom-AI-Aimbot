"""docs/templates + tools/game_data.py: the shipped templates work end to end with the app's own importers."""
import importlib.util
import json
import os
import shutil
import zipfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(ROOT, "docs", "templates")
spec = importlib.util.spec_from_file_location("game_data", os.path.join(ROOT, "tools", "game_data.py"))
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)

PROFILE = os.path.join(TEMPLATES, "weapon_profiles.template.json")
RECOIL = os.path.join(TEMPLATES, "recoil_trajectories.template.json")
PACK = os.path.join(TEMPLATES, "attachment_pack")


class TestTemplatesPassTheirOwnChecks:
    def test_profile(self):
        errors, _w, info = gd.check_profile(PROFILE)
        assert errors == [] and "3 weapon(s)" in info[0]

    def test_recoil_with_profile(self):
        errors, warnings, info = gd.check_recoil(RECOIL, PROFILE)
        assert errors == []
        assert any("Example Rifle" in i for i in info) and any("Example Burst" in i for i in info)
        assert any("semi" in w for w in warnings)               # the pistol shows what is skipped and why

    def test_pack(self):
        errors, warnings, info = gd.check_pack(PACK)
        assert errors == [] and warnings == []
        assert "4 of 4" in info[0]


def test_recoil_template_really_imports_into_the_profile_template(tmp_path):
    from core.recoil_import import run_import
    dest = tmp_path / "weapon_profiles.json"
    shutil.copy(PROFILE, dest)
    res = run_import(RECOIL, str(dest))
    assert res.error is None and sorted(res.imports) == ["Example Burst", "Example Rifle"]
    book = json.loads(dest.read_text(encoding="utf-8"))
    rifle = book["weapons"]["Example Rifle"]
    assert rifle["aliases"] and rifle["recoil"]["interval_ms"] == 100
    assert rifle["recoil"]["pattern"][0] == [-0.0 + 0.0, 0.8]          # [-dx, +dy]
    assert book["weapons"]["Example Pistol"]["recoil"] is None
    errors, _w, info = gd.check_profile(str(dest))
    assert errors == [] and "2 with a recoil pattern" in info[0]


def test_pack_template_builds_a_library_with_the_app_builder(tmp_path):
    pytest.importorskip("cv2")
    from core.attachment_icon_builder import SIZE, build_library

    def render(svg, size):                                     # stand-in renderer: a filled square
        m = np.zeros((size, size), np.uint8)
        m[8:size - 8, 8:size - 8] = 255
        return m

    res = build_library(PACK, str(tmp_path / "lib"), render)
    assert (res.icons, res.items, res.skipped) == (4, 4, 0) and SIZE == 64
    index = json.loads((tmp_path / "lib" / "index.json").read_text())
    assert {e["category"] for e in index["icons"]} == {"Optics", "Magazines", "Barrels_and_Lasers"}


def test_pack_template_zipped_is_accepted(tmp_path):
    z = tmp_path / "pack.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for root, _d, files in os.walk(PACK):
            for f in files:
                p = os.path.join(root, f)
                zf.write(p, "my_pack/" + os.path.relpath(p, PACK).replace(os.sep, "/"))
    errors, _w, info = gd.check_pack(str(z))
    assert errors == [] and "4 of 4" in info[0]


class TestChecksCatchMistakes:
    def test_recoil_unknown_weapon_is_reported_against_the_profile(self, tmp_path):
        data = json.load(open(RECOIL, encoding="utf-8"))
        data["weapons"]["Mystery Gun"] = data["weapons"]["Example Rifle"]
        p = tmp_path / "t.json"
        p.write_text(json.dumps(data))
        _e, warnings, _i = gd.check_recoil(str(p), PROFILE)
        assert any("Mystery Gun" in w and "no matching weapon" in w for w in warnings)

    def test_recoil_nothing_usable_is_an_error(self, tmp_path):
        p = tmp_path / "t.json"
        p.write_text(json.dumps({"weapons": {"A": {"fire_mode": "semi", "shot_interval_ms": 10, "per_shot_deltas": [[0, 1]]}}}))
        errors, _w, _i = gd.check_recoil(str(p))
        assert "nothing would be imported" in errors

    def test_recoil_not_json(self, tmp_path):
        p = tmp_path / "t.json"
        p.write_text("{nope")
        assert gd.check_recoil(str(p))[0]

    def test_profile_bad_recoil_and_alias_collision(self, tmp_path):
        p = tmp_path / "p.json"
        p.write_text(json.dumps({"weapons": {
            "A-1": {"recoil": {"pattern": "x"}, "aliases": ["B 2"]},
            "B2": {"recoil": None}}}))
        errors, warnings, _i = gd.check_profile(str(p))
        assert any("not a valid pattern" in e for e in errors)
        assert any("B2" in w and "A-1" in w for w in warnings)

    def test_pack_missing_svg_and_bad_xml(self, tmp_path):
        pack = tmp_path / "pack"
        shutil.copytree(PACK, pack)
        with open(pack / "metadata" / "manifest_audit.csv", "a", encoding="utf-8") as f:
            f.write("ghost.svg,Ghost,Optics,standard,icons/Optics/ghost.svg\n")
        (pack / "icons" / "Optics" / "example_scope.svg").write_text("<svg><oops")
        errors, _w, _i = gd.check_pack(str(pack))
        assert any("ghost.svg" in e and "no matching SVG" in e for e in errors)
        assert any("example_scope" in e and "XML" in e for e in errors)

    def test_pack_rejects_entity_declarations(self, tmp_path):
        pack = tmp_path / "pack"
        shutil.copytree(PACK, pack)
        (pack / "icons" / "Optics" / "example_holo.svg").write_text(
            '<!DOCTYPE svg [<!ENTITY a "b">]><svg xmlns="http://www.w3.org/2000/svg"/>')
        assert any("DOCTYPE" in e for e in gd.check_pack(str(pack))[0])

    def test_pack_unknown_category_is_only_a_warning(self, tmp_path):
        pack = tmp_path / "pack"
        shutil.copytree(PACK, pack)
        manifest = pack / "metadata" / "manifest_audit.csv"
        manifest.write_text(manifest.read_text().replace("Magazines", "Ammo_Types").replace(
            "icons/Ammo_Types", "icons/Magazines"))
        errors, warnings, _i = gd.check_pack(str(pack))
        assert errors == [] and any("Ammo_Types" in w for w in warnings)

    def test_pack_path_traversal_name_is_an_error(self, tmp_path):
        pack = tmp_path / "pack"
        shutil.copytree(PACK, pack)
        manifest = pack / "metadata" / "manifest_audit.csv"
        manifest.write_text(manifest.read_text().replace(",Optics,standard,icons/Optics/example_holo.svg",
                                                         ",../Optics,standard,icons/Optics/example_holo.svg", 1))
        assert gd.check_pack(str(pack))[0]

    def test_pack_missing_manifest(self, tmp_path):
        (tmp_path / "empty").mkdir()
        assert "manifest" in gd.check_pack(str(tmp_path / "empty"))[0][0]


class TestInit:
    def test_copies_all_templates(self, tmp_path):
        files = gd.init(str(tmp_path / "my_game"))
        assert "weapon_profiles.template.json" in files and "recoil_trajectories.template.json" in files
        assert any(f.endswith("manifest_audit.csv") for f in files)

    def test_refuses_a_non_empty_folder(self, tmp_path):
        (tmp_path / "x").mkdir()
        (tmp_path / "x" / "keep.txt").write_text("hi")
        with pytest.raises(FileExistsError):
            gd.init(str(tmp_path / "x"))

    def test_cli_exit_codes(self, tmp_path, capsys):
        assert gd.main(["check-pack", PACK]) == 0
        assert gd.main(["check-recoil", str(tmp_path / "missing.json")]) == 1
        assert gd.main(["init", str(tmp_path / "g")]) == 0
        assert gd.main(["init", str(tmp_path / "g")]) == 2
