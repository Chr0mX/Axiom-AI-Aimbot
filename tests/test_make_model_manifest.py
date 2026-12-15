"""tools/make_model_manifest.py: what it writes must be exactly what the app's catalogue accepts."""

import hashlib
import importlib.util
import json
import os
import pathlib

import pytest

from core import model_catalog as mc

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "make_model_manifest.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("make_model_manifest", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def models(tmp_path):
    (tmp_path / "Model").mkdir()
    (tmp_path / "Model_Hud").mkdir()
    (tmp_path / "Model" / "Apex_16k_640_Y26s.onnx").write_bytes(b"apex" * 1000)
    (tmp_path / "Model" / "Delta Force Hawk.onnx").write_bytes(b"delta" * 500)
    (tmp_path / "Model" / "notes.txt").write_text("not a model")
    (tmp_path / "Model_Hud" / "best.onnx").write_bytes(b"hud" * 800)
    return tmp_path


def _run(tool, models, *extra):
    out = models / "manifest.json"
    code = tool.main([str(models / "Model"), str(models / "Model_Hud"), "--out", str(out), *extra])
    return code, out


class TestManifestTool:
    def test_output_round_trips_through_the_apps_own_parser(self, tool, models):
        code, out = _run(tool, models)
        assert code == 0
        entries, warnings = mc.parse_manifest(json.loads(out.read_text(encoding="utf-8")))
        assert warnings == []
        by_file = {e.file: e for e in entries}
        assert set(by_file) == {"Apex_16k_640_Y26s.onnx", "Delta Force Hawk.onnx", "best.onnx"}
        assert by_file["best.onnx"].kind == "hud" and by_file["Apex_16k_640_Y26s.onnx"].kind == "model"

    def test_size_hash_asset_and_game(self, tool, models):
        _, out = _run(tool, models)
        entry = {e["file"]: e for e in json.loads(out.read_text(encoding="utf-8"))["models"]}["Delta Force Hawk.onnx"]
        data = b"delta" * 500
        assert entry["size"] == len(data) and entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["asset"] == "Delta.Force.Hawk.onnx"
        assert entry["game"] == "Delta Force"
        assert "_path" not in entry

    def test_stage_copies_files_under_their_asset_names(self, tool, models):
        stage = models / "stage"
        code, _ = _run(tool, models, "--stage", str(stage))
        assert code == 0
        assert sorted(os.listdir(stage)) == ["Apex_16k_640_Y26s.onnx", "Delta.Force.Hawk.onnx", "best.onnx"]
        assert (stage / "Delta.Force.Hawk.onnx").read_bytes() == b"delta" * 500

    def test_kind_override(self, tool, models):
        _, out = _run(tool, models, "--kind", "model")
        assert {e["kind"] for e in json.loads(out.read_text(encoding="utf-8"))["models"]} == {"model"}

    def test_unsafe_names_and_asset_collisions_are_skipped_with_a_warning(self, tool, tmp_path, capsys):
        folder = tmp_path / "Model"
        folder.mkdir()
        (folder / "good.onnx").write_bytes(b"1")
        (folder / "CON.onnx").write_bytes(b"1")                    # Windows device name
        (folder / "a b.onnx").write_bytes(b"2")
        (folder / "a.b.onnx").write_bytes(b"3")                    # same asset name as "a b.onnx"
        entries, warnings = tool.build_entries([str(folder)])
        assert sorted(e["file"] for e in entries) == ["a b.onnx", "good.onnx"]
        assert any("CON.onnx" in w for w in warnings) and any("already used" in w for w in warnings)

    def test_identical_content_under_two_names_is_listed_once(self, tool, tmp_path):
        folder = tmp_path / "Model"
        folder.mkdir()
        (folder / "Pubg-640x640.onnx").write_bytes(b"same weights")
        (folder / "Pubg_8n.onnx").write_bytes(b"same weights")
        (folder / "Roblox_8n.onnx").write_bytes(b"other")
        entries, warnings = tool.build_entries([str(folder)])
        assert sorted(e["file"] for e in entries) == ["Pubg_8n.onnx", "Roblox_8n.onnx"]     # shortest name wins
        assert len(warnings) == 1 and "Pubg-640x640.onnx" in warnings[0] and "identical to Pubg_8n.onnx" in warnings[0]

    def test_same_bytes_in_different_kinds_are_both_kept(self, tool, tmp_path):
        (tmp_path / "Model").mkdir()
        (tmp_path / "Model_Hud").mkdir()
        (tmp_path / "Model" / "a.onnx").write_bytes(b"same")
        (tmp_path / "Model_Hud" / "b.onnx").write_bytes(b"same")
        entries, warnings = tool.build_entries([str(tmp_path / "Model"), str(tmp_path / "Model_Hud")])
        assert sorted((e["kind"], e["file"]) for e in entries) == [("hud", "b.onnx"), ("model", "a.onnx")]
        assert warnings == []

    def test_the_same_file_name_in_two_folders_collides_as_a_release_asset(self, tool, tmp_path):
        (tmp_path / "Model").mkdir(exist_ok=True)
        (tmp_path / "Model_Hud").mkdir(exist_ok=True)
        (tmp_path / "Model" / "a.onnx").write_bytes(b"one")
        (tmp_path / "Model_Hud" / "a.onnx").write_bytes(b"two")
        entries, warnings = tool.build_entries([str(tmp_path / "Model"), str(tmp_path / "Model_Hud")])
        assert [(e["kind"], e["file"]) for e in entries] == [("model", "a.onnx")]
        assert any("already used" in w for w in warnings)

    def test_staging_links_instead_of_copying_when_it_can(self, tool, tmp_path):
        src = tmp_path / "a.onnx"
        src.write_bytes(b"x" * 100)
        dst = tmp_path / "stage_a.onnx"
        dst.write_bytes(b"old")                                    # an older staged file is replaced
        tool.stage_file(str(src), str(dst))
        assert dst.read_bytes() == b"x" * 100
        assert os.path.samefile(src, dst)                         # hard link on this filesystem

    def test_no_models_is_an_error(self, tool, tmp_path):
        (tmp_path / "empty").mkdir()
        assert tool.main([str(tmp_path / "empty"), "--out", str(tmp_path / "m.json")]) == 1
        assert not (tmp_path / "m.json").exists()

    def test_missing_folder_is_reported_not_a_crash(self, tool, tmp_path):
        entries, warnings = tool.build_entries([str(tmp_path / "nope")])
        assert entries == [] and warnings

    @pytest.mark.parametrize("name, game", [
        ("Apex_x.onnx", "Apex Legends"), ("Valorant[PURPLE]_8s.onnx", "Valorant"), ("CS2_8n.onnx", "Counter-Strike 2"),
        ("Fornite_8n.onnx", "Fortnite"), ("Pubg_8n.onnx", "PUBG"), ("unknown.onnx", ""),
    ])
    def test_game_guess(self, tool, name, game):
        assert tool.guess_game(name) == game

    def test_garbage_bytes_just_mean_no_extra_facts(self, tool, tmp_path):
        bad = tmp_path / "x.onnx"
        bad.write_bytes(b"definitely not onnx")
        assert tool.read_model_facts(str(bad)) == {}

    def test_reads_input_precision_and_classes_from_a_real_model(self, tool, tmp_path):
        onnx = pytest.importorskip("onnx")
        np = pytest.importorskip("numpy")
        from onnx import TensorProto, helper, numpy_helper
        weights = numpy_helper.from_array(np.zeros((4, 4), dtype=np.float16), "w")
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])], "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 640, 640])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 640, 640])], initializer=[weights])
        model = helper.make_model(graph)
        model.metadata_props.add(key="names", value="{0: 'enemy', 1: 'team'}")
        path = tmp_path / "m.onnx"
        onnx.save(model, str(path))
        assert tool.read_model_facts(str(path)) == {"input": "640", "precision": "FP16", "classes": 2}
