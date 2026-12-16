"""tools/import_recoil_trajectories.py with a small synthetic file (never real weapon data)."""
import importlib.util
import json
import os


from core import weapon_context as wc
from core.recoil_pattern import parse_spec

_PATH = os.path.join(os.path.dirname(__file__), "..", "tools", "import_recoil_trajectories.py")
_spec = importlib.util.spec_from_file_location("import_recoil_trajectories", _PATH)
imp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(imp)


def _entry(mode="auto", interval=80.0, deltas=((1.0, 2.0), (-0.5, 3.0), (0.0, 1.0))):
    return {"fire_mode": mode, "shot_interval_ms": interval, "per_shot_deltas": [list(d) for d in deltas]}


def _book():
    return {"weapons": {"R-301 Carbine": {"recoil": None}, "RE-45": {"recoil": None, "aliases": ["RE45"]},
                        "Kraber": {"recoil": None}, "Mozambique": {"recoil": None}}}


def test_sign_mapping_is_compensation():
    imports, skipped = imp.convert({"weapons": {"R-301 Carbine": _entry()}}, _book())
    steps = imports["R-301 Carbine"]["pattern"]
    assert steps == [[-1.0, 2.0], [0.5, 3.0], [0.0, 1.0]]
    assert imports["R-301 Carbine"]["interval_ms"] == 80.0 and not skipped


def test_non_auto_modes_are_skipped_with_a_reason():
    imports, skipped = imp.convert({"weapons": {"Kraber": _entry("bolt")}}, _book())
    assert not imports and "bolt" in skipped[0][1]


def test_name_variants_map_to_profile_keys():
    src = {"weapons": {"RE-45 Auto": _entry(), "Mozambique Shotgun": _entry()}}
    imports, skipped = imp.convert(src, _book())
    assert set(imports) == {"RE-45", "Mozambique"}, skipped


def test_unmatched_and_malformed_entries_are_skipped():
    src = {"weapons": {"Nonexistent Gun": _entry(),
                       "R-301 Carbine": {"fire_mode": "auto", "shot_interval_ms": 80,
                                         "per_shot_deltas": [[1, float("nan")]]},
                       "RE-45": _entry(deltas=[(0, 0)]),
                       "Mozambique": _entry(deltas=[(1, 1)] * (imp.MAX_STEPS + 1)),
                       "Kraber": "oops"}}
    imports, skipped = imp.convert(src, _book())
    assert not imports and len(skipped) == 5


def test_existing_pattern_kept_unless_force():
    book = _book()
    book["weapons"]["RE-45"]["recoil"] = {"pattern": [[0, 1]], "interval_ms": 50}
    src = {"weapons": {"RE-45": _entry()}}
    imports, skipped = imp.convert(src, book)
    assert not imports and "--force" in skipped[0][1]
    imports, _ = imp.convert(src, book, force=True)
    assert "RE-45" in imports


def _write(tmp_path, src, book=None):
    s = tmp_path / "src.json"
    d = tmp_path / "dest.json"
    s.write_text(json.dumps(src))
    d.write_text(json.dumps(book or _book()))
    return str(s), str(d)


def test_main_writes_preserves_aliases_and_round_trips(tmp_path):
    s, d = _write(tmp_path, {"weapons": {"RE-45 Auto": _entry(), "Kraber": _entry("bolt")}})
    assert imp.main(["--source", s, "--dest", d]) == 0
    data = json.load(open(d))
    assert data["weapons"]["RE-45"]["aliases"] == ["RE45"]
    assert data["weapons"]["Kraber"]["recoil"] is None
    book = wc.book_from_dict(data)
    assert parse_spec(data["weapons"]["RE-45"]["recoil"]) is not None
    assert book.resolve("RE-45", "").recoil is not None


def test_dry_run_writes_nothing(tmp_path):
    s, d = _write(tmp_path, {"weapons": {"RE-45": _entry()}})
    before = open(d).read()
    assert imp.main(["--source", s, "--dest", d, "--dry-run"]) == 0
    assert open(d).read() == before


def test_unreadable_source_fails_cleanly(tmp_path):
    d = tmp_path / "dest.json"
    d.write_text(json.dumps(_book()))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert imp.main(["--source", str(bad), "--dest", str(d)]) == 2


def test_run_import_reports_replaced_and_blocked_and_never_raises(tmp_path):
    from core import recoil_import as ri
    book = _book()
    book["weapons"]["RE-45"]["recoil"] = {"pattern": [[0, 1]], "interval_ms": 50}
    s, d = _write(tmp_path, {"weapons": {"RE-45": _entry(), "R-301 Carbine": _entry()}}, book)
    res = ri.run_import(s, d)
    assert set(res.imports) == {"R-301 Carbine"} and res.blocked == 1 and res.written == d
    assert ri.count_patterns(json.load(open(d))) == 2
    res = ri.run_import(s, d, force=True)
    assert res.replaced == 2 and res.blocked == 0
    bad = tmp_path / "bad.json"
    bad.write_text("[1,")
    assert ri.run_import(str(bad), d).error
    assert ri.run_import(str(tmp_path / "missing.json"), d).error


def test_count_patterns_ignores_garbage():
    from core import recoil_import as ri
    assert ri.count_patterns(None) == 0 and ri.count_patterns({"weapons": {"A": "x", "B": {"recoil": {"pattern": [[0, 1]]}}}}) == 1
