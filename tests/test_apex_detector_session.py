"""apex_detector: end-to-end replay analysis on a synthetic video (decode, sampling, tracking, resume, CLI)."""

import csv
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from apex_detector import cli  # noqa: E402
from apex_detector.analyzer import Analyzer  # noqa: E402
from apex_detector.config import DetectorConfig  # noqa: E402
from apex_detector.hud import HudProfile, extract, prepare_for_ocr, prepare_for_template  # noqa: E402
from apex_detector.recognition.catalog import default_catalog  # noqa: E402
from apex_detector.recognition.ocr import OcrLine  # noqa: E402
from apex_detector.recognition.templates import NONE_LABEL, TemplateLibrary  # noqa: E402
from apex_detector.session import CheckpointMismatch, read_checkpoint, run_analysis  # noqa: E402

W, H, FPS = 640, 360, 10
PROFILE = HudProfile(regions={
    "weapon_name": (0.60, 0.88, 0.30, 0.06), "weapon_icon": (0.60, 0.80, 0.30, 0.06),
    "optic_icon": (0.60, 0.70, 0.08, 0.08), "slot_primary": (0.60, 0.95, 0.10, 0.04),
    "slot_secondary": (0.72, 0.95, 0.10, 0.04)}, calibrated=True)

WEAPON_SEED = {"Wingman": 21, "R-301 Carbine": 22, "Kraber": 23}
OPTIC_SEED = {"3x HCOG Ranger": 31, "6x Sniper": 32}
TEXT = {"Wingman": "WINGMAN", "R-301 Carbine": "R-301 CARBINE", "Kraber": "KRABER"}

# (start_s, end_s, weapon | None (HUD hidden), optic | None (empty slot), slot)
SEGMENTS = [(0, 6, "Wingman", "3x HCOG Ranger", "primary"), (6, 7, None, None, "primary"),
            (7, 14, "R-301 Carbine", None, "secondary"), (14, 20, "Kraber", "6x Sniper", "primary"),
            (20, 24, "Wingman", "3x HCOG Ranger", "primary")]
EXPECTED = [(0.0, "Wingman", "known", "3x HCOG Ranger", "primary"),
            (7.0, "R-301 Carbine", "none", "", "secondary"),
            (14.0, "Kraber", "known", "6x Sniper", "primary"),
            (20.0, "Wingman", "known", "3x HCOG Ranger", "primary")]


def noise(seed, shape):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, shape, dtype=np.uint8), (0, 0), 1.0)


def draw(weapon, optic, slot, with_icons=True):
    f = np.full((H, W, 3), 15, np.uint8)
    if weapon is None:
        return f
    x1, y1, x2, y2 = PROFILE.rect_px("weapon_name", W, H)
    cv2.putText(f, TEXT[weapon], (x1 + 3, y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
    if with_icons:
        ix1, iy1, ix2, iy2 = PROFILE.rect_px("weapon_icon", W, H)
        f[iy1:iy2, ix1:ix2] = cv2.cvtColor(noise(WEAPON_SEED[weapon], (iy2 - iy1, ix2 - ix1)), cv2.COLOR_GRAY2BGR)
    if optic:
        ox1, oy1, ox2, oy2 = PROFILE.rect_px("optic_icon", W, H)
        f[oy1:oy2, ox1:ox2] = cv2.cvtColor(noise(OPTIC_SEED[optic], (oy2 - oy1, ox2 - ox1)), cv2.COLOR_GRAY2BGR)
    for name, on in (("slot_primary", slot == "primary"), ("slot_secondary", slot == "secondary")):
        a, b, c, d = PROFILE.rect_px(name, W, H)
        f[b:d, a:c] = 230 if on else 70
    return f


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("vid") / "replay.avi")
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    if not wr.isOpened():
        pytest.skip("no MJPG writer in this OpenCV build")
    for i in range(24 * FPS):
        t = i / FPS
        seg = next(s for s in SEGMENTS if s[0] <= t < s[1])
        wr.write(draw(*seg[2:]))
    wr.release()
    return path


class LookupOcr:
    """Fake PaddleOCR: 'reads' a crop by nearest reference rendering."""

    def __init__(self):
        self.refs = {}
        for w, text in TEXT.items():
            crop = extract(draw(w, None, "primary"), PROFILE).get("weapon_name")
            self.refs[text] = prepare_for_ocr(crop).astype(np.float32)

    def read(self, img):
        best = min(self.refs, key=lambda k: float(np.mean((self.refs[k] - img.astype(np.float32)) ** 2)))
        return [OcrLine(best, 0.95)]


def optic_library():
    lib = TemplateLibrary()
    for name in OPTIC_SEED:
        lib.add(name, prepare_for_template(extract(draw("Wingman", name, "primary"), PROFILE).get("optic_icon")))
    lib.add(NONE_LABEL, prepare_for_template(extract(draw("Wingman", None, "primary"), PROFILE).get("optic_icon")))
    return lib


def weapon_library():
    lib = TemplateLibrary()
    for name in WEAPON_SEED:
        lib.add(name, prepare_for_template(extract(draw(name, None, "primary"), PROFILE).get("weapon_icon")))
    return lib


def make_analyzer(cfg, with_ocr=True, with_weapon_templates=False):
    return Analyzer(cfg, PROFILE, catalog=default_catalog(), ocr=LookupOcr() if with_ocr else None,
                    weapon_templates=weapon_library() if with_weapon_templates else TemplateLibrary(),
                    optic_templates=optic_library())


def cfg_for_test(**kw):
    return DetectorConfig(sample_fps=5, checkpoint_every_s=1.0, **kw).validate()


def summarize(events):
    return [(round(e.ts_s, 1), e.weapon, e.optic_state, e.optic, e.slot) for e in events]


def assert_expected(events):
    got = summarize(events)
    assert len(got) == len(EXPECTED), got
    for g, e in zip(got, EXPECTED):
        assert g[1:] == e[1:], got
        assert g[0] == pytest.approx(e[0], abs=0.45), got       # back-dated to the segment start (5 fps grid)


class TestEndToEnd:
    def test_ocr_plus_optic_templates(self, video, tmp_path):
        cfg = cfg_for_test()
        res = run_analysis(video, cfg, make_analyzer(cfg), str(tmp_path / "out"))
        assert res.done and res.frames_analyzed == 24 * 5
        assert_expected(res.history.events)
        assert res.state.weapon == "Wingman"

    def test_exports_json_and_csv(self, video, tmp_path):
        cfg = cfg_for_test()
        res = run_analysis(video, cfg, make_analyzer(cfg), str(tmp_path / "out"))
        doc = json.loads(open(res.json_path, encoding="utf-8").read())
        assert doc["source"] == video and doc["complete"] is True and len(doc["events"]) == 4
        assert doc["final_state"]["weapon"] == "Wingman" and sum(doc["time_equipped_s"].values()) == pytest.approx(
            res.last_ts_s, abs=0.5)
        rows = list(csv.DictReader(open(res.csv_path, encoding="utf-8")))
        assert [r["weapon"] for r in rows] == ["Wingman", "R-301 Carbine", "Kraber", "Wingman"]

    def test_hud_animation_gap_does_not_create_events(self, video, tmp_path):
        cfg = cfg_for_test()
        res = run_analysis(video, cfg, make_analyzer(cfg), str(tmp_path / "out"))
        assert not any(6.0 < e.ts_s < 7.0 for e in res.history.events)        # the hidden second is ignored

    def test_template_only_weapon_recognition(self, video, tmp_path):
        cfg = cfg_for_test()
        res = run_analysis(video, cfg, make_analyzer(cfg, with_ocr=False, with_weapon_templates=True),
                           str(tmp_path / "out"))
        assert_expected(res.history.events)
        assert {e.weapon for e in res.history.events} == set(WEAPON_SEED)

    def test_nothing_recognised_without_ocr_or_templates(self, video, tmp_path):
        cfg = cfg_for_test()
        res = run_analysis(video, cfg, make_analyzer(cfg, with_ocr=False), str(tmp_path / "out"))
        assert res.history.events == []

    def test_every_frame_sampling_gives_same_events(self, video, tmp_path):
        cfg = DetectorConfig(sample_fps=0, checkpoint_every_s=1.0, confirm_samples=3, confirm_window=5,
                             switch_holdoff_s=0.5).validate()
        res = run_analysis(video, cfg, make_analyzer(cfg), str(tmp_path / "out"))
        assert res.frames_analyzed == 240
        assert [e.weapon for e in res.history.events] == ["Wingman", "R-301 Carbine", "Kraber", "Wingman"]


class TestResume:
    def test_interrupted_then_resumed_equals_uninterrupted(self, video, tmp_path):
        cfg = cfg_for_test()
        full = run_analysis(video, cfg, make_analyzer(cfg), str(tmp_path / "full"))

        out = str(tmp_path / "part")
        seen = {"n": 0}

        def stop():
            seen["n"] += 1
            return seen["n"] > 70                         # ~14 s of video

        first = run_analysis(video, cfg, make_analyzer(cfg), out, should_stop=stop)
        assert not first.done and first.frames_analyzed == 70
        cp = read_checkpoint(out)
        assert cp is not None and cp["done"] is False and cp["last_idx"] >= 130

        second = run_analysis(video, cfg, make_analyzer(cfg), out)
        assert second.done and second.resumed_from_frame == cp["last_idx"] + 1
        assert [e.row() for e in second.history.events] == [e.row() for e in full.history.events]
        assert second.frames_analyzed == full.frames_analyzed

    def test_finished_run_is_not_redone(self, video, tmp_path):
        cfg = cfg_for_test()
        out = str(tmp_path / "o")
        a = run_analysis(video, cfg, make_analyzer(cfg), out)
        calls = {"n": 0}
        ocr = make_analyzer(cfg).ocr
        orig = ocr.read
        ocr.read = lambda img: calls.__setitem__("n", calls["n"] + 1) or orig(img)
        b = run_analysis(video, cfg, Analyzer(cfg, PROFILE, catalog=default_catalog(), ocr=ocr), out)
        assert calls["n"] == 0 and b.done
        assert [e.row() for e in b.history.events] == [e.row() for e in a.history.events]

    def test_restart_discards_checkpoint(self, video, tmp_path):
        cfg = cfg_for_test()
        out = str(tmp_path / "o")
        run_analysis(video, cfg, make_analyzer(cfg), out)
        again = run_analysis(video, cfg, make_analyzer(cfg), out, restart=True)
        assert again.resumed_from_frame is None and again.frames_analyzed == 120

    def test_checkpoint_for_other_settings_or_file_is_rejected(self, video, tmp_path):
        cfg = cfg_for_test()
        out = str(tmp_path / "o")
        run_analysis(video, cfg, make_analyzer(cfg), out)
        with pytest.raises(CheckpointMismatch):
            run_analysis(video, cfg_for_test(weapon_min_conf=0.9), make_analyzer(cfg), out)
        other = tmp_path / "other.avi"
        other.write_bytes(open(video, "rb").read() + b"\0")
        with pytest.raises(CheckpointMismatch):
            run_analysis(str(other), cfg, make_analyzer(cfg), out)
        assert run_analysis(video, cfg_for_test(weapon_min_conf=0.9), make_analyzer(cfg), out, restart=True).done


class TestCli:
    def test_analyze_validate_and_build_templates(self, video, tmp_path, capsys, monkeypatch):
        monkeypatch.chdir(tmp_path)
        PROFILE.save("hud_profile.json")
        lib_dir = "templates"
        for w in WEAPON_SEED:
            TemplateLibrary.save_sample(lib_dir, "weapons", w,
                                        prepare_for_template(extract(draw(w, None, "primary"), PROFILE).get("weapon_icon")))
        for o in OPTIC_SEED:
            TemplateLibrary.save_sample(lib_dir, "optics", o,
                                        prepare_for_template(extract(draw("Wingman", o, "primary"), PROFILE).get("optic_icon")))
        TemplateLibrary.save_sample(lib_dir, "optics", NONE_LABEL,
                                    prepare_for_template(extract(draw("Wingman", None, "primary"), PROFILE).get("optic_icon")))

        rc = cli.main(["analyze", video, "--no-ocr", "--sample-fps", "5", "--out", "res"])
        out = capsys.readouterr().out
        assert rc == 0 and "4 change events" in out and "wrote" in out
        doc = json.loads(open("res/detections.json", encoding="utf-8").read())
        assert [e["weapon"] for e in doc["events"]] == ["Wingman", "R-301 Carbine", "Kraber", "Wingman"]

        with open("truth.csv", "w") as fh:
            fh.write("ts_s,slot,weapon,optic\n0,primary,Wingman,3x HCOG Ranger\n0:07,secondary,R301,none\n"
                     "0:14,primary,Kraber,6x Sniper\n0:20,primary,Wingman,3x HCOG Ranger\n")
        assert cli.main(["validate", "res/detections.json", "truth.csv"]) == 0
        rep = capsys.readouterr().out
        assert "weapon accuracy     : 100.0%" in rep and "change recall       : 100.0%" in rep

        # resume message on a second run, and --restart
        assert cli.main(["analyze", video, "--no-ocr", "--sample-fps", "5", "--out", "res"]) == 0
        assert cli.main(["analyze", video, "--no-ocr", "--sample-fps", "2", "--out", "res"]) == 2   # settings changed
        assert "different detector settings" in capsys.readouterr().err
        assert cli.main(["analyze", video, "--no-ocr", "--sample-fps", "2", "--out", "res", "--restart"]) == 0

        rc = cli.main(["build-templates", video, "--at", "3", "--kind", "optic", "--label", "none"])
        assert rc == 0 and "saved" in capsys.readouterr().out

    def test_missing_video_reports_error(self, tmp_path, capsys, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert cli.main(["analyze", "nope.mp4", "--no-ocr", "--out", "o"]) == 1
        assert "error" in capsys.readouterr().err
