"""apex_detector: temporal confirmation, change events, history export, validation."""

import csv
import io
import json

import pytest

from apex_detector.config import DetectorConfig
from apex_detector.fusion import Observation, OpticObs, OpticState, WeaponObs
from apex_detector.history import ChangeEvent, History, format_ts
from apex_detector.tracker import Confirmer, Tracker
from apex_detector.validate import evaluate, load_truth, parse_ts

CFG = DetectorConfig(confirm_samples=3, confirm_window=5, switch_holdoff_s=1.0).validate()
DT = 0.2


def obs(i, weapon="Wingman", optic=("known", "3x HCOG Ranger"), slot="primary", wconf=0.9, oconf=0.9):
    w = WeaponObs(weapon, wconf, "ocr") if weapon else WeaponObs()
    st, name = optic
    o = OpticObs(OpticState(st), name, oconf if st != "unreadable" else 0.0)
    return Observation(i * DT, i, slot, 0.5 if slot != "unknown" else 0.0, weapon is not None, w, o)


def feed(tr, seq):
    out = []
    for o in seq:
        out += tr.update(o)
    return out


class TestConfirmer:
    def test_needs_n_of_window(self):
        c = Confirmer(3, 5)
        assert not c.update("A", 0.9, 0.0, 0) and not c.update("A", 0.9, 0.2, 1)
        assert c.update("A", 0.9, 0.4, 2) and c.current == "A" and c.since_ts == 0.0

    def test_single_flicker_is_ignored_and_none_is_skipped(self):
        c = Confirmer(3, 5)
        for i in range(3):
            c.update("A", 0.9, i, i)
        assert not c.update("B", 0.9, 3, 3) and not c.update(None, 0, 4, 4) and c.current == "A"

    def test_new_value_replaces_after_confirmation_and_is_back_dated(self):
        c = Confirmer(3, 5)
        for i in range(3):
            c.update("A", 0.9, i, i)
        changed = [c.update("B", 0.8, 10 + i, 10 + i) for i in range(3)]
        assert changed == [False, False, True] and c.current == "B" and c.since_ts == 10
        assert c.confidence == pytest.approx(0.8)

    def test_state_round_trip(self):
        c = Confirmer(3, 5)
        for i in range(4):
            c.update("A", 0.9, i, i)
        d = Confirmer(3, 5)
        d.load(json.loads(json.dumps(c.to_dict())))
        assert d.current == "A" and d.to_dict() == c.to_dict()


class TestTracker:
    def test_initial_event_back_dated_with_optic(self):
        ev = feed(Tracker(CFG), [obs(i) for i in range(6)])
        assert len(ev) == 1
        e = ev[0]
        assert (e.reason, e.weapon, e.optic_state, e.optic, e.slot) == ("initial", "Wingman", "known", "3x HCOG Ranger", "primary")
        assert e.ts_s == 0.0 and e.frame_idx == 0

    def test_no_duplicates_while_stable(self):
        tr = Tracker(CFG)
        ev = feed(tr, [obs(i) for i in range(60)])
        assert len(ev) == 1

    def test_flicker_and_unreadable_frames_do_not_change_state(self):
        seq = [obs(i) for i in range(6)]
        seq += [obs(6, weapon="Kraber"), obs(7, weapon=None, optic=("unreadable", None)), obs(8),
                obs(9, optic=("unreadable", None)), obs(10), obs(11, weapon="R-99 SMG"), obs(12), obs(13)]
        tr = Tracker(CFG)
        ev = feed(tr, seq)
        assert len(ev) == 1 and tr.state().weapon == "Wingman" and tr.state().optic == "3x HCOG Ranger"

    def test_weapon_switch_is_one_event_with_new_optic(self):
        seq = [obs(i) for i in range(8)]
        seq += [obs(i, weapon="R-301 Carbine", optic=("known", "6x Sniper"), slot="secondary") for i in range(8, 20)]
        ev = feed(Tracker(CFG), seq)
        assert [e.reason for e in ev] == ["initial", "weapon_change"]
        sw = ev[1]
        assert (sw.weapon, sw.optic, sw.slot) == ("R-301 Carbine", "6x Sniper", "secondary")
        assert sw.ts_s == pytest.approx(8 * DT)          # when the new weapon first appeared

    def test_optic_only_change(self):
        seq = [obs(i) for i in range(8)] + [obs(i, optic=("none", None)) for i in range(8, 16)]
        ev = feed(Tracker(CFG), seq)
        assert [e.reason for e in ev] == ["initial", "optic_change"]
        assert (ev[1].optic_state, ev[1].optic, ev[1].weapon) == ("none", "", "Wingman")

    def test_slot_only_change(self):
        seq = [obs(i) for i in range(8)] + [obs(i, slot="secondary") for i in range(8, 16)]
        ev = feed(Tracker(CFG), seq)
        assert [e.reason for e in ev] == ["initial", "slot_change"]

    def test_swap_there_and_back_before_confirm_emits_nothing_extra(self):
        seq = [obs(i) for i in range(8)] + [obs(8, weapon="Kraber"), obs(9, weapon="Kraber")] + [obs(i) for i in range(10, 20)]
        assert len(feed(Tracker(CFG), seq)) == 1

    def test_switch_back_to_reported_weapon_inside_holdoff_is_not_duplicated(self):
        # Kraber confirmed, then back to Wingman before the holdoff resolves: state equals last reported.
        seq = [obs(i) for i in range(8)] + [obs(i, weapon="Kraber", optic=("unreadable", None)) for i in range(8, 11)]
        seq += [obs(i) for i in range(11, 20)]
        ev = feed(Tracker(CFG), seq)
        assert all(e.weapon in ("Wingman", "Kraber") for e in ev)
        keys = [e.state_key() for e in ev]
        assert all(a != b for a, b in zip(keys, keys[1:]))                        # never two equal in a row

    def test_unreadable_optic_after_timeout_reported_as_unreadable(self):
        seq = [obs(i, optic=("unreadable", None)) for i in range(12)]
        ev = feed(Tracker(CFG), seq)
        assert len(ev) == 1 and ev[0].optic_state == "unreadable" and ev[0].optic == ""

    def test_finish_flushes_pending_change(self):
        tr = Tracker(CFG)
        ev = feed(tr, [obs(i, optic=("unreadable", None)) for i in range(4)])      # inside the hold-off
        assert ev == []
        fin = tr.finish()
        assert len(fin) == 1 and fin[0].weapon == "Wingman"
        assert tr.finish() == []

    def test_nothing_known_nothing_emitted(self):
        assert feed(Tracker(CFG), [obs(i, weapon=None, optic=("unreadable", None)) for i in range(20)]) == []

    def test_checkpoint_round_trip_continues_identically(self):
        seq = ([obs(i) for i in range(8)] + [obs(i, weapon="Kraber", optic=("none", None)) for i in range(8, 20)])
        full = feed(Tracker(CFG), seq)
        for cut in (3, 8, 10, 13):
            a = Tracker(CFG)
            first = feed(a, seq[:cut])
            b = Tracker(CFG)
            b.load(json.loads(json.dumps(a.to_dict())))
            rest = feed(b, seq[cut:])
            assert [e.row() for e in first + rest] == [e.row() for e in full], cut


class TestHistoryExport:
    def events(self):
        return [ChangeEvent(0.0, 0, "initial", "primary", "Wingman", "known", "3x HCOG Ranger", 0.91, 0.88),
                ChangeEvent(65.5, 1310, "weapon_change", "secondary", "Kraber", "none", "", 0.8, 0.7)]

    def test_csv_columns_and_timestamp(self):
        rows = list(csv.DictReader(io.StringIO(History(self.events()).to_csv())))
        assert rows[1]["timestamp"] == "00:01:05.500" and rows[1]["weapon"] == "Kraber" and rows[0]["optic"] == "3x HCOG Ranger"
        assert list(rows[0].keys()) == ["ts_s", "timestamp", "frame_idx", "reason", "slot", "weapon", "optic_state",
                                        "optic", "weapon_conf", "optic_conf"]

    def test_json_final_state_and_time_equipped(self):
        doc = json.loads(History(self.events()).to_json({"source": "x.mp4"}, end_ts=100.0))
        assert doc["source"] == "x.mp4" and doc["final_state"]["weapon"] == "Kraber" and len(doc["events"]) == 2
        assert doc["time_equipped_s"] == {"Wingman": 65.5, "Kraber": 34.5}

    def test_export_files_and_reload(self, tmp_path):
        h = History(self.events())
        jp, cp = h.export(str(tmp_path / "o"), {"source": "x"}, 100.0)
        back = History.from_json_file(jp)
        assert [e.weapon for e in back.events] == ["Wingman", "Kraber"] and cp.endswith(".csv")

    def test_format_ts(self):
        assert format_ts(3661.0021) == "01:01:01.002" and format_ts(-1) == "00:00:00.000"


class TestValidate:
    def truth(self, tmp_path, text):
        p = tmp_path / "t.csv"
        p.write_text(text)
        return load_truth(str(p))

    def test_perfect_run(self, tmp_path):
        truth = self.truth(tmp_path, "ts_s,slot,weapon,optic\n0,primary,R301,3x HCOG Ranger\n0:10,secondary,Wingman,none\n")
        evs = [ChangeEvent(0.4, 8, "initial", "primary", "R-301 Carbine", "known", "3x HCOG Ranger", 0.9, 0.9),
               ChangeEvent(10.6, 212, "weapon_change", "secondary", "Wingman", "none", "", 0.9, 0.9)]
        rep = evaluate(evs, truth, 20.0)
        assert rep.weapon_accuracy > 0.95 and rep.optic_accuracy > 0.95 and rep.slot_accuracy > 0.95
        assert rep.event_precision == 1.0 and rep.event_recall == 1.0
        assert rep.mean_latency_s == pytest.approx(0.5, abs=0.01)

    def test_errors_show_in_confusions_and_precision(self, tmp_path):
        truth = self.truth(tmp_path, "ts_s,slot,weapon,optic\n0,primary,Wingman,\n")
        evs = [ChangeEvent(0.5, 0, "initial", "primary", "Wingman", "none", "", 0.9, 0.9),
               ChangeEvent(7.0, 1, "weapon_change", "primary", "Kraber", "none", "", 0.9, 0.9)]
        rep = evaluate(evs, truth, 10.0)
        assert 0.6 < rep.weapon_accuracy < 0.8
        assert rep.confusions[0][:2] == ("Wingman", "Kraber")
        assert rep.optic_accuracy is None                       # no optic labels given
        assert rep.event_precision == pytest.approx(0.5) and rep.event_recall == 1.0

    def test_parse_ts(self):
        assert parse_ts("1:02:03.5") == 3723.5 and parse_ts("45") == 45.0 and parse_ts("2:00") == 120.0

    def test_empty_truth(self):
        assert evaluate([], [], 10.0).samples == 0
