"""Fuzzy weapon/optic matching over weapon_profiles.json (pure Python)."""
import json
import os
import random

import pytest

from core import weapon_match as wm

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "weapon_profiles.example.json")


@pytest.fixture(scope="module")
def matchers():
    with open(EXAMPLE, encoding="utf-8") as f:
        return wm.build_matchers(json.load(f))


@pytest.mark.parametrize("text,want", [
    ("ALTERNAT0R", "Alternator SMG"), ("Alternator", "Alternator SMG"),
    ("R-3O1", "R-301 Carbine"), ("R301", "R-301 Carbine"), ("R-99", "R-99 SMG"), ("R99", "R-99 SMG"),
    ("RE-4S", "RE-45"), ("P2020", "P2020"), ("P2O2O", "P2020"), ("P2020 akimbo", "P2020 Akimbo"),
    ("Mozambique", "Mozambique"), ("Mozambique Akimbo", "Mozambique Akimbo"),
    ("Mastif", "Mastiff Shotgun"), ("FLATLINE", "VK-47 Flatline"), ("DEVOT10N LMG", "Devotion LMG"),
    ("3030", "30-30 Repeater"), ("Hemlock", "Hemlock"),
])
def test_weapon_matches(matchers, text, want):
    assert matchers[0].match(text) == want


@pytest.mark.parametrize("text", ["", "2", "xx", "12345", "the"])
def test_unmatched_is_none(matchers, text):
    assert matchers[0].match(text) is None


def test_r99_and_r301_never_cross(matchers):
    assert matchers[0].match("R-99") != matchers[0].match("R-301")


def test_optics(matchers):
    assert matchers[1].match("2X HC0G BRUISER") == "2x HCOG Bruiser"
    assert matchers[1].match("3x HCOG") == "3x HCOG Ranger"   # the only 3x HCOG
    assert matchers[1].match("Holo") is None                 # several holos: never guess


def test_aliases_and_underscore_keys():
    data = {"weapons": {"Foo Gun": {"aliases": ["Fuu"]}, "_note": {}}, "optics": {}}
    w, _o = wm.build_matchers(data)
    assert w.match("Fuu") == "Foo Gun"
    assert w.match("_note") is None


def test_noisy_corpus_rarely_wrong(matchers):
    """Synthetic OCR noise over every profile name: nothing may be matched to a different weapon often."""
    rng = random.Random(7)
    with open(EXAMPLE, encoding="utf-8") as f:
        names = [n for n in json.load(f)["weapons"] if not n.startswith("_")]
    swaps = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2"}
    wrong = ok = 0
    for name in names:
        for _ in range(20):
            t = "".join(swaps.get(c.upper(), c) if rng.random() < 0.15 else c for c in name)
            got = matchers[0].match(t)
            if got is None:
                continue
            if wm.fold(got) == wm.fold(name) or wm.fold(name) in wm.fold(got) or wm.fold(got) in wm.fold(name):
                ok += 1
            else:
                wrong += 1
    assert wrong <= 0.02 * (ok + wrong)
    assert ok > 0
