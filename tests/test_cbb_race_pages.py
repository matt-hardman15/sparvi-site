"""CBB-CONF-RACE: the title race's sentences and lines on the conference and team pages (site/build/cbb_races.py)."""
import sys

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_races as cr  # noqa: E402

NAMES = {"1": "Alpha", "2": "Beta", "3": "Gamma"}


def test_chances_are_never_printed_as_certain():
    assert [cr.pct(x) for x in (0.0, 0.004, 0.006, 0.5, 0.996, 1.0)] == ["under 1%", "under 1%", "1%", "50%", "over 99%", "100%"]


def test_the_sentence_names_the_favorite_or_the_champions():
    race = {"left": 12, "chance": {"1": 0.6, "2": 0.3, "3": 0.1}}
    assert cr.sentence(race, NAMES, "Big Ten") == "Alpha has the best chance to win the Big Ten regular-season title, 60%, with 12 conference games left."
    assert cr.sentence({"left": 1, "chance": {"1": 0.45, "2": 0.45, "3": 0.1}}, NAMES, "SEC").startswith("Alpha and Beta have the best chance")
    assert cr.sentence({"left": 0, "chance": {"1": 0.5, "2": 0.5, "3": 0.0}}, NAMES, "SEC") == "Alpha and Beta shared the SEC regular-season title."


def test_team_line_gives_the_chance_and_place():
    races = {"conferences": {"B": {"left": 12, "chance": {"1": 0.6, "2": 0.3, "3": 0.1}}}}
    line = cr.team_line(races, {"id": 2, "team": "Beta", "conf": "B"}, "Big B", "/cbb/conferences/big-b/")
    assert "<strong>30%</strong>" in line and "the 2nd best" in line and 'href="/cbb/conferences/big-b/#race"' in line
    assert cr.team_line(None, {"id": 2, "team": "Beta", "conf": "B"}, "Big B", "/x/") == ""
