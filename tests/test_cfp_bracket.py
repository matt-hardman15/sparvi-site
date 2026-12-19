"""College Football Playoff chances (CFP-CHANCES): the chances are a bracket's and follow the matchup forecast; finished games
count as results; a game the bracket does not hold stops the build; the page and the team sections say what the file says;
the standing test fails on doctored copies."""
from __future__ import annotations

import copy
import json
import sys

import pandas as pd
import pytest

from cfb.adjusted_ratings.matchup import expected
from cfb.cfp import bracket as B
from plausibility import cfb as suite_cfb
from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_playoff as cpo  # noqa: E402

DATA = ROOT / "site" / "data" / "cfb"
FIELD = [f"T{k:02d}" for k in range(1, 13)]                  # T01 is the top seed
MODEL = {"home_points": 2.5, "margin_sd": 16.0}
POWER = {t: 30.0 - 2 * k for k, t in enumerate(FIELD)}         # better seeds are better teams


def doc(games=(), power=POWER, model=MODEL, **kw):
    return B.document(FIELD, power, list(games), model, season=2026, week=16, version="CFB power rating v1.1.1",
                      status="experimental: a reason", through=kw.get("through"), record=kw.get("record"))


def game(home, away, hp=None, ap=None, neutral=False, date="2026-12-19"):
    return {"home": home, "away": away, "neutral": neutral, "completed": hp is not None, "home_points": hp, "away_points": ap, "date": date}


def reach(d):
    return {t["team"]: t["reach"] for t in d["teams"]}


def test_even_teams_on_neutral_fields_split_the_title_by_the_bracket():
    """With every rating equal and no home field, a bye team wins the title one time in eight and a first-round team one
    time in sixteen, exactly: the bracket's arithmetic, with no simulation in it."""
    r = reach(doc(power=dict.fromkeys(FIELD, 10.0), model={"home_points": 0.0, "margin_sd": 16.0}))
    for t in FIELD[:4]:
        assert r[t] == pytest.approx([1, 0.5, 0.25, 0.125])
    for t in FIELD[4:]:
        assert r[t] == pytest.approx([0.5, 0.25, 0.125, 0.0625])


def test_rounds_add_up_and_a_first_round_game_is_the_matchup_forecast_at_the_higher_seed():
    d = doc()
    r = reach(d)
    for i, places in enumerate((8, 4, 2, 1)):
        assert sum(x[i] for x in r.values()) == pytest.approx(places, abs=1e-3)
    assert all(r[t][0] == 1 for t in FIELD[:4])
    p = expected({"power": POWER["T05"]}, {"power": POWER["T12"]}, "a", MODEL)["p_a"]
    assert r["T05"][0] == pytest.approx(p, abs=1e-4) and r["T12"][0] == pytest.approx(1 - p, abs=1e-4)
    # The quarterfinal: T01 meets the T08-T09 winner on a neutral field.
    q = [expected({"power": POWER["T01"]}, {"power": POWER[o]}, "n", MODEL)["p_a"] for o in ("T08", "T09")]
    assert r["T01"][1] == pytest.approx(r["T08"][0] * q[0] + r["T09"][0] * q[1], abs=1e-3)
    assert [g["name"] for g in d["games"]] == ["First round"] * 4 and d["champion"] is None
    assert not suite_cfb.playoff_problems(d, FIELD)


def test_finished_games_count_as_results_and_a_listed_site_is_used():
    d = doc([game("T08", "T09", 17, 24), game("T05", "T12", 31, 10)], through="2026-12-19")
    r = reach(d)
    assert r["T08"] == [0, 0, 0, 0] and r["T09"][0] == 1 and r["T12"] == [0, 0, 0, 0]
    t08 = next(t for t in d["teams"] if t["team"] == "T08")
    assert t08["out"] == "First round"
    qf = [g for g in d["games"] if g["name"] == "Quarterfinal"]
    assert {(g["a"], g["b"]) for g in qf} == {("T01", "T09"), ("T04", "T05")} and all(g["site"] == "n" for g in qf)
    # A quarterfinal the data lists as a home game is forecast with home field.
    d2 = doc([game("T08", "T09", 17, 24), game("T09", "T01", neutral=False)])
    g = next(g for g in d2["games"] if g["name"] == "Quarterfinal")
    assert g["site"] == "b" and g["p_a"] == pytest.approx(expected({"power": POWER["T01"]}, {"power": POWER["T09"]}, "b", MODEL)["p_a"], abs=1e-4)
    assert not suite_cfb.playoff_problems(d, FIELD)


def test_a_whole_bracket_names_its_champion():
    gs = [game("T08", "T09", 7, 21), game("T05", "T12", 30, 3), game("T06", "T11", 28, 14), game("T07", "T10", 10, 13),
          game("T01", "T09", 35, 10, True), game("T04", "T05", 20, 27, True), game("T02", "T10", 24, 17, True), game("T03", "T06", 31, 30, True),
          game("T01", "T05", 21, 24, True), game("T02", "T03", 14, 28, True), game("T05", "T03", 27, 20, True, date="2027-01-19")]
    d = doc(gs, through="2027-01-19")
    assert d["champion"] == "T05" and reach(d)["T05"] == [1, 1, 1, 1]
    assert sum(not t["out"] for t in d["teams"]) == 1
    assert not suite_cfb.playoff_problems(d, FIELD)
    assert cpo.summary(d, {}) == "T05 won the 2026 College Football Playoff."


def test_a_game_the_bracket_does_not_hold_stops_the_build():
    with pytest.raises(ValueError, match="does not hold"):
        doc([game("T01", "T02")])                                  # the top two seeds can meet only in the title game
    with pytest.raises(ValueError, match="does not hold"):
        doc([game("T08", "T09", 17, 24), game("T01", "T08", 30, 3)])   # a result for a team already out
    with pytest.raises(ValueError, match="outside the field"):
        doc([game("T01", "Elsewhere")])
    with pytest.raises(ValueError, match="12-team field"):
        B.document(FIELD[:11], POWER, [], MODEL, season=2026, week=1, version="", status="", through=None)


def test_from_export_seeds_by_the_committee_and_waits_for_the_field():
    rows = [{"team": t, "committee_rank": None if t == "T12" else k + 1} for k, t in enumerate(FIELD)]
    sel = {"season": 2026, "final": True, "field_size": 12, "rows": list(reversed(rows))}
    power = pd.DataFrame([{"season": 2026, "week": w, "team": t, "power": POWER[t] + w - 16} for t in FIELD for w in (15, 16)])
    games = pd.DataFrame([{"seasonType": "postseason", "homeTeam": "T08", "awayTeam": "T09", "neutralSite": False, "completed": True,
                           "homePoints": 10.0, "awayPoints": 20.0, "startDate": "2026-12-20T01:00:00.000Z"},
                          {"seasonType": "regular", "homeTeam": "T01", "awayTeam": "T02", "neutralSite": False, "completed": True,
                           "homePoints": 10.0, "awayPoints": 20.0, "startDate": "2026-11-20T01:00:00.000Z"}])
    d = B.from_export(sel, power, games, MODEL, 2026, "v", "s", None)
    assert [t["team"] for t in d["teams"]] == FIELD and d["week"] == 16
    assert d["through"] == "2026-12-19", "01:00 UTC on the 20th kicked off on the evening of the 19th, US time"
    assert reach(d)["T09"][0] == 1 and d["teams"][0]["power"] == POWER["T01"]
    assert B.from_export({**sel, "final": False}, power, games, MODEL, 2026, "v", "s", None) is None
    assert B.from_export(sel, power, games, MODEL, 2027, "v", "s", None) is None


def test_a_games_day_is_its_us_day_not_its_utc_date():
    assert B.game_day("2026-12-19T01:00:00.000Z") == "2026-12-18", "Friday 7 pm Central"
    assert B.game_day("2026-12-20T00:30:00.000Z") == "2026-12-19", "Saturday 6:30 pm Central"
    assert B.game_day("2026-12-19T17:00:00.000Z") == "2026-12-19" and B.game_day("2026-12-19T17:00:00+00:00") == "2026-12-19"


def test_the_page_and_sections_say_what_the_file_says(tmp_path):
    d = doc([game("T08", "T09", 17, 24)], through="2026-12-19", record={"n": 52, "power_right": 38, "seasons": [2014, 2025]})
    (tmp_path / "cfp_bracket.json").write_text(json.dumps(d), encoding="utf-8")
    (tmp_path / "teams.json").write_text(json.dumps([{"id": t, "slug": t.lower(), "name": t} for t in FIELD]), encoding="utf-8")
    (page,) = cpo.build(tmp_path)
    assert page["path"] == "cfb/playoff" and len(page["title"]) <= 51 and 120 <= len(page["desc"]) <= 155
    assert "T01</a>, the 1st seed, has the best chance" in page["body"] and "Through the games of December 19, 2026, 11 of the 12" in page["body"]
    assert "won 38 of 52" in page["body"] and "experimental: a reason" in page["body"] and "odds" not in page["body"].lower()
    assert "<1%" not in page["body"] and "T09</a> beat <a" in page["body"]
    s = cpo.sections(tmp_path)
    assert set(s) == {t.lower() for t in FIELD}
    assert "lost to T09 in the first round, 24–17" in s["t08"] and 'href="/cfb/playoff/"' in s["t08"]
    assert s["t01"].count("Next, in the quarterfinal: ") == 1 and "% to reach the semifinals" in s["t01"]
    assert cpo.build(tmp_path / "none") == [] and cpo.sections(tmp_path / "none") == {}


def test_the_standing_test_fails_on_doctored_copies():
    good = doc([game("T08", "T09", 17, 24)])

    def bad(f):
        d = copy.deepcopy(good)
        f(d)
        return suite_cfb.playoff_problems(d, FIELD)

    assert not bad(lambda d: None)
    assert bad(lambda d: d["teams"][0].update(seed=2))                                  # two second seeds
    assert bad(lambda d: d["teams"][5]["reach"].__setitem__(2, 0.9))                     # a chance that rises
    assert bad(lambda d: d["teams"][0]["reach"].__setitem__(3, 0.9))                     # a title round that adds past one
    assert bad(lambda d: d["teams"][1]["reach"].__setitem__(0, 0.8))                     # a bye short of the quarterfinals
    assert bad(lambda d: d["teams"][7]["reach"].__setitem__(1, 0.01))                    # alive after losing
    assert bad(lambda d: d["games"][-1].update(hi80=d["games"][-1]["lo80"] + 10))        # a range far too narrow
    assert bad(lambda d: d.update(champion="T01"))                                       # a champion before the title game
    assert suite_cfb.playoff_problems(good, FIELD[:11])                                  # a team without a page


@pytest.mark.skipif(not (DATA / "cfp_bracket.json").exists(), reason="no published playoff file")
def test_the_published_file_passes_and_makes_a_page():
    d = json.loads((DATA / "cfp_bracket.json").read_text(encoding="utf-8"))
    teams = json.loads((DATA / "teams.json").read_text(encoding="utf-8"))
    assert not suite_cfb.playoff_problems(d, [t["id"] for t in teams])
    (page,) = cpo.build(DATA)
    assert len(page["title"]) <= 51 and 120 <= len(page["desc"]) <= 155 and len(cpo.sections(DATA)) == 12
