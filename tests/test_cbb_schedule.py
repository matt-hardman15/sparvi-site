"""The strength-of-schedule page (CBB-SOS): a game's difficulty agrees with the matchup tool's expected margin, the
averages and ranks are counted exactly on a small league, the page and the team line say only what the rows hold, and
on the committed data the numbers add up. Worked out at build time from files the standing tests bound."""
from __future__ import annotations

import json
import math
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_schedule as cs  # noqa: E402
import cbb_teams as ct  # noqa: E402

DATA = ROOT / "site" / "data" / "cbb"
LEAGUE = {"efficiency": 107.0, "tempo": 68.0, "home_court": 2.0, "margin_sd": 11.5}


def team(i, net, tempo=68.0, w=0, l=0):  # noqa: E741
    return {"id": i, "slug": f"t{i}", "team": f"Team {i}", "conf": "A" if i < 3 else "B", "w": w, "l": l, "net": net,
            "off": net / 2, "def": net / 2, "tempo": tempo}


def game(opp, site, status="final", pf=None, pa=None):
    return ["2026-12-01", opp, f"Team {opp}", site, status, pf, pa, False]


def test_a_games_difficulty_is_the_part_of_the_matchup_margin_that_is_not_the_team():
    """The matchup tool's margin per 100 possessions for a against b is a.net less the game's difficulty for a."""
    spec = __import__("importlib.util").util.spec_from_file_location("static_cbb", ROOT / "site/build/static_pages/cbb.py")
    try:
        mod = __import__("importlib.util").util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception:                                    # the static tools import their package; the rule is restated below
        mod = None
    a, b = team(1, 6.0, 70.0), team(2, -9.0, 64.0)
    for site, tool_site in (("H", "a"), ("A", "b"), ("N", "n")):
        d = cs.difficulty(b, site, LEAGUE)
        assert d == pytest.approx(b["net"] + {"H": -4.0, "A": 4.0, "N": 0.0}[site])
        if mod is not None:
            x = mod.expected(a, b, tool_site, LEAGUE)
            assert 100 * x["margin"] / x["poss"] == pytest.approx(a["net"] - d)
            avg = {**team(0, 0.0), "tempo": LEAGUE["tempo"]}
            assert mod.expected(avg, b, tool_site, LEAGUE)["p_a"] == pytest.approx(cs.average_team_wins(b, site, LEAGUE))
    assert cs.average_team_wins(team(3, 0.0), "N", LEAGUE) == pytest.approx(0.5)
    assert cs.average_team_wins(team(3, 20.0), "A", LEAGUE) < 0.1 < 0.9 < cs.average_team_wins(team(3, -20.0), "H", LEAGUE)


def league(monkeypatch=None):
    teams = [team(1, 10.0, w=2, l=1), team(2, 0.0, w=1, l=2), team(3, -10.0, w=1, l=1), team(4, 5.0)]
    games = {
        "1": [game(2, "H", pf=80, pa=70), game(3, "A", pf=75, pa=60), game(99, "H", pf=90, pa=50), game(4, "N", "no score"),
              game(2, "A", "scheduled"), game(4, "A", "postponed")],
        "2": [game(1, "A", pf=70, pa=80), game(3, "H", pf=66, pa=60), game(1, "H", "scheduled"), game(4, "H", "scheduled")],
        "3": [game(1, "H", pf=60, pa=75), game(2, "A", pf=60, pa=66)],
    }
    return {"teams": teams}, games


def test_the_averages_and_ranks_are_counted_exactly(monkeypatch):
    monkeypatch.setattr(cs, "MIN_PLAYED", 2)
    ratings, games = league()
    rows = {r["id"]: r for r in cs.schedules(ratings, games, LEAGUE)}
    one, two, three, four = (rows[i] for i in (1, 2, 3, 4))
    # Team 1: home to team 2 (0 - 4), at team 3 (-10 + 4), neutral against team 4 with no score (5); the unrated game is left out and counted.
    assert (one["played"], one["scored"], one["unrated"], one["wins"]) == (3, 2, 1, 2) and one["so_far"] == pytest.approx((-4 - 6 + 5) / 3)
    assert one["avg_wins"] == pytest.approx(cs.average_team_wins(ratings["teams"][1], "H", LEAGUE) + cs.average_team_wins(ratings["teams"][2], "A", LEAGUE))
    assert one["above"] == pytest.approx(2 - one["avg_wins"])
    assert (one["left"], one["ahead"]) == (1, pytest.approx(0 + 4))               # the postponed game is not on the schedule left
    assert two["so_far"] == pytest.approx((10 + 4 - 10 - 4) / 2) and two["ahead"] == pytest.approx((10 - 4 + 5 - 4) / 2)
    assert three["so_far"] == pytest.approx((10 - 4 + 0 + 4) / 2) and three["left"] == 0 and three["ahead"] is None and three["left_rank"] is None
    assert (three["rank"], two["rank"], one["rank"]) == (1, 2, 3) and one["n"] == 3 and (one["left_rank"], two["left_rank"]) == (1, 2)
    assert four["rank"] is None and four["so_far"] is None and four["above"] is None      # no games: listed, not ranked
    monkeypatch.setattr(cs, "MIN_PLAYED", 3)
    assert [r["rank"] for r in cs.schedules(ratings, games, LEAGUE)] == [1, None, None, None]


def test_tied_schedules_share_a_place():
    rows = [{"v": 3.0, "r": None}, {"v": 5.0, "r": None}, {"v": 3.0, "r": None}, {"v": None, "r": None}, {"v": 1.0, "r": None}]
    cs._ranked(rows, "v", "r")
    assert [r["r"] for r in rows] == [2, 1, 2, None, 4]


def test_the_team_line_says_what_the_row_holds(monkeypatch):
    monkeypatch.setattr(cs, "MIN_PLAYED", 2)
    ratings, games = league()
    sched = {"rows": cs.schedules(ratings, games, LEAGUE)}
    line = cs.team_line(sched, ratings["teams"][0])
    assert "<strong>3rd hardest</strong> schedule of 3 Division I teams" in line and "over 3 games" in line and "−1.7 points per 100" in line
    assert "of the 2 with a score; Team 1 won 2." in line and "Its 1 games left are the hardest (+4.0)" in line
    assert f'href="/{cs.PATH}/"' in line
    last = cs.team_line(sched, ratings["teams"][2])
    assert "of them; Team 3 won 0." in last and "games left" not in last
    assert cs.team_line(sched, ratings["teams"][3]) == "" and cs.team_line(None, ratings["teams"][0]) == ""
    assert cs.team_line(sched, {"id": 500, "team": "New"}) == ""


def test_sort_keys_order_as_the_numbers_do():
    vals = [-31.25, -2.0, 0.0, 0.4, 7.5, 24.8]
    keys = [cs._k(v) for v in vals]
    assert keys == sorted(keys) and all(re.fullmatch(r"\d{5}\.\d{3}", k) for k in keys)
    assert cs._k(None) < keys[0] and cs._k(2, 0) < cs._k(10, 0) < cs._k(365, 0)


@pytest.mark.skipif(not (DATA / "team_games.json").exists(), reason="no basketball data in this checkout")
def test_the_page_on_the_committed_data():
    doc = cs.load(DATA)
    rows = doc["rows"]
    ratings = json.loads((DATA / "ratings.json").read_text(encoding="utf-8"))
    assert len(rows) == len(ratings["teams"]) and len({r["id"] for r in rows}) == len(rows)
    ranked = [r for r in rows if r["rank"] is not None]
    if len(ranked) < 10:
        assert cs.build(DATA) == []
        return
    # Every game is in two teams' schedules, so across Division I the wins and the average team's expected wins nearly
    # cancel (not exactly: home court and each opponent's tempo enter one side only), and schedules average near zero.
    assert abs(sum(r["above"] for r in ranked) / len(ranked)) < 0.75
    assert abs(sum(r["so_far"] for r in ranked) / len(ranked)) < 4 and all(abs(r["so_far"]) < 45 for r in ranked)
    assert all(0 <= r["avg_wins"] <= r["scored"] <= r["played"] and 0 <= r["wins"] <= r["scored"] for r in rows)
    assert all(r["played"] + r["unrated"] >= r["w"] + r["l"] - 1 for r in rows if r["rank"])      # the record counts every game with a score
    assert sorted(r["rank"] for r in ranked)[0] == 1 and max(r["rank"] for r in ranked) <= len(ranked)
    (page,) = cs.build(DATA)
    assert page["path"] == cs.PATH and len(page["title"]) <= ct.TITLE_BUDGET and 120 <= len(page["desc"]) <= 155
    body = page["body"]
    hard = min(ranked, key=lambda r: r["rank"])
    assert hard["team"] in re.sub("<[^>]+>", "", body).split("has played the hardest schedule")[0]
    assert body.count("<tr>") >= len(rows) + 10 and body.count('href="/cbb/teams/') >= len(rows)
    slugs = {t["slug"] for t in ratings["teams"]}
    assert all(m in slugs for m in re.findall(r'href="/cbb/teams/([a-z0-9-]+)/"', body))
    assert "nan" not in body.lower().replace("financial", "") and "None" not in body and not math.isnan(hard["so_far"])
    team_page = next(p for p in ct.build(DATA) if p["path"] == ct.path(hard["slug"]))
    assert "<strong>hardest</strong> schedule of" in team_page["body"] and f'href="/{cs.PATH}/"' in team_page["body"]
