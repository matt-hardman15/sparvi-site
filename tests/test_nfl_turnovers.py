"""The turnover analysis (NFL-TURNOVERS) on synthetic seasons: turnovers are counted from the right plays, a known share
of a start carries over, the rule's games are recovered, and the table of teams prices what is not expected to last.
The standing test must fail on a doctored copy of the published file."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import plausibility.nfl as pn
from nfl.turnovers import analysis as A
from nfl.turnovers import export as E
from sparvi.config import ROOT


def _team_games(m_true: float | None, seasons=range(2016, 2026), teams: int = 32, games: int = 16, seed: int = 2) -> pd.DataFrame:
    """Team-game rows where a team's giveaways are Poisson around its own rate (spread set so that a rate over n games
    keeps n / (n + m_true) of its gap) and its takeaways around the league's (nothing to keep). m_true None: no team differs."""
    rng = np.random.default_rng(seed)
    lam = 1.25
    sd = 0.0 if m_true is None else (lam / m_true) ** 0.5            # var(true rate) = lam / m gives kept(n) = n / (n + m)
    rows = []
    for s in seasons:
        rate = np.clip(lam + rng.normal(0, sd, teams), 0.2, None)
        for t in range(teams):
            for n in range(1, games + 1):
                give, take = rng.poisson(rate[t]), rng.poisson(lam)
                rows.append((s, f"T{t:02d}", n, n, float(take), float(give), float(take - give), rng.normal(0, 10) + 4 * (take - give)))
    return pd.DataFrame(rows, columns=["season", "team", "week", "n", "take", "give", "margin", "pts"])


def test_turnovers_are_counted_from_passes_and_runs_and_seen_from_both_sides():
    p = pd.DataFrame([
        ("g1", "A", "B", "pass", 1, 0, -4.0), ("g1", "A", "B", "run", 0, 1, -3.0), ("g1", "A", "B", "pass", 0, 0, 0.5),
        ("g1", "B", "A", "run", 0, 0, 0.1), ("g1", "B", "A", "pass", 1, 1, -5.0)],            # an interception fumbled back is one turnover
        columns=["game_id", "posteam", "defteam", "play_type", "int", "fum", "epa"]).assign(season=2025, week=1)
    p["to"] = ((p["int"] + p["fum"]) > 0).astype(int)
    sched = pd.DataFrame([{"game_id": "g1", "home_team": "A", "away_team": "B", "result": -7.0}])
    tg = A.team_games(p, sched).set_index("team")
    assert tg.loc["A", ["give", "take", "give_int", "take_int", "margin", "pts"]].tolist() == [2, 1, 1, 1, -1, -7]
    assert tg.loc["B", ["give", "take", "margin", "pts", "n"]].tolist() == [1, 2, 1, 7, 1]
    v = A.value(p)
    assert v["turnovers"] == 3 and v["turnover"] == pytest.approx(0.3 + 4.0, abs=1e-3)


def test_a_known_share_carries_over_and_none_when_teams_do_not_differ():
    tg = _team_games(24.0)
    x = A.split(tg, 8)
    give, take = A.kept(x, "give"), A.kept(x, "take")
    assert abs(give["kept"] - 8 / 32) < 0.1 and give["ci90"][0] < 8 / 32 < give["ci90"][1] and give["ci90"][0] > 0
    assert abs(take["kept"]) < 0.1 and take["ci90"][0] < 0 < take["ci90"][1]
    flat = A.kept(A.split(_team_games(None), 8), "give")
    assert flat["ci90"][0] < 0 < flat["ci90"][1]
    assert len(x) == 320 and (x["rest_games"] == 8).all() and abs(x["give_da"].mean()) < 1e-9


def test_the_rule_recovers_the_games_to_add_and_beats_the_rate_so_far():
    assert A.fit_m({k: k / (k + 30.0) for k in A.CUTS}) == pytest.approx(30.0)
    tg = _team_games(24.0, seasons=range(2016, 2046), seed=4)            # many seasons: the fit is about the method, not the noise
    m = A.fit_m({k: A.kept(A.split(tg, k), "give")["kept"] for k in A.CUTS})
    assert 15 < m < 40
    t = A.predict_test(A.split(tg, 8), 8, {"give": m, "take": 400.0})
    assert t["give"]["rule"] < t["give"]["so_far"] and t["give"]["rule_vs_so_far"]["ci90"][1] < 0 and t["give"]["rule"] <= t["give"]["league"] + 0.002
    assert abs(t["take"]["rule"] - t["take"]["league"]) < 0.01 < t["take"]["so_far"] - t["take"]["rule"]


def test_the_results_test_finds_points_that_follow_turnovers_that_do_not_last():
    tg = _team_games(None, seasons=range(2016, 2046), seed=6)            # turnovers are chance and worth four points each
    r = A.results_test(A.split(tg, 8))
    assert abs(r["points"]) < 0.15 and abs(r["turnovers"]) < 1.0      # the start says nothing about the rest, with or without them


def test_the_table_prices_what_is_not_expected_to_last():
    tg = pd.DataFrame([("A", 1, 3.0, 0.0, 2.0, 0.0), ("B", 1, 0.0, 3.0, 0.0, 2.0), ("A", 2, 1.0, 1.0, 0.0, 1.0), ("C", 2, 1.0, 1.0, 1.0, 0.0)],
                      columns=["team", "week", "take", "give", "take_int", "give_int"])
    sched = pd.DataFrame([{"home_team": "A", "away_team": "B", "result": 10.0}, {"home_team": "C", "away_team": "A", "result": 0.0}, {"home_team": "B", "away_team": "C", "result": None}])
    teams = [{"id": k, "name": f"Team {k}"} for k in "ABC"]
    rows = E.season_table(tg, sched, teams, {"take": 6.0, "give": 2.0}, 4.0)
    a = next(r for r in rows if r["id"] == "A")
    assert [r["id"] for r in rows] == ["A", "C", "B"] and (a["w"], a["l"], a["t"], a["games"], a["take"], a["give"], a["take_int"]) == (1, 0, 1, 2, 4, 1, 2)
    lg = 5 / 4                                                       # the league's takeaways (and giveaways) a team-game
    wt, wg = 2 / 8, 2 / 4
    assert a["expected"] == pytest.approx(wt * (2 - lg) - wg * (0.5 - lg), abs=1e-3)
    assert a["fade"] == pytest.approx(4 * ((1 - wt) * (2 - lg) - (1 - wg) * (0.5 - lg)), abs=0.01)
    assert sum(r["fade"] for r in rows) == pytest.approx(4 * ((1 - 1 / 7) * (0 - lg) - (1 - 1 / 3) * (3 - lg)) + a["fade"] + 4 * ((1 - 1 / 7) * (1 - lg) - (1 - 1 / 3) * (1 - lg)), abs=0.03)


FILE = ROOT / "site" / "data" / "nfl" / "turnovers.json"


def test_the_published_file_passes_and_a_doctored_one_fails():
    d = json.loads(FILE.read_text(encoding="utf-8"))
    teams = json.loads((ROOT / "site/data/nfl/teams.json").read_text(encoding="utf-8"))
    week = d["through_week"]
    assert pn.turnover_problems(d, week, teams) == []
    doctored = {
        "a takeaway nobody gave away": lambda x: x["teams"][0].update(take=x["teams"][0]["take"] + 1),
        "a team listed twice": lambda x: x["teams"].append(copy.deepcopy(x["teams"][0])),
        "a week the site has not reached": lambda x: x.update(through_week=week + 1),
        "a league that turns it over four times a game": lambda x: x["league"].update(take=4.0, give=4.0),
        "a turnover worth nine points": lambda x: x.update(cost=9.0),
        "more interceptions than takeaways": lambda x: x["teams"][3].update(take_int=x["teams"][3]["take"] + 2),
        "a rate that is not the count over the games": lambda x: x["teams"][4].update(give_pg=x["teams"][4]["give_pg"] + 0.5),
        "ten points a game from turnovers": lambda x: x["teams"][0].update(fade=10.0),
        "the most helped team shown as hurt": lambda x: x["teams"][0].update(fade=-x["teams"][0]["fade"]),
        "teams out of order": lambda x: x["teams"].reverse(),
        "a share kept of 140%": lambda x: x["cuts"][2]["take"].update(fit=1.4),
        "an estimate outside its interval": lambda x: x["cuts"][1]["give"].update(check_ci90=[0.9, 0.95]),
        "this season among the past seasons": lambda x: x["history"]["rows"][0].__setitem__(0, x["season"]),
        "seven giveaways a game in a past season": lambda x: x["history"]["rows"][5].__setitem__(4, 7.0),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(d)
        change(x)
        assert pn.turnover_problems(x, week, teams), what
