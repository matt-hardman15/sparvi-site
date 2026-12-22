"""The recent-form analysis (NFL-FORM) on synthetic seasons: a team's numbers are weighted by plays and split at the
right game, a league where every game counts the same shows no extra weight on recent ones, a league where teams change
during the season shows it, and the table of teams follows the weights. The standing test must fail on a doctored copy
of the published file."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import plausibility.nfl as pn
from nfl.recent_form import analysis as A
from nfl.recent_form import export as E
from sparvi.config import ROOT


def _season_files(tmp_path, drift: float, seasons=range(2016, 2024), teams: int = 32, games: int = 17, seed: int = 4):
    """Per-game files in the site's shape. A team's level starts at its own value and moves by `drift` a game (0: one
    level all season, so every game says the same about the rest). Points follow the game's net EPA per play."""
    rng = np.random.default_rng(seed)
    for s in seasons:
        out = {}
        for t in range(teams):
            level, log = rng.normal(0, 0.08), []
            for g in range(1, games + 1):
                level += rng.normal(0, drift)
                off, de = level / 2 + rng.normal(0, 0.12), -level / 2 + rng.normal(0, 0.12)
                margin = int(round(38 * (off - de) + rng.normal(0, 6)))
                log.append({"week": g + (g > 9), "off_epa": off, "off_plays": int(rng.integers(55, 75)), "def_epa": de, "def_plays": int(rng.integers(55, 75)),
                            "pf": 24 + margin, "pa": 24})
            out[f"T{t:02d}"] = log
        (tmp_path / f"team_games_{s}.json").write_text(json.dumps({"season": s, "teams": out}), encoding="utf-8")
    return tmp_path


def test_numbers_are_weighted_by_plays_and_split_at_the_cut(tmp_path):
    log = [{"week": w, "off_epa": o, "off_plays": n, "def_epa": 0.0, "def_plays": 60, "pf": 20 + int(100 * o), "pa": 20}
           for w, o, n in [(1, 0.4, 50), (2, 0.0, 100), (3, 0.1, 60), (5, 0.1, 60), (6, 0.1, 60), (7, 0.3, 60), (8, 0.0, 60), (9, 0.0, 60), (10, 0.0, 60), (11, 0.0, 60)]]
    (tmp_path / "team_games_2020.json").write_text(json.dumps({"season": 2020, "teams": {"AAA": log}}), encoding="utf-8")
    tg = A.games(2020, tmp_path)
    assert list(tg["g"]) == list(range(1, 11))                                     # the bye in week 4 does not count as a game
    assert A.net(tg[tg["g"] <= 2]) == pytest.approx(0.4 * 50 / 150)                # plays, not games, are the weights
    x = A.split(tg, 6, recent=4, min_rest=4).iloc[0]
    assert x["all"] == pytest.approx((0.4 * 50 + 0.3 * 60 + 0.3 * 60) / 390) and x["recent"] == pytest.approx(0.6 * 60 / 240)
    assert x["rest"] == pytest.approx(0.0) and x["rest_games"] == 4 and x["gap"] == pytest.approx(x["recent"] - x["all"])
    assert A.split(tg, 7, recent=4, min_rest=4).empty                              # three games left: not counted


def test_a_league_where_every_game_counts_the_same_gives_no_weight_to_the_gap(tmp_path):
    x = A.table(pd.concat([A.games(s, _season_files(tmp_path, drift=0.0)) for s in range(2016, 2024)], ignore_index=True))
    b = A.ols(x, ["all", "gap"])
    assert A.r(x, "all") > A.r(x, "recent") + 0.03 and abs(b[2]) < 0.15 * b[1]


def test_a_league_where_teams_change_puts_weight_on_recent_games(tmp_path):
    x = A.table(pd.concat([A.games(s, _season_files(tmp_path, drift=0.05)) for s in range(2016, 2024)], ignore_index=True))
    b = A.ols(x, ["all", "gap"])
    assert b[2] > 0.3 * b[1]
    lo, hi = A.boot(x, lambda d: float(A.ols(d, ["all", "gap"])[2]), n=200)
    assert 0 < lo < b[2] < hi


def test_the_test_scores_weights_on_rows_they_were_not_fitted_on(tmp_path):
    x = A.table(pd.concat([A.games(s, _season_files(tmp_path, drift=0.0)) for s in range(2016, 2024)], ignore_index=True))
    fit, check = x[x["season"] < 2021], x[x["season"] >= 2021]
    t = A.test(A.weights(fit), check)
    assert t["all"] < t["recent"] < t["league"] and abs(t["both_vs_all"]["est"]) < 0.1 and t["all_vs_league"]["est"] < 0
    assert t["rows"] == len(check) and t["recent_vs_all"]["est"] == pytest.approx(t["recent"] - t["all"], abs=0.002)


def test_the_table_follows_the_weights_and_lists_the_hottest_team_first(tmp_path):
    data = _season_files(tmp_path, drift=0.0, seasons=[2024], teams=4, games=9)
    teams = [{"id": f"T{t:02d}", "name": f"Team {t}"} for t in range(4)]
    w = {"all": [0.0, 40.0], "recent": [0.0, 25.0], "both": [0.5, 40.0, 5.0]}
    rows = E.season_table(A.games(2024, data), teams, w)
    assert [r["gap"] for r in rows] == sorted((r["gap"] for r in rows), reverse=True) and {r["games"] for r in rows} == {9}
    for r in rows:
        assert r["exp"] == pytest.approx(0.5 + 40 * r["all"] + 5 * r["gap"], abs=0.06) and r["exp_recent"] == pytest.approx(25 * r["recent"], abs=0.06)
        assert r["w"] + r["l"] + r["t"] == 9 and r["from_week"] == 6               # games 6 to 9 are weeks 6, 7, 8 and 9: the bye comes after week 9


FILE = ROOT / "site" / "data" / "nfl" / "recent_form.json"


def test_the_published_file_passes_and_a_doctored_one_fails():
    d = json.loads(FILE.read_text(encoding="utf-8"))
    teams = json.loads((ROOT / "site/data/nfl/teams.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "site/data/nfl/meta.json").read_text(encoding="utf-8"))
    games = json.loads((ROOT / f"site/data/nfl/team_games_{d['season']}.json").read_text(encoding="utf-8"))["teams"]
    args = (meta["season"], meta["last_week"], teams, games)
    assert pn.form_problems(d, *args) == []
    doctored = {
        "a season number that is not the game log's": lambda x: x["teams"][0].update(all=x["teams"][0]["all"] + 0.05, gap=x["teams"][0]["gap"] - 0.05),
        "a last four that is not the last four": lambda x: x["teams"][1].update(recent=x["teams"][1]["recent"] + 0.05, gap=x["teams"][1]["gap"] + 0.05),
        "a gap that is not the difference": lambda x: x["teams"][2].update(gap=x["teams"][2]["gap"] + 0.02),
        "a team listed twice": lambda x: x["teams"].append(copy.deepcopy(x["teams"][0])),
        "a week the site has not reached": lambda x: x.update(through_week=meta["last_week"] + 1),
        "a win nobody lost": lambda x: x["teams"][3].update(w=x["teams"][3]["w"] + 1, l=x["teams"][3]["l"] - 1),
        "an expected margin the weights do not give": lambda x: x["teams"][4].update(exp=x["teams"][4]["exp"] + 3),
        "a team a point a play better than the league": lambda x: x["teams"][5].update(all=1.0),
        "teams out of order": lambda x: x["teams"].reverse(),
        "a correlation of 0.95": lambda x: x["fit"].update(r_all=0.95),
        "an estimate outside its interval": lambda x: x["check"].update(slope_gap_ci90=[20.0, 30.0]),
        "a difference that is not the two correlations'": lambda x: x["fit"].update(r_diff=0.3, r_diff_ci90=[0.2, 0.4]),
        "weights that turn a good team into a bad one": lambda x: x["weights"].update(all=[0.0, -38.0]),
        "a miss of a point a game": lambda x: x["test"].update(all=1.0),
        "the league average beating the season": lambda x: x["test"].update(league=4.0),
        "this season among the past seasons": lambda x: x["history"]["rows"][0].__setitem__(0, meta["season"]),
        "a past team sixty points a game from even": lambda x: x["history"]["rows"][5].__setitem__(4, 60.0),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(d)
        change(x)
        assert pn.form_problems(x, *args), what
