"""The New Year's analysis (CBB-NONCONF) on synthetic seasons: a measure that sees a team's strength beats one that sees
only its wins against an uneven schedule, a measure that only tells conferences apart scores nothing, what the record
adds once the rating is known is found to be nothing when it is nothing, and the leader counts are counted. Then the
export on the committed results: its claims hold, a claim that stops holding is refused, the table keeps after
January 1, and the standing test fails on a doctored copy."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import plausibility.cbb as pc
from cbb.nonconf import analysis as A
from cbb.nonconf import export as E
from sparvi.config import ROOT
from sparvi.io import SchemaError, StaleProse


def _teams(seasons=(2022, 2023, 2024, 2025), confs: int = 12, size: int = 10, seed: int = 5, schedule_sd: float = 6.0) -> pd.DataFrame:
    """Team-season rows as analysis.team_rows gives them. A team's true strength is its conference's level plus its own;
    its rating sees that strength with a little noise; its early margin and record see strength less the strength of a
    schedule that differs team by team; its conference results depend on its strength within the league only."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        for c in range(confs):
            level = rng.normal(0, 8)
            for t in range(size):
                own = rng.normal(0, 6)
                sched = rng.normal(0, schedule_sd)                       # how hard its first two months were
                margin = 0.7 * (level + own - sched) + rng.normal(0, 3)
                record = float(np.clip(0.5 + margin / 30 + rng.normal(0, 0.06), 0, 1))
                conf_margin = 0.65 * own + rng.normal(0, 3.5)
                rows.append({"season": s, "team": 1000 * c + t, "conference": f"C{c}", "games_before": 12, "games_after": 17,
                             "record": record, "margin": margin, "rating": level + own + rng.normal(0, 2),
                             "prior": level + 0.5 * own + rng.normal(0, 4), "conf_margin": conf_margin,
                             "conf_win": float(np.clip(0.5 + conf_margin / 25, 0, 1)), "conf_games": 18,
                             "conf_record": float(np.clip(0.5 + conf_margin / 25 + rng.normal(0, 0.03), 0, 1))})
    return pd.DataFrame(rows)


def test_the_rating_beats_the_record_when_schedules_differ_and_not_when_they_do_not():
    d = A.describe(_teams())
    m = d["measures"]
    assert m["rating"]["r"] > m["margin"]["r"] > m["record"]["r"] and m["rating"]["r"] > 0.7
    assert m["record"]["rating_less"]["ci90"][0] > 0 and m["rating"]["ci90"][0] < m["rating"]["r"] < m["rating"]["ci90"][1]
    assert d["teams"] == 480 and d["conferences"] == 48 and 0.5 < d["slope"]["per_point"] < 0.75
    even = A.describe(_teams(schedule_sd=0.0))["measures"]            # one schedule for everyone: the margin sees what the rating sees
    assert even["rating"]["r"] - even["margin"]["r"] < m["rating"]["r"] - m["margin"]["r"]


def test_a_measure_that_only_tells_conferences_apart_scores_nothing():
    t = _teams()
    t["rating"] = t.groupby(["season", "conference"])["rating"].transform("mean") + np.random.default_rng(1).normal(0, 1e-9, len(t))
    assert abs(A.describe(t)["measures"]["rating"]["r"]) < 0.1


def test_the_record_adds_nothing_given_the_rating_when_it_holds_nothing_more():
    d = A.describe(_teams())
    p = d["partial"]
    assert p["record_given_rating"]["ci90"][0] < 0.05 and abs(p["record_given_rating"]["r"]) < 0.1 and p["rating_given_record"]["r"] > 0.5
    over, mid, under = d["bands"]
    assert over["d_record"] > 0 > under["d_record"] and over["d_conf_margin"] < mid["d_conf_margin"] < under["d_conf_margin"]
    assert over["teams"] + mid["teams"] + under["teams"] == d["teams"]


def test_the_leader_counts_are_counted_with_ties_at_the_top():
    t = pd.DataFrame({"season": 2022, "conference": ["A"] * 3 + ["B"] * 3, "team": range(6),
                      "rating": [9.0, 5.0, 1.0, 4.0, 8.0, 2.0], "record": [0.7, 0.9, 0.5, 0.9, 0.6, 0.5], "margin": 0.0,
                      "conf_record": [0.8, 0.8, 0.2, 0.5, 0.9, 0.1]})
    x = A.leaders(t)
    # A: the rating's leader (team 0) and the record's (team 1) tie for the best conference record. B: only the rating's does.
    assert (x["conferences"], x["rating"], x["record"], x["same_team"]) == (2, 2, 1, 0) and x["rating_top3"] == 2


def test_team_rows_count_only_games_on_the_right_side_of_january_1():
    g = pd.DataFrame([
        (1, 2022, "2021-12-20", 10, 11, True, "regular", "REG", 8.0), (2, 2022, "2021-12-30", 10, 12, False, "regular", "REG", -3.0),
        (3, 2022, "2022-01-01", 10, 11, True, "regular", "REG", 5.0), (4, 2022, "2022-03-10", 10, 11, True, "regular", "TRNMNT", 20.0),
        (5, 2022, "2022-01-08", 11, 10, True, "regular", "REG", 1.0)],
        columns=["game_id", "season", "date", "home", "away", "conference_game", "season_type", "site_type", "margin"])
    g["date"] = pd.to_datetime(g["date"])
    conf = pd.DataFrame({"season": 2022, "team": [10, 11, 12], "conference": "A"})
    ratings = {2022: pd.DataFrame({"team": [10, 11, 12], "rating": [3.0, 1.0, 0.0], "prior": [2.0, np.nan, 0.0]})}
    was = (A.MIN_BEFORE, A.MIN_AFTER, A.MIN_TEAMS)
    A.MIN_BEFORE, A.MIN_AFTER, A.MIN_TEAMS = 1, 1, 1
    try:
        t = A.team_rows(g, conf, ratings).set_index("team")
    finally:
        A.MIN_BEFORE, A.MIN_AFTER, A.MIN_TEAMS = was
    ten = t.loc[10]
    assert (ten["games_before"], ten["record"], ten["margin"]) == (2, 0.5, 2.5)          # the two December games
    assert (ten["games_after"], ten["conf_margin"]) == (2, 2.0)                           # Jan 1 and Jan 8; not the tournament game
    assert ten["conf_games"] == 3 and 12 not in t.index                                  # team 12 has no conference game after


def _ratings() -> dict:
    return json.loads((ROOT / "site/data/cbb/ratings.json").read_text(encoding="utf-8"))


def test_the_export_on_the_committed_results_and_the_table_keeps_after_january_1():
    r = _ratings()
    cut = A.cut_of(r["season"])
    doc = E.document(r, cut - pd.Timedelta(days=2), None)
    n = E.numbers(doc)
    assert all(isinstance(v, str) and v for v in n.values()) and n["nc_r_rating"] > n["nc_r_margin"] > n["nc_r_record"]
    res = E.results()
    assert len(doc["points"]) == res["fit"]["teams"] + res["check"]["teams"] and doc["now"]["frozen"] is False
    gaps = [t["gap"] for t in doc["now"]["teams"]]
    assert gaps == sorted(gaps, reverse=True) and int(n["nc_now_over"]) == sum(g >= E.GAP for g in gaps)
    later = copy.deepcopy(r)
    later["through"] = f"{r['season']}-01-09"
    for t in later["teams"]:
        t["w"] += 3                                                  # a week of conference games must not reach the table
    kept = E.document(later, cut + pd.Timedelta(days=9), doc)
    assert kept["now"]["frozen"] is True and kept["now"]["teams"] == doc["now"]["teams"] and kept["now"]["through"] == doc["now"]["through"]
    assert E.document(later, cut, doc)["now"]["frozen"] is False       # New Year's morning itself is still made fresh
    with pytest.raises(SchemaError):
        E.document(later, cut + pd.Timedelta(days=9), None)
    assert pc.nonconf_problems(doc, r["teams"]) == [] and pc.nonconf_problems(kept, later["teams"]) == []


def test_a_claim_that_stops_holding_is_refused(monkeypatch):
    doc = E.document(_ratings(), A.cut_of(_ratings()["season"]) - pd.Timedelta(days=2), None)
    res = E.results()
    doctored = {
        "the record ahead of the margin": lambda x: x["fit"]["measures"]["record"].update(r=0.75),
        "a lead over the record that could be chance": lambda x: x["check"]["measures"]["record"]["rating_less"].update(ci90=[-0.02, 0.2]),
        "a record that adds a lot": lambda x: x["fit"]["partial"]["record_given_rating"].update(r=0.3),
        "flattered teams that finish above average": lambda x: x["check"]["bands"][0].update(d_conf_margin=1.5),
        "a record far ahead of last season's rating": lambda x: x["fit"]["measures"]["prior"].update(r=0.4),
        "a conference season mostly settled": lambda x: x["fit"].update(unexplained=0.2),
        "a leader who nearly always wins": lambda x: x["fit"]["leaders"].update(rating=110),
        "a check season where the rating's leader did better": lambda x: x["check"]["leaders"].update(rating=20),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(res)
        change(x)
        monkeypatch.setattr(E, "results", lambda x=x: x)
        with pytest.raises(StaleProse):
            E.numbers(doc)
        assert what


def test_the_standing_test_fails_a_doctored_copy():
    r = _ratings()
    d = E.document(r, A.cut_of(r["season"]) - pd.Timedelta(days=2), None)
    assert pc.nonconf_problems(d, r["teams"]) == []
    big = next(i for i, t in enumerate(d["now"]["teams"]) if t["of"] >= 10)
    doctored = {
        "a correlation outside its interval": lambda x: x["measures"][2]["fit"].update(r=0.9),
        "a correlation of 0.99": lambda x: x["measures"][2]["check"].update(r=0.99, ci90=[0.98, 0.995]),
        "a team 80 points a game from its conference": lambda x: x["points"][5].__setitem__(5, 80.0),
        "points from a season not listed": lambda x: x["points"][0].__setitem__(0, 2019),
        "differences that do not average zero": lambda x: [p.__setitem__(3, p[3] + 2) for p in x["points"] if p[0] == 2023],
        "a correlation the points do not give": lambda x: [p.__setitem__(1, -p[1]) for p in x["points"] if p[0] == x["check"]],
        "a team listed twice": lambda x: x["now"]["teams"][1].update(slug=x["now"]["teams"][0]["slug"]),
        "a record the ratings page does not show": lambda x: x["now"]["teams"][0].update(w=x["now"]["teams"][0]["w"] + 4),
        "a rank past the end of its conference": lambda x: x["now"]["teams"][big].update(rate_rank=40),
        "gaps that do not cancel within a conference": lambda x: x["now"]["teams"][big].update(gap=x["now"]["teams"][big]["gap"] + 1 if big == 0 else x["now"]["teams"][big]["gap"] - 0.5),
        "a table out of order": lambda x: x["now"]["teams"].reverse(),
        "only three measures": lambda x: x["measures"].pop(),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(d)
        change(x)
        assert pc.nonconf_problems(x, r["teams"]), what
