"""The transfer-class study (TV-1) on made-up teams with known answers, and the published file's standing test on
doctored copies."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import plausibility.cfb as pc
from cfb.transfer_value import export as E
from cfb.transfer_value import teams as T
from sparvi.config import ROOT


@pytest.fixture(autouse=True)
def few_draws(monkeypatch):
    monkeypatch.setattr(T.boot_teams, "__defaults__", (200, 7))


def _table(b: dict, teams=130, seasons=(2022, 2023, 2024), seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        z = {c: rng.normal(size=teams) for c in T.CLASSES}
        prev = rng.normal(0, 10, teams) + 3 * z["hs_prior3"]                 # good programs recruit better
        y = 0.5 * prev + sum(b[c] * z[c] for c in T.CLASSES) + rng.normal(0, 4, teams)
        rows.append(pd.DataFrame({"season": s, "team": [f"T{i}" for i in range(teams)], "power": y, "prev": prev, "in_n": rng.integers(0, 40, teams), **{f"z_{c}": z[c] for c in T.CLASSES}}))
    return pd.concat(rows, ignore_index=True)


def test_known_effects_are_recovered_with_the_other_classes_held():
    r = T.relation(_table({"in": 1.0, "out": -2.0, "hs_prior3": 4.0, "hs_new": 0.0}))
    for c, v in (("in", 1.0), ("out", -2.0), ("hs_prior3", 4.0), ("hs_new", 0.0)):
        assert abs(r[c]["points_per_sd"] - v) < 0.6 and r[c]["points_per_sd_ci90"][0] <= r[c]["points_per_sd"] <= r[c]["points_per_sd_ci90"][1]
    assert abs(r["hs_minus_in"]["points_per_sd"] - 3.0) < 0.8 and r["hs_minus_in"]["points_per_sd_ci90"][0] > 0


def test_a_forecast_gains_only_from_a_class_that_matters():
    b = {"in": 0.0, "out": 0.0, "hs_prior3": 4.0, "hs_new": 0.0}
    f = T.forecast(_table(b), _table(b, seasons=(2025, 2026), seed=2))
    assert f["last_hs_vs_last"]["ci90"][1] < 0 and abs(f["last_portal_vs_last"]["est"]) < 0.2


def test_class_score_and_who_counts_as_a_power_team():
    assert T.score(pd.Series([0.90, 0.85, 0.70, None])) == pytest.approx(0.15)            # below the floor or unrated: nothing
    assert T.score(pd.Series([0.90] * 40)) == pytest.approx(0.10 * T.TOP_N)
    d = pd.DataFrame({"conf": ["SEC", "Pac-12", "Pac-12", "FBS Independents", "MAC"], "season": [2025, 2023, 2025, 2025, 2025], "team": ["A", "B", "C", "Notre Dame", "D"]})
    assert T.is_power(d["conf"], d["season"], d["team"]).tolist() == [True, True, False, True, False]


def test_team_seasons_join_the_right_classes():
    rt = pd.DataFrame([(s, t, "SEC", p) for s, t, p in ((2023, "A", 1.0), (2023, "B", 2.0), (2024, "A", 5.0), (2024, "B", 6.0))], columns=["season", "team", "conf", "power"])
    portal = {2024: pd.DataFrame({"origin": ["B", "X", "A"], "destination": ["A", "A", None], "rating": [0.90, None, 0.95]})}
    rec = lambda a, b: pd.DataFrame({"committedTo": ["A", "B"], "rating": [a, b]})  # noqa: E731
    x = T.team_seasons(rt, portal, {2021: rec(0.9, 0.8), 2022: rec(0.9, 0.8), 2023: rec(0.9, 0.8), 2024: rec(0.8, 1.0)}, [2024]).set_index("team")
    assert x.loc["A", ["power", "prev", "in_n", "in_rated", "out_n"]].tolist() == [5.0, 1.0, 2, 1, 1]
    assert x.loc["A", "in"] == pytest.approx(0.10) and x.loc["A", "out"] == pytest.approx(0.15) and x.loc["B", "in"] == 0
    assert x.loc["A", "hs_prior3"] == pytest.approx(0.30) and x.loc["A", "hs_new"] == 0 and x.loc["B", "hs_new"] == pytest.approx(0.20)


def _skill(seed, spread):
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, spread, 80)
    return pd.DataFrame([{"team_to": f"T{t}", "transfer_season": s, "position": "WR", "dest_tier": "Power", "rating": 0.85, "fbs": True, "won_role": rng.random() < np.clip(0.4 + skill[t], 0.02, 0.98)}
                         for t in range(80) for s in (2021, 2022, 2023, 2024) for _ in range(8)])


def test_a_program_skill_shows_as_carry_over_and_luck_does_not():
    assert T.programs(_skill(3, 0.25))[1]["ci90"][0] > 0.3
    rows, luck = T.programs(_skill(4, 0.0))
    assert luck["ci90"][0] < 0.1 and abs(luck["r"]) < 0.3
    assert sum(r["won"] for r in rows) == pytest.approx(sum(r["expected"] for r in rows), abs=5)


def test_the_published_file_matches_the_results_and_doctored_copies_fail():
    res = json.loads(T.OUT.read_text(encoding="utf-8"))
    assert set(res["budget"]) == {"season", "teams", "unmatched", "r", "r_with_last", "r_given_last", "points_per_10m", "points_per_10m_given_last"}   # no team's budget
    d = json.loads((ROOT / pc.CLASSES_FILE).read_text(encoding="utf-8"))
    ids = [t["id"] for t in json.loads((ROOT / "site/data/cfb/teams.json").read_text(encoding="utf-8"))]
    assert d == json.loads(json.dumps(E.document(res))) and E.numbers(res)
    assert pc.transfer_class_problems(d, ids) == []
    doctored = {
        "a team twice": lambda x: x["teams"].append(copy.deepcopy(x["teams"][0])),
        "a team that does not exist": lambda x: x["teams"][0].update(team="Nowhere State"),
        "a change that is not the difference": lambda x: x["teams"][0].update(change=x["teams"][0]["change"] + 3),
        "ranks swapped": lambda x: [x["teams"][i].update(in_rank=r) for i, r in ((0, x["teams"][1]["in_rank"]), (1, x["teams"][0]["in_rank"]))],
        "more rated than added": lambda x: x["classes"][0].update(in_rated=99),
        "a class worth twenty points": lambda x: x["relation"]["fbs"]["all"]["in"].update(points=20, ci90=[18, 22]),
        "an estimate outside its interval": lambda x: x["relation"]["power4"]["fit"]["out"].update(points=4),
        "seasons that do not add up": lambda x: x["relation"]["fbs"]["fit"].update(team_seasons=1),
        "more roles won than transfers": lambda x: x["programs"]["rows"][0].update(won=500),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(d)
        change(x)
        assert pc.transfer_class_problems(x, ids), what
