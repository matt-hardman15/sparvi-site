"""The transfer price study (TV-2) on made-up players with known answers, and the published file's standing test on
doctored copies."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import plausibility.cfb as pc
from cfb.transfer_value import value as V
from cfb.transfer_value import value_export as E
from sparvi.config import ROOT


def _players(n=60, seed=1, by="rating") -> pd.DataFrame:
    """Every class and position alike. The return follows `by` (rating or prior_vor) and nothing else."""
    rng, rows = np.random.default_rng(seed), []
    for t in range(2021, 2026):
        for g in V.GROUPS:
            for i in range(n):
                z = {"rating": rng.normal(), "prior_vor": rng.normal()}
                vor = 5 * z[by] + rng.normal(0, 2)
                rows.append({"player_id": f"{t}{g}{i}", "player": f"P{t}{g}{i}", "group": g, "transfer_season": t, "team_from": "A", "team_to": "B", "dest_tier": "Power" if i % 2 else "G5", "from_tier": "G5",
                             "won_role": vor > 3, "success": vor > 6, "played": True, "share": 0.3, "volume": 50, "vor": vor, "rating": 0.85 + 0.03 * z["rating"], "prior_vor": z["prior_vor"], "prior_share": rng.random(),
                             "prior_won_role": i % 3 == 0, "year2_seen": t < 2025, "stayed": t < 2025 and i % 2 == 0, "vor_2": vor + 1 if t < 2025 and i % 2 == 0 else np.nan, "won_role_2": vor > 3, "earlier_transfer": (i % 4 == 0) if t > 2022 else None})
    return V.rank_tiers(pd.DataFrame(rows))


def test_ranks_are_within_position_and_class_and_unrated_players_fall_last():
    d = V.rank_tiers(pd.DataFrame({"transfer_season": [2025] * 4 + [2024], "group": ["QB", "QB", "QB", "RB", "QB"], "rating": [0.9, 0.9, None, 0.7, 0.5]}))
    assert d["rank"].tolist()[:2] == [1, 1] and pd.isna(d["rank"][2]) and d["rank"][3] == 1 and d["rank"][4] == 1
    assert d["tier"].tolist() == ["top10", "top10", "rest", "top10", "top10"]


def test_return_per_million_uses_the_middle_of_the_range():
    d, price = _players(), V.bands()
    q = V.positions(d, price)["QB"]
    lo, hi = price["QB"]["ESPN 2025 typical"]
    assert q["price"]["ESPN 2025 typical"]["per_million"] == pytest.approx(q["vor"]["est"] / ((lo + hi) / 2e6), abs=0.06)
    assert set(price) == set(V.GROUPS) and all(s in price[g] for g in V.GROUPS for s in V.SURVEYS)
    same = {g: {s: [1_000_000, 1_000_000] for s in V.SURVEYS} for g in V.GROUPS}              # alike positions at one price: no lead
    assert V.contrasts(d, same)["ESPN 2025 typical"]["RB"]["ci90"][0] < 0 < V.contrasts(d, same)["ESPN 2025 typical"]["RB"]["ci90"][1]


def test_the_signal_that_drives_the_return_is_the_one_found():
    rank, last = V.signals(_players(by="rating"), boot=200), V.signals(_players(by="prior_vor"), boot=200)
    assert rank["r"]["ranking"]["est"] > 0.8 and rank["last_minus_ranking"]["ci90"][1] < 0
    assert last["r"]["last season"]["est"] > 0.8 and last["last_minus_ranking"]["ci90"][0] > 0


def test_named_players_are_held_to_earlier_classes_only():
    d = _players()
    rows, _ = V.named(d)
    want = d[(d["transfer_season"] < 2025) & (d["group"] == "QB") & (d["tier"] == "top10")]["vor"].mean()
    assert {r["expected"] for r in rows if r["pos"] == "QB" and r["tier"] == "top10"} == {round(want, 1)}
    later = d.assign(vor=np.where(d["transfer_season"] == 2025, d["vor"] + 50, d["vor"]))
    assert {r["expected"] for r in V.named(later)[0]} == {r["expected"] for r in rows}
    assert all(r["pid"].startswith("2025") for r in rows)


def test_second_season_gain_and_no_repeat_penalty_where_there_is_none():
    s = V.second(_players())
    assert s["change"]["est"] == pytest.approx(1.0) and s["n"] == 4 * 4 * 60                   # the last class has no second season
    assert s["again"]["vor_diff"]["ci90"][0] < 0 < s["again"]["vor_diff"]["ci90"][1]


def test_the_published_file_matches_the_results_and_doctored_copies_fail():
    res = json.loads(V.OUT.read_text(encoding="utf-8"))
    d = json.loads((ROOT / pc.PRICE_FILE).read_text(encoding="utf-8"))
    ids = [t["id"] for t in json.loads((ROOT / "site/data/cfb/teams.json").read_text(encoding="utf-8"))]
    assert d == json.loads(json.dumps(E.document(res, E.predicted()))) and E.numbers(res) and E.predict_numbers(E.predicted())
    assert pc.transfer_price_problems(d, ids) == []
    doctored = {
        "a pay figure beside a name": lambda x: x["players"][0].update(price=2_000_000),
        "a player twice": lambda x: x["players"].append(copy.deepcopy(x["players"][0])),
        "a team that does not exist": lambda x: x["players"][0].update(team="Nowhere State"),
        "a return no one has had": lambda x: x["players"][0].update(vor=900, diff=900 - x["players"][0]["expected"]),
        "a difference that is not the difference": lambda x: x["players"][0].update(diff=x["players"][0]["diff"] + 5),
        "a role with no plays": lambda x: next(r for r in x["players"] if r["won_role"]).update(share=0),
        "an average of three players": lambda x: x["tiers"]["all"]["QB"]["top10"].update(n=3),
        "groups that do not add up": lambda x: x.update(n=x["n"] + 1),
        "a split that is not a split": lambda x: x["halves"]["projected"]["QB"].update(n_high=150),
        "a gap that is not the gap": lambda x: x["halves"]["last_role"]["WR"]["gap"].update(est=9),
        "a price in thousands": lambda x: x["positions"]["QB"]["price"]["ESPN 2025 typical"].update(low=1000, high=2000),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(d)
        change(x)
        assert pc.transfer_price_problems(x, ids), what
