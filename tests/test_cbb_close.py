"""The close-games analysis (CBB-CLOSE) on synthetic seasons: close games are counted from both sides and split at
February 1; when winning close games is chance the early record says nothing about the later one, and when a team
carries a real edge in them the analysis finds it. Then the export on the committed results: its claims hold, a claim
that stops holding is refused, a team's close record is counted from its games, and the standing test fails on a
doctored copy."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import plausibility.cbb as pc
from cbb.close import analysis as A
from cbb.close import export as E
from sparvi.config import ROOT
from sparvi.io import StaleProse


def _rows(edge_sd: float, seasons=(2022, 2023, 2024, 2025), teams: int = 200, seed: int = 3) -> pd.DataFrame:
    """Team-season rows as analysis.team_rows gives them. A team wins each close game with probability 0.5 plus its own
    edge (the same before and after February 1) plus a little for its rating."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        for t in range(teams):
            rating = rng.normal(0, 10)
            p = float(np.clip(0.5 + rng.normal(0, edge_sd) + rating / 200, 0.02, 0.98))
            nb, na = int(rng.integers(4, 10)), int(rng.integers(3, 8))
            win_after = float(np.clip(0.5 + rating / 40 + rng.normal(0, 0.12), 0, 1))
            rows.append({"season": s, "team": t, "games_before": 20, "games_after": 12, "close_n_before": nb, "close_n_after": na,
                         "close": rng.binomial(nb, p) / nb, "close_after": rng.binomial(na, p) / na,
                         "record": float(np.clip(0.5 + rating / 40 + rng.normal(0, 0.08), 0, 1)), "rating": rating,
                         "win_after": win_after, "margin_after": rating / 2})
    return pd.DataFrame(rows)


def test_close_games_are_counted_from_both_sides_and_split_at_february_1():
    g = pd.DataFrame({"season": 2024, "date": pd.to_datetime(["2023-12-01", "2024-01-31", "2024-02-01", "2024-02-10", "2024-02-20"]),
                      "home": [1, 1, 2, 1, 2], "away": [2, 2, 1, 2, 1], "margin": [3, -12, 5, 6, -1]})
    h = A.halves(A.long_games(g), A.cut_of(2024)).set_index("team")
    one, two = h.loc[1], h.loc[2]
    assert (one["games_before"], one["close_n_before"], one["close_before"]) == (2, 1, 1.0)          # won by 3; the 12-point loss is not close
    assert (two["close_n_before"], two["close_before"]) == (1, 0.0)
    assert (one["games_after"], one["close_n_after"], one["close_after"]) == (3, 2, 0.5)              # lost by 5 away, won by 1 away; 6 is not close
    assert (two["close_n_after"], two["close_after"]) == (2, 0.5)
    assert A.cut_of(2024) == pd.Timestamp("2024-02-01")


def test_chance_shows_no_carryover_and_both_bands_come_back_to_even():
    d = A.describe(_rows(edge_sd=0.0))
    c = d["measures"]["close"]
    assert abs(c["r_close"]) < 0.08 and c["ci90_close"][0] < c["r_close"] < c["ci90_close"][1]
    hi, mid, lo = d["bands"]
    assert hi["before"]["share"] > 0.75 and lo["before"]["share"] < 0.25
    assert abs(hi["after"]["share"] - 0.5) < 0.06 and abs(lo["after"]["share"] - 0.5) < 0.06
    assert hi["teams"] + mid["teams"] + lo["teams"] == d["teams"] == 800 and d["programs"] == 200
    assert d["measures"]["rating"]["r_win"] > 0.5 > abs(d["partial"]["close_given_rating_win"]["r"]) + 0.4


def test_a_real_edge_in_close_games_is_found():
    d = A.describe(_rows(edge_sd=0.2))
    assert d["measures"]["close"]["r_close"] > 0.25 and d["measures"]["close"]["ci90_close"][0] > 0.15
    hi, _, lo = d["bands"]
    assert hi["after"]["share"] > 0.6 > 0.4 > lo["after"]["share"]


def test_points_name_nobody_and_rerun_to_the_same_rows():
    t = _rows(edge_sd=0.0, teams=30)
    p = A.points(t)
    assert len(p) == len(t) and all(len(r) == 6 for r in p) and p == A.points(t.sample(frac=1, random_state=1))
    assert A.compare(t, boot=50) == A.compare(t, boot=50)


RATINGS = json.loads((ROOT / "site/data/cbb/ratings.json").read_text(encoding="utf-8"))
GAMES = json.loads((ROOT / "site/data/cbb/team_games.json").read_text(encoding="utf-8"))


def test_a_teams_close_record_is_counted_from_its_finished_division_one_games():
    fields = ["date", "opp", "opp_name", "site", "status", "pf", "pa", "conf"]
    games = [["2026-11-05", 2, "B", "H", "final", 70, 66, False], ["2026-11-09", 3, "C", "A", "final", 60, 65, False],
             ["2026-11-12", None, "Small College", "H", "final", 71, 70, False], ["2026-11-15", 4, "D", "H", "final", 80, 74, False],
             ["2026-11-20", 5, "E", "A", "scheduled", None, None, False]]
    assert E.close_record(games, fields) == (1, 1)


def test_the_export_holds_its_claims_and_refuses_one_that_stopped_holding(monkeypatch):
    doc = E.document(RATINGS, GAMES)
    N = E.numbers(doc)
    assert N["cl_points"] == "5" and N["cl_fit_first"] == "2021–22" and N["cl_check"] == "2025–26"
    assert all(isinstance(v, str) and v for v in N.values()) and all(k.startswith("cl_") for k in N)
    assert [m["key"] for m in doc["measures"]] == ["close", "record", "rating"] and len(doc["now"]["teams"]) == len(RATINGS["teams"])
    res = E.results()
    for change, match in ((lambda r: r["fit"]["bands"][0]["after"].update(share=0.7), "near even"),
                          (lambda r: r["check"]["measures"]["close"].update(r_close=0.3), "almost nothing"),
                          (lambda r: r["fit"]["measures"]["rating"].update(r_win=0.1), "far more")):
        bad = copy.deepcopy(res)
        change(bad)
        monkeypatch.setattr(E, "results", lambda bad=bad: bad)
        with pytest.raises(StaleProse, match=match):
            E.numbers(E.document(RATINGS, GAMES))


def test_the_standing_test_passes_the_file_and_fails_a_doctored_copy():
    doc = E.document(RATINGS, GAMES)
    assert pc.close_problems(doc, RATINGS["teams"], GAMES) == []
    for change in (lambda d: d["points"][0].__setitem__(3, 1.4),
                   lambda d: d["measures"][0]["fit"].update(r_close=0.2),
                   lambda d: d["bands"]["fit"][0].update(teams=d["bands"]["fit"][0]["teams"] + 1),
                   lambda d: d["now"]["teams"][0].update(cw=d["now"]["teams"][0]["cw"] + 1),
                   lambda d: d["now"]["teams"].pop(),
                   lambda d: d["points"].pop()):
        bad = copy.deepcopy(doc)
        change(bad)
        assert pc.close_problems(bad, RATINGS["teams"], GAMES), "a doctored copy passed"
