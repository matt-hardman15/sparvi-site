"""The poll comparison's breakdown (cfb/adjusted_ratings/polls.py `breakdown`, REV-22): every split is the same games counted
another way, a season is ahead only on a count of right picks, and the committed result adds up to its own headline."""
import json
import sys

import pandas as pd

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "cfb" / "adjusted_ratings"))
import polls as P  # noqa: E402


def game(season, week, ap_ok, pw_ok, both=False, gap=10.0, post=False):
    return {"season": season, "week": week, "post": post, "both": both, "ap_ok": ap_ok, "pw_ok": pw_ok, "gap": gap}


GAMES = pd.DataFrame([
    # 2020: the power rating right once more than the poll
    game(2020, 5, True, True), game(2020, 6, False, True, both=True, gap=5.0), game(2020, 12, True, True, both=True),
    # 2021: level (one disagreement each way), one close and early, one clear and late
    game(2021, 5, True, False, gap=1.0), game(2021, 11, False, True, gap=3.0), game(2021, 7, False, False, both=True),
    # 2022: the poll ahead, in a bowl whose week number is small enough to look early
    game(2022, 16, True, False, both=True, gap=2.9, post=True), game(2022, 8, True, True),
])


def test_every_split_counts_the_same_games():
    b = P.breakdown(GAMES)
    assert [(r["season"], r["n"], r["n_disagree"]) for r in b["by_season"]] == [(2020, 3, 1), (2021, 3, 2), (2022, 2, 1)]
    assert b["season_count"] == {"n": 3, "power_ahead": 1, "ap_ahead": 1, "level": 1}
    assert b["by_season"][0]["power_right_when_disagree"] == 1.0 and b["by_season"][2]["power_right_when_disagree"] == 0.0
    assert b["both_ranked"]["n"] + b["one_ranked"]["n"] == len(GAMES) and b["both_ranked"] == {"n": 4, "ap_right": 0.5, "power_right": 0.5}
    # a gap of exactly CLOSE points is not close; a bowl is in the second half whatever its week
    assert b["close_points"] == P.CLOSE == 3.0 and b["disagree_close"]["n"] == 2 and b["disagree_clear"]["n"] == 2
    assert b["disagree_close"]["right"] == 0.0 and b["disagree_clear"]["right"] == 1.0
    assert b["disagree_early"]["n"] == 2 and b["disagree_late"]["n"] == 2 and b["disagree_early"]["right"] == 0.5
    lo, hi = b["disagree_clear"]["ci90"]
    assert 0 < lo < 1.0 and hi <= 1.0 + 1e-9


def test_a_season_with_no_disagreement_and_an_empty_split():
    b = P.breakdown(GAMES[GAMES["season"] == 2022].iloc[1:])
    assert b["by_season"] == [{"season": 2022, "n": 1, "ap_right": 1.0, "power_right": 1.0, "n_disagree": 0, "power_right_when_disagree": None}]
    assert b["season_count"] == {"n": 1, "power_ahead": 0, "ap_ahead": 0, "level": 1}
    assert b["disagree_close"] == {"n": 0, "right": None, "ci90": None}


def test_the_committed_result_adds_up():
    r = json.loads((ROOT / "cfb" / "adjusted_ratings" / "output" / "polls.json").read_text(encoding="utf-8"))
    assert sum(s["n"] for s in r["by_season"]) == r["n_games"] and sum(s["n_disagree"] for s in r["by_season"]) == r["n_disagree"]
    assert r["both_ranked"]["n"] == r["n_both_ranked"] and r["both_ranked"]["n"] + r["one_ranked"]["n"] == r["n_games"]
    assert r["disagree_close"]["n"] + r["disagree_clear"]["n"] == r["n_disagree"] == r["disagree_early"]["n"] + r["disagree_late"]["n"]
    sc = r["season_count"]
    assert sc["n"] == len(r["by_season"]) == r["seasons"][1] - r["seasons"][0] + 1 == sc["power_ahead"] + sc["ap_ahead"] + sc["level"]
    right = sum(round(s["power_right"] * s["n"]) for s in r["by_season"])
    assert abs(right / r["n_games"] - r["power_right"]) < 1e-9
