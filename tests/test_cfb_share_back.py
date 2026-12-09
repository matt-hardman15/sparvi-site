"""SHARE-LEVEL: the tables of the development run for a share given that the player is back (cfb/research/share_back.py)."""
import numpy as np
import pandas as pd

from cfb.research import share_back as B


def rows(n=600, seed=3):
    rng = np.random.default_rng(seed)
    share = rng.uniform(0, 1, n)
    y = np.clip(share + rng.normal(0, 0.1, n), 0, 1)
    return pd.DataFrame({"season": 2024, "segment": "QB", "entity": np.arange(n), "share_l1": share, "continues": share, "y": y,
                         "pred": y, "lo": y - 0.1, "hi": y + 0.1, "held": True})


def test_rows_are_players_who_were_back_and_had_not_filed():
    d = pd.DataFrame({"on_team_last_season": [1, 1, 1, 0], "y_stay": [1, 0, 1, 1], "who_portal_in": [np.nan, 0, 1, 0]})
    assert B.back(d).tolist() == [True, False, False, False]


def test_level_bands_and_a_perfect_projection_beats_carrying_forward():
    out = B.level(rows())
    assert [r["last_season"] for r in out] == [*B.NAMES, "all"]
    assert sum(r["n"] for r in out[:-1]) == out[-1]["n"] == 600
    for r in out:
        assert r["miss_projected"] == 0 and r["edge"] > 0 and r["edge_ci90"][0] > 0 and r["projected"] == r["actual"]
    top = out[-2]
    assert top["share_before"] >= 0.70 and top["actual_under_a_tenth"] == 0 and top["actual_median_of_the_rest"] > 0.6


def test_a_small_cell_is_left_out():
    t = rows()
    assert not [r for r in B.level(t[t["share_l1"] < 0.05].head(B.MIN_CELL - 1))]


def test_rooms_add_up_a_programs_projections():
    t = pd.DataFrame({"season": 2024, "team": ["A"] * 3 + ["B"] * 3 + ["C"] * 2, "segment": "QB",
                      "pred": [0.7, 0.2, 0.2, 0.5, 0.2, 0.1, 0.9, 0.1], "y": [0.8, 0.1, 0.1, 0.6, 0.3, 0.1, 1.0, 0.0]})
    (r,) = B.rooms(t)
    assert r["rooms"] == 2 and r["projected_sum"][2] == 0.95 and r["projected_sum_over_one"] == 0.5 and r["largest_projection"][-1] <= 0.7


def test_assumption_counts_who_the_rule_takes_to_be_back():
    n = 60
    a = pd.DataFrame({"segment": "QB", "share_l1": 0.8, "y_stay": [1.0] * 30 + [0.0] * 30, "y_share": [0.8] * 30 + [0.0] * 30,
                      "left": [1.0] * 40 + [0.0] * 20, "filed": 0.0})
    (top, every) = B.assumption(a)
    assert top["last_season"] == "70% and over" and every["last_season"] == "all" and top["n"] == n
    assert top["taken_to_be_back"] == 40 and top["were_back"] == 0.75 and top["actual_who_were_back"] == 0.8
    assert top["estimate_says_none_left"] == 20 and top["of_those_were_back"] == 0.0


def test_absent_says_where_the_players_the_rule_took_to_be_back_went():
    a = pd.DataFrame({"segment": "QB", "share_l1": 0.8, "y_stay": [1.0] * 30 + [0.0] * 10, "y_on_team": [1.0] * 30 + [1.0] * 4 + [0.0] * 6,
                      "left": 1.0, "drafted": [0.0] * 30 + [1.0] * 2 + [0.0] * 8, "first_ago": 4.0, "roster_seasons": [4.0] * 37 + [2.0] * 3})
    top, every = B.absent(a)
    assert top["last_season"] == "half or more" and every["last_season"] == "all" and top["were_back"] == 0.75
    assert top["not_back"] == {"drafted": 2, "on_another_team": 2, "no_team_four_or_more_roster_seasons": 3, "no_team_fewer": 3}
    assert sum(top["not_back"].values()) == 10 and top["were_back_not_drafted"] == round(30 / 38, 4)
    assert top["were_back_by_seasons_left"] == {"1": {"n": 40, "were_back": 0.75}}
