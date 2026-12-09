"""A5-port, step 1 (nfl/team_efficiency/develop.py): the rating's search rerun forward. Made-up seasons only; the
development run itself is made on a runner (dev-nfl)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nfl.team_efficiency import develop as D

TEAMS = [f"T{i}" for i in range(8)]
PUBLISHED = {"lambda": 200, "lambda_schedule": [100, 200]}
KW = {"lams": [50, 200, 800], "first": 2023, "schedule_grid": [100, 400], "pair_grid": [(100, 200), (100, 400)]}


def league(seasons=range(2020, 2027), seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eight teams, seven weeks a season (each pair meets once). A team's plays follow its strength, and a game's
    margin follows the two teams' strengths and home field."""
    rng = np.random.default_rng(seed)
    plays, games = [], []
    for s in seasons:
        off, deff = rng.normal(0, 0.12, 8), rng.normal(0, 0.08, 8)
        order = list(range(8))
        for w in range(1, 8):
            for k in range(4):
                h, a = order[k], order[7 - k]
                if (w + k) % 2:
                    h, a = a, h
                gid = f"{s}_{w:02d}_{TEAMS[a]}_{TEAMS[h]}"
                for o, d, home in ((h, a, 1), (a, h, 0)):
                    n = 45
                    plays.append(pd.DataFrame({"season": s, "week": w, "game_id": gid, "offense": TEAMS[o], "defense": TEAMS[d],
                                               "is_home": home, "is_pass": rng.random(n) < 0.6, "is_garbage": rng.random(n) < 0.05,
                                               "epa": off[o] + deff[d] + 0.02 * home + rng.normal(0, 1.0, n)}))
                net = (off[h] - deff[h]) - (off[a] - deff[a])
                games.append({"season": s, "week": w, "game_id": gid, "home_team": TEAMS[h], "away_team": TEAMS[a], "home_site": 1,
                              "margin": float(round(2 + 60 * net + rng.normal(0, 9)))})
            order = [order[0], order[-1], *order[1:-1]]
    return pd.concat(plays, ignore_index=True), pd.DataFrame(games)


@pytest.fixture(scope="module")
def made():
    plays, games = league()
    return plays, games, D.run(plays, games, PUBLISHED, **KW)


def test_the_test_season_is_never_read(made):
    plays, games, out = made
    assert out["test_season_not_read"] == D.TEST == 2026 and out["seasons"] == [2020, 2021, 2022, 2023, 2024, 2025]
    # Every play and result of the test season replaced: nothing in the record moves.
    p2, g2 = plays.copy(), games.copy()
    p2.loc[p2["season"] >= D.TEST, "epa"] = 9.0
    g2.loc[g2["season"] >= D.TEST, "margin"] = -50.0
    assert D.run(p2, g2, PUBLISHED, **KW) == out
    assert D.dev_only(plays)["season"].max() == 2025


def test_a_season_is_forecast_from_the_seasons_before_it_only(made):
    plays, games, out = made
    folds = {f["season"]: f for f in out["forward"]["folds"]}
    assert list(folds) == [2023, 2024, 2025] and folds[2023]["trained_on"] == [2020, 2022] and folds[2025]["trained_on"] == [2020, 2024]
    # A later season's results changed: an earlier season's forecast, penalty and errors stay as they were.
    g2 = games.copy()
    g2.loc[g2["season"] == 2025, "margin"] *= -3
    p2 = plays.copy()
    p2.loc[p2["season"] == 2025, "epa"] *= -2
    later = {f["season"]: f for f in D.run(p2, g2, PUBLISHED, **KW)["forward"]["folds"]}
    assert later[2023] == folds[2023] and later[2024] == folds[2024] and later[2025] != folds[2025]
    # The reading at the published penalties holds them for every season.
    assert {f["lambda"] for f in out["published_penalties"]["folds"]} == {200}
    assert all(f["lambda_schedule"] == [100, 200] for f in out["published_penalties"]["folds"])


def test_the_penalty_is_the_published_rule_on_the_training_seasons():
    def frame(err):
        rows = [{"season": s, "home_site": 1.0, "d_ridge": d, "margin": 3 * d + e} for s in (2020, 2021, 2022)
                for d, e in zip((-1.0, 0.0, 1.0, 2.0), err, strict=True)]
        return pd.DataFrame(rows)
    grid = {50: frame((4, -4, 4, -4)), 200: frame((1, -1, 1, -1)), 800: frame((1, -1, 1, -1))}
    assert D.choose(grid, [2020, 2021, 2022]) == 200          # the lowest error; a tie goes to the lighter penalty
    single = [{"lambda": 100, "sse": 9.0, "sse_mean": 10.0, "plays": 10.0}, {"lambda": 400, "sse": 8.0, "sse_mean": 10.0, "plays": 10.0}]
    worse = [{"lambda": (100, 200), "sse": 8.5, "sse_mean": 10.0, "plays": 10.0}]
    better = [{"lambda": (100, 200), "sse": 7.0, "sse_mean": 10.0, "plays": 10.0}]
    assert D.choose_schedule({2020: {"single": single, "pairs": worse}}, [2020]) == (400, 400)
    assert D.choose_schedule({2020: {"single": single, "pairs": better}}, [2020]) == (100, 200)


def test_the_line_is_fit_on_the_training_games_and_the_gap_has_both_intervals(made):
    train = pd.DataFrame({"home_site": 1.0, "d_ridge": [-1.0, 0.0, 1.0, 2.0], "margin": [0.0, 2.0, 4.0, 6.0]})
    test = pd.DataFrame({"home_site": 1.0, "d_ridge": [3.0, -2.0], "margin": [9.0, -2.0]})
    assert D.forward_errors(train, test, ["d_ridge"]) == pytest.approx([1.0, 0.0])      # margin = 2 + 2 d
    assert D.forward_errors(train, test, []) == pytest.approx([6.0, 5.0])               # home field alone: 3
    out = made[2]["forward"]
    g = out["ridge_minus_home"]
    assert out["games"] == 3 * 4 * 4 and g["weeks"] == 3 * 4                             # weeks 4 to 7 of three seasons
    assert g["diff"] == pytest.approx(out["mae"]["ridge"] - out["mae"]["home"], abs=2e-4)
    for k in ("ci90_games", "ci90_weeks"):
        assert g[k][0] <= g["diff"] <= g[k][1]
    assert g["diff"] < 0                                     # ratings that follow strength beat home field here, by construction
    assert sum(f["games"] for f in out["folds"]) == out["games"]
