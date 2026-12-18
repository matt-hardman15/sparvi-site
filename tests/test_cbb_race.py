"""CBB-CONF-RACE: the title-race simulation (cbb/tournament/race.py)."""
import numpy as np
import pandas as pd

from cbb.tournament import race as R


def games():
    rows = [(1, 2, "2026-01-05", 1), (3, 4, "2026-01-05", 1), (1, 3, "2026-01-12", 0), (2, 4, "2026-01-12", 1),
            (1, 4, "2026-01-19", 1), (2, 3, "2026-01-19", 0)]
    return pd.DataFrame([{"id": i, "homeTeamId": h, "awayTeamId": a, "day": pd.Timestamp(d), "home_won": w}
                         for i, (h, a, d, w) in enumerate(rows)])


def test_tied_teams_share_the_title():
    s = R.shares(np.array([[2, 1], [2, 2], [1, 0]]), np.array([3, 3, 3]))
    assert np.allclose(s[:, 0], [0.5, 0.5, 0]) and np.allclose(s[:, 1], [0, 1, 0])


def test_a_race_never_reads_the_results_of_games_left():
    g, on = games(), pd.Timestamp("2026-01-12")
    flipped = g.assign(home_won=np.where(g["day"] >= on, 1 - g["home_won"], g["home_won"]))
    p = np.full(int((g["day"] >= on).sum()), 0.6)
    a = R.race(g, on, p, np.random.default_rng(1))
    b = R.race(flipped, on, p, np.random.default_rng(1))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert abs(a[1].sum() - 1) < 1e-9 and np.allclose(a[2], [0.5, 0, 0.5, 0])


def test_final_shares_follow_the_standings():
    assert R.final_shares(games()) == {1: 0.0, 2: 0.0, 3: 1.0, 4: 0.0}       # 3 went 3-0
