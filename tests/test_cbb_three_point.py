"""The three-point luck analysis (CBB-3PT) on synthetic team-games: it recovers a known K, a row's figures come only from
the team's earlier games, and the current-season table is the same arithmetic."""
import numpy as np
import pandas as pd

from cbb.three_point_luck import analysis as A

P0, GAMES, ATT = 0.34, 30, 22


def _team_games(k_true: float, teams: int = 400, seasons=(2022, 2023), seed: int = 3, opp_k: float | None = None) -> pd.DataFrame:
    """Team-game rows where each team-season's underlying rate is drawn from a beta distribution with `k_true` attempts
    of prior around P0 (so the right K is `k_true`), and its opponents' from one with `opp_k`."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        for t in range(teams):
            p = rng.beta(k_true * P0, k_true * (1 - P0))
            q = rng.beta((opp_k or k_true) * P0, (opp_k or k_true) * (1 - P0))
            a, oa = rng.poisson(ATT, GAMES), rng.poisson(ATT, GAMES)
            rows.append(pd.DataFrame({"season": s, "team": t, "game_id": s * 10**6 + t * 100 + np.arange(GAMES),
                                      "date": pd.Timestamp(f"{s - 1}-11-05") + pd.to_timedelta(np.arange(GAMES) * 4, unit="D"),
                                      "m": rng.binomial(a, p).astype(float), "a": a.astype(float),
                                      "om": rng.binomial(oa, q).astype(float), "oa": oa.astype(float), "k": np.arange(GAMES)}))
    return pd.concat(rows, ignore_index=True)


def test_fit_recovers_a_known_k_on_each_side():
    t = _team_games(600.0, opp_k=2500.0)
    s = A.splits(t)
    own, opp = A.fit_k(s, "own"), A.fit_k(s, "opp")
    assert 450 < own < 800, own
    assert 1700 < opp < 3800, opp
    lo, hi = A.boot_k(s, "own", boot=200)
    assert lo < own < hi
    # The estimate predicts the rest of the season better than the rate so far, and better than the league rate.
    sc = A.score(s, "own", own)
    assert sc["estimate"] < sc["league"] < sc["so_far"]
    kept = A.kept_by_cut(s, "own", own)
    assert all(abs(c["kept"] - c["kept_estimate"]) < 0.06 for c in kept) and kept[0]["kept"] < kept[-1]["kept"]
    assert 0.74 < A.coverage(s, "own", own)["inside80"] < 0.86


def test_splits_use_each_teams_first_games_only():
    t = _team_games(600.0, teams=40)
    s = A.splits(t, [8])
    one = t[(t["season"] == 2022) & (t["team"] == 5)]
    row = s[(s["season"] == 2022) & (s["team"] == 5)].iloc[0]
    assert row["m1"] == one["m"].iloc[:8].sum() and row["a2"] == one["a"].iloc[8:].sum() and row["games"] == GAMES
    early = t[(t["season"] == 2022) & (t["k"] < 8)]
    assert np.isclose(row["p0"], early["m"].sum() / early["a"].sum())


def test_fade_reads_only_earlier_games():
    t = _team_games(600.0, teams=30, seasons=(2022,))
    p0 = A.league_before(t)
    base = A.fade(t, p0, 600.0, 2500.0)
    changed = t.copy()
    later = changed["k"] >= 10
    changed.loc[later, ["m", "om"]] = 0.0                      # every game from the eleventh on: nobody makes a three
    again = A.fade(changed, A.league_before(changed), 600.0, 2500.0)
    upto = t["k"] <= 10                                        # the row for game 10 reads games 0 to 9
    assert np.allclose(base.loc[upto, "fade"], again.loc[upto, "fade"])
    assert not np.allclose(base.loc[~upto, "fade"], again.loc[~upto, "fade"])
    assert (base.loc[base["k"] == 0, "fade"] == 0).all()
    # A team that has made more than expected and whose opponents have made fewer has a positive figure, on both sides.
    r = base[base["k"] == 10].assign(own_gap=lambda d: d["m_td"] / d["a_td"], opp_gap=lambda d: d["om_td"] / d["oa_td"])
    league = p0[r.index]
    assert ((r["fade_own"] > 0) == (r["own_gap"] > league)).all() and ((r["fade_opp"] > 0) == (r["opp_gap"] < league)).all()


def test_league_before_is_the_rate_on_earlier_dates():
    t = _team_games(600.0, teams=20, seasons=(2022,))
    p0 = A.league_before(t)
    day = sorted(t["date"].unique())[6]
    earlier = t[t["date"] < day]
    assert np.allclose(p0[t["date"] == day], earlier["m"].sum() / earlier["a"].sum())


def test_slope_and_extremes_find_a_planted_effect():
    rng = np.random.default_rng(1)
    n = 6000
    d = pd.DataFrame({"date": pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D"), "fade_diff": rng.normal(0, 3, n)})
    d["err"] = -0.3 * d["fade_diff"] + rng.normal(0, 11, n)
    s = A.slope_by_date(d, "fade_diff", "err", boot=300)
    assert s["ci90"][0] < -0.3 < s["ci90"][1] and s["ci90"][1] < 0
    e = A.extremes(d)
    assert e["games"] == 600 and e["mean_error"] < 0 and e["min_gap"] > 4


class _Box:
    """A loader that serves one season's team box scores in the source's column names."""

    def __init__(self, t: pd.DataFrame):
        self.t = t.rename(columns={"game_id": "gameId", "team": "teamId", **A.COLS})

    def load(self, table, as_of, columns=None):
        return self.t[columns] if columns else self.t


def test_now_is_one_row_a_team_with_the_same_arithmetic():
    t = _team_games(600.0, teams=25, seasons=(2022,)).query("k < 9")
    played = t[["game_id", "season", "date"]].drop_duplicates("game_id")
    d, p0 = A.now(_Box(t), played, 2022, "2022-05-01", 600.0, 2500.0)
    assert len(d) == 25 and (d["games"] == 9).all() and np.isclose(p0, t["m"].sum() / t["a"].sum())
    x = d.iloc[0]
    exp = (x["m"] + 600 * p0) / (x["a"] + 600)
    assert np.isclose(x["own_exp"], exp) and np.isclose(x["fade_own"], 3 * (x["m"] - x["a"] * exp) / 9)
    assert np.isclose(x["fade_opp"], -3 * (x["om"] - x["oa"] * (x["om"] + 2500 * p0) / (x["oa"] + 2500)) / 9)
    assert ((d["own_lo"] < d["own_exp"]) & (d["own_exp"] < d["own_hi"])).all() and np.allclose(d["fade"], d["fade_own"] + d["fade_opp"])
    # The expected rate is between the league's and the team's own.
    assert (((d["own_exp"] - p0) * (d["own_pct"] - d["own_exp"])) >= 0).all()
