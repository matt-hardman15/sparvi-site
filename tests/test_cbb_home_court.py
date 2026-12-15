"""The home court analysis (CBB-HOME) on synthetic games: the stretch of the ratings' expectation and the league's edge
are recovered, a team that is better than its rating gets no edge from that, and the spread among teams is found when
it is there and not when it isn't."""
import numpy as np
import pandas as pd

from cbb.home_court import analysis as A


def _games(sd_true: float, league: float = 3.0, c: float = 0.08, teams: int = 120, rounds: int = 4, seed: int = 3, bias: dict | None = None) -> pd.DataFrame:
    """Every team hosts every other `rounds` times over the FIT seasons, plus neutral games. A team's true strength is
    its rating stretched by (1 + c), plus `bias` for a team the ratings have wrong; its building is worth league + its own draw."""
    rng = np.random.default_rng(seed)
    rating, own = rng.normal(0, 8, teams), rng.normal(0, sd_true, teams)
    off = np.zeros(teams)
    for t, v in (bias or {}).items():
        off[t] = v
    rows = []
    for r in range(rounds):
        for h in range(teams):
            for a in rng.choice([t for t in range(teams) if t != h], 14, replace=False):
                neutral = rng.random() < 0.1
                exp = rating[h] - rating[a]
                margin = (1 + c) * exp + off[h] - off[a] + (0 if neutral else league + own[h]) + rng.normal(0, 10.4)
                rows.append((A.FIT[r % len(A.FIT)], h, int(a), neutral, exp, margin))
    d = pd.DataFrame(rows, columns=["season", "home", "away", "neutral", "neutral_exp", "margin"])
    d["game_id"] = np.arange(len(d))
    d["date"] = pd.Timestamp("2023-11-06") + pd.to_timedelta(rng.integers(0, 120, len(d)), unit="D")
    d["attendance"] = 1000.0
    return A.prepare(d), own


def test_the_stretch_and_the_leagues_edge_are_recovered():
    g, _ = _games(1.0)
    assert abs(g.attrs["c"] - 0.08) < 0.01
    own = g[~g["neutral"]]
    e = A.edge(own)
    assert abs(e["edge"] - 3.0) < 0.2 and e["ci90"][0] < 3.0 < e["ci90"][1]
    assert abs(g.loc[g["neutral"], "resid"].mean()) < 1.0      # about 670 games: a standard error of 0.4
    # Without the stretch, hosts that are stronger than their visitors would be credited with a larger edge.
    flat = A.prepare(g, c=0.0)
    strong = flat[~flat["neutral"] & (flat["neutral_exp"] > 8)]
    assert strong["resid"].mean() > own.loc[own["neutral_exp"] > 8, "resid"].mean() + 0.5


def test_a_team_the_ratings_have_wrong_gets_no_edge_from_it():
    raw, home_only = [], []
    for seed in range(8):                                # team 0 is six points better than its rating, home and away
        g, _ = _games(0.0, bias={0: 6.0}, seed=seed, teams=60)
        d = g[~g["neutral"]]
        t = A.team_estimates(d, 20).set_index("team")
        raw.append(t.loc[0, "raw"])
        home_only.append(d.loc[d["home"] == 0, "resid"].mean())
        assert abs(t["raw"].mean() - 3.0) < 0.5
    assert abs(np.mean(raw) - 3.0) < 1.5 and np.mean(home_only) > 7.5      # its home results alone would say nine


def test_the_spread_among_teams_is_found_only_when_it_is_there():
    g, own = _games(1.5)
    d = g[~g["neutral"]]
    t, s = A.shrink(A.team_estimates(d, 30), float(d["resid"].mean()))
    assert 1.1 < s["sd_true"] < 1.9 and 0 < s["reliability"] < 1
    assert np.corrcoef(t["edge"], own[t["team"].to_numpy()])[0, 1] > 0.5
    assert (t["edge"] - 3).abs().max() < (t["raw"] - 3).abs().max() and ((t["post_sd"] < t["se"]).all())
    none, _ = _games(0.0)
    d0 = none[~none["neutral"]]
    t0, s0 = A.shrink(A.team_estimates(d0, 30), float(d0["resid"].mean()))
    assert s0["sd_true"] < 0.6 and (t0["edge"] - float(d0["resid"].mean())).abs().max() < 1.0


def test_persistence_is_there_only_for_real_edges():
    g, _ = _games(1.5)
    d = g[~g["neutral"]]
    halves = lambda x: A.persistence(A.team_estimates(x[x["season"].isin(A.HALVES[0])], 10), A.team_estimates(x[x["season"].isin(A.HALVES[1])], 10))  # noqa: E731
    real = halves(d)
    none, _ = _games(0.0)
    flat = halves(none[~none["neutral"]])
    assert real["r"] > 0.15 and real["ci90"][0] > 0 and flat["ci90"][0] < 0 < flat["ci90"][1]


def test_the_forecast_test_rewards_a_real_edge_and_punishes_noise():
    g, own = _games(3.0, seed=11)                        # buildings that truly differ a lot
    d = g[~g["neutral"]]
    league = float(d["resid"].mean())
    t, _ = A.shrink(A.team_estimates(d, 30), league)
    rng = np.random.default_rng(1)
    check = d.sample(4000, random_state=1).assign(season=A.CHECK)
    truth = (1 + g.attrs["c"]) * check["neutral_exp"] + league
    check = check.assign(pred_margin=truth, margin=truth + own[check["home"].to_numpy()] + rng.normal(0, 10.4, len(check)))
    f = A.forecast_test(check, t, league)
    assert f["shrunk"]["change"] < 0 and f["shrunk"]["ci90"][1] < 0
    flat = check.assign(margin=truth + rng.normal(0, 10.4, len(check)))        # the same forecasts, but no building differs
    worse = A.forecast_test(flat, t.assign(raw=league + rng.normal(0, 2, len(t))), league)
    assert worse["raw"]["change"] > 0 and worse["raw"]["ci90"][0] > 0
