"""The tempo analysis (CBB-TEMPO) on synthetic games: the spread rule recovers a known power of pace, the underdog's
chance follows from the rule, and the slow-against-fast comparison finds a pace effect that is there and none that isn't."""
import numpy as np
import pandas as pd

from cbb.tempo import analysis as A


def _games(b_true: float, s0: float = 11.5, n: int = 40000, seed: int = 5) -> pd.DataFrame:
    """Games whose result misses the forecast margin by a normal error with sd s0 * (N / P0) ** b_true."""
    rng = np.random.default_rng(seed)
    poss = rng.normal(68, 3.5, n)
    gap = rng.uniform(-25, 25, n)                       # home team's edge per 100 possessions
    pred = gap * poss / 100
    margin = pred + rng.normal(0, 1, n) * s0 * (poss / A.P0) ** b_true
    dates = pd.Timestamp("2023-11-06") + pd.to_timedelta(rng.integers(0, 120, n), unit="D")
    return A.prepare(pd.DataFrame({"game_id": np.arange(n), "season": 2023, "date": dates, "neutral": False,
                                   "margin": margin, "poss": poss, "pred_margin": pred, "pred_poss": poss}))


def test_rule_recovers_a_known_power_of_pace():
    for b_true in (0.0, 0.5, 1.0):
        s0, b = A.fit_rule(_games(b_true))
        assert abs(s0 - 11.5) < 0.15 and abs(b - b_true) < 0.15, (b_true, s0, b)


def test_weights_count_rows_as_repeated():
    d = _games(0.5, n=4000)
    w = np.random.default_rng(1).integers(0, 3, len(d)).astype(float)
    rep = d.loc[d.index.repeat(w.astype(int))]
    assert np.allclose(A.fit_rule(d, w), A.fit_rule(rep), atol=1e-4)


def test_underdog_chance_rises_as_the_game_shortens_and_the_gap_closes():
    s0, b = 11.5, 0.5
    assert A.dog_p(10, 60, s0, b) > A.dog_p(10, 68, s0, b) > A.dog_p(10, 76, s0, b)
    assert A.dog_p(5, 68, s0, b) > A.dog_p(10, 68, s0, b) and abs(A.dog_p(0, 68, s0, b) - 0.5) < 1e-12
    # With one fixed spread (b = 0) the chance falls faster with pace than under the square-root rule.
    drop = lambda bb: A.dog_p(10, 60, s0, bb) - A.dog_p(10, 76, s0, bb)  # noqa: E731
    assert drop(0.0) > drop(0.5) > 0.01 and abs(drop(1.0)) < 1e-9      # sd in proportion to pace: pace changes nothing
    t = A.trade(s0, b, 10)
    assert t["p_short"] > t["p"] and abs(A.same_as_points(s0, b, t["gain"]) - t["same_as_points"]) < 0.01      # the gain is rounded to four places


def test_slow_against_fast_finds_an_effect_only_when_there_is_one():
    d = _games(0.5)
    thirds = np.quantile(d["pred_poss"], [1 / 3, 2 / 3])
    s0, b = A.fit_rule(d)
    d = d.assign(dog_rule=A.dog_p(d["gap"], d["pred_poss"], s0, b))
    u = A.underdogs(d, thirds)
    # Under the square-root rule a slower game helps the underdog a little, and the observed difference agrees with the rule.
    assert u["slow_minus_fast"] > 0 and abs(u["slow_minus_fast"] - u["rule_slow_minus_fast"]) < 0.02
    assert u["slow_minus_fast_ci90"][0] < u["rule_slow_minus_fast"] < u["slow_minus_fast_ci90"][1]
    ex = A.excess(d, thirds)
    assert ex["ci90"][0] < 0 < ex["ci90"][1]
    # Shuffling the results across paces within a gap removes any pace effect.
    flat = _games(1.0)                                   # sd proportional to pace: z, and so the chance, doesn't depend on pace
    flat = flat.assign(dog_rule=A.dog_p(flat["gap"], flat["pred_poss"], *A.fit_rule(flat)))
    assert abs(A.underdogs(flat, thirds)["rule_slow_minus_fast"]) < 0.003


def test_out_of_sample_scores_never_read_their_own_season():
    a, b = _games(0.5, seed=7).assign(season=2022), _games(0.5, seed=8).assign(season=2024)
    base = A.scored(b, a)
    changed = a.copy()
    changed["margin"] = changed["margin"] + np.random.default_rng(2).normal(0, 3, len(changed))
    changed = A.prepare(changed)
    moved = A.scored(b, changed)
    assert not np.allclose(base["p_pace"], moved["p_pace"])          # the training season matters
    b2 = b.copy()
    b2["margin"] = -b2["margin"]
    b2 = A.prepare(b2)
    assert np.allclose(A.scored(b2, a)["p_pace"], base["p_pace"])    # the scored season's results do not
