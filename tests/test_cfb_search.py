"""CFBM-2a: the search harness. Made-up rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cfb.research import search as S

SEASONS = (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)


def _problem(seed=0, n=500, signal=True) -> S.Problem:
    rng = np.random.default_rng(seed)
    parts = []
    for t in SEASONS:
        last = rng.normal(size=n)
        hidden = rng.normal(size=n)                                             # in the "context" group, not in "core"
        junk = rng.normal(size=(n, 6))
        y = 0.5 * last + (0.7 * hidden if signal else 0.0) + rng.normal(0, 1.0, n)
        d = pd.DataFrame({"season": t, "entity": [f"p{i}" for i in range(n)], "segment": rng.choice(["QB", "RB", "WR", "TE"], n),
                          "y": y, "last": last, "ctx_a": hidden + rng.normal(0, 0.3, n), "ctx_b": np.where(rng.random(n) < 0.2, np.nan, hidden)})
        for j in range(6):
            d[f"junk_{j}"] = junk[:, j]
        d["continues"] = last                                                   # the baseline: he continues as before
        parts.append(d)
    rows = pd.concat(parts, ignore_index=True)
    return S.Problem(name="toy", rows=rows, groups={"core": ["last"], "context": ["ctx_a", "ctx_b"], "junk": [f"junk_{j}" for j in range(6)]},
                     baselines=["continues"], test_seasons=(2023, 2024, 2025), first_train=2018)


def test_a_trial_is_a_function_of_its_seed_and_number():
    p = _problem()
    assert S.draw(p, 7, 3) == S.draw(p, 7, 3)
    drawn = [S.draw(p, 7, n) for n in range(60)]
    assert len({str(t) for t in drawn}) > 40                                    # trials differ
    assert all("core" in t["groups"] and set(t["groups"]) <= set(p.groups) for t in drawn)
    assert {t["family"] for t in drawn} == {"ridge", "gbm"} and S.draw(p, 8, 3) != S.draw(p, 7, 3)
    for t in drawn:
        assert set(t["params"]) == set(S.SPACE[t["family"]]) and t["space"] == "v1"


def test_a_season_is_predicted_from_earlier_seasons_only():
    p = _problem(n=300)
    for trial in (S.draw(p, 1, n) for n in range(4)):
        base = S.walk_forward(p, trial)
        later = p.rows.copy()
        later.loc[later["season"] >= 2024, "y"] = 99.0                          # outcomes of 2024 and 2025 changed
        again = S.walk_forward(p, trial, later)
        assert sorted(p.rows.loc[base.index, "season"].unique()) == [2021, 2022, 2023, 2024, 2025]   # the test seasons and the two before
        early = (p.rows["season"] <= 2024) & (p.rows["season"] >= 2021)
        assert np.allclose(base[early[early].index], again[early[early].index])  # 2024's own prediction included
        assert not np.allclose(base[p.rows.index[p.rows["season"] == 2025]], again[p.rows.index[p.rows["season"] == 2025]])


def test_the_choice_for_a_season_reads_only_the_seasons_before_it():
    p = _problem()
    by = {0: {2021: 0.1, 2022: 0.1, 2023: 0.9}, 1: {2021: 0.3, 2022: 0.2, 2023: 0.0}, 2: {2021: 0.2, 2022: 0.2, 2023: 0.0},
          3: {2021: 0.0, 2022: 0.0, 2023: 0.5}, 4: {2021: 0.25, 2022: float("nan"), 2023: 0.1}}
    assert S.select(p, by, 2023) == [1, 4, 2]                                    # trial 0 is best on 2023 itself and is not chosen for it
    assert S.select(p, by, 2024, inner=1, keep=1) == [0]
    with pytest.raises(ValueError):
        S.select(p, by, 2019)


def test_the_search_finds_a_real_signal_and_nothing_in_shuffled_outcomes():
    p = _problem()
    out = S.search(p, n_trials=14, seeds=(1, 2), log=None)
    m = out["summary"]
    assert m["rows"] == 1500 and set(m["selected"]) == {"2023", "2024", "2025"} and all(len(v) == S.KEEP for v in m["selected"].values())
    edge = m["baselines"]["continues"]
    assert edge["edge"]["est"] > 0.1 and edge["edge"]["ci90"][0] > 0 and edge["clear"]      # the context group holds a real signal
    assert m["selected_r"] <= m["best_trial_in_hindsight_r"] + 0.02                         # choosing blind does not beat peeking
    assert abs(out["shuffled"]["selected_r"]) < 0.08                                        # nothing to find, nothing found
    assert out["seeds"]["spread"] < 0.08 and len(out["seeds"]["selected_r"]) == 2
    # What is written holds no row: a line a trial, with its choices and its score by season.
    assert len(out["trials"]) == 14 and set(out["trials"][0]) == {"number", "seed", "space", "family", "segmented", "half_life", "groups", "params", "score_by_season"}
    assert "_predictions" in out and len(out["_predictions"]) == 1500


def test_with_no_signal_the_search_does_not_claim_one():
    p = _problem(seed=3, signal=False)
    out = S.search(p, n_trials=10, seeds=(1, 2))
    edge = out["summary"]["baselines"]["continues"]
    assert not edge["clear"] and edge["edge"]["est"] < 0.03


def test_the_probability_of_overfitting():
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(size=(40, 8)))                               # forty trials that are all luck
    assert 0.3 < S.overfit_probability(noise)["pbo"] < 0.7                       # the best in sample is a coin flip out of sample
    real = noise * 0.05
    real.iloc[7] += 1.0                                                          # one trial truly better everywhere
    r = S.overfit_probability(real)
    assert r["pbo"] == 0.0 and r["splits"] == 70 and r["blocks"] == 8
    assert S.overfit_probability(noise.iloc[:, :2])["pbo"] is None                # too few blocks to say


def test_shuffling_keeps_each_seasons_and_positions_outcomes():
    p = _problem(n=200)
    sh = S.shuffled(p.rows, 5)
    assert not np.allclose(sh["y"], p.rows["y"])
    a = p.rows.groupby(["season", "segment"])["y"].apply(lambda v: sorted(v))
    b = sh.groupby(["season", "segment"])["y"].apply(lambda v: sorted(v))
    assert all(np.allclose(x, y) for x, y in zip(a, b, strict=True))             # the same outcomes, other players
    assert sh.drop(columns="y").equals(p.rows.drop(columns="y"))


def test_within_segment_is_blind_to_which_segment_runs_higher():
    """The first profile search (Dec 1 2026) found +0.07 on shuffled outcomes: components differ in their average among
    players who qualify twice, and the pooled measure pays a model for knowing it. Ranked within segment, it cannot."""
    rng = np.random.default_rng(0)
    parts = []
    for t in SEASONS:
        for seg, shift in (("a", 0.0), ("b", 0.8), ("c", -0.6)):
            n = 300
            last = rng.normal(size=n)
            parts.append(pd.DataFrame({"season": t, "entity": [f"{seg}{i}" for i in range(n)], "segment": seg, "last": last,
                                       "y": shift + 0.4 * last + rng.normal(0, 1, n), "continues": last}))
    rows = pd.concat(parts, ignore_index=True)
    # A prediction that knows only the segments: paid by the pooled measure, worth nothing within.
    seg_only = rows["segment"].map({"a": 0.0, "b": 0.8, "c": -0.6}).to_numpy()
    noise = seg_only + 1e-6 * rng.normal(size=len(rows))
    assert S.spearman(noise, rows["y"].to_numpy()) > 0.25 and abs(S.within(rows, noise)) < 0.03
    assert S.within(rows, rows["last"].to_numpy()) == pytest.approx(0.36, abs=0.04)
    for by, pooled_null in (("pooled", True), ("within", False)):
        p = S.Problem("segments", rows, {"core": ["last"]}, ["continues"], test_seasons=(2023, 2024, 2025), first_train=2018, rank_by=by)
        out = S.search(p, n_trials=6, seeds=(1, 2))
        assert out["summary"]["rank_by"] == by and out["seeds"]["measure"] == by
        assert abs(out["shuffled"]["selected_within"]) < 0.04                       # nothing to find inside a segment
        if pooled_null:
            assert out["shuffled"]["selected_r"] > 0.15                             # the pooled measure still finds the segments
        e = out["summary"]["baselines"]["continues"]
        assert set(e) >= {"r", "within", "edge", "edge_within", "clear"} and abs(e["edge_within"]["est"]) < 0.03
        assert not e["clear"] or by == "pooled"                                     # within a segment the search adds nothing here


def test_a_problem_that_cannot_be_searched_is_refused_before_any_trial():
    """The first fit search ran every trial and then failed at selection: its first test season had no season before
    it to rank trials on. That is checked first now."""
    import dataclasses
    p = _problem(n=120)
    S.check(p, p.rows)
    calls = []
    orig = S.walk_forward
    try:
        S.walk_forward = lambda *a, **k: calls.append(1) or orig(*a, **k)
        for bad, word in ((dataclasses.replace(p, first_train=2022), "rank trials"), (dataclasses.replace(p, test_seasons=(2023, 2031)), "no rows"),
                          (dataclasses.replace(p, baselines=["nope"]), "not in the rows"),
                          (dataclasses.replace(p, groups={**p.groups, "oops": ["y"]}), "listed as an input"),
                          (dataclasses.replace(p, groups={**p.groups, "oops": ["continues"]}), "listed as an input")):
            with pytest.raises(ValueError, match=word):
                S.run(bad, 2, 1)
    finally:
        S.walk_forward = orig
    assert not calls                                                             # refused before a single trial was fitted


def test_a_search_in_pieces_is_the_search():
    """CFBM-2b: one job a seed and one for the shuffled outcomes give the figures one process gives."""
    import json
    p = _problem(n=120)
    whole = S.search(p, 5, (1, 2))
    whole.pop("_predictions")
    pieces = {w: json.loads(json.dumps(S.part(p, 5, w))) for w in ("1", "2", "shuffled")}
    assert all("_predictions" not in v for v in pieces.values())
    again = S.combine([pieces["1"], pieces["2"]], pieces["shuffled"])
    assert json.loads(json.dumps(again)) == json.loads(json.dumps(whole))
    with pytest.raises(ValueError, match="seeds"):
        S.combine([pieces["2"], pieces["1"]], pieces["shuffled"])                # the shuffled run belongs to the first seed
    other = json.loads(json.dumps(pieces["2"]))
    other["summary"]["trials"] = 6
    with pytest.raises(ValueError, match="not of one search"):
        S.combine([pieces["1"], other], pieces["shuffled"])


def test_the_design_matrix_filled_in_place_is_the_stacked_one():
    """Sized first and filled a column at a time (the stacked build held it twice and ran the runners out of memory,
    Dec 2 2026): the same columns, in the same order, with the same values."""
    rng = np.random.default_rng(4)
    d = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("abcd"))
    d.loc[rng.random(90) < 0.3, "b"] = np.nan
    d["c"] = np.nan
    d["segment"] = np.repeat(["x", "y", "z"], 30)
    train, test = d.iloc[:60], d.iloc[60:]
    A, B, names = S._design(train, test, ["a", "b", "c", "d"], True)
    assert names == ["a", "b", "b__missing", "d", "segment__y"]                   # c is never known; z is not in training
    med = float(np.nanmedian(train["b"]))
    want = np.column_stack([train["a"], train["b"].fillna(med), train["b"].isna().astype(float), train["d"], (train["segment"] == "y").astype(float)])
    assert np.array_equal(A, want) and B.shape == (30, 5) and not np.isnan(B).any() and A.flags["C_CONTIGUOUS"]
    assert S._design(train, test, ["c"], False)[0].shape == (60, 0)

