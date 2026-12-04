"""CFBM-PUBLISH: a refitted procedure kept as fitted models must predict what the search's own code predicts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cfb.research import search as S
from cfb.research import serve as V


def problem(seed: int = 0, seasons=range(2018, 2025), n: int = 160) -> S.Problem:
    """A small problem with what the real ones have: gaps, an all-missing column, a constant column, a small segment."""
    rng = np.random.default_rng(seed)
    parts = []
    for s in seasons:
        d = pd.DataFrame(rng.normal(size=(n, 6)), columns=["a", "b", "c", "x1", "x2", "x3"])
        d["segment"] = rng.choice(["QB", "RB", "WR", "TE"], size=n, p=[0.1, 0.3, 0.45, 0.15])
        d.loc[rng.random(n) < 0.2, "b"] = np.nan
        d.loc[rng.random(n) < 0.5, "x2"] = np.nan
        d["empty"] = np.nan
        d["flat"] = 1.0
        d["y"] = 0.5 * d["a"] + 0.3 * d["x1"].fillna(0) + (d["segment"] == "QB") * 0.4 + rng.normal(scale=0.5, size=n)
        d["base"] = d["a"]
        parts.append(d.assign(season=s, entity=[f"p{s}_{i}" for i in range(n)]))
    rows = pd.concat(parts, ignore_index=True)
    return S.Problem("toy", rows, {"core": ["a", "b"], "g1": ["c", "empty", "flat"], "g2": ["x1", "x2", "x3"]}, ["base"],
                     test_seasons=(2023, 2024), first_train=2018)


@pytest.mark.parametrize("number", range(24))
def test_a_fitted_trial_predicts_what_the_search_predicts(number):
    p = problem()
    t = S.draw(p, 1, number)
    last = int(p.rows["season"].max())
    want = S.walk_forward(p, t)
    want = want[p.rows.loc[want.index, "season"] == last]
    f = V.fit_trial(p, t, last)
    got = V.apply_trial(f, p.rows.loc[want.index])
    assert np.allclose(got, want.to_numpy(), rtol=0, atol=1e-12), (t["family"], t["segmented"], np.abs(got - want.to_numpy()).max())


def test_both_families_and_both_shapes_are_covered():
    p = problem()
    seen = {(S.draw(p, 1, n)["family"], S.draw(p, 1, n)["segmented"]) for n in range(24)}
    assert seen == {("ridge", False), ("ridge", True), ("gbm", False), ("gbm", True)}


def test_the_model_is_the_freeze_and_reads_back_the_same():
    p = problem()
    last = int(p.rows["season"].max())
    held = p.rows[p.rows["season"] < last]
    q = S.Problem(p.name, held.reset_index(drop=True), p.groups, p.baselines, test_seasons=(last - 1,), first_train=p.first_train)
    blind = p.rows[p.rows["season"] == last].drop(columns=["y"]).reset_index(drop=True)
    fz = S.freeze(q, blind, 12, 1)
    m = V.fitted(q, fz["summary"]["selected"], 1, last)
    assert m["selected"] == fz["summary"]["selected"] and m["trained_on"] == fz["summary"]["trained_on"]
    want = fz["_predictions"].set_index("entity")["prediction"]
    got = pd.Series(V.apply(m, blind), index=blind["entity"])
    assert np.allclose(got.reindex(want.index).to_numpy(), want.to_numpy(), rtol=0, atol=1e-12)
    back = V.loads(V.dumps(m))
    assert V.dumps(back) == V.dumps(m)
    assert np.array_equal(V.apply(back, blind), V.apply(m, blind))


def test_a_freeze_with_no_row_still_selects():
    """A refit of the fit in December: no entry of the coming window names a program, so there is nothing to predict;
    the trials are ranked and selected all the same, and they are the ones a freeze with rows selects."""
    p = problem()
    last = int(p.rows["season"].max())
    blind = p.rows[p.rows["season"] == last].drop(columns=["y"]).reset_index(drop=True)
    q = S.Problem(p.name, p.rows[p.rows["season"] < last].reset_index(drop=True), p.groups, p.baselines, test_seasons=(last - 1,), first_train=p.first_train)
    full = S.freeze(q, blind, 8, 1)
    none = S.freeze(q, blind.iloc[:0], 8, 1, season=last)
    assert none["summary"]["selected"] == full["summary"]["selected"] and none["summary"]["rows"] == 0 and none["summary"]["season"] == last
    assert len(none["_predictions"]) == 0 and "prediction" in none["_predictions"].columns
    assert S.frozen_bytes(full["_predictions"]) == S.frozen_bytes(S.freeze(q, blind, 8, 1, season=last)["_predictions"])
    with pytest.raises(ValueError):
        S.freeze(q, blind.iloc[:0], 8, 1)                    # no rows and no season named
    with pytest.raises(ValueError):
        S.freeze(q, blind.iloc[:0], 8, 1, season=last + 1)
    with pytest.raises(ValueError):
        S.freeze(q, blind, 8, 1, season=last + 1)


def test_a_small_or_unseen_segment_gets_the_training_mean():
    p = problem()
    t = next(S.draw(p, 1, n) for n in range(40) if S.draw(p, 1, n)["segmented"])
    rows = p.rows.copy()
    rows.loc[(rows["segment"] == "QB") & (rows.index % 12 > 0), "segment"] = "RB"          # too few quarterbacks to fit
    f = V.fit_trial(p, t, 2024, rows)
    assert "QB" not in f["models"]
    new = rows[rows["season"] == 2024].head(4).assign(segment=["QB", "K", "RB", "WR"])
    got = V.apply_trial(f, new)
    assert got[0] == got[1] == f["fallback"] and got[2] != f["fallback"]


def test_an_input_is_never_guessed():
    p = problem()
    f = V.fit_trial(p, S.draw(p, 1, 0), 2024)
    with pytest.raises(KeyError):
        V.apply_trial(f, p.rows.drop(columns=[f["columns"][0]]))


def test_no_row_or_player_is_in_the_model():
    p = problem()
    m = V.fitted(p, [0, 1, 2], 1, 2024)
    text = V.dumps(m).decode()
    assert "p2019_" not in text and "entity" not in text


# ---- the fit's rows for any player and program, on the made-up league (tests/test_cfb_destination.py) --------------------
@pytest.fixture
def league(tmp_path, monkeypatch):
    from test_cfb_context import _tables
    from test_cfb_store import _ctx

    from cfb.research import store
    from cfb.research.groups import context as C
    from cfb.research.groups import destination as D
    for m in (store, C, D):
        monkeypatch.setattr(m, "first_season", lambda: 2022)
    store.load_groups()
    ctx = _ctx(_tables(tmp_path))
    folder = tmp_path / "features"
    folder.mkdir()
    store.build(2024, ctx).to_parquet(folder / "features_2024.parquet")
    from cfb.research import matrix_problems as MP
    return ctx, MP.season_frame(ctx, 2024, with_outcomes=False, features=folder)


def _same(a: pd.Series, b: pd.Series) -> bool:
    x, y = a.to_numpy(float), b.to_numpy(float)
    return bool(((x == y) | (np.isnan(x) & np.isnan(y))).all())


def test_a_pair_made_for_a_signee_is_his_row_in_the_matrix(league):
    """Alpha's back (11) entered for Bravo: the pair built for him there must be the row the matrix holds for him."""
    from cfb.research.groups import novel as N
    ctx, frame = league
    assert frame.loc["11", "dst_known"] == 1
    x = V.pair_rows(ctx, 2024, frame, pd.DataFrame({"player_id": ["11"], "team": ["Bravo"]}))
    there = [c for c in frame.columns if c.startswith("dst_") or c in [f"nov_{k}" for k in N.OF_THE_DESTINATION]]
    assert len(there) > 50 and set(there) <= set(x.columns)
    assert _same(x.iloc[0][there], frame.loc["11", there])
    own = [c for c in frame.columns if c not in there and c not in ("entity", "segment")]
    assert _same(x.iloc[0][own], frame.loc["11", own]) and x.iloc[0]["team"] == "Bravo"


def test_a_pair_nobody_filed_has_the_destination_columns(league):
    """Alpha's second receiver (13) has no entry: at Bravo and at Charlie he gets destination columns, they differ by
    program, and his own columns do not. A player the season has no row for is left out."""
    ctx, frame = league
    assert np.isnan(frame.loc["13", "dst_known"])
    pairs = pd.DataFrame({"player_id": ["13", "13", "nobody"], "team": ["Bravo", "Charlie", "Bravo"]}, index=[7, 8, 9])
    x = V.pair_rows(ctx, 2024, frame, pairs)
    assert list(x.index) == [7, 8] and (x["dst_known"] == 1).all() and list(x["team"]) == ["Bravo", "Charlie"]
    dst = [c for c in x.columns if c.startswith("dst_") and c != "dst_known"]
    assert x[dst].notna().any(axis=1).all()
    assert x.loc[7, "own_role_target_season_share_l1"] == x.loc[8, "own_role_target_season_share_l1"]
    assert x.loc[7, "nov_dst_rivals_n"] == 0 and x.loc[7, "dst_room_in_others"] == x.loc[7, "dst_room_in"]      # he is not one of the arrivals


def test_scoring_pairs_gives_one_prediction_a_pair(league):
    ctx, frame = league
    rows = frame.assign(y=np.where(frame["share_l1"].notna(), frame["share_l1"], 0.0), season=2023)
    p = S.Problem("fit", pd.concat([rows.assign(season=s) for s in (2021, 2022, 2023)], ignore_index=True),
                  {"core": ["share_l1"], "dst": [c for c in frame.columns if c.startswith("dst_")]}, [], test_seasons=(2023,), first_train=2021)
    model = V.fitted(p, [0, 1], 1, 2024)
    pairs = pd.DataFrame({"player_id": ["13", "13", "11"], "team": ["Bravo", "Charlie", "Bravo"]})
    sc = V.score_pairs(model, ctx, 2024, frame, pairs, chunk=2)
    assert list(sc["player_id"]) == ["13", "13", "11"] and list(sc["team"]) == ["Bravo", "Charlie", "Bravo"] and sc["prediction"].notna().all()


def test_a_served_range_comes_from_the_band_of_the_prediction_and_stays_a_share():
    """serve.range_of: prediction plus its band's error percentiles, inside 0 and 1; no range for a position group the
    table lacks. serve._range_table: the percentiles are of the rows in the band."""
    import numpy as np
    import pandas as pd

    from cfb.research import serve
    rng = np.random.default_rng(3)
    pred = rng.uniform(0, 0.6, 900)
    d = pd.DataFrame({"segment": "QB", "pred": pred, "err": rng.normal(0, 0.02 + pred / 5)})
    t = serve._range_table(d)
    assert list(t) == ["QB"] and len(t["QB"]["edges"]) == serve.RANGE_BANDS - 1 and sum(b["n"] for b in t["QB"]["bands"]) == 900
    widths = [b["hi"] - b["lo"] for b in t["QB"]["bands"]]
    assert widths[0] < widths[1] < widths[2]                       # the error grows with the prediction, and the table follows
    low = d[d["pred"] < t["QB"]["edges"][0]]
    assert t["QB"]["bands"][0]["lo"] == float(np.quantile(low["err"], 0.10)) and t["QB"]["bands"][0]["hi"] == float(np.quantile(low["err"], 0.90))
    lo, hi = serve.range_of(t, ["QB", "QB", "QB", "RB"], [0.0, 0.3, 0.99, 0.3])
    assert lo[0] == 0.0 and hi[2] == 1.0 and lo[1] == 0.3 + t["QB"]["bands"][1]["lo"] and hi[1] == 0.3 + t["QB"]["bands"][1]["hi"]
    assert np.isnan(lo[3]) and np.isnan(hi[3])
    inside = (d["pred"] + d["err"] >= serve.range_of(t, d["segment"], d["pred"])[0]) & (d["pred"] + d["err"] <= serve.range_of(t, d["segment"], d["pred"])[1])
    assert 0.78 <= inside.mean() <= 0.84


def test_a_refit_of_few_rows_is_held_to_its_predictions_not_their_order():
    """serve.agrees: the fit's December refit predicts one row, where a rank correlation does not exist (the first
    serving stopped there, run 47349079251). Few rows: each prediction within MAX_DIFFERENCE. Many: the order."""
    from cfb.research import serve
    one = {"rows_in_both": 1, "rank_correlation": None, "largest_difference": 0.0004}
    assert serve.agrees(one, 1)
    assert not serve.agrees({**one, "largest_difference": 0.02}, 1)
    assert not serve.agrees({**one, "rows_in_both": 0, "largest_difference": None}, 1)
    assert serve.agrees({"rows_in_both": 0, "rank_correlation": None, "largest_difference": None}, 0)       # a refit with no row
    many = {"rows_in_both": 500, "rank_correlation": 0.995, "largest_difference": 0.05}
    assert serve.agrees(many, 500)
    assert not serve.agrees({**many, "rank_correlation": 0.98}, 500)
    assert not serve.agrees({**many, "rows_in_both": 499}, 500)
    assert not serve.agrees({**many, "rank_correlation": None}, 500)
