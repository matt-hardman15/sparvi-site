"""PROJ-1X-2026: the diagnosis of the 1.x projection's folds (cfb/proj/diagnose.py) on made-up rows."""
import json

import numpy as np
import pandas as pd
import pytest

from cfb.proj import diagnose as DG


def _rows(n=200, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"share": rng.uniform(0, 0.6, n), "plays": rng.uniform(300, 500, n), "mult": 1.0, "rate_used": rng.uniform(5, 9, n)})
    d["share_actual"] = (d["share"] + rng.normal(0, 0.15, n)).clip(0, 1)
    d["plays_actual"] = d["plays"] + rng.normal(0, 40, n)
    d["mult_actual"] = 1.0
    d["rate_actual"] = np.where(rng.uniform(size=n) < 0.5, d["rate_used"] + rng.normal(0, 1, n), np.nan)   # half have too few plays for a rate
    d["point"] = d["share"] * d["plays"] * d["rate_used"]
    d["y"] = d["share_actual"] * d["plays_actual"] * d["rate_actual"].fillna(d["rate_used"])
    return d


def test_a_swap_replaces_one_piece_and_all_of_them_give_the_outcome():
    d = _rows()
    assert np.allclose(DG.swapped(d, "all"), d["y"])
    assert np.allclose(DG.swapped(d, "share"), d["share_actual"] * d["plays"] * d["rate_used"])
    assert np.allclose(DG.swapped(d, "plays"), d["share"] * d["plays_actual"] * d["rate_used"])
    # A piece with no actual value keeps its projection.
    none = d["rate_actual"].isna().to_numpy()
    assert none.any() and np.allclose(DG.swapped(d, "rate")[none], d["point"][none])
    p = DG.pieces(d.assign(last_share=d["share"]))
    assert p["r_with_a_piece_replaced_by_what_happened"]["all"] == 1.0 and p["lift"]["share"] > p["lift"]["plays"]


def test_it_refuses_a_season_after_the_last_it_may_score():
    with pytest.raises(AssertionError, match="may not score a season after 2025"):
        DG.rows([2025, 2026])


def test_the_record_says_what_broke_and_that_treating_the_bad_rating_as_missing_mends_it():
    """The committed record (a runner's): the 2025 fold lost to last season's yards at quarterback, the share piece is
    the one whose replacement lifts the correlation, and with ratings under the floor read as missing the fold wins."""
    r = json.loads(DG.OUT.read_text(encoding="utf-8"))
    assert r["reads_no_season_after"] == 2025 and max(r["seasons"]) == 2025 and r["run"]
    assert r["ratings_on_file"]["lowest"] < DG.RATING_FLOOR <= r["ratings_on_file"]["lowest_at_or_over_the_floor"]
    assert r["ratings_on_file"]["under_the_floor_with_a_player_id"] == 1
    qb, chk = r["positions"]["QB"], r["check"]["positions"]["QB"]
    assert qb["by_season"]["2025"]["edge"]["carry"]["interval_90"][1] < 0 < chk["2025"]["edge"]["carry"]["interval_90"][0]
    for g, P in r["positions"].items():
        lift = P["spans"]["2025"]["pieces"]["lift"]
        assert lift["share"] > 10 * max(lift["plays"], lift["rate"]), g
        for s in ("2021", "2022", "2023"):                       # the rating is in no row of these folds
            assert abs(P["by_season"][s]["r"]["point"] - r["check"]["positions"][g][s]["r"]["point"]) < 1e-9
        for s in ("2024", "2025"):
            assert r["check"]["positions"][g][s]["r"]["point"] > P["by_season"][s]["r"]["point"] + 0.04, (g, s)
    no = r["by_rating"]["QB"]["2025"]["without"]
    assert no["share_mean_projected"] > 3 * no["share_mean_actual"]
