"""CFBM-3b, 3c: the share, fit and stay problems. Made-up rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.research import matrix_problems as M
from cfb.research import search as S
from cfb.research import store


def _frame(seed=0, n=300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for t in range(2018, 2026):
        share = np.clip(rng.normal(0.2, 0.15, n), 0, 1)
        entered = rng.random(n) < 0.15
        has_dst = entered & (rng.random(n) < 0.7) & (t >= 2021)
        trn = np.where(has_dst, np.clip(share - 0.05 + rng.normal(0, 0.03, n), 0, 1), np.nan)
        stay = np.where(entered, 0.0, (rng.random(n) < 0.9).astype(float))
        y_share = np.clip(np.where(has_dst, trn, share) + rng.normal(0, 0.08, n), 0, 1)
        parts.append(pd.DataFrame({
            "season": t, "entity": [f"p{i}" for i in range(n)], "segment": rng.choice(["QB", "RB", "WR", "TE"], n),
            "on_team_last_season": (rng.random(n) < 0.9).astype(float), "share_l1": share, "share_l2": share + rng.normal(0, 0.05, n),
            "share_l3": np.where(rng.random(n) < 0.5, np.nan, share), "share_three": share,
            "own_role_carry_season_share_l1": share, "own_split_red_zone_epa_l1": rng.normal(size=n), "ctx_tm_off_adj_epa_l1": rng.normal(size=n),
            "who_portal_in": entered.astype(float), "who_elig_left": rng.integers(0, 4, n).astype(float), "who_roster_seasons": rng.integers(1, 5, n).astype(float),
            "dst_trn_share_w5_expected": trn, "dst_room_trn_norm_share": np.where(has_dst, rng.random(n), np.nan), "dst_class_change": np.where(has_dst, 0.0, np.nan),
            "nov_share_x_level_change": np.where(has_dst, 0.0, np.nan), "home_room_n": rng.integers(3, 9, n).astype(float),
            "empty_col_x": np.nan, "y_share": y_share, "y_stay": stay, "y_share_dst": np.where(has_dst, y_share * (rng.random(n) < 0.8), np.nan),
            "y_on_team": 1.0, "y_eff": np.nan, "y_opps": 0.0, "y_at_dst": np.where(has_dst, 1.0, np.nan)}))
    return pd.concat(parts, ignore_index=True)


def test_a_column_belongs_to_its_block():
    store.load_groups()
    blocks = set(store.BLOCKS)
    assert M.group_of("own_split_red_zone_epa_l1", blocks) == "own_split" and M.group_of("own_role_carry_season_share_l1", blocks) == "own_role"
    assert M.group_of("ctx_tm_off_adj_epa_l1", blocks) == "ctx_tm" and M.group_of("ctx_same_team_2_back", blocks) == "ctx"
    assert M.group_of("who_portal_in", blocks) == "who" and M.group_of("dst_trn_share_w5_expected", blocks) == "dst"
    assert M.group_of("nov_big", blocks) == "nov" and M.group_of("home_room_n", blocks) == "home"


def test_the_three_problems_have_their_rows_their_baselines_and_their_groups():
    store.load_groups()
    d = _frame()
    share, fit, stay = M.share(d), M.fit(d), M.stay(d)
    # share: everyone on a team last season; continuing is a baseline, and for a mover so is the translated share.
    assert (share.rows["on_team_last_season"] == 1).all() and share.baselines == ["continues", "three_season", "translated"]
    has = share.rows["dst_trn_share_w5_expected"].notna()
    assert (share.rows.loc[has, "translated"] == share.rows.loc[has, "dst_trn_share_w5_expected"]).all()
    assert (share.rows.loc[~has, "translated"] == share.rows.loc[~has, "share_l1"]).all()
    assert share.groups["core"] == ["share_l1", "share_l2", "share_l3"] and "own_split" in share.groups and "ctx_tm" in share.groups
    assert "empty_col_x" not in [c for cols in share.groups.values() for c in cols]              # an always-empty column is no input
    assert not [c for cols in share.groups.values() for c in cols if c.startswith("y_") or c in ("season", "entity", "segment")]
    # fit: only players whose entry names a program, from the first window on.
    assert fit.rows["y_share_dst"].notna().all() and fit.rows["season"].min() == M.FIT_FIRST and fit.first_train == M.FIT_FIRST
    assert fit.baselines == ["share_before", "translated", "room"] and fit.test_seasons == (2023, 2024, 2025)
    # No baseline and no outcome is an input, and every problem passes the harness's own check before a trial runs.
    for p in (share, fit, stay):
        cols = [c for g in p.groups.values() for c in g]
        assert not set(cols) & (set(p.baselines) | {"y"}) and not [c for c in cols if c.startswith("y_")]
        S.check(p, p.rows)
        assert p.rank_by == "within"
    assert len(fit.rows) < len(share.rows) / 3
    # stay: nothing that knows a destination is an input.
    cols = [c for g in stay.groups.values() for c in g]
    assert not [c for c in cols if c.startswith(("dst_", "nov_"))] and "who_portal_in" in stay.groups["core"]
    assert set(stay.rows["y"].unique()) <= {0.0, 1.0}


def test_a_search_runs_on_the_share_problem():
    store.load_groups()
    p = M.share(_frame(n=250))
    out = S.search(p, n_trials=6, seeds=(1, 2))
    m = out["summary"]
    assert m["baselines"]["continues"]["r"] < m["baselines"]["translated"]["r"]  # movers do not keep their share here
    assert m["selected_r"] > 0.5 and abs(out["shuffled"]["selected_r"]) < 0.1
    assert set(m["selected"]) == {"2022", "2023", "2024", "2025"}
