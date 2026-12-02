"""CFBM-N: the outcomes, and the examination of one register entry against a simple model. Made-up rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_cfb_context import _tables
from test_cfb_store import _ctx

from cfb.research import novel_exam as X
from cfb.research import store, targets
from cfb.research.groups import context as C
from cfb.research.groups import destination as D


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(store, "first_season", lambda: 2022)
    monkeypatch.setattr(C, "first_season", lambda: 2022)
    monkeypatch.setattr(D, "first_season", lambda: 2022)


def test_the_vault_seasons_outcomes_are_refused(tmp_path, small):
    ctx = _ctx(_tables(tmp_path))
    with pytest.raises(targets.VaultOutcome):
        targets.outcomes(ctx, targets.VAULT)
    with pytest.raises(targets.VaultOutcome):
        targets.outcomes(ctx, targets.VAULT + 1)


def test_outcomes_say_what_happened_in_the_season(tmp_path, small):
    ctx = _ctx(_tables(tmp_path, seasons=(2022, 2023)))
    y = targets.outcomes(ctx, 2023)
    assert set(y.columns) == {"y_on_team", "y_stay", "y_opps", "y_share", "y_eff", "y_at_dst", "y_share_dst"}
    role = store.season_block(ctx, "role", 2023)
    team_now, team_before = C.team_in(ctx, 2023), C.team_in(ctx, 2022)
    u = store.units(ctx, 2023)
    for pid in y.index:
        kind = D.OPP_OF[u.loc[pid, "group"]]
        on = pid in team_now.index
        assert y.loc[pid, "y_on_team"] == float(on)
        want = role[f"role_{kind}_season_share"].get(pid, np.nan) if f"role_{kind}_season_share" in role.columns else np.nan
        assert y.loc[pid, "y_share"] == pytest.approx(0.0 if np.isnan(want) else want)
        if pid in team_before.index:
            assert y.loc[pid, "y_stay"] == float(on and team_now[pid] == team_before[pid])
        else:
            assert np.isnan(y.loc[pid, "y_stay"])
    # A share needs no minimum; an efficiency does, and is missing below it.
    assert (y["y_share"] >= 0).all() and y["y_eff"].isna().any()
    # With no destination there is no destination outcome; where there is one, the share there is his share or zero.
    has = y["y_at_dst"].notna()
    assert (y.loc[~has, "y_share_dst"].isna()).all()
    assert (y.loc[has, "y_share_dst"] == y.loc[has, "y_share"] * y.loc[has, "y_at_dst"]).all()


def _rows(rng, n=1500, seasons=(2019, 2020, 2021, 2022, 2023, 2024, 2025)):
    parts = []
    for t in seasons:
        talent = rng.normal(size=n)
        hidden = rng.normal(size=n)                                  # what the simple model cannot see
        share_l1 = 0.2 + 0.08 * talent + rng.normal(0, 0.05, n)
        y = 0.2 + 0.06 * talent + 0.05 * hidden + rng.normal(0, 0.05, n)
        parts.append(pd.DataFrame({"season": t, "last_season": t - 1, "player_id": [f"{t}-{i}" for i in range(n)],
                                   "group": rng.choice(["QB", "RB", "WR", "TE"], n), "y_share": y, "share_l1": share_l1,
                                   "share_l2": share_l1 + rng.normal(0, 0.05, n), "eff_l1": rng.normal(size=n),
                                   "who_roster_seasons": rng.integers(1, 5, n).astype(float), "who_portal_in": 0.0,
                                   "nov_real": hidden + rng.normal(0, 0.5, n), "nov_noise": rng.normal(size=n),
                                   "nov_sparse": np.where(rng.random(n) < 0.3, hidden, np.nan)}))
    return pd.concat(parts, ignore_index=True)


def test_a_real_signal_clears_its_shuffled_copies_and_noise_does_not(monkeypatch):
    monkeypatch.setattr(X, "BOOT", 120)
    monkeypatch.setattr(X, "NULL_DRAWS", 40)
    rows = _rows(np.random.default_rng(0))
    rng = np.random.default_rng(1)
    real, null_real = X.examine(rows, "projection", ["nov_real"], rng)
    noise, null_noise = X.examine(rows, "projection", ["nov_noise"], rng)
    sparse, _ = X.examine(rows, "projection", ["nov_sparse"], rng)
    assert real["seasons"] == list(X.DEV) and real["rows"] == 1500 * len(X.DEV) and real["filled"] == 1.0
    assert real["edge"] > 0.05 and real["ci90"][0] > 0 and real["edge"] > 3 * real["null_p95"]
    assert abs(noise["edge"]) < 0.01 and noise["ci90"][0] < 0 < noise["ci90"][1] + 0.01
    assert sparse["edge"] > 0.01 and 0.25 < sparse["filled"] < 0.35             # a signal most players lack still shows
    assert real["simple_r"] == noise["simple_r"]                                # the same simple model under both
    best = np.max(np.vstack([null_real, null_noise]), axis=0)
    assert np.quantile(best, 0.95) >= max(np.quantile(null_real, 0.95), np.quantile(null_noise, 0.95)) - 1e-12
    assert real["edge"] > np.quantile(best, 0.95) > noise["edge"]


def test_a_season_is_predicted_only_from_the_seasons_before_it():
    rows = _rows(np.random.default_rng(2), n=400)
    base = X.walk(rows, ["share_l1"], "y_share")
    later = rows.copy()
    later.loc[later["season"] == 2025, "y_share"] = 99.0                        # the last season's outcomes changed
    again = X.walk(later, ["share_l1"], "y_share")
    pd.testing.assert_series_equal(base, again)                                 # no prediction moved, its own season included
    earlier = rows.copy()
    earlier.loc[earlier["season"] == 2024, "y_share"] += 1.0
    moved = X.walk(earlier, ["share_l1"], "y_share")
    assert np.allclose(moved[rows["season"].isin([2022, 2023, 2024])], base[rows["season"].isin([2022, 2023, 2024])])
    assert not np.allclose(moved[rows["season"] == 2025], base[rows["season"] == 2025])


def test_the_report_states_the_number_of_tries_and_the_bar():
    res = {"register": {"entries": 10, "examined": 0, "columns": 19}, "dev_seasons": [2022, 2023, 2024, 2025], "first_train": 2018, "ridge": 1.0,
           "bootstrap": 1000, "null_draws": 200, "seed": 7, "simple": X.SIMPLE, "tries_made": 2,
           "best_of_null": {"median": 0.004, "p95": 0.009},
           "tries": [{"entry": "a", "columns": ["x"], "model": "fit", "outcome": "y_share_dst", "rows": 900, "players": 880, "seasons": [2022], "filled": 0.5,
                      "simple_r": 0.4, "with_entry_r": 0.43, "edge": 0.03, "ci90": [0.01, 0.05], "null_p95": 0.006},
                     {"entry": "b", "columns": ["z"], "model": "fit", "outcome": "y_share_dst", "rows": 900, "players": 880, "seasons": [2022], "filled": 0.5,
                      "simple_r": 0.4, "with_entry_r": 0.405, "edge": 0.005, "ci90": [0.001, 0.009], "null_p95": 0.006},
                     {"entry": "c", "model": "stay", "outcome": "y_stay", "skipped": "under 30 rows hold a value"}]}
    md = X.report(res)
    assert "holds **10 entries**" in md and "**2 tries**" in md and "**+0.0090**" in md
    assert "**1 of 2 tries**" in md and "`a` for fit" in md and "`b` for fit" not in md.split("## Every try")[0]
    assert "not examined: under 30 rows hold a value" in md
