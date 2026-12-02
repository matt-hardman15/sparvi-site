"""CFBM-3a: the profile as a search problem. Made-up data only."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
from test_cfb_context import _tables
from test_cfb_store import _ctx

from cfb.research import profile_problem as P
from cfb.research import search as S
from cfb.research import search_run, store
from cfb.research.groups import context as C
from sparvi.config import ROOT


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(store, "first_season", lambda: 2022)
    monkeypatch.setattr(C, "first_season", lambda: 2022)


def test_a_row_is_a_player_and_a_component_with_the_minimum_in_both_seasons(tmp_path, small, monkeypatch):
    monkeypatch.setattr(P, "components", lambda: {k: {**v, "min_n": 20.0} for k, v in _real_components().items()})
    ctx = _ctx(_tables(tmp_path, seasons=(2022, 2023)))
    p = P.build(ctx, last_outcome=2023, with_matrix=False)
    r = p.rows
    assert len(r) and set(r["season"]) == {2023} and r["y"].notna().all()
    assert p.baselines == ["champion", "last_season", "three_season"] and set(p.groups) == {"core", "detail", "history"}
    assert (r["champion"] == r["z_shrunk_l1"]).all() and (r["last_season"] == r["z_raw_l1"]).all()
    assert (r["entity"] == r["player_id"]).all() and (r["segment"] == r["component"]).all()
    # Every row had the minimum in both seasons, and its outcome is the season's adjusted value on the component's scale.
    last, cur = P.season_long(ctx, 2022), P.season_long(ctx, 2023)
    q_last = set(zip(last.loc[last["qualified"], "player_id"], last.loc[last["qualified"], "component"], strict=True))
    q_cur = cur[cur["qualified"]].set_index(["player_id", "component"])["z_adj"]
    for pid, comp, y in zip(r["player_id"], r["component"], r["y"], strict=True):
        assert (pid, comp) in q_last and y == pytest.approx(q_cur[(pid, comp)])
    # A component with no spread between players that season has no standardised outcome, and no row.
    assert len(r) == len(q_last & set(q_cur.dropna().index)) and len(r) <= len(q_last & set(q_cur.index))
    # With no season before the last, the older lags are missing, not zero.
    assert r["z_shrunk_l2"].isna().all() and r["z_shrunk_l3"].isna().all()


def _real_components():
    from cfb.profile import engine as G
    return {f["id"]: {"min_n": float(f["min_n"]), "group": list(f["group"])} for f in G.load_features() if f["adjust"] == "opponent"}


def test_the_three_season_baseline_is_the_registered_one():
    """The same arithmetic as the registered test's baseline (models/cfb/player_profile/backtest.py)."""
    spec = importlib.util.spec_from_file_location("profile_bt", ROOT / "models" / "cfb" / "player_profile" / "backtest.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    assert P.THREE_SEASON == bt.THREE_SEASON
    rng = np.random.default_rng(0)
    comps = list(P.components())[:3]

    def season(n):
        return pd.DataFrame({"player_id": [f"p{i}" for i in range(n)] * len(comps), "component": np.repeat(comps, n),
                             "n": rng.integers(5, 200, n * len(comps)).astype(float), "raw": rng.normal(size=n * len(comps))})
    a, b, c = season(40), season(30), season(20)
    mins = {k: v["min_n"] for k, v in P.components().items()}
    for d in (a, b, c):
        d["qualified"] = d["n"] >= d["component"].map(mins)
    mine = P.three_season([a, b, c])
    as_bt = lambda d: d.rename(columns={"component": "feature"})                                  # noqa: E731
    theirs = bt.three_season([as_bt(a[a["qualified"]]), as_bt(b), as_bt(c)])
    assert np.allclose(mine.to_numpy(), theirs.to_numpy())


def test_the_search_runs_on_the_profile_problem_and_reports_only_aggregates(tmp_path, small, monkeypatch):
    monkeypatch.setattr(P, "components", lambda: {k: {**v, "min_n": 20.0} for k, v in _real_components().items()})
    # A made-up problem of the profile's shape: three baselines, the component as the segment.
    rng = np.random.default_rng(1)
    parts = []
    for t in range(2016, 2026):
        n = 240
        z = rng.normal(size=n)
        prior = rng.normal(size=n)
        d = pd.DataFrame({"season": t, "player_id": [f"p{i % 80}" for i in range(n)], "component": np.repeat(["qb_epa", "rb_epa", "rec_epa"], n // 3),
                          "z_shrunk_l1": z, "z_raw_l1": z + rng.normal(0, 0.3, n), "z_shrunk_l2": prior,
                          "y": 0.4 * z + 0.4 * prior + rng.normal(0, 0.8, n)})
        d["champion"], d["last_season"], d["three_season"] = d["z_shrunk_l1"], d["z_raw_l1"], 0.6 * d["z_raw_l1"] + 0.4 * d["z_shrunk_l2"]
        parts.append(d)
    rows = pd.concat(parts, ignore_index=True)
    rows["entity"], rows["segment"] = rows["player_id"], rows["component"]
    p = S.Problem("profile", rows, {"core": ["z_shrunk_l1"], "history": ["z_shrunk_l2"]}, ["champion", "last_season", "three_season"],
                  test_seasons=(2023, 2024, 2025), first_train=2016)
    res = S.search(p, n_trials=8, seeds=(1, 2))
    res.pop("_predictions")
    res["problem"] = search_run.describe(p)
    assert res["summary"]["baselines"]["champion"]["edge"]["est"] > 0.03            # the earlier season adds to the latest alone
    md = search_run.report(res)
    assert "**8 trials**" in md and "| `champion` |" in md and "Shuffled outcomes" in md and "Probability the search overfit" in md
    import json
    text = json.dumps(res, default=str)
    assert "p17" not in text and "_predictions" not in text                         # no player, no prediction


def test_every_committed_search_report_is_its_result_laid_out():
    import json
    found = sorted(search_run.OUT.glob("search_*.json"))
    assert found
    for f in found:
        res = json.loads(f.read_text(encoding="utf-8"))
        doc = search_run.DOCS / (f.stem + ".md")
        assert doc.read_text(encoding="utf-8") == search_run.report(res), f.name
        assert max(res["summary"]["test_seasons"]) < 2026 and "_predictions" not in res
        # The check that the procedure finds nothing where there is nothing: inside a segment, shuffled outcomes give about zero.
        assert abs(res["shuffled"]["selected_within"]) < 0.02, f.name
