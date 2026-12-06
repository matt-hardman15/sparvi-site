"""CFBM-1g: feature reliability. Made-up data only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from test_cfb_context import _tables

from cfb.research import reliability as R
from cfb.research import store
from cfb.research.groups import context as C


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(store, "first_season", lambda: 2022)
    monkeypatch.setattr(C, "first_season", lambda: 2022)


def test_the_two_halves_step_up_to_the_whole():
    assert R.stepped_up(0.5) == pytest.approx(2 / 3) and R.stepped_up(1.0) == 1.0 and R.stepped_up(0.0) == 0.0
    assert np.isnan(R.stepped_up(float("nan")))
    # A season of forty plays, split in two: the stepped-up correlation of the halves is the reliability of the whole.
    rng = np.random.default_rng(0)
    skill = rng.normal(0, 1, 4000)
    half = lambda: skill + rng.normal(0, 2 ** 0.5, 4000)                       # noqa: E731  (each half twice as noisy as the whole)
    a, b = pd.Series(half()), pd.Series(half())
    r, n = R.rank_corr(a, b)
    whole_a, whole_b = (a + pd.Series(half())) / 2, (b + pd.Series(half())) / 2   # two independent whole seasons
    truth, _ = R.rank_corr(whole_a, whole_b)
    assert n == 4000 and R.stepped_up(r) == pytest.approx(truth, abs=0.04)
    assert np.isnan(R.rank_corr(a.head(10), b.head(10))[0])                      # too few to say


def test_redundant_columns_count_as_one(monkeypatch):
    monkeypatch.setattr(R, "MIN_N", 10)
    rng = np.random.default_rng(1)
    apart = pd.DataFrame(rng.normal(size=(3000, 12)))
    eff, n = R.participation(apart)
    assert n == 12 and eff == pytest.approx(12, abs=0.6)                          # unrelated columns: all of them
    one = pd.DataFrame({i: apart[0] * (i + 1) + 1e-9 * rng.normal(size=3000) for i in range(12)})
    assert R.participation(one)[0] == pytest.approx(1.0, abs=0.01)                # twelve copies of one thing
    mostly_empty = apart.copy()
    mostly_empty.iloc[:2000, 5] = np.nan
    assert R.participation(mostly_empty)[1] == 11                                 # a column under the fill line is left out


def test_half_the_games_is_half_the_games(tmp_path, small):
    tables = _tables(tmp_path)
    full = R.ResearchLoader()
    full.tables = tables
    halves = []
    for parity in (0, 1):
        h = R.HalfLoader(parity=parity)
        h.tables = tables
        halves.append(h)
    when = pd.Timestamp("2024-02-01")
    plays = full.load("plays_2023", when)
    a, b = (h.load("plays_2023", when) for h in halves)
    assert len(a) + len(b) == len(plays) and len(a) and len(b)
    assert set(a["gameId"] % 2) == {0} and set(b["gameId"] % 2) == {1}
    games = full.load("games_2023", when)
    ga, gb = (h.load("games_2023", when) for h in halves)
    assert sorted(list(ga["id"]) + list(gb["id"])) == sorted(games["id"])
    # A season table is served whole to both: it cannot be split.
    roster = full.load("players_roster_2023", when)
    assert all(len(h.load("players_roster_2023", when)) == len(roster) for h in halves)


def test_the_audit_runs_end_to_end_and_writes_only_aggregates(tmp_path, small, monkeypatch):
    tables = _tables(tmp_path)

    def loader(cls=R.ResearchLoader, **kw):
        L = cls(**kw)
        L.tables = tables
        return L

    monkeypatch.setattr(R, "SPLIT_SEASONS", (2023,))
    monkeypatch.setattr(R, "STABILITY_SEASONS", (2023,))
    monkeypatch.setattr(R, "MIN_N", 3)
    real_ctx = store.Ctx
    monkeypatch.setattr(R.store, "Ctx", lambda loader=None, cache_dir=None, **kw: real_ctx(
        loader=R.HalfLoader(parity=loader.parity) if isinstance(loader, R.HalfLoader) else R.ResearchLoader(), cache_dir=None, **kw))
    made = []
    orig_half, orig_full = R.HalfLoader, R.ResearchLoader

    def half(parity=0):
        h = orig_half(parity=parity)
        h.tables = tables
        made.append(parity)
        return h

    def whole():
        w = orig_full()
        w.tables = tables
        return w

    monkeypatch.setattr(R, "HalfLoader", half)
    monkeypatch.setattr(R, "ResearchLoader", whole)
    monkeypatch.setattr(R.store, "Ctx", lambda loader=None, cache_dir=None, **kw: real_ctx(loader=loader or whole(), cache_dir=None, **kw))
    store.load_groups()
    names = ["role", "tm", "tsrc"]
    sh, st = R.split_half(names), R.stability(names)
    assert sorted(made) == [0, 1]
    # A block made from plays splits; the source's season tables do not.
    assert sh["r"]["role"] and "role_carry_n" in sh["r"]["role"] and "role_carry_n" not in sh["unsplittable"]["role"]
    assert sh["unsplittable"]["tsrc"] and not set(sh["r"]["tsrc"]) & sh["unsplittable"]["tsrc"]
    # Player blocks are read by position group, team blocks across teams.
    assert set(next(iter(sh["r"]["role"].values()))) <= set(R.POSITIONS) and set(next(iter(sh["r"]["tm"].values()))) == {"team"}
    assert st["role"] and all(isinstance(v, list) for d in st["role"].values() for v in d.values())
    # The result holds no player or team: names of blocks and columns, correlations and counts.
    res = {"columns": [{"block": "role", "column": c, "group": g, "splittable": True, "reliability": 0.8, "n_split": 100, "stability": 0.5,
                        "n_stability": 90} for c, d in list(sh["r"]["role"].items())[:3] for g in d],
           "blocks": {"role": {"index": "player_id", "doc": "x"}}, "split_seasons": [2023], "stability_seasons": [2023], "min_n": 3, "min_fill": 0.5,
           "redundancy": {"target": 2025, "by_group": {"own": {pg: {"columns": 10, "effective": 3.2, "rows": 50} for pg in R.POSITIONS}},
                          "all": {pg: {"columns": 10, "effective": 3.2} for pg in R.POSITIONS}}}
    text = json.dumps(res)
    assert not any(team in text for team in ("Alpha", "Bravo", "Charlie", "Delta"))
    md = R.report(res)
    assert "## By block" in md and "## Redundancy" in md and "| `role` |" in md


def test_the_committed_report_is_the_committed_result_laid_out():
    res = json.loads(R.OUT.read_text(encoding="utf-8"))
    assert R.DOC.read_text(encoding="utf-8") == R.report(res)
    assert max(res["split_seasons"] + res["stability_seasons"]) < 2026 and res["redundancy"]["target"] <= 2026
    assert set(res["columns"][0]) == {"block", "column", "group", "splittable", "reliability", "n_split", "stability", "n_stability"}
