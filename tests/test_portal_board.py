"""SC-3a portal board: market tier rules, the ledger freeze (ranking records only when a list changes), and that the
public site data never carries recruiting-service ratings."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cfb.portal import board as B
from cfb.portal import freeze as F
from cfb.proj import pit
from sparvi import ledger
from sparvi.config import ROOT


def _p(**kw):
    base = dict(group="QB", won_role=False, volume=0, hs_stars=None, level="FCS", above_average=False, vor=0.0,
                composite=None, power_bar=0.3)
    return SimpleNamespace(**{**base, **kw})


def test_market_tier_rules():
    assert B.market_tier(_p(level="Power", won_role=True, above_average=True, volume=300)) == 1
    assert B.market_tier(_p(level="FCS", hs_stars=5, vor=5.0)) == 1                 # high recruit producing
    assert B.market_tier(_p(level="G5", won_role=True, volume=300, composite=0.4)) == 2   # Power-level production
    assert B.market_tier(_p(level="Power", volume=60)) == 2                         # Power rotation (backup minimum 50)
    assert B.market_tier(_p(level="G5", won_role=True, volume=300, composite=0.1)) == 3
    assert B.market_tier(_p(level="FCS", hs_stars=4, vor=-1.0)) == 3                # high recruit, little production
    assert B.market_tier(_p(level="FCS", won_role=True, volume=300)) == 4
    assert B.market_tier(_p(level="Power", volume=10)) == 4                         # thin sample


def _res():
    b = pd.DataFrame({"player": ["a", "b", "c", "a", "b", "c"], "team": ["X"] * 3 + ["Y"] * 3, "group": ["QB"] * 6,
                      "yards": [300, 100, 200] * 2, "eff": [0.1, None, 0.3] * 2, "stars": [3, 4, None] * 2, "rating": [0.8, 0.9, None] * 2})
    progs = [{"team": "X", "fit": {"QB": [["c", "similar"], ["a", None]]}}, {"team": "Y St.", "fit": {"QB": [["a", None]], "RB": []}}]
    return {"window": 2027, "board": b, "programs": progs}


def test_freeze_writes_rankings_only_when_a_list_changes(tmp_path):
    day = pd.Timestamp("2027-01-03")
    recs = F.records(_res(), "1.1.0", [], day)
    assert [r["forecast_id"] for r in recs] == ["cfb-portal-2027-x-qb-20270103", "cfb-portal-2027-y-st-qb-20270103"]
    r = recs[0]
    assert r["detail"]["list"] == ["c", "a"] and r["baselines"]["production"] == ["a", "c", "b"]
    assert r["baselines"]["profile"] == ["c", "a", "b"] and r["baselines"]["transfer_rating"] == ["b", "a", "c"]
    gate = lambda m: {"model": m, "version": "1.1.0", "state": "experimental", "reason": "test"}  # noqa: E731
    assert ledger.append_forecasts("cfb", 2027, recs, root=tmp_path, gate=gate) == 2
    existing, _ = ledger.read("cfb", 2027, tmp_path)
    assert F.records(_res(), "1.1.0", existing, day + pd.Timedelta(days=1)) == []      # nothing changed: nothing written
    res = _res()
    res["programs"][0]["fit"]["QB"] = [["a", None], ["c", "similar"]]
    again = F.records(res, "1.1.0", existing, day + pd.Timedelta(days=1))
    assert [x["entity_id"] for x in again] == ["2027:X:QB"]
    # A second run on the day a list was recorded writes nothing for it, even changed (the ledger never replaces a
    # record, and the id carries the day); the next day's run records the change.
    assert F.records(res, "1.1.0", existing, day) == []


def test_site_data_has_no_recruiting_ratings():
    """Matt, Nov 15: 247Sports stars and ratings feed the market tier only; the public files never carry them."""
    d = ROOT / "site" / "data" / "cfb" / "portal"
    seen = 0
    for f in d.glob("board_*.json"):          # a coming window has no entrants yet; the check must not be vacuous overall
        for pl in json.loads(f.read_text(encoding="utf-8"))["players"]:
            assert not ({"stars", "rating", "hs_stars"} & set(pl)), f.name
            seen += 1
    assert seen > 0


def test_freeze_writes_projection_lists_separately(tmp_path):
    """Projected-yards lists (cfb_player_projection) are frozen beside the fit lists, each changing on its own."""
    day = pd.Timestamp("2027-01-03")
    res = _res()
    res["programs"][0]["proj"] = {"QB": [["a", 2100, 900, 3300, 0.6], ["c", 1500, 400, 2700, 0.4]]}
    recs = F.records(res, "1.1.0", [], day, proj_version="1.1.0")
    proj = [r for r in recs if r["model"] == F.PROJ_MODEL]
    assert [r["forecast_id"] for r in proj] == ["cfb-proj-2027-x-qb-20270103"]
    assert proj[0]["detail"]["projections"] == [["a", 2100, 900, 3300], ["c", 1500, 400, 2700]]
    assert proj[0]["target"] == "season_yards" and proj[0]["resolves_after"] == "2028-03-01"
    gate = lambda m: {"model": m, "version": "1.1.0", "state": "experimental", "reason": "test"}  # noqa: E731
    ledger.append_forecasts("cfb", 2027, recs, root=tmp_path, gate=gate)
    existing, _ = ledger.read("cfb", 2027, tmp_path)
    assert F.records(res, "1.1.0", existing, day + pd.Timedelta(days=1), proj_version="1.1.0") == []
    res["programs"][0]["proj"]["QB"].reverse()
    again = F.records(res, "1.1.0", existing, day + pd.Timedelta(days=1), proj_version="1.1.0")
    assert [(r["model"], r["entity_id"]) for r in again] == [(F.PROJ_MODEL, "2027:X:QB:proj")]


# ---- best landing spots by relative fit (Matt, Nov 17) -------------------------------------------------------------
def _fit_board():
    import pandas as pd
    # Two entrants, four programs. "Easy" scores high for everyone (a program-wide effect); the entrants differ in where
    # they fit better than the other does.
    rows = []
    p = {("A", "Easy"): .9, ("A", "X"): .6, ("A", "Y"): .3, ("A", "Closed"): .8,
         ("B", "Easy"): .9, ("B", "X"): .3, ("B", "Y"): .6, ("B", "Closed"): .8}
    for (pl, tm), v in p.items():
        rows.append({"player": pl, "team": tm, "group": "WR", "p": v})
    return pd.DataFrame(rows)


def test_best_spots_rank_by_relative_fit_not_program_wide_scores():
    import pandas as pd
    b = _fit_board()
    avail = pd.Series({("Easy", "WR"): .5, ("X", "WR"): .5, ("Y", "WR"): .5, ("Closed", "WR"): .01})
    intake = pd.Series({"Easy": 10, "X": 10, "Y": 10, "Closed": 10})
    best = B.best_spots(b, avail, intake, {("X", "A"): 812}, n=1)
    assert best["A"] == [["X", 812]] and best["B"] == [["Y", None]]       # each his own program, not "Easy"
    assert "Closed" not in {s[0] for v in B.best_spots(b, avail, intake, {}).values() for s in v}   # below-median opening


def test_best_spots_leave_out_the_program_he_is_leaving():
    """BOARD-OWN-TEAM: 47 of the 1,352 players on the 2026 board had their own team among their spots."""
    import pandas as pd
    b = _fit_board()
    avail = pd.Series({(t, "WR"): .5 for t in ("Easy", "X", "Y", "Closed")})
    intake = pd.Series({"Easy": 10, "X": 10, "Y": 10, "Closed": 10})
    assert B.best_spots(b, avail, intake, {}, n=1)["A"] == [["X", None]]
    best = B.best_spots(b, avail, intake, {}, n=1, leaving={"A": "X", "B": "Easy"})
    assert best["A"][0][0] != "X" and best["B"] == [["Y", None]]
    assert "X" not in {s[0] for s in B.best_spots(b, avail, intake, {}, leaving={"A": "X"})["A"]}
    assert "X" in {s[0] for s in B.best_spots(b, avail, intake, {}, leaving={"A": "X"})["B"]}


def test_best_spots_skip_programs_that_dont_take_transfers():
    import pandas as pd
    b = _fit_board()
    avail = pd.Series({(t, "WR"): .5 for t in ("Easy", "X", "Y", "Closed")})
    best = B.best_spots(b, avail, pd.Series({"Easy": 10, "Y": 10, "Closed": 10, "X": 0}), {})
    assert "X" not in {s[0] for s in best["A"]}


def test_ledger_freeze_waits_for_entries_but_the_site_shows_the_coming_window(monkeypatch):
    import pandas as pd

    from cfb.portal import export as X
    from sparvi.config import cfb
    monkeypatch.setattr(X.M, "portal", lambda *a, **k: pd.DataFrame())     # no entries yet
    nxt = cfb().season + 1
    day = pd.Timestamp("2026-11-17")
    assert nxt in dict(X.windows(day)) and nxt not in dict(X.windows(day, require_entries=True))


def test_freeze_refreshes_the_board_but_records_nothing_before_entries(monkeypatch):
    from cfb.portal import export as X
    calls = {"export": 0, "ledger": 0}
    monkeypatch.setattr(X, "windows", lambda day, require_entries=False: [] if require_entries else [(2027, day)])
    monkeypatch.setattr(X, "export", lambda t, d: calls.__setitem__("export", calls["export"] + 1) or {"window": t, "result": {}})
    monkeypatch.setattr(X, "write_index", lambda done: None)
    monkeypatch.setattr(F.ledger, "append_forecasts", lambda *a, **k: calls.__setitem__("ledger", calls["ledger"] + 1))
    monkeypatch.setattr(F, "cfb", lambda: SimpleNamespace(season=2026))
    assert F.main() == 0 and calls == {"export": 1, "ledger": 0}


def test_the_fit_label_quotes_the_stored_results():
    """The board prints the fit card's `experimental:` reason above every program's list. Its numbers are the stored
    ones (2.0.0, CFBM-PUBLISH): the candidate's one score on the 2026 season against every registered baseline and the
    version it replaces, and the early-window reading on 2025 whose edge over a player's share could not be told from zero."""
    import yaml
    reason = " ".join(yaml.safe_load((ROOT / "models/cfb/system_fit/card.yml").read_text(encoding="utf-8"))["experimental"].split())
    c = json.loads((ROOT / "cfb/research/output/vault_2026_first.json").read_text(encoding="utf-8"))["candidates"]["fit"]
    e, b = c["evaluation"], c["evaluation"]["baselines"]
    assert f"({e['n']} signed transfers)" in reason
    assert (f"{e['point']:.2f} vs. the earlier version {b['champion']['value']:.2f}, raw production {b['raw_production']['value']:.2f}, "
            f"profile only {b['profile_only']['value']:.2f}, share before the move {b['share_before']['value']:.2f} and transfer rating "
            f"{b['transfer_rating']['value']:.2f}") in reason
    assert c["passed"] and all(v["ci90_low"] > 0 for v in c["gate"]["per_baseline"].values()) and "above zero" in reason
    jan = json.loads((ROOT / "cfb/research/output/serve_early_fit.json").read_text(encoding="utf-8"))["dates"]["2025-01-15"]["as_the_source_shows"]
    lo, hi = jan["baselines"]["share_before"]["edge"]["ci90"]
    assert lo < 0 < hi and "could not be told from zero" in reason and f"({jan['rows']} signed transfers)" in reason


def test_leave_rates_fall_back_when_a_cell_is_thin():
    from cfb.fit import model as M
    d = pd.DataFrame({"group": ["QB"] * 10 + ["WR"] * 100, "exp": [4] * 110, "gone": [True] * 10 + [False] * 100})
    r = M.leave_rates_by_group(d)
    assert r[("WR", 4)] == 0.0                         # 100 rows: its own rate
    assert r[("QB", 4)] == r[("*", 4)] == 10 / 110     # 10 rows: the pooled rate
    assert M.UNDERCLASS == 3                           # underclassmen not in the portal count as returning (Matt, Nov 17)


def test_seasons_left_is_the_clock_minus_seasons_in_college():
    """BOARD-EXPORT: an estimate under the five-year rule, never negative, and absent for a window before the rule."""
    from cfb.portal import export as E
    assert [E.seasons_left(x, E.ELIGIBILITY_FROM) for x in (1, 2, 5, 6)] == [4, 3, 0, 0]
    assert E.seasons_left(2, E.ELIGIBILITY_FROM - 1) is None and E.seasons_left(float("nan"), E.ELIGIBILITY_FROM) is None
    pl = pd.DataFrame({"player_id": ["1"], "name": ["A B"], "group": ["QB"], "team_from": ["X"], "level": ["G5"], "height": [74.0],
                       "weight": [210.0], "exp": [3], "share": [0.5], "epa_adj": [0.1], "epa_pct": [60.0], "vor": [1.0], "yards": [900.0],
                       "tier": [2], "floor": [True], "strengths": [[]], "similar": [[]], "destination": [None], "best": [[]],
                       "transferDate": [None], "unfiled": [False], "status": ["portal"], "announced": [None]})
    new, old = E.player_rows(pl, E.ELIGIBILITY_FROM)[0], E.player_rows(pl, E.ELIGIBILITY_FROM - 1)[0]
    assert new["left"] == E.ELIGIBILITY_YEARS - 3 and list(new)[list(new).index("exp") + 1] == "left" and "left" not in old

def test_value_index_blends_history_and_projection_on_the_starters_scale():
    """BOARD-VALUE, on made-up numbers: the reference is the mean of each team's starters; the model's yards are the
    weighted sum with the level term and never below zero; a player's yards are the median over programs at or above
    the position's median opening, never the program he is leaving; the index is 100 x yards / reference."""
    from cfb.portal import value as V
    p = pd.DataFrame({"player_id": list("abcdefgh"), "group": ["QB", "QB", "QB", "REC", "REC", "REC", "REC", "REC"],
                      "team": ["A", "A", "B", "A", "A", "A", "A", "X"], "yards": [3000, 500, 2000, 900, 800, 700, 100, 5000]})
    pos = pd.Series({"a": "QB", "b": "QB", "c": "QB", "d": "WR", "e": "WR", "f": "WR", "g": "WR", "h": "WR"})
    ref = V.starter_yards(p, pos, {"A", "B"})                       # team X is not FBS; the backup and the fourth receiver don't count
    assert ref["QB"] == 2500 and ref["WR"] == 800 and np.isnan(ref["RB"]) and np.isnan(ref["TE"])
    wts = {"QB": {"intercept": 100.0, "y1": 0.5, "y2": 0.1, "y1_d1": -0.1, "proj": 0.2}}
    rows = pd.DataFrame({"pos": ["QB"] * 3, "y1": [2000.0, 2000.0, 0.0], "y2": [1000.0, 1000.0, 0.0], "d1": [0, 1, 0], "proj": [1500.0, 1500.0, -900.0]})
    assert V.predict(rows, wts, V.COLS["A"]).tolist() == [1500.0, 1300.0, 0.0]            # a step up in level costs 200; never below zero
    assert V.predict(rows, {"QB": {k: v for k, v in wts["QB"].items() if k != "proj"}}, V.COLS["B"]).tolist() == [1200.0, 1000.0, 100.0]
    lo, hi = V.band(np.array([100.0, 600.0, 2000.0]), pd.Series(["QB"] * 3), {"QB": {"cuts": [500, 1000], "lo": [-300, -400, -500], "hi": [300, 400, 500]}})
    assert lo.tolist() == [0.0, 200.0, 1500.0] and hi.tolist() == [400.0, 1000.0, 2500.0]
    w = pd.DataFrame({"team": ["A", "B", "C", "D", "A", "B", "C", "D"], "key": ["p"] * 4 + ["q"] * 4, "pos": ["QB"] * 8,
                      "yards": [9000.0, 1000, 2000, 3000, 100, 200, 600, 400], "lo": [0.0, 0, 500, 1500, 0, 0, 0, 0], "hi": [9500.0] * 4 + [900.0] * 4})
    open_share = {("A", "QB"): 0.9, ("B", "QB"): 0.5, ("C", "QB"): 0.5, ("D", "QB"): 0.1}     # the line is 0.5: A, B, C are open
    v = V.typical(w, open_share, {"p": "A", "q": "Z"})
    assert v.loc["p", ["yards", "lo", "programs"]].tolist() == [1500, 250, 2] and v.loc["q", ["yards", "programs"]].tolist() == [300, 3]     # the average, not the median (200)
    i = V.index(v, {"QB": 2500.0})
    assert i.loc["p"].tolist() == [60, 10, 380] and i.loc["q", "val"] == 12
    assert V.index(v, {"QB": float("nan")}).empty and V.ref_seasons(2027) == [2024, 2025]
    assert V.seasons_factor(1, 0.5) == 1 and V.seasons_factor(3, 0.5) == 1.75 and V.seasons_factor(0, 0.5) == 0
    from cfb.portal import export as E
    pl = pd.DataFrame({"player_id": ["p", "z"], "name": ["A B", "C D"], "group": ["QB", "QB"], "team_from": ["X", "Y"], "level": ["G5", "G5"],
                       "height": [74.0, 74.0], "weight": [210.0, 210.0], "exp": [3, 3], "share": [0.5, 0.1], "epa_adj": [0.1, 0.1],
                       "epa_pct": [60.0, None], "vor": [1.0, 0.5], "yards": [900.0, 50.0], "tier": [2, 4], "floor": [True, False],
                       "strengths": [[], []], "similar": [[], []], "destination": [None, None], "best": [[], []], "transferDate": [None, None],
                       "unfiled": [False, False], "status": ["portal", "portal"], "announced": [None, None]})
    out = {r["id"]: r for r in E.player_rows(pl, 2027, i)}
    assert (out["p"]["val"], out["p"]["val_lo"], out["p"]["val_hi"]) == (60, 10, 380) and type(out["p"]["val"]) is int and "val" not in out["z"]
    f = V.fitted()
    assert ("val_all" in out["p"]) == (f is not None) and "val_all" not in out["z"]
    if f:                                                           # three seasons played: two left under the five-year clock
        assert out["p"]["val_all"] == round(60 * (1 + f["discount"]))


def _pairs():
    import pandas as pd
    return pd.DataFrame({"player": ["1", "1", "2", "2", "3", "3"], "team": ["A", "B"] * 3, "group": "QB", "p": 0.5,
                         "eff": 0.0, "yards": 0.0, "stars": 3.0, "rating": 0.8})


def _scored(day="2026-12-04", window=2027):
    import pandas as pd
    return pd.DataFrame({"player_id": ["1", "1", "2", "2"], "team": ["A", "B", "A", "B"], "segment": "QB",
                         "prediction": [0.60, 0.40, 0.20, 0.30], "lo80": [0.3, 0.2, 0.0, 0.1], "hi80": [0.8, 0.6, 0.4, 0.5],
                         "share_l1": 0.5, "window": window, "as_of": day, "model_sha256": "x"})


def test_the_served_fit_replaces_the_score_and_never_silently():
    """board.with_served (CFBM-PUBLISH): a pair takes the served projection and its range; a player the table lacks
    leaves the lists and is counted; no table, or one for another day or window, stops the build."""
    import pytest

    from cfb.portal import board as B
    b = B.with_served(_pairs(), _scored(), 2027, "2026-12-04")
    assert list(b["player"]) == ["1", "1", "2", "2"] and list(b["p"]) == [0.60, 0.40, 0.20, 0.30] and b.attrs["unscored"] == 1
    assert list(b["lo"]) == [0.3, 0.2, 0.0, 0.1] and list(b["hi"]) == [0.8, 0.6, 0.4, 0.5]
    for bad in (None, _scored(day="2026-12-03"), _scored(window=2026)):
        with pytest.raises(B.NotScored):
            B.with_served(_pairs(), bad, 2027, "2026-12-04")


def test_best_spots_of_the_served_fit_compare_a_player_with_his_own_average():
    """A projected share is mostly the player. Player 1 projects higher than player 2 at both programs; relative to
    his own average his best program is A and player 2's is B."""
    import pandas as pd

    from cfb.portal import board as B
    b = B.with_served(_pairs(), _scored(), 2027, "2026-12-04")
    rel = B.relative_fit(b, own=True)
    assert [round(x, 2) for x in rel] == [0.10, -0.10, -0.05, 0.05]
    avail = pd.Series({("A", "QB"): 0.5, ("B", "QB"): 0.5})
    best = B.best_spots(b, avail, pd.Series({"A": 5, "B": 5}), {}, n=1, own=True)
    assert best == {"1": [["A", None]], "2": [["B", None]]}


def test_a_served_fit_list_is_recorded_with_its_own_target_and_projections():
    """freeze.records (CFBM-PUBLISH): a list ranked by the served fit forecasts his first-season share at the program
    and carries each player's share and range; a list of the retired model keeps the two-season target."""
    day = pd.Timestamp("2027-01-03")
    res = _res()
    old = F.records(res, "1.1.16", [], day)[0]
    assert old["target"] == "transfer_success_2y" and old["resolves_after"] == "2029-03-01" and "projections" not in old["detail"]
    res["served"] = True
    res["programs"][0]["fit"]["QB"] = [["c", None, None, 0.41, 0.12, 0.68], ["a", "similar", 1800, 0.30, 0.05, 0.55]]
    res["programs"][1]["fit"]["QB"] = [["a", None, None, 0.22, 0.02, 0.47]]
    new = [r for r in F.records(res, "2.0.0", [], day) if r["entity_id"] == "2027:X:QB"][0]
    assert new["target"] == "year_one_share" and new["horizon"] == "season 2027" and new["resolves_after"] == "2028-03-01"
    assert new["detail"]["list"] == ["c", "a"] and new["detail"]["projections"] == [["c", 0.41, 0.12, 0.68], ["a", 0.30, 0.05, 0.55]]
    assert new["model_version"] == "2.0.0"


def test_the_2026_window_is_never_rebuilt_and_an_unscored_window_keeps_its_published_board(monkeypatch, capsys):
    """export.windows leaves out a frozen window (its board is version 1.1.16's); export_or_keep keeps a window's
    published files when its scored table is missing, unless the run is one that must have made it."""
    from cfb.portal import export as X
    monkeypatch.setattr(X.M, "portal", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(X, "cfb", lambda: SimpleNamespace(season=2026))
    assert 2026 in X.FROZEN_WINDOWS and [t for t, _ in X.windows(pd.Timestamp("2026-12-04"))] == [2027]

    def unscored(t, d):
        raise X.B.NotScored("no table")
    monkeypatch.setattr(X, "export", unscored)
    monkeypatch.delenv("SPARVI_REQUIRE_SCORED", raising=False)
    assert X.export_or_keep(2027, pd.Timestamp("2026-12-04")) is None and "kept as published" in capsys.readouterr().out
    monkeypatch.setenv("SPARVI_REQUIRE_SCORED", "1")
    with pytest.raises(X.B.NotScored):
        X.export_or_keep(2027, pd.Timestamp("2026-12-04"))


def test_defender_totals_are_the_sources_counts_and_fcs_teams_get_no_per_game_divisor():
    """cfb/portal/defense.py (BOARD-DEFENSE): totals under the listing's names, summed over a player's teams, halves kept
    for tackles and sacks; no entry for a player with no defensive line; the groups in the order Matt set."""
    from cfb.portal import defense as DF
    st = pd.DataFrame({"playerId": ["1", "1", "1", "1", "1", "2", "3"],
                       "category": ["defensive", "defensive", "defensive", "defensive", "interceptions", "rushing", "defensive"],
                       "statType": ["TOT", "TOT", "SACKS", "QB HUR", "INT", "YDS", "PD"], "stat": [20.5, 4.0, 2.5, 3.0, 1.0, 55.0, 2.0]})
    games = pd.DataFrame({"homeTeam": ["A", "A", "B"], "awayTeam": ["B", "C", "C"], "homePoints": [21, 14, None], "awayPoints": [7, 10, None]})

    class L:
        tables = {"players_stats_2026": None}

        def load(self, name, as_of, columns=None):
            return (st if name.startswith("players_stats") else games)[columns]
    tot = DF.totals(L(), 2026, pd.Timestamp("2026-12-04"), {"1", "2", "3"})
    assert tot == {"1": {"tkl": 24.5, "sack": 2.5, "hur": 3, "int": 1}, "3": {"pd": 2}}                    # 2 has no defensive line
    assert DF.team_games(L(), 2026, pd.Timestamp("2026-12-04")).to_dict() == {"A": 2, "B": 1, "C": 1}       # only games with a result
    assert list(DF.GROUPS) == ["EDGE", "DB", "LB", "DL"] and DF.GROUP_OF == {"EDGE": "EDGE", "CB": "DB", "S": "DB", "LB": "LB", "DL": "DL"}


def test_the_defenders_listing_reads_a_season_in_progress_on_a_loader_nobody_marked_live(monkeypatch):
    """defense.rows: the export builds the listing before the board, on a loader the board has not yet marked live, and
    in December last season is not complete. The first run on main stopped there (Dec 4 2026): rows marks the loader."""
    from cfb.fit import model as M
    from cfb.portal import defense as DF

    class L:
        pass
    loader = L()
    with pytest.raises(ValueError, match="isn't complete"):                       # what the run hit
        M.season(loader, 2026, pd.Timestamp("2026-12-04"))
    seen = {}

    def entrants(L, t, as_of):
        seen["live"] = getattr(L, "_fit_live", False)
        return pd.DataFrame()
    monkeypatch.setattr(DF, "entrants", entrants)
    assert DF.rows(loader, 2027, "2026-12-04") == [] and seen["live"] is True


def test_the_board_file_itself_says_its_fit_list_is_a_projected_share(monkeypatch):
    """export.export: the description of a served fit list (`fit`) is in the board file, which the page and the
    standing test read, and in the programs file. It was first added after the board file had been written (found
    Dec 4 2026, before the first refresh)."""
    from cfb.portal import export as X
    pl = pd.DataFrame({c: pd.Series(dtype=object) for c in ("group", "vor", "player_id", "status")})
    res = {"players": pl, "programs": [], "served": True, "unscored": 3, "window": 2027,
           "yards": {"kind": "rebuilt", "shown": 9, "players_shown_yards": 7}}
    wrote = {}
    monkeypatch.setattr(X.B, "build", lambda t, as_of, loader=None: res)
    monkeypatch.setattr(X.V, "for_board", lambda *a, **k: (None, None))
    monkeypatch.setattr(X.P, "register_urls", lambda path, rows: {})
    monkeypatch.setattr(X.P, "records", lambda *a, **k: [])
    monkeypatch.setattr(X, "value_check", lambda: None)
    monkeypatch.setattr(X, "export_defense", lambda L, t, as_of: 0)             # the defenders' listing reads real tables
    monkeypatch.setattr(X.P, "with_forecast", lambda prof, sc, t, as_of: prof)  # the forecast profile's table is the daily job's
    monkeypatch.setattr(X, "write_json", lambda path, obj, **k: wrote.__setitem__(path.name, obj))
    X.export(2027, pd.Timestamp("2026-12-04"))
    assert wrote["board_2027.json"]["fit"]["kind"] == "share" and wrote["board_2027.json"]["fit"]["unscored"] == 3
    assert wrote["programs_2027.json"]["fit"] == wrote["board_2027.json"]["fit"] and 0 < wrote["board_2027.json"]["fit"]["range_held"] < 1
    hp = wrote["board_2027.json"]["profile"]                                      # the profile's forecast is described there too
    assert hp["model"].startswith("CFB player profile v") and 0 < hp["range_held"] < 1 and hp["range_rows"] > 0
    # Projected yards rebuilt from that share (cfb_player_projection 2.0.0): the board says so, how its range has held,
    # how many shown players have none, and what the one test of the procedure found.
    pj = wrote["board_2027.json"]["proj"]
    assert pj["kind"] == "rebuilt" and pj["unprojected"] == 2 and 0 < pj["range_held"] < 1 and pj["range_rows"] > 0
    assert pj["test"]["passed"] is True and pj["test"]["edge_90"][0] > 0 and set(pj["test"]["positions"]) == {"QB", "RB", "WR", "TE"}
    assert wrote["programs_2027.json"]["numbers"]["proj_last_train"] == X.B.PROJ_LAST_TRAIN
    res["served"] = False
    X.export(2027, pd.Timestamp("2026-12-04"))
    assert "fit" not in wrote["board_2027.json"] and "proj" not in wrote["board_2027.json"]


def test_a_components_forecast_is_a_percentile_in_the_better_direction_and_never_silent():
    """players.with_forecast (CFBM-PUBLISH 3): the served profile's forecast for a component becomes a percentile among
    next season's qualified players with its range, flipped where lower is better; a component without a forecast, a
    style trait and one under its minimum keep last season's fields alone; no table, or one for another day or window,
    stops the build."""
    from cfb.portal import players as P
    from cfb.portal import served as SV
    assert [round(float(x), 1) for x in SV.percentile([0.0, 1.0, -1.0])] == [50.0, 84.1, 15.9]
    lower = next(f["id"] for f in P.G.load_features() if f.get("better") == "lower" and f["adjust"] == "opponent")
    prof = {"1": [{"id": "qb_epa", "label": "EPA per dropback", "pct": 80}, {"id": lower, "label": "x", "pct": 40},
                  {"id": "qb_ypa", "label": "Yards per attempt", "pct": None}, {"id": "qb_success", "label": "Success rate", "pct": 55}]}
    sc = pd.DataFrame({"player_id": ["1", "1", "1"], "component": ["qb_epa", lower, "qb_ypa"], "z": [1.0, 1.0, 0.5], "lo80": [0.0, 0.0, 0.0],
                       "hi80": [2.0, 2.0, 1.0], "window": 2027, "as_of": "2026-12-04"})
    out = P.with_forecast(prof, sc, 2027, "2026-12-04")["1"]
    assert (out[0]["proj"], out[0]["proj_lo"], out[0]["proj_hi"]) == (84, 50, 98)
    assert (out[1]["proj"], out[1]["proj_lo"], out[1]["proj_hi"]) == (16, 2, 50)                 # lower is better: flipped, range too
    assert "proj" not in out[2] and "proj" not in out[3]                                         # under its minimum; no forecast for him
    for bad in (None, sc.assign(as_of="2026-12-03"), sc.assign(window=2026)):
        with pytest.raises(B.NotScored):
            P.with_forecast(prof, bad, 2027, "2026-12-04")


def _def_stats(rows):
    """A synthetic season-statistics table: (player, team, position, tackles, tfl, pd, int)."""
    out = []
    for pid, team, pos, tkl, tfl, pdef, ints in rows:
        out += [(pid, team, pos, "defensive", "TOT", tkl), (pid, team, pos, "defensive", "TFL", tfl), (pid, team, pos, "defensive", "PD", pdef),
                (pid, team, pos, "interceptions", "INT", ints)]
    return pd.DataFrame(out, columns=["playerId", "team", "position", "category", "statType", "stat"])


class _DefLoader:
    def __init__(self, by_season):
        self.by, self.tables = by_season, {f"players_stats_{s}": None for s in by_season}

    def load(self, name, as_of, columns=None):
        return self.by[int(name.rsplit("_", 1)[1])][columns]


def test_a_defenders_room_and_shares_come_from_the_season_statistics():
    """DEF-PAGES: defense.lines gives a row a player and team with the room his statistics position puts him in and his
    disruption count; defense_open.workload turns them into shares of the room; defense.team_shares into shares of the team."""
    from cfb.portal import defense as DF
    from cfb.portal import defense_open as DO
    L = _DefLoader({2026: _def_stats([("1", "A", "DL", 30.0, 6.0, 1, 0), ("2", "A", "DE", 10.0, 4.0, 0, 0), ("3", "A", "LB", 60.5, 5.0, 2, 1),
                                      ("4", "A", "CB", 20.0, 0.0, 6, 2), ("5", "A", "WR", 2.0, 0.0, 0, 0), ("6", "B", "S", 40.0, 1.0, 3, 1)])})
    w = DF.lines(L, 2026, pd.Timestamp("2026-12-04")).set_index("pid")
    assert w["room"].dropna().to_dict() == {"1": "DL", "2": "DL", "3": "LB", "4": "DB", "6": "DB"} and pd.isna(w.loc["5", "room"])   # a receiver's tackles have no room
    assert w.loc["3", ["tkl", "tfl", "pd", "int", "hav"]].tolist() == [60.5, 5.0, 2.0, 1.0, 8.0]
    assert DF.ROOM_OF_GROUP == {"EDGE": "DL", "DL": "DL", "LB": "LB", "DB": "DB"} and set(DF.ROOM_OF_GROUP.values()) == set(DF.ROOMS)
    wl = DO.workload(L, 2026, pd.Timestamp("2026-12-04")).set_index("pid")
    assert "5" not in wl.index and wl.loc["1", "tkl_sh"] == 0.75 and wl.loc["2", "tkl_sh"] == 0.25 and wl.loc["2", "hav_sh"] == pytest.approx(4 / 11)
    assert wl.loc["3", "tkl_sh"] == 1.0 and wl.loc["6", "hav_sh"] == 1.0
    sh = DF.team_shares(L, 2026, pd.Timestamp("2026-12-04"))
    assert sh[("3", "A")] == (round(60.5 / 122.5, 3), round(8 / 27, 3)) and sh[("6", "B")] == (1.0, 1.0)     # the receiver's two tackles are the team's too
    assert DF.lines(_DefLoader({}), 2025, pd.Timestamp("2026-12-04")).empty


def test_defensive_openings_count_portal_entries_in_full_seniors_at_their_rate_and_underclassmen_not_at_all(monkeypatch):
    """DEF-PAGES: cfb/portal/defense_open.py. A room's opening is the share credited to players with a portal entry,
    plus seniors' shares times the rate seniors have been gone before; an underclassman outside the portal returns."""
    from cfb.fit import model as M
    from cfb.portal import defense_open as DO
    past = _def_stats([(str(i), "A", "LB", 10.0, 1.0, 0, 0) for i in range(10)])
    nxt = _def_stats([(str(i), "A", "LB", 10.0, 1.0, 0, 0) for i in range(6)])                 # 4 of 10 fifth-year players gone
    now = _def_stats([("p", "A", "LB", 50.0, 5.0, 0, 0), ("s", "A", "LB", 30.0, 5.0, 0, 0), ("u", "A", "LB", 20.0, 0.0, 0, 0),
                      ("c", "A", "CB", 10.0, 0.0, 4, 0), ("x", "Z", "LB", 99.0, 9.0, 0, 0)])
    L = _DefLoader({2024: past, 2025: nxt, 2026: now})
    monkeypatch.setattr(M, "CLOCK_FROM", 2028)                     # the rates' rule: the windows before the five-year clock
    monkeypatch.setattr(M, "LEAVE_SEASONS", 2)
    monkeypatch.setattr(M, "LEAVE_MIN_N", 5)
    monkeypatch.setattr(M, "FIRST_SEASON", 2024)
    monkeypatch.setattr(M, "live", lambda loader: loader)
    monkeypatch.setattr(M, "done", lambda s: pd.Timestamp(s + 1, 1, 20))
    monkeypatch.setattr(M, "season", lambda loader, s, as_of: {"conf": {"A": "Sun Belt"}})
    monkeypatch.setattr(DO, "_fbs", lambda loader, s, as_of: {"A"})                          # Z is not an FBS program: no row
    monkeypatch.setattr(DO, "_links", lambda loader, s, as_of: {"p"} if s == 2027 else set())
    monkeypatch.setattr(DO, "_exp", lambda loader, s, as_of: pd.Series({**{str(i): 5 for i in range(10)}, "p": 2, "s": 5, "u": 2, "c": 4}))
    rates, n = DO.leave_rates(L, 2027, pd.Timestamp("2026-12-04"))
    assert n == 16 and rates[("LB", 5)] == pytest.approx(10 / 16)        # 2024->2025: 4 of 10 gone; 2025->2026: all 6 (none has a 2026 line)
    progs, numbers = DO.openings(L, 2027, pd.Timestamp("2026-12-04"))
    assert [x["team"] for x in progs] == ["A"] and progs[0]["conf"] == "Sun Belt"
    lb, db = progs[0]["open"]["LB"], progs[0]["open"]["DB"]
    assert lb == {"n": 3, "tkl": round(0.5 + 0.3 * 10 / 16, 3), "tkl_p": 0.5, "hav": round(0.5 + 0.5 * 10 / 16, 3), "hav_p": 0.5}
    assert db == {"n": 1, "tkl": DO.DEFAULT_RATE, "tkl_p": 0.0, "hav": DO.DEFAULT_RATE, "hav_p": 0.0}       # a room and experience never seen
    assert "DL" not in progs[0]["open"]                                                       # no line there: no room
    assert numbers["leave_players"] == 16 and numbers["underclass"] == M.UNDERCLASS and numbers["leave_rates"]["LB"] == {"5": 0.62}
    assert numbers["clock_years"] is None
    # BOARD-FIVE-YEAR: from the 2027 window no rate is used. The fifth-year player counts in full, the fourth-year corner
    # (a season left) not at all, and nothing is measured on past seasons.
    monkeypatch.setattr(M, "CLOCK_FROM", 2027)
    monkeypatch.setattr(DO, "leave_rates", lambda loader, t, as_of: pytest.fail("the clock reads no leave rates"))
    progs, numbers = DO.openings(L, 2027, pd.Timestamp("2026-12-04"))
    assert progs[0]["open"]["LB"] == {"n": 3, "tkl": 0.8, "tkl_p": 0.5, "hav": 1.0, "hav_p": 0.5}
    assert progs[0]["open"]["DB"] == {"n": 1, "tkl": 0.0, "tkl_p": 0.0, "hav": 0.0, "hav_p": 0.0}
    assert numbers["clock_years"] == 5 and numbers["leave_players"] == 0 and not any(numbers["leave_rates"].values())


def test_a_projection_is_inside_its_own_range():
    """PROJ-RANGE: a bin whose 90th residual is below zero (most such players finish under their projection) used to
    put the range's top under the projection. The range holds the point, never goes below zero, and is otherwise the
    projection plus the bin's residuals."""
    bins = {"QB": {"edges": [0.0, 100.0], "q10": [-90.0, -200.0], "q90": [-6.0, 300.0]}}
    c = pit._intervals(pd.DataFrame({"category": ["QB", "QB", "QB", "TE_rec"], "proj": [50.0, 95.0, 400.0, 30.0]}), bins)
    q = c[c["category"] == "QB"]
    assert (q["lo80"] <= q["proj"]).all() and (q["proj"] <= q["hi80"]).all() and (q["lo80"] >= 0).all()
    assert q["hi80"].tolist() == [50.0, 95.0, 700.0] and q["lo80"].tolist() == [0.0, 5.0, 200.0]
    assert c.loc[c["category"] == "TE_rec", ["lo80", "hi80"]].isna().all().all()      # a category without bins has no range


def test_board_yards_are_the_served_share_times_the_programs_plays_times_his_rate(monkeypatch):
    """cfb/proj/rebuilt.py `board_yards` (cfb_player_projection 2.0.0): the registered assembly on the board's pairs.
    The share is the served fit's, inside 0 and 1; the plays and the passer's and runner's rates are the projection's;
    a receiver's rate is his own yards per target. A pair the fit predicts in another position has no yards."""
    from cfb.proj import rebuilt as R
    day, nan = pd.Timestamp("2026-12-06"), float("nan")
    w = pd.DataFrame({"team": ["X", "X", "X", "X", "Y"], "player_id": ["q", "r", "w", "e", "q"], "key": ["q", "r", "w", "e", "q"],
                      "pos": ["QB", "RB", "WR", "TE", "QB"], "group": ["QB", "RB", "REC", "REC", "QB"],
                      "category": ["QB", "RB", "WR_rec", "TE_rec", "QB"], "share": [0.5, 0.3, 0.2, 0.1, 0.4], "rate": [7.0, 5.0, nan, nan, 7.0],
                      "proj": [1000.0, 300.0, 400.0, 100.0, 900.0], "level_t": [2, 2, 2, 2, 1], "lo80": 0.0, "hi80": 0.0})
    monkeypatch.setattr(pit, "whatif", lambda L, t, as_of, entrants, programs, last_train=None: w.copy())

    class Loader_:
        pass
    L = Loader_()
    L._proj_state = {(2027, day, None, 2025): {"vol": pd.DataFrame({"pass_pg": [30.0, 40.0], "run_pg": [35.0, 30.0], "games": [12.0, 12.0]}, index=["X", "Y"])}}
    hist = pd.DataFrame({"season": 2026, "player_id": ["w", "z", "e"], "pos": ["WR", "WR", "TE"], "n": [100.0, 100.0, 50.0],
                         "yards": [1000.0, 600.0, 300.0], "level": [2, 2, 2], "team": "A"})
    hist["rate"] = hist["yards"] / hist["n"]
    seen = {}

    def model(L, t, last_train=None):
        seen["last_train"] = last_train
        return {"t": t, "p": hist, "k": {"WR": 100, "TE": 100}, "last": last_train, "position_mean": {"WR": 8.0, "TE": 6.0}}
    monkeypatch.setattr(R, "receiver_model", model)
    sc = pd.DataFrame({"player_id": ["q", "q", "r", "w", "e"], "team": ["X", "Y", "X", "X", "X"], "segment": ["QB", "QB", "RB", "WR", "WR"],
                       "prediction": [0.6, 1.3, 0.25, 0.2, 0.1]})
    table = {c: {"edges": [0.0], "q10": [-100.0], "q90": [200.0]} for c in R.CATEGORY.values()}
    out = R.board_yards(L, 2027, day, None, ["X", "Y"], sc, last_train=2025, table=table).set_index(["key", "team"])
    assert seen["last_train"] == 2025
    # QB: share x pass plays x yards per dropback (a share above 1 is shown as 1); RB: share x run plays x yards per carry
    assert out.loc[("q", "X"), "proj"] == pytest.approx(0.6 * 360 * 7.0) and out.loc[("q", "Y"), "proj"] == pytest.approx(1.0 * 480 * 7.0)
    assert out.loc[("r", "X"), "proj"] == pytest.approx(0.25 * 420 * 5.0)
    # WR: his 10 yards a target over 100 targets, pulled halfway to the position's 8 (K 100): 9 a target
    assert out.loc[("w", "X"), "proj"] == pytest.approx(0.2 * 360 * 9.0) and out.loc[("w", "X"), "share"] == 0.2
    assert ("e", "X") not in out.index                                           # predicted as a receiver, listed as a tight end
    assert (out["lo80"] == out["proj"] - 100).all() and (out["hi80"] == out["proj"] + 200).all()
    assert out.loc[("q", "X"), "published"] == 1000.0 and out.loc[("q", "X"), "published_share"] == 0.5
    c = out.attrs["counts"]
    assert (c["players"], c["players_with_yards"], c["players_predicted_in_another_position"], c["players_without_a_fit_prediction"]) == (4, 3, 1, 0)


def test_the_rebuilt_yards_range_is_tabled_from_misses_and_checked_on_a_season_left_out():
    """cfb/proj/rebuilt.py `ranges`: outcome minus projection by position and band of the projection; how often the
    range held is measured on each season with a table made from the others, on the players a board shows. The table
    made from those players is the one of record unless a band of it is thin."""
    from cfb.proj import rebuilt as R
    rng = np.random.default_rng(3)
    n = 2400
    d = pd.DataFrame({"season": rng.choice([2023, 2024, 2025], n), "position": rng.choice(["QB", "RB", "WR", "TE"], n),
                      R.REGISTERED: rng.uniform(0, 1000, n), "shown": rng.random(n) < 0.6})
    d["y"] = (d[R.REGISTERED] + rng.normal(0, 150, n)).clip(lower=0)
    r = R.ranges(d)
    assert r["of_record"] == "shown" and not r["thin_bands"] and r["seasons"] == [2023, 2024, 2025]
    t = r["shown"]["table"]
    assert set(t) == set(R.CATEGORY.values()) and all(len(b["q10"]) == R.RANGE_BINS and sum(b["rows"]) > 0 for b in t.values())
    assert sum(sum(b["rows"]) for b in t.values()) == int(d["shown"].sum()) == r["shown"]["rows"]
    assert 0.7 < r["shown"]["held_out"]["all"] < 0.9 and r["shown"]["held_out"]["rows"] == int(d["shown"].sum())
    w = R.with_range(d, t, R.REGISTERED)
    assert ((w["lo80"] <= w[R.REGISTERED]) & (w[R.REGISTERED] <= w["hi80"]) & (w["lo80"] >= 0)).all()
    few = d.assign(shown=d["shown"] & (rng.random(n) < 0.1))                    # under 30 rows a band
    r2 = R.ranges(few)
    assert r2["of_record"] == "every_transfer" and r2["thin_bands"]


def test_the_projection_label_quotes_the_stored_results():
    """The board prints the projection card's `experimental:` reason above every projected-yards list. Its numbers are
    the stored ones (2.0.0, CFBM-PUBLISH (2)): the rebuilt yards' one score on the 2026 season's transfers, and the 1.x
    projection's own registered test on that season, which the plays and two of the rates still come from."""
    import yaml
    reason = " ".join(yaml.safe_load((ROOT / "models/cfb/player_projection/card.yml").read_text(encoding="utf-8"))["experimental"].split())
    y = json.loads((ROOT / "cfb/research/output/vault_2026_yards_first.json").read_text(encoding="utf-8"))["yards"]
    v, e, bp = y["version"], y["edge"]["point"], y["by_position"]
    assert y["run"] and y["passed"] and f"({y['rows']} players, read once" in reason
    assert (f"rank correlation {y['within'][v]:.2f} vs. the earlier projection {y['within']['point']:.2f} and last season's yards "
            f"{y['within']['carry']:.2f}") in reason
    assert f"was {e['point']:.2f} (90% interval {e['interval_90'][0]:.2f} to {e['interval_90'][1]:.2f})" in reason and e["interval_90"][0] > 0
    clear = {g for g, p in bp.items() if p["edge"]["point"]["interval_90"][0] > 0}
    assert clear == {"QB", "RB"} and "clear of zero for quarterbacks and running backs and not for wide receivers or tight ends" in reason
    assert bp["TE"]["bias"][v] > 0 and f"tight ends came out {bp['TE']['bias'][v]:.0f} yards high on an average of {bp['TE']['mean_outcome']:.0f}" in reason
    p = json.loads((ROOT / "cfb/research/output/vault_2026_first.json").read_text(encoding="utf-8"))["published"]["cfb_player_projection"]
    seg, gate = p["evaluation"]["segments"], p["gate"]["per_segment"]
    assert f"({p['evaluation']['n']:,} players of every kind" in reason
    assert f"at quarterback ({seg['QB']['point']:.2f} vs. {seg['QB']['baselines']['carry']['value']:.2f})" in reason
    assert not gate["QB"]["checks"]["beats_baseline"] and gate["TE"]["checks"]["beats_baseline"] and not gate["TE"]["passed"]


def test_seasons_left_confirmed_by_hand_replaces_the_estimate(tmp_path):
    """BOARD-ELIG: a count read from a public report replaces the estimate on that player's row and marks it; nobody
    else's row changes, a window before the rule gains nothing, and a bad table is refused."""
    from cfb.portal import eligibility as EL
    assert all(r["window"] >= 2027 and r["source"] and r["checked"] for r in EL.rows())      # the committed table is well formed
    f = tmp_path / "e.csv"
    head = "# a comment\n" + ",".join(EL.COLUMNS) + "\n"
    f.write_text(head + '2027,7,A B,1,"a report, with a comma",2026-12-07\n2028,7,A B,0,later,2027-12-01\n', encoding="utf-8")
    known = EL.confirmed(2027, f)
    assert known == {"7": 1} and EL.confirmed(2028, f) == {"7": 0} and EL.confirmed(2026, f) == {}
    assert EL.apply({"id": "7", "left": 4}, known) == {"id": "7", "left": 1, "left_by": "hand"}
    assert EL.apply({"id": "8", "left": 4}, known) == {"id": "8", "left": 4}
    assert EL.apply({"id": "7"}, known) == {"id": "7"}                                       # no estimate: a window before the rule
    for bad in ('2027,7,A B,6,x,2026-12-07\n', '2027,7,A B,1,,2026-12-07\n', '2027,7,A B,1,x,2026-12-07\n2027,7,A B,2,y,2026-12-07\n'):
        f.write_text(head + bad, encoding="utf-8")
        with pytest.raises(ValueError):
            EL.rows(f)


def test_a_declared_defender_leaves_in_full_and_his_room_says_how_much(monkeypatch):
    """Dec 14 2026: a defender on the declarations table counts as leaving whatever his class. His room's record gives the
    part of the opening that is declarations, his program names him, a declared player who is in the portal too stays
    the portal's, and a name two defenders at the school share links nobody."""
    from cfb.fit import model as M
    from cfb.portal import defense_open as DO
    day = pd.Timestamp("2026-12-14")
    now = _def_stats([("p", "A", "LB", 50.0, 5.0, 0, 0), ("s", "A", "LB", 30.0, 5.0, 0, 0), ("u", "A", "LB", 20.0, 0.0, 0, 0),
                      ("c", "A", "CB", 10.0, 0.0, 4, 0), ("d", "A", "CB", 30.0, 0.0, 0, 0)])
    L = _DefLoader({2026: now})
    monkeypatch.setattr(M, "live", lambda loader: loader)
    monkeypatch.setattr(M, "done", lambda s: pd.Timestamp(s + 1, 1, 20))
    monkeypatch.setattr(M, "season", lambda loader, s, as_of: {"conf": {"A": "Sun Belt"}})
    monkeypatch.setattr(DO, "_fbs", lambda loader, s, as_of: {"A"})
    monkeypatch.setattr(DO, "_links", lambda loader, s, as_of: {"p"})
    monkeypatch.setattr(DO, "_exp", lambda loader, s, as_of: pd.Series({k: 2 for k in "psucd"}))      # every one an underclassman
    monkeypatch.setattr(DO, "leave_rates", lambda loader, t, as_of: ({}, 0))
    monkeypatch.setattr(DO, "_names", lambda loader, s, as_of: {"p": "Pat Portal", "s": "Sam Stay", "u": "Ulric Young Jr.", "c": "Cal Corner", "d": "Cal Corner"})
    assert DO.openings(L, 2027, day)[0][0]["open"]["LB"] == {"n": 3, "tkl": 0.5, "tkl_p": 0.5, "hav": 0.5, "hav_p": 0.5}   # no table here: as before
    table = pd.DataFrame({"school": ["A", "A", "A", "B"], "name": ["ULRIC YOUNG", "Cal Corner", "Pat Portal", "Sam Stay"],
                          "announced": ["2026-12-10", None, "2026-12-11", "2026-12-12"]})
    monkeypatch.setattr(DO, "_declarations", lambda loader, t, as_of: table)
    progs, numbers = DO.openings(L, 2027, day)
    assert progs[0]["open"]["LB"] == {"n": 3, "tkl": 0.7, "tkl_p": 0.5, "tkl_d": 0.2, "hav": 0.5, "hav_p": 0.5, "hav_d": 0.0}
    assert progs[0]["open"]["DB"] == {"n": 2, "tkl": 0.0, "tkl_p": 0.0, "hav": 0.0, "hav_p": 0.0}       # two Cal Corners: neither is taken out
    assert progs[0]["declared"] == [["Ulric Young Jr.", "LB", 0.2, "2026-12-10"]] and numbers["declared"] == 1


def test_from_2027_an_opening_counts_the_five_year_clock_and_no_leave_rate(monkeypatch):
    """BOARD-FIVE-YEAR (Matt, Jan 1 2027): cfb/fit/model.py `availability`. A player not in the portal counts in full once
    five seasons have passed since he first enrolled and not at all before: the quarterback in his fourth season, whom the
    rates before the five-year rule had mostly gone, is back. A portal entry still counts in full."""
    from cfb.fit import data as D
    from cfb.fit import model as M
    from cfb.portal import export as EX
    assert (M.CLOCK_YEARS, M.CLOCK_FROM) == (EX.ELIGIBILITY_YEARS, EX.ELIGIBILITY_FROM)        # one clock for the openings and the seasons-left column
    assert [M.clock_leave(x) for x in (1, 3, 4, 5, 6)] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert M.clock_applies(2027) and M.clock_applies(2028) and not M.clock_applies(2026)
    work = pd.DataFrame({"team": ["A"] * 5 + ["B"], "group": ["QB", "QB", "RB", "RB", "RB", "QB"],
                         "player_id": ["q4", "q5", "r4", "r6", "rp", "b2"], "share": [0.64, 0.36, 0.41, 0.15, 0.30, 1.0]})
    monkeypatch.setattr(M, "season", lambda loader, s, as_of: {"workload": work, "roster": pd.DataFrame()})
    monkeypatch.setattr(M, "recruits", lambda loader, s, as_of: pd.DataFrame())
    monkeypatch.setattr(D, "experience", lambda s, rosters, recruits: pd.Series({"q4": 4, "q5": 5, "r4": 4, "r6": 6, "rp": 2, "b2": 2}))
    monkeypatch.setattr(M, "portal", lambda loader, s, as_of: pd.DataFrame({"name": ["rp"]}))
    monkeypatch.setattr(M, "link", lambda p, rosters: pd.DataFrame({"player_id": ["rp"], "transferDate": ["2026-12-20T00:00:00.000Z"]}))
    monkeypatch.setattr(M, "leave_rates_by_group", lambda d: pytest.fail("the clock reads no leave rates"))
    a = M.availability(object(), 2027, pd.Timestamp("2027-01-01")).set_index(["team", "group"])
    assert a.loc[("A", "QB")].round(3).tolist() == [0.36, 0.0, 0.36]                # the fifth-year backup only: open, from the portal, expected
    assert a.loc[("A", "RB")].round(3).tolist() == [0.45, 0.30, 0.15]               # the portal entry and the sixth-year back
    assert a.loc[("B", "QB")].round(3).tolist() == [0.0, 0.0, 0.0]
