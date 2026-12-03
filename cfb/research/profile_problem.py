"""The profile as a search problem (CFBM-3a): who will play well next season, component by component.

A row is a player, a profile component and an outcome season t: the player had the component's minimum number of
opportunities in t-1 (so the profile publishes a value for him) and again in t (so there is an outcome). The outcome
is his opponent-adjusted value in t, standardised within the component and season. This is the profile's registered
test as amended on Dec 1, 2026 (G-PROFILE-NEXT: every player, rank correlation), built in the research code from the
store's blocks; the store's profile block counts FCS games from 2022, which the registered test's FBS-only build
does not, so a figure here is close to the registered one and not the same number.

The baselines every candidate must beat, as columns:
  champion      the published profile's value for t-1 (opponent-adjusted and shrunk)
  last_season   his raw value in t-1
  three_season  the weighted mean of his raw values in t-1, t-2 and t-3 (opportunities times 5, 4 and 3, plus the
                component's minimum at the component's average): the same fixed definition as the registered test

The inputs a trial may use, by group (the search decides which): the component's own record (three seasons of value,
volume and reliability), his role, who he is, his team and teammates, and whether and where he is moving. One model
serves every component: values are on each component's own standardised scale, and the segment is the component, so a
trial may fit one model with an offset a component or a model a component.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.profile import engine as G
from cfb.research import features_build as FB
from cfb.research import store
from cfb.research.search import Problem

THREE_SEASON = (5.0, 4.0, 3.0)
FIRST_OUTCOME = 2016                    # the first outcome season with a season before it in the store
TEST = (2022, 2023, 2024, 2025)
KIND = {"QB": "dropback", "RB": "carry", "WR": "target", "TE": "target"}
STATS = ("n", "raw", "adj", "shrunk", "rel")

# Columns of the feature matrix a trial may use, by group. {kind} is the player's own kind of opportunity.
MATRIX = {
    "role": ["own_role_{kind}_season_share_l1", "own_role_{kind}_season_share_l2", "own_games_played_l1", "own_games_share_l1"],
    "who": ["who_roster_seasons", "who_rec_rating", "who_level", "who_weight_z", "who_height_z", "who_elig_left"],
    "team": ["ctx_tm_off_adj_epa_l1", "ctx_tm_off_adj_pass_epa_l1", "ctx_tm_off_adj_run_epa_l1", "ctx_tsrc_srs_rating_l1",
             "ctx_tline_line_yards_adj_l1"],
    "mates": ["ctx_cmates_{kind}_epa_vs_mates_l1", "ctx_cmates_{kind}_pos_rank_l1", "nov_blocked_behind_eff"],
    "move": ["who_portal_in", "dst_class_change", "dst_trn_eff_w5_expected", "dst_trn_share_w5_expected", "home_next_coach_new"],
    "novel": ["nov_rating_minus_share_pct", "nov_ahead_rated_lower", "nov_ahead_rated_higher"],
}
OWN = {"core": ["z_shrunk_l1"], "detail": ["z_raw_l1", "z_adj_l1", "rel_l1", "log_n_l1"],
       "history": ["z_shrunk_l2", "z_shrunk_l3", "log_n_l2", "log_n_l3", "z_three_season"]}


def components() -> dict[str, dict]:
    """The opponent-adjusted components: id -> its minimum and the position groups it is for."""
    return {f["id"]: {"min_n": float(f["min_n"]), "group": list(f["group"])} for f in G.load_features() if f["adjust"] == "opponent"}


def season_long(ctx: store.Ctx, s: int) -> pd.DataFrame:
    """One row per player and component for season s: n, raw, adj, shrunk, rel; and z_* standardised within the
    component among the players who had its minimum (missing for the others)."""
    prof = store.season_block(ctx, "prof", s)
    parts = []
    for fid, info in components().items():
        cols = {st: f"prof_{fid}_{st}" for st in STATS}
        if cols["n"] not in prof.columns:
            continue
        d = pd.DataFrame({st: prof[c] if c in prof.columns else np.nan for st, c in cols.items()})
        d = d[d["n"].notna() & (d["n"] > 0)]
        ok = d["n"] >= info["min_n"]
        for st in ("raw", "adj", "shrunk"):
            mu, sd = d.loc[ok, st].mean(), d.loc[ok, st].std()
            d[f"z_{st}"] = ((d[st] - mu) / sd).where(ok) if sd and sd > 0 else np.nan
        d["qualified"] = ok
        parts.append(d.assign(component=fid, player_id=d.index.to_numpy()))
    if not parts:
        return pd.DataFrame(columns=["player_id", "component", *STATS, "z_raw", "z_adj", "z_shrunk", "qualified"])
    return pd.concat(parts, ignore_index=True)


def three_season(seasons: list[pd.DataFrame]) -> pd.Series:
    """The registered baseline for the qualified rows of seasons[0] (the latest), as a raw value: see THREE_SEASON."""
    last = seasons[0][seasons[0]["qualified"]]
    key = pd.MultiIndex.from_frame(last[["player_id", "component"]])
    mins = last["component"].map({k: v["min_n"] for k, v in components().items()}).to_numpy(float)
    mean = last.groupby("component")["raw"].transform("mean").to_numpy(float)
    num, den = mins * mean, mins.copy()
    for w, df in zip(THREE_SEASON, seasons, strict=False):
        d = df.dropna(subset=["raw"]).drop_duplicates(["player_id", "component"]).set_index(["player_id", "component"])
        n = d["n"].reindex(key).fillna(0.0).to_numpy(float)
        num += w * n * d["raw"].reindex(key).fillna(0.0).to_numpy(float)
        den += w * n
    return pd.Series(num / den, index=last.index)


def rows_for(ctx: store.Ctx, t: int, long: dict[int, pd.DataFrame], matrix: pd.DataFrame | None) -> pd.DataFrame:
    """The rows of outcome season t (outcome missing where he lacked the minimum in t, or t is not a finished season
    the caller passed)."""
    back = [long[s] for s in (t - 1, t - 2, t - 3) if s in long]
    last = back[0][back[0]["qualified"]].copy()
    last["three"] = three_season(back)
    g = last.groupby("component")["three"]
    r = pd.DataFrame({"player_id": last["player_id"].to_numpy(), "component": last["component"].to_numpy(), "season": t,
                      "z_shrunk_l1": last["z_shrunk"].to_numpy(), "z_raw_l1": last["z_raw"].to_numpy(), "z_adj_l1": last["z_adj"].to_numpy(),
                      "rel_l1": last["rel"].to_numpy(), "log_n_l1": np.log(last["n"].to_numpy(float)),
                      "z_three_season": ((last["three"] - g.transform("mean")) / g.transform("std")).to_numpy()})
    key = pd.MultiIndex.from_frame(r[["player_id", "component"]])
    for k, df in enumerate(back[1:], start=2):
        d = df.drop_duplicates(["player_id", "component"]).set_index(["player_id", "component"])
        r[f"z_shrunk_l{k}"] = d["z_shrunk"].reindex(key).to_numpy()
        r[f"log_n_l{k}"] = np.log(d["n"].reindex(key).to_numpy(float))
    for k in (2, 3):
        for c in (f"z_shrunk_l{k}", f"log_n_l{k}"):
            if c not in r.columns:
                r[c] = np.nan
    if t in long:
        cur = long[t][long[t]["qualified"]].drop_duplicates(["player_id", "component"]).set_index(["player_id", "component"])
        r["y"] = cur["z_adj"].reindex(key).to_numpy()
    else:
        r["y"] = np.nan
    r["champion"], r["last_season"], r["three_season"] = r["z_shrunk_l1"], r["z_raw_l1"], r["z_three_season"]
    if matrix is not None:
        pos = matrix["group"].reindex(r["player_id"]).to_numpy()
        for cols in MATRIX.values():
            for tpl in cols:
                v = np.full(len(r), np.nan)
                for pg, kind in KIND.items():
                    c = tpl.format(kind=kind)
                    if c in matrix.columns:
                        v = np.where(pos == pg, matrix[c].reindex(r["player_id"]).to_numpy(float), v)
                r[tpl.replace("{kind}", "kind")] = v
    return r


def vault_rows(season: int, ctx: store.Ctx | None = None, with_matrix: bool = True, features=None) -> pd.DataFrame:
    """The profile's rows for a season, built without reading anything of that season: every player and component with
    the minimum in the season before. For the freeze; the outcome column is empty."""
    store.load_groups()
    ctx = ctx or store.Ctx()
    long = {s: season_long(ctx, s) for s in range(max(season - 3, store.first_season()), season)}
    m = pd.read_parquet((features or FB.OUT) / f"features_{season}.parquet") if with_matrix else None
    r = rows_for(ctx, season, long, m)
    r["entity"], r["segment"] = r["player_id"], r["component"]
    return r.reset_index(drop=True)


def build(ctx: store.Ctx | None = None, last_outcome: int = TEST[-1], with_matrix: bool = True) -> Problem:
    """The problem on finished seasons through `last_outcome` (never the vault season: the loader refuses its block)."""
    store.load_groups()
    ctx = ctx or store.Ctx()
    seasons = range(max(FIRST_OUTCOME - 3, store.first_season()), last_outcome + 1)
    long = {}
    for s in seasons:
        long[s] = season_long(ctx, s)
        ctx.release(before=s + 1, over=0)
    parts = []
    for t in range(FIRST_OUTCOME, last_outcome + 1):
        if t - 1 not in long or not len(long[t - 1]):
            continue
        m = pd.read_parquet(FB.OUT / f"features_{t}.parquet") if with_matrix and (FB.OUT / f"features_{t}.parquet").exists() else None
        parts.append(rows_for(ctx, t, long, m))
    rows = pd.concat(parts, ignore_index=True)
    rows = rows[rows["y"].notna()].reset_index(drop=True)
    rows["entity"], rows["segment"] = rows["player_id"], rows["component"]
    groups = dict(OWN)
    for g, cols in MATRIX.items():
        have = [c.replace("{kind}", "kind") for c in cols if c.replace("{kind}", "kind") in rows.columns and rows[c.replace("{kind}", "kind")].notna().any()]
        if have:
            groups[g] = have
    return Problem(name="profile", rows=rows, groups=groups, baselines=["champion", "last_season", "three_season"],
                   test_seasons=tuple(t for t in TEST if t <= last_outcome), first_train=FIRST_OUTCOME,
                   # The profile ranks players inside a component, so its trials are ranked on that. Ranked on the pooled
                   # measure, a model is paid for knowing that some components run higher among players who qualify
                   # twice, which says nothing about any player (the first search, Dec 1 2026).
                   rank_by="within")
