"""CFBM-0 (PLAN-cfb-models Phase 0): the three champions' registered folds, row by row, for the error and power analysis.

    python -m cfb.research.phase0_rows projection|fit|profile|hindsight

Runs each model's backtest module on its registered folds (2021-2025; never the 2026 vault) through the point-in-time
loader, exactly as backtest.runner does, and keeps the scored rows with the attributes the analysis splits on. Rows go to
data/raw/cfb/research/ (never committed: they are player-level); only the aggregates in phase0_report.py leave the
laptop. No model is changed and nothing is written to a model folder.

EXPLORATORY: every season here has been seen. Logged in PLAN-fit's test-use log.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from backtest import runner
from backtest.asof import Loader
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.proj import pit
from sparvi import registry
from sparvi.config import ROOT

OUT = ROOT / "data" / "raw" / "cfb" / "research"
VAULT = 2026
SPRING = "04-01"                       # entries filed from April 1 are the spring window's


def _spec(name: str):
    m = registry.get(name)
    spec = m.card["backtest"]
    folds = runner.folds_for(spec, fast=False)
    assert all(f.test_season < VAULT for f in folds), "a registered fold reads the vault"
    return runner.load_module(spec["module"]), spec, folds


def _games_played(L, s: int) -> pd.DataFrame:
    """player_id -> games he was credited in and his team's games, season s (an injury or benching proxy)."""
    as_of = M.done(s)
    pp = L.load(f"play_players_{s}", as_of, columns=["game_id", "player_id", "role", "team"])
    pp = pp[pp["player_id"].notna() & pp["role"].isin(["passer", "rusher", "target"])]
    g = pp.groupby("player_id").agg(games=("game_id", "nunique"), team=("team", lambda x: x.mode().iloc[0])).reset_index()
    tg = pp.groupby("team")["game_id"].nunique()
    g["team_games"] = g["team"].map(tg)
    return g.assign(player_id=g["player_id"].astype(str))[["player_id", "games", "team_games"]]


def _oc_kept() -> dict[tuple[int, str], bool]:
    """(season, school) -> the program kept an offensive coordinator from the season before (FIT-OC's continuity)."""
    from cfb.fit.oc_report import continuity
    c = continuity()
    return {(int(s), sc): bool(k) for s, sc, k in zip(c["season"], c["school"], c["kept_oc"], strict=True)}


# ---- projection -------------------------------------------------------------------------------------------------------
def projection(L: Loader | None = None) -> pd.DataFrame:
    mod, spec, folds = _spec("cfb_player_projection")
    L = L or Loader()
    oc = _oc_kept()
    out = []
    for f in folds:
        t = f.test_season
        pred, audit = runner.fold_predictions(mod, L, f)
        assert audit["passes"], audit
        df = runner.score_fold(mod, L, f, pred)
        cte = L.__dict__["_proj_state"][(t, pd.Timestamp(f.decision_date), None, None)]["cte"]
        cte = cte.assign(entity_id=[f"{t}|{tm}|{c}|{k}" for tm, c, k in zip(cte["team"], cte["category"], cte["key"], strict=True)])
        keep = ["entity_id", "team", "exp", "dlvl", "last_share", "any_last", "eff", "hs", "level_t", "share", "rate"]
        df = df.merge(cte[keep].drop_duplicates("entity_id"), on="entity_id", how="left")
        vr = pit._volume_rows(L, [t]).set_index("team")
        df["new_hc"] = df["team"].map(vr["new_hc"])
        df["oc_kept"] = [oc.get((t, tm)) for tm in df["team"]]
        for s, tag in ((t - 1, "prev"), (t, "cur")):
            g = _games_played(L, s).set_index("player_id")
            df[f"games_{tag}"] = df["player"].map(g["games"])
            df[f"team_games_{tag}"] = df["player"].map(g["team_games"])
        # Season-t yards by players nobody projected, per category (the universe gap).
        cur = pit.season(L, t)
        prod = cur["p"][cur["p"]["team"].isin(set(cur["conf"]))]
        df.attrs.setdefault("produced", {})[t] = prod.groupby("group")["yards"].sum().to_dict()
        out.append(df)
        print(t, len(df), flush=True)
    d = pd.concat(out, ignore_index=True)
    produced = pd.DataFrame([{"fold": f.test_season, "group": g, "yards": y}
                             for f, x in zip(folds, out, strict=True) for g, y in x.attrs["produced"][f.test_season].items()])
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "projection_rows.parquet", index=False)
    produced.to_parquet(OUT / "projection_produced.parquet", index=False)
    return d


def hindsight() -> pd.DataFrame:
    """The portal destination is today's value, not what was public on May 1. Rerun the projection's folds with it
    withheld, two ways, and keep each variant's projection on the registered rows (a player no longer placed projects 0):
      none     no destination known for anyone (the floor: nothing about landing spots)
      winter   destinations known only for entries filed before April 1 (the winter window, almost all settled by
               May 1); spring-window entries are treated as uncommitted
    Training rosters are rebuilt the same way, as the pipeline does for every portal-era season."""
    mod, spec, folds = _spec("cfb_player_projection")
    base = pd.read_parquet(OUT / "projection_rows.parquet")[["entity_id", "fold", "position", "status", "point", "y", "player"]]
    real = M.portal
    for variant in ("none", "winter"):
        def portal(loader, t, as_of, _v=variant):
            p = real(loader, t, as_of).copy()
            if len(p):
                filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
                hide = np.ones(len(p), bool) if _v == "none" else (filed >= pd.Timestamp(f"{t}-{SPRING}")).to_numpy()
                p.loc[hide, "destination"] = None
            return p
        M.portal = portal
        try:
            L = Loader()
            got = []
            for f in folds:
                pred = mod.predict(mod.fit(L, f), L, f)
                got.append(pred[["entity_id", "point"]].rename(columns={"point": variant}))
                print(variant, f.test_season, len(pred), flush=True)
            base = base.merge(pd.concat(got), on="entity_id", how="left")
            base[f"{variant}_placed"] = base[variant].notna()
            base[variant] = base[variant].fillna(0.0)
        finally:
            M.portal = real
    base.to_parquet(OUT / "projection_hindsight.parquet", index=False)
    return base


# ---- system fit -------------------------------------------------------------------------------------------------------
def fit() -> pd.DataFrame:
    mod, spec, folds = _spec("cfb_system_fit")
    L = Loader()
    out, boards = [], []
    for f in folds:
        t = f.test_season
        fitted = mod.fit(L, f)
        b = M.board(fitted, L, t, f.decision_date)
        by = [b["team"], b["group"]]
        b["rank"] = b.groupby(["team", "group"])["p"].rank(ascending=False, method="average")
        b["credit25"] = M.credit(b["p"], by, 25)
        for c in ("raw_production", "profile_only", "transfer_rating"):
            src = {"raw_production": b["yards"], "profile_only": b["eff"].fillna(-1e9),
                   "transfer_rating": b["stars"].fillna(0) + b["rating"].fillna(0) / 10}[c]
            b[f"{c}_credit25"] = M.credit(src, by, 25)
        b["entity_id"] = b["season"].astype(str) + "|" + b["player"] + "|" + b["team"]
        lab = M.cohort_outcomes(L, t, t + 1)
        pf = M.player_frame(L, t, f.decision_date, fitted["dims"])[["eff", "no_prior", "share", "exp", "hs", "no_hs", "lvl_from"]]
        lab = lab.merge(b.drop(columns=["season", "group"]), on="entity_id", how="left")
        lab = lab.join(pf.add_prefix("x_"), on=lab["prev_id"].astype(str))
        lab["on_board"] = lab["p"].notna()
        lab["fold"] = t
        e = M.entrants(L, t, f.decision_date)
        boards.append({"fold": t, "entrants": len(e), "programs": b["team"].nunique(),
                       **{f"entrants_{g}": int((e["group"] == g).sum()) for g in ("QB", "RB", "WR", "TE")},
                       "with_destination": int(e["destination"].notna().sum()),
                       "rated": int(e["rating"].notna().sum()), "starred": int(e["stars"].notna().sum()),
                       "C": {g: m["C"] for g, m in fitted["models"].items()},
                       "train_n": {g: m["n"] for g, m in fitted["models"].items()},
                       "train_rate": {g: m["rate"] for g, m in fitted["models"].items()}})
        out.append(lab)
        print(t, len(lab), int(lab["on_board"].sum()), flush=True)
    d = pd.concat(out, ignore_index=True)
    d["tier_from"] = d["x_lvl_from"].map({0: "FCS", 1: "G5", 2: "Power"})
    OUT.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["firstName", "lastName"], errors="ignore").to_parquet(OUT / "fit_rows.parquet", index=False)
    pd.DataFrame(boards).to_json(OUT / "fit_boards.json", orient="records")
    return d


# ---- profile ----------------------------------------------------------------------------------------------------------
def profile() -> pd.DataFrame:
    mod, spec, folds = _spec("cfb_player_profile")
    L = Loader()
    out = []
    for f in folds:
        t = f.test_season
        pred = mod.predict(mod.fit(L, f), L, f)
        prev = mod._profile(L, t - 1, f.decision_date)
        n = prev.assign(entity_id=prev["player_id"] + ":" + prev["feature"]).set_index("entity_id")
        pred["n_prev"], pred["group"] = pred["entity_id"].map(n["n"]), pred["entity_id"].map(n["group"])
        pr = mod.pairs(L, f)
        d = pred.merge(pr[["entity_id", "adj", "raw", "team", "mover", "n"]].rename(
            columns={"adj": "y", "raw": "y_raw", "team": "team_cur", "n": "n_cur"}), on="entity_id")
        conf = {s: dict(zip(*[L.load(f"teams_{s}", f.resolve_after, columns=["school", "conference"])[c] for c in ("school", "conference")],
                            strict=True)) for s in (t - 1, t)}
        d["tier_prev"] = [LB.tier(x, t - 1, conf[t - 1]) for x in d["team_prev"]]
        d["tier_cur"] = [LB.tier(x, t, conf[t]) for x in d["team_cur"]]
        out.append(d.assign(fold=t))
        print(t, len(d), int(d["mover"].sum()), flush=True)
    d = pd.concat(out, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "profile_rows.parquet", index=False)
    return d


if __name__ == "__main__":
    {"projection": projection, "fit": fit, "profile": profile, "hindsight": hindsight}[sys.argv[1]]()
