"""CFBM-PUBLISH (2), development: projected yards rebuilt from the fit model's share, against the published projection.

    python -m cfb.proj.rebuilt --trials 40

The proposal (Matt, Dec 3): a transfer's projected yards at a program become the fit model's projected share of that
program's work, times the program's projected volume, times the player's projected efficiency, in place of the
published projection's own share. This measures that on seasons already seen, before anything is built for the board:

  rows      transfers of the fit search's test seasons (never the vault season) whose destination was on record by the
            research decision date and who are on that program's projected roster in the published projection's own
            registered fold (as of May 1), in the position's own category (QB passing, RB rushing, WR and TE receiving)
  share     the fit search's prediction for the pair, made without that season (cfb/research/search.py, the procedure
            of record: same space, seed and trials as the served ranges)
  volume    the published projection's team terms for that fold: dropbacks and run plays (pit's ridge)
  rate      the published projection's rate for him: yards per dropback (QB), yards per carry (RB)
  rebuilt   QB: share x dropbacks x rate.  RB: share x run plays x rate (the fit's share is of all the team's carries,
            so the running backs' fraction of them is not applied).  WR, TE: share x dropbacks x the team's receiving
            yards per dropback (the fit's share is of targets; this reads it as his share of the yards: nothing about
            his own yards per target, which the published projection does not have either)
  outcome   his yards that season in the category, as the published projection's backtest counts them

Compared, within position: the rebuilt yards, the published projection, and his last season's yards, by rank
correlation with the outcome, with the rebuilt's edge over each (players resampled), mean absolute error, and bias.
A second variant keeps the published projection wherever the fit has no prediction, which is what a board would do.

EXPLORATORY: every season here has been seen, and the published projection was debugged on them. Row-level frames
stay in memory; the file written holds counts and statistics only.
"""
from __future__ import annotations

import argparse
import gc
import json
import os

import numpy as np
import pandas as pd

from sparvi.config import ROOT

OUT = ROOT / "cfb" / "proj" / "output" / "development_rebuilt.json"
CATEGORY = {"QB": "QB", "RB": "RB", "WR": "WR_rec", "TE": "TE_rec"}
N_BOOT, SEED = 1000, 7


def published(seasons: list[int], log=print) -> pd.DataFrame:
    """The published projection's registered folds for `seasons`: every projected player's row with its outcome, and
    the team and player terms the rebuilt yards reuse."""
    from backtest import runner
    from backtest.asof import Loader
    from cfb.research.phase0_rows import _spec
    mod, _, folds = _spec("cfb_player_projection")
    L = Loader()
    out = []
    for f in folds:
        t = f.test_season
        if t not in seasons:
            continue
        pred, audit = runner.fold_predictions(mod, L, f)
        assert audit["passes"], audit
        df = runner.score_fold(mod, L, f, pred)
        st = L.__dict__["_proj_state"][(t, pd.Timestamp(f.decision_date), None, None)]
        cte = st["cte"].assign(entity_id=[f"{t}|{tm}|{c}|{k}" for tm, c, k in zip(st["cte"]["team"], st["cte"]["category"], st["cte"]["key"], strict=True)])
        df = df.merge(cte[["entity_id", "team", "group", "pos", "category", "share", "rate", "last_share"]].drop_duplicates("entity_id"), on="entity_id", how="left")
        assert df["category"].notna().all(), "a scored row has no row in the projection's state"
        vol, ctx = st["vol"], st["ctx"]
        games = df["team"].map(vol["games"]).to_numpy(float)
        df["dropbacks"] = df["team"].map(vol["pass_pg"]).to_numpy(float) * games
        df["runs"] = df["team"].map(vol["run_pg"]).to_numpy(float) * games
        df["rec_ypd"] = df["team"].map(ctx["rec_ypd_hat"]).to_numpy(float)
        out.append(df.assign(season=t))
        log(f"published projection, fold {t}: {len(df):,} scored rows, {int((df['status'] == 'transfer').sum()):,} transfers")
        L.__dict__["_proj_state"].clear()
        gc.collect()
    return pd.concat(out, ignore_index=True)


def fit_shares(trials: int, seed: int = 1, log=print) -> pd.DataFrame:
    """The fit search's prediction for every test-season pair: season, player, destination, position group, share."""
    from cfb.research import matrix_problems as MP
    from cfb.research import search as S
    from cfb.research import store, targets
    from cfb.research.groups import destination as D
    store.load_groups()
    p = MP.fit(MP.frames(targets.VAULT - 1, ctx=store.Ctx()))
    r = S.run(p, trials, seed, log=log)
    pred = r["_predictions"]
    d = p.rows.loc[pred.index, ["season", "entity", "segment", "y", "share_l1"]].assign(fit_share=np.clip(pred.to_numpy(float), 0.0, 1.0))
    ctx = store.Ctx()
    dest = {}
    for t in sorted(d["season"].unique()):
        e = D.entries(ctx, int(t))
        e = e[e["player_id"].notna() & e["destination"].notna()].drop_duplicates("player_id", keep="last")
        dest.update({(int(t), str(i)): tm for i, tm in zip(e["player_id"], e["destination"], strict=True)})
    d["player"] = d["entity"].astype(str)
    d["destination"] = [dest.get((int(s), i)) for s, i in zip(d["season"], d["player"], strict=True)]
    return d.rename(columns={"y": "share_actual"})[["season", "player", "segment", "destination", "fit_share", "share_actual", "share_l1"]]


def rebuild(d: pd.DataFrame) -> np.ndarray:
    """Yards from the fit's share and the published projection's team and player terms (see the module's note)."""
    return np.select([d["group"] == "QB", d["group"] == "RB"],
                     [d["fit_share"] * d["dropbacks"] * d["rate"], d["fit_share"] * d["runs"] * d["rate"]],
                     d["fit_share"] * d["dropbacks"] * d["rec_ypd"])


def _rho(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank())) if a.nunique() > 1 and b.nunique() > 1 else float("nan")


def _within(d: pd.DataFrame, col: str) -> float:
    """Rank correlation with the outcome inside each position, averaged by rows."""
    parts = [(len(g), _rho(g[col], g["y"])) for _, g in d.groupby("position")]
    parts = [(n, r) for n, r in parts if r == r]
    return float(sum(n * r for n, r in parts) / sum(n for n, _ in parts)) if parts else float("nan")


def compare(d: pd.DataFrame, col: str, others: tuple[str, ...]) -> dict:
    rng = np.random.default_rng(SEED)
    out = {"rows": int(len(d)), "players": int(d["player"].nunique()), "outcome_zero": round(float((d["y"] == 0).mean()), 4),
           "within": {c: round(_within(d, c), 4) for c in (col, *others)},
           "mae": {c: round(float((d[c] - d["y"]).abs().mean()), 1) for c in (col, *others)},
           "bias": {c: round(float((d[c] - d["y"]).mean()), 1) for c in (col, *others)},
           "mean_outcome": round(float(d["y"].mean()), 1)}
    ids = d["player"].to_numpy()
    uniq = np.unique(ids)
    by = {u: np.flatnonzero(ids == u) for u in uniq}
    draws = {o: [] for o in others}
    for _ in range(N_BOOT):
        idx = np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])
        b = d.iloc[idx]
        base = _within(b, col)
        for o in others:
            draws[o].append(base - _within(b, o))
    out["edge"] = {o: {"point": round(out["within"][col] - out["within"][o], 4),
                       "interval_90": [round(float(np.nanquantile(v, 0.05)), 4), round(float(np.nanquantile(v, 0.95)), 4)]} for o, v in draws.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    a = ap.parse_args()
    fs = fit_shares(a.trials)
    seasons = sorted(int(s) for s in fs["season"].unique())
    print(f"fit search: {len(fs):,} test pairs of {seasons}", flush=True)
    gc.collect()
    pub = published(seasons)
    pub = pub[pub["category"] == pub["pos"].map(CATEGORY)].reset_index(drop=True)
    tr = pub[pub["status"] == "transfer"]
    d = tr.merge(fs, left_on=["season", "player", "team"], right_on=["season", "player", "destination"], how="left")
    matched = d[d["fit_share"].notna()].reset_index(drop=True)
    matched["rebuilt"] = rebuild(matched)
    matched = matched[matched["rebuilt"].notna()].reset_index(drop=True)
    every = d.assign(rebuilt_or_published=np.where(d["fit_share"].notna(), np.nan, d["point"]))
    every.loc[d["fit_share"].notna(), "rebuilt_or_published"] = rebuild(d[d["fit_share"].notna()])
    every["rebuilt_or_published"] = every["rebuilt_or_published"].fillna(every["point"])
    res = {"what": "development: projected yards rebuilt from the fit search's share, against the published projection, on transfers of seasons already seen",
           "exploratory": True, "trials": a.trials, "seed": 1, "seasons": seasons,
           "fit_pairs": int(len(fs)), "published_transfers": int(len(tr)), "matched": int(len(matched)),
           "fit_pairs_not_in_the_published_projection": int(len(fs) - d["fit_share"].notna().sum()),
           "share": {"rows": int(len(matched)),
                     "fit_share_vs_actual_share": round(_rho(matched["fit_share"], matched["share_actual"]), 4),
                     "published_share_vs_actual_share": round(_rho(matched["share"], matched["share_actual"]), 4)},
           "matched_rows": {"all": compare(matched, "rebuilt", ("point", "carry")),
                            "by_position": {str(k): compare(g, "rebuilt", ("point", "carry")) for k, g in matched.groupby("position")},
                            "by_season": {str(int(k)): compare(g, "rebuilt", ("point", "carry")) for k, g in matched.groupby("season")}},
           "every_published_transfer": {"all": compare(every, "rebuilt_or_published", ("point", "carry")),
                                        "by_position": {str(k): compare(g, "rebuilt_or_published", ("point", "carry")) for k, g in every.groupby("position")}},
           "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("fit_pairs", "published_transfers", "matched", "share")}), flush=True)
    print(json.dumps(res["matched_rows"]["all"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
