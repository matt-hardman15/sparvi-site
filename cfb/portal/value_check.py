"""Does the value index order portal entrants by what they went on to produce? (BOARD-VALUE)

For each completed window t in WINDOWS, as of May 1 of t, with the projection trained only on seasons before t: every
entrant who reached the backup minimum gets his index (cfb/portal/value.py), and is followed to season t (a new id at
his new school is linked through the rosters, as the projection's backtest does). The question is whether a higher
index went with more yards in season t, and whether it did so better than the two things a staff could already sort
the board by: last season's yards and last season's value over replacement.

Reported per position: n, Spearman rank correlation with season-t yards for the index and both baselines, the
index's edge over each with a 90% interval (bootstrap by player, 2,000 draws, seed 7), mean season-t yards by third
of the index, and how often the 80% range held his season-t yards. Season 2026 is never read (the vault): windows
stop at 2025. Aggregates only are written (cfb/portal/output/value_check.json); nothing per player leaves this script.

    python -m cfb.portal.value_check
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from backtest.asof import Loader
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.portal import board as B
from cfb.portal import value as V
from cfb.proj import pit
from sparvi.config import ROOT
from sparvi.io import write_json

OUT = ROOT / "cfb" / "portal" / "output" / "value_check.json"
WINDOWS = (2022, 2023, 2024, 2025)          # CFBD's portal starts in 2021; the 2022 window is the first with two reference seasons of rosters behind it
BOOT, SEED = 2000, 7


def window(L, t: int) -> pd.DataFrame:
    """One row per entrant with an index: pos, val, val_lo/hi in yards terms, last season's yards and VOR, season-t yards."""
    as_of = pd.Timestamp(f"{t}-05-01")
    pl = B.entrant_frame(L, t, as_of, M.entrants(L, t, as_of))
    teams = sorted(L.load(f"teams_{t}", as_of, columns=["school"])["school"])
    av = M.availability(L, t, as_of)
    open_share = {(tm, g): float(o) for tm, g, o in zip(av["team"], av["group"], av["open_share"], strict=True)}
    proven = pl[pl["floor"].astype(bool)]
    wf = pit.whatif(L, t, as_of, proven[["player_id", "group", "team_from"]], teams)          # trained on seasons before t
    v = V.typical(wf, open_share, dict(zip(proven["player_id"], proven["team_from"], strict=True)))
    idx = V.index(v, V.reference(L, t))
    cur, prev = pit.season(L, t), pit.season(L, t - 1)
    moved = LB.transfers({t - 1: prev["roster"], t: cur["roster"]}, t, M.portal(L, t, M.done(t)).assign(season=t),
                         {t - 1: prev["played"], t: cur["played"]})
    new_id = dict(zip(moved["prev_id"].dropna().astype(str), moved.loc[moved["prev_id"].notna(), "player_id"].astype(str), strict=True))
    yards = cur["p"].groupby(["player_id", "group"])["yards"].sum()
    d = proven.set_index("player_id").loc[idx.index, ["group", "yards", "vor", "destination"]].rename(columns={"group": "pos", "yards": "last_yards"})
    d = d.join(idx.astype(float)).join(v[["yards", "lo", "hi"]].rename(columns={"yards": "proj"}))
    d["actual"] = [float(yards.get((new_id.get(k, k), V.POOL[g]), 0.0)) for k, g in zip(d.index, d["pos"], strict=True)]
    d["landed"] = d["destination"].notna()
    print(f"  {t}: {len(d)} entrants with an index, {int(d['landed'].sum())} with a destination", flush=True)
    return d.assign(window=t).reset_index(drop=True)


def _rho(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def summary(d: pd.DataFrame, rng: np.random.Generator) -> dict:
    n = len(d)
    if n < 30:
        return {"n": int(n)}
    a, val, last, vor = (d[c].to_numpy(float) for c in ("actual", "val", "last_yards", "vor"))
    out = {"n": int(n), "rho_index": round(_rho(val, a), 3), "rho_last_yards": round(_rho(last, a), 3), "rho_vor": round(_rho(vor, a), 3)}
    draws = rng.integers(0, n, size=(BOOT, n))
    e_last = np.array([_rho(val[i], a[i]) - _rho(last[i], a[i]) for i in draws])
    e_vor = np.array([_rho(val[i], a[i]) - _rho(vor[i], a[i]) for i in draws])
    r_idx = np.array([_rho(val[i], a[i]) for i in draws])
    for k, e in (("edge_over_last_yards", e_last), ("edge_over_vor", e_vor), ("rho_index_90", r_idx)):
        lo, hi = np.nanquantile(e, [0.05, 0.95])
        out[k] = [round(float(lo), 3), round(float(hi), 3)] if k.endswith("_90") else {"mean": round(float(np.nanmean(e)), 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3)}
    third = pd.qcut(d["val"].rank(method="first"), 3, labels=["bottom", "middle", "top"])
    out["actual_yards_by_third"] = {str(k): round(float(x)) for k, x in d.groupby(third, observed=True)["actual"].mean().items()}
    out["index_by_third"] = {str(k): round(float(x)) for k, x in d.groupby(third, observed=True)["val"].mean().items()}
    out["coverage80"] = round(float(((d["actual"] >= d["lo"]) & (d["actual"] <= d["hi"])).mean()), 3)
    out["mean_projected"] = round(float(d["proj"].mean()))
    out["mean_actual"] = round(float(d["actual"].mean()))
    return out


def main() -> None:
    L = Loader()
    d = pd.concat([window(L, t) for t in WINDOWS], ignore_index=True)
    rng = np.random.default_rng(SEED)
    res = {"windows": list(WINDOWS), "as_of": "May 1 of each window", "boot": BOOT, "seed": SEED,
           "note": "backtest on completed windows; the projection for window t is trained on seasons before t; season 2026 is not read",
           "positions": {g: {"all": summary(d[d["pos"] == g], rng), "landed": summary(d[(d["pos"] == g) & d["landed"]], rng)} for g in V.POSITIONS},
           "by_window": {str(t): {g: int(((d["window"] == t) & (d["pos"] == g)).sum()) for g in V.POSITIONS} for t in WINDOWS}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT, res, indent=1)
    print(json.dumps(res["positions"], indent=1))


if __name__ == "__main__":
    main()
