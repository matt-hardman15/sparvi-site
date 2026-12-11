"""CFB-TRANSFERS: which skill-position transfers win the job at their new school, and what in the season before
predicted it.

Sample: every quarterback, running back, receiver and tight end who changed schools into an FBS program (Power or
Group of Five in the transfer season), 2018-2025, from the SYSTEM-FIT F3 transfer history (cfb/fit/labels.py: roster
moves, re-issued ids and portal entries with a destination). Outcomes are F3's year-1 labels, with the definitions
Matt approved on Nov 14:
  won the role   QB at least 50% of the team's dropbacks; RB the team's largest carry share or at least 35%; WR top
                 three in targets with at least 12%; TE top two with at least 8% (shares of the team's whole season)
  success        won the role and an efficiency composite (opponent-adjusted EPA and success rate per opportunity)
                 above the average of the players who won the role at his position and competition level that season
And the same labels by the end of year 2 at the same school (cohorts through 2024).

The season before (t-1), from the same F3 outcome tables, at his old school and the same position group:
  prior role     starter (won the role there), backup with work (at least the profile's backup minimum: 50 dropbacks,
                 30 carries or 15 targets), little or none (less, including no plays at all); unknown when his old
                 record can't be linked to him
  prior share    his share of the old team's work of his kind
  efficient      above the starters' average at his old level (the same "above average" as success); also, for the
                 prediction test, his efficiency composite and value over replacement per play there, where he had
                 the opportunities for them
  recruiting     stars as a high school recruit (247 composite via CFBD); unrated when not listed
  experience     seasons of college football before the transfer (cfb/fit/data.experience)
Move = old level -> new level (FCS, G5, Power). FCS players before 2022 have only their games against FBS teams in
the play-by-play, so FCS-origin transfers count from 2023 on (their t-1 season 2022 is complete).

Prediction test: logistic regressions on four nested sets of inputs, each scored on transfer seasons it was not fit
on (leave one season out, 2018-2025), area under the ROC curve, with paired bootstrap intervals for each set's gain
over the one before. Aggregates only -> cfb/transfers/output/results.json (row-level table: data/raw/cfb, private).
Deterministic (fixed seed). About 6 minutes, mostly the F3 rebuild; --from-rows reuses the last row table.

    python -m cfb.transfers.analysis [--from-rows]
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cfb.fit import data as FD
from cfb.fit import f3_report as F3
from cfb.fit import labels as LB
from sparvi.config import RAW, ROOT

OUT = ROOT / "cfb" / "transfers" / "output"
ROWS = RAW / "cfb" / "transfers_rows.parquet"
FIRST, LAST = F3.FIRST, F3.LAST
FCS_FROM = 2023                 # first transfer season whose FCS-origin prior season (2022) has every FCS game
LEVELS = ("FCS", "G5", "Power")
MOVES = ["FCS→G5", "FCS→Power", "G5→G5", "G5→Power", "Power→G5", "Power→Power"]
PRIOR = ["starter", "backup", "little"]
GROUPS = ["QB", "RB", "WR", "TE"]
MIN_CELL = 15                   # the explorer shows no rate for a cell smaller than this
Z90 = 1.6449
BOOT, SEED = 2000, 11
SETS = {"base": ["group", "move"],
        "role": ["group", "move", "prior_role", "prior_share", "measured"],
        "efficiency": ["group", "move", "prior_role", "prior_share", "measured", "prior_eff", "prior_comp", "prior_vor"],
        "profile": ["group", "move", "prior_role", "prior_share", "measured", "prior_eff", "prior_comp", "prior_vor", "stars", "experience"]}
# "measured" (he had the opportunities for an efficiency number) is volume, so it is in the role set: the efficiency set
# adds only how well he played.


def conf_map(s: int) -> dict[str, str]:
    return dict(pd.read_parquet(RAW / "cfb" / f"teams_{s}.parquet")[["school", "conference"]].values)


def rows() -> pd.DataFrame:
    """One row per transfer into an FBS program, with his year-1 and year-2 labels and his season before."""
    d, y, outcomes = F3.build(with_outcomes=True)
    P = RAW / "cfb" / "players"
    recruits = pd.concat([pd.read_parquet(P / f"recruits_{s}.parquet") for s in range(2010, LAST + 1) if (P / f"recruits_{s}.parquet").exists()],
                         ignore_index=True)
    rosters = {s: pd.read_parquet(P / f"roster_{s}.parquet") for s in range(FIRST - 4, LAST + 1) if (P / f"roster_{s}.parquet").exists()}
    hs = recruits[(recruits["recruitType"] == "HighSchool") & recruits["athleteId"].notna()]
    stars = hs.assign(pid=hs["athleteId"].astype("int64").astype(str)).sort_values("year").drop_duplicates("pid", keep="first").set_index("pid")["stars"]
    out = []
    for t, g in d.groupby("season"):
        c_now, c_prev = conf_map(t), conf_map(t - 1)
        g = g.assign(to_level=[LB.tier(x, t, c_now) for x in g["team_to"]],
                     from_level=[LB.tier(x, t - 1, c_prev) for x in g["team_from"]])
        g = g[g["to_level"] != "FCS"]
        prev = outcomes[t - 1].set_index(["player_id", "group"])
        key = list(zip(g["prev_id"].fillna(""), g["group"], strict=True))
        pick = lambda col, k=key, p=prev: [p[col].get(x, np.nan) for x in k]  # noqa: E731
        share = pd.Series(pick("share"), index=g.index, dtype=float)
        won = pd.Series(pick("won_role"), index=g.index, dtype=object)
        vol = pd.Series(pick("volume"), index=g.index, dtype=float)
        above = pd.Series(pick("above_average"), index=g.index, dtype=object)
        comp = pd.Series(pick("composite"), index=g.index, dtype=float)
        vor = pd.Series(pick("vor_rate"), index=g.index, dtype=float)
        linked = g["prev_id"].notna()
        mins = g["group"].map(LB.BACKUP_MIN)
        role = np.where(~linked, "unknown",
                        np.where(won.fillna(False).astype(bool), "starter",
                                 np.where(vol.fillna(0) >= mins, "backup", "little")))
        exp = FD.experience(t, rosters, recruits)
        g = g.assign(prior_role=role, prior_share=np.where(linked, share.fillna(0.0), np.nan),
                     prior_eff=np.where(role == "starter", above.fillna(False).astype(bool), False),
                     prior_comp=comp, prior_vor=vor,
                     stars=g["prev_id"].fillna(g["player_id"]).map(stars).fillna(0).astype(int),
                     experience=(g["player_id"].map(exp) - 1).clip(0, 5),
                     move=g["from_level"] + "→" + g["to_level"])
        out.append(g)
    r = pd.concat(out, ignore_index=True)
    r = r[(r["from_level"] != "FCS") | (r["season"] >= FCS_FROM)]
    two = y[y["year"] <= 2].groupby(["transfer_season", "player_id"])[["won_role", "success"]].any()
    idx = list(zip(r["season"], r["player_id"], strict=True))
    r["won_role_y2"] = [bool(two["won_role"].get(k, False)) for k in idx]
    r["success_y2"] = [bool(two["success"].get(k, False)) for k in idx]
    r["won_role"] = r["won_role"].astype(bool)
    r["success"] = r["success"].astype(bool)
    keep = ["player_id", "season", "group", "team_from", "team_to", "from_level", "to_level", "move", "prior_role", "prior_share",
            "prior_eff", "prior_comp", "prior_vor", "stars", "experience", "won_role", "success", "won_role_y2", "success_y2", "composite"]
    return r[keep].reset_index(drop=True)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + Z90 ** 2 / n
    mid = (p + Z90 ** 2 / (2 * n)) / den
    half = Z90 * np.sqrt(p * (1 - p) / n + Z90 ** 2 / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def rate(x: pd.DataFrame, col: str) -> dict:
    n, k = len(x), int(x[col].sum())
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "rate": round(k / n, 4) if n else None, "lo": round(lo, 4) if n else None, "hi": round(hi, 4) if n else None}


def cells(r: pd.DataFrame) -> list[dict]:
    """The explorer's table: every position x move x prior role, 'all' included, with the four rates."""
    out = []
    for g in ["all", *GROUPS]:
        a = r if g == "all" else r[r["group"] == g]
        for m in ["all", *MOVES]:
            b = a if m == "all" else a[a["move"] == m]
            for p in ["all", *PRIOR]:
                c = b if p == "all" else b[b["prior_role"] == p]
                y2 = c[c["season"] <= LAST - 1]
                row = {"group": g, "move": m, "prior": p, "n": len(c)}
                if len(c) >= MIN_CELL:
                    row |= {"won_role": rate(c, "won_role"), "success": rate(c, "success")}
                if len(y2) >= MIN_CELL:
                    row |= {"won_role_y2": rate(y2, "won_role_y2"), "success_y2": rate(y2, "success_y2")}
                out.append(row)
    return out


def design(r: pd.DataFrame, cols: list[str]) -> np.ndarray:
    parts = []
    for c in cols:
        if c in ("group", "move", "prior_role"):
            parts.append(pd.get_dummies(r[c], prefix=c, dtype=float))
        elif c == "stars":
            parts.append(pd.get_dummies(r["stars"].clip(0, 5).replace({1: 2}), prefix="stars", dtype=float))
        elif c == "measured":
            parts.append(pd.DataFrame({f"{k}_known": r[k].notna().astype(float) for k in ("prior_comp", "prior_vor")}))
        elif c in ("prior_comp", "prior_vor"):
            # Efficiency exists only for a player with enough opportunities: the value where it does, 0 where not.
            parts.append(pd.DataFrame({c: r[c].astype(float).fillna(0.0)}))
        else:
            parts.append(r[[c]].astype(float).fillna(0.0))
    return pd.concat(parts, axis=1).to_numpy()


def out_of_fold(r: pd.DataFrame, cols: list[str], target: str) -> np.ndarray:
    X = design(r, cols)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1)
    y = r[target].to_numpy().astype(int)
    p = np.zeros(len(r))
    for s in sorted(r["season"].unique()):
        test = (r["season"] == s).to_numpy()
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X[~test], y[~test])
        p[test] = m.predict_proba(X[test])[:, 1]
    return p


def prediction(r: pd.DataFrame, target: str) -> dict:
    """AUC of each set of inputs on seasons it was not fit on, and each set's gain over the one before."""
    r = r[r["prior_role"] != "unknown"].reset_index(drop=True)
    y = r[target].to_numpy().astype(int)
    preds = {k: out_of_fold(r, v, target) for k, v in SETS.items()}
    auc = {k: roc_auc_score(y, p) for k, p in preds.items()}
    rng = np.random.default_rng(SEED)
    names = list(SETS)
    boot = {k: [] for k in names}
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        for k in names:
            boot[k].append(roc_auc_score(y[i], preds[k][i]))
    boot = {k: np.array(v) for k, v in boot.items()}
    res = {"n": int(len(y)), "positives": int(y.sum()), "sets": {}}
    for j, k in enumerate(names):
        e = {"auc": round(float(auc[k]), 4), "ci90": [round(float(x), 4) for x in np.quantile(boot[k], [0.05, 0.95])]}
        if j:
            diff = boot[k] - boot[names[j - 1]]
            e["gain"] = round(float(auc[k] - auc[names[j - 1]]), 4)
            e["gain_ci90"] = [round(float(x), 4) for x in np.quantile(diff, [0.05, 0.95])]
        res["sets"][k] = e
    return res


def share_curve(r: pd.DataFrame) -> list[dict]:
    """Won-the-role rate by prior share of the old team's work (bands), for moving up a level, across, and down."""
    bands = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 1.01)]
    direction = {"FCS→G5": "up", "FCS→Power": "up", "G5→Power": "up", "G5→G5": "same", "Power→Power": "same", "Power→G5": "down"}
    k = r[r["prior_role"] != "unknown"].assign(direction=r["move"].map(direction))
    out = []
    for d in ("up", "same", "down"):
        for lo, hi in bands:
            c = k[(k["direction"] == d) & (k["prior_share"] >= lo) & (k["prior_share"] < hi)]
            if len(c) >= MIN_CELL:
                out.append({"direction": d, "from": lo, "to": min(hi, 1.0), **rate(c, "won_role")})
    return out


def carryover(r: pd.DataFrame) -> dict:
    """For transfers who won the role and have an efficiency composite in both seasons: the correlation between the
    two (90% bootstrap interval), overall and by direction; and, for starters who won the job, the share above
    average at the new school by whether they were above average at the old one."""
    w = r[r["won_role"] & r["prior_comp"].notna() & r["composite"].notna()].reset_index(drop=True)
    up = w["move"].isin(["FCS→G5", "FCS→Power", "G5→Power"]).to_numpy()
    rng = np.random.default_rng(SEED)

    def corr(x: pd.DataFrame) -> dict:
        a, b = x["prior_comp"].to_numpy(), x["composite"].to_numpy()
        bs = [np.corrcoef(a[i], b[i])[0, 1] for i in (rng.integers(0, len(a), len(a)) for _ in range(BOOT))]
        return {"n": len(a), "r": round(float(np.corrcoef(a, b)[0, 1]), 4), "ci90": [round(float(q), 4) for q in np.quantile(bs, [0.05, 0.95])]}

    s = w[w["prior_role"] == "starter"]
    return {"all": corr(w), "up": corr(w[up]), "not_up": corr(w[~up]), **{g: corr(w[w["group"] == g]) for g in GROUPS},
            "starters_above_after": {str(e): rate(s[s["prior_eff"] == e], "success") for e in (True, False)}}


def main(from_rows: bool = False) -> None:
    """from_rows: reuse the last run's row table (data/raw/cfb/transfers_rows.parquet) instead of rebuilding it."""
    if from_rows:
        r = pd.read_parquet(ROWS)
    else:
        r = rows()
        ROWS.parent.mkdir(parents=True, exist_ok=True)
        r.to_parquet(ROWS, index=False)
    known = r[r["prior_role"] != "unknown"]
    starters = known[known["prior_role"] == "starter"]
    res = {
        "seasons": [FIRST, LAST], "fcs_from": FCS_FROM, "min_cell": MIN_CELL, "n": len(r), "n_known": len(known),
        "linked_share": round(len(known) / len(r), 4),
        "overall": {"won_role": rate(r, "won_role"), "success": rate(r, "success"),
                    "won_role_y2": rate(r[r["season"] <= LAST - 1], "won_role_y2"), "success_y2": rate(r[r["season"] <= LAST - 1], "success_y2")},
        "by_prior": {p: {"won_role": rate(known[known["prior_role"] == p], "won_role"), "success": rate(known[known["prior_role"] == p], "success")}
                     for p in PRIOR},
        "by_move": {m: {"won_role": rate(r[r["move"] == m], "won_role"), "success": rate(r[r["move"] == m], "success")} for m in MOVES},
        "starters_by_move": {m: {"won_role": rate(starters[starters["move"] == m], "won_role"),
                                 "success": rate(starters[starters["move"] == m], "success")} for m in MOVES},
        "starters_by_eff": {str(e): {"won_role": rate(starters[starters["prior_eff"] == e], "won_role"),
                                     "success": rate(starters[starters["prior_eff"] == e], "success")} for e in (True, False)},
        "by_group": {g: {"won_role": rate(r[r["group"] == g], "won_role"), "success": rate(r[r["group"] == g], "success")} for g in GROUPS},
        "stars_nonstarters": {str(s): rate(known[(known["prior_role"] != "starter") & (known["stars"].clip(2, 5).replace({0: 2}) == s)], "won_role")
                              for s in (2, 3, 4, 5)},
        "share_curve": share_curve(r),
        "carryover": carryover(r),
        "prediction": {"won_role": prediction(r, "won_role"), "success": prediction(r, "success")},
        "cells": cells(r),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n",
                                      encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1, default=str))


if __name__ == "__main__":
    import sys
    main(from_rows="--from-rows" in sys.argv)
