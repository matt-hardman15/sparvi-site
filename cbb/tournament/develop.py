"""Development numbers for the tournament card (REV-8, PLAN-march-madness §4), before anything is registered.

    python -m cbb.tournament.develop     # writes cbb/tournament/output/development.json (aggregates only)

The question the card has to settle first: what game forecast the bracket (and CBB-CONF-RACE's conference race) should
simulate with, and what the registered gate's statistic looks like on seasons the test never reads. For every NCAA
tournament game of the development seasons, the forecast that morning (the season's games before that day):

  ratings     the first stage alone on a neutral court (model.walk's margin): works for any pair of teams, so it can
              simulate rounds whose matchups are not known yet
  published   the full daily forecast (cbb/ratings/daily.py `day`: the second stage on top), as the ledger records it.
              It needs the seasons before to fit its second stage, so it starts in 2023

Each margin becomes a chance with the published spread (the margin's spread on the seasons before, `scoring.fixed_from`).
Baseline: the better seed's chance by seed difference, a one-parameter logistic fit on the other development seasons
(leave one season out). Measure: log loss on the winner. The gate's statistic is the difference against the baseline,
with a 90% interval from resampling tournaments' games (games within a season, 2,000 draws, seed 7).

Seasons: 2022 to 2025 through the development loader, which refuses 2026 and later; 2026 is the proposed test. 2021
only seeds 2022's prior. Only aggregates are written.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from cbb.ratings import daily as D
from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.ratings.develop import AS_OF, DevLoader
from cbb.tournament.history import GAME_COLS, SEASONS, SEED_SEASON
from sparvi.config import ROOT

OUT = ROOT / "cbb" / "tournament" / "output" / "development.json"
BOOT, SEED = 2000, 7
EPS = 1e-6


def ncaa(loader, season: int) -> pd.DataFrame:
    g = loader.load(f"cbb_games_{season}", AS_OF, columns=GAME_COLS).drop_duplicates("id")
    g = g[g["tournament"].eq("NCAA") & g["status"].eq("final")].copy()
    g["day"] = M.game_day(g["startDate"])
    g["home_won"] = (g["homePoints"] > g["awayPoints"]).astype(int)
    g["seed_diff"] = (g["awaySeed"] - g["homeSeed"]).astype(float)          # > 0: the home team is the better seed
    return g.rename(columns={"id": "game_id"})[["game_id", "day", "home_won", "seed_diff", "homeTeamId", "awayTeamId"]]


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def seed_fit(x: np.ndarray, y: np.ndarray) -> float:
    """The slope a of P(home wins) = 1 / (1 + exp(-a * seed_diff)); no intercept (the sites are neutral)."""
    def nll(a):
        return float(log_loss(1 / (1 + np.exp(-a * x)), y).sum())
    return float(minimize_scalar(nll, bounds=(0, 2), method="bounded").x)


def build(loader) -> dict:
    g = M.load_games(loader, [SEED_SEASON, *SEASONS], pd.Timestamp(AS_OF))
    walk = M.walk(g, SEASONS, M.PUBLISHED)
    rows = []
    for s in SEASONS:
        t = ncaa(loader, s)
        # the published spread comes from the forecast seasons before; the first has none, so its own games before the tournament
        before = walk[walk["season"] < s] if s > SEASONS[0] else walk[(walk["season"] == s) & (walk["date"] < t["day"].min())]
        sd = S.fixed_from(before)["margin_sd"]
        w = walk[walk["game_id"].isin(t["game_id"])][["game_id", "home", "pred_margin", "neutral"]]
        t = t.merge(w, on="game_id", how="left")
        flip = t["home"].notna() & t["home"].ne(t["homeTeamId"])        # the walk's home side is the source's home team
        t.loc[flip, "pred_margin"] = -t.loc[flip, "pred_margin"]
        t["p_ratings"] = M.win_probability(t["pred_margin"].to_numpy(float), sd)
        t["season"], t["sd"] = s, sd
        if s > SEASONS[0]:
            fitted = D.fit_other_seasons(loader, list(range(SEED_SEASON, s)), pd.Timestamp(f"{s - 1}-10-31"))
            pub = []
            for day in sorted(t["day"].unique()):
                f, _ = D.day(loader, day, s, list(range(SEED_SEASON, s)), fitted=fitted)
                pub.append(f[["game_id", "p_home", "home"]])
            p = pd.concat(pub, ignore_index=True).rename(columns={"home": "pub_home"})
            t = t.merge(p, on="game_id", how="left")
            flip = t["pub_home"].notna() & t["pub_home"].ne(t["homeTeamId"])
            t.loc[flip, "p_home"] = 1 - t.loc[flip, "p_home"]
            t["p_published"] = t["p_home"]
            t = t.drop(columns=["p_home", "pub_home"])
        rows.append(t)
    d = pd.concat(rows, ignore_index=True)
    missing = int(d["p_ratings"].isna().sum())
    if missing:
        raise SystemExit(f"{missing} tournament games without a ratings forecast")
    d["p_seed"] = np.nan
    slopes = {}
    for s in SEASONS:
        other = d[(d["season"] != s) & d["seed_diff"].ne(0)]
        a = seed_fit(other["seed_diff"].to_numpy(), other["home_won"].to_numpy())
        slopes[s] = round(a, 4)
        m = d["season"] == s
        d.loc[m, "p_seed"] = 1 / (1 + np.exp(-a * d.loc[m, "seed_diff"].to_numpy()))
    return summarize(d, slopes)


def interval(diff: np.ndarray, season: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    idx = [np.flatnonzero(season == s) for s in np.unique(season)]
    means = [np.mean(np.concatenate([diff[rng.choice(i, len(i))] for i in idx])) for _ in range(BOOT)]
    return [round(float(np.quantile(means, 0.05)), 4), round(float(np.quantile(means, 0.95)), 4)]


def summarize(d: pd.DataFrame, slopes: dict) -> dict:
    y = d["home_won"].to_numpy()
    out = {"seasons": SEASONS, "games": len(d), "seed_slopes": {str(k): v for k, v in slopes.items()},
           "margin_sd": {str(int(s)): round(float(v), 3) for s, v in d.groupby("season")["sd"].first().items()}, "by_season": {}}
    ll = {k: log_loss(d[f"p_{k}"].to_numpy(), y) for k in ("ratings", "seed")}
    out["log_loss"] = {k: round(float(v.mean()), 4) for k, v in ll.items()}
    out["ratings_minus_seed"] = {"mean": round(float((ll["ratings"] - ll["seed"]).mean()), 4),
                                 "ci90": interval(ll["ratings"] - ll["seed"], d["season"].to_numpy())}
    acc = lambda p: round(float(((p > 0.5) == (y == 1)).mean()), 4)  # noqa: E731
    out["accuracy"] = {"ratings": acc(d["p_ratings"].to_numpy()), "seed": acc(d["p_seed"].to_numpy())}
    pub = d[d["p_published"].notna()] if "p_published" in d else d.iloc[0:0]
    if len(pub):
        yp = pub["home_won"].to_numpy()
        lp = {k: log_loss(pub[f"p_{k}"].to_numpy(), yp) for k in ("published", "ratings", "seed")}
        out["published"] = {"seasons": sorted(int(s) for s in pub["season"].unique()), "games": len(pub),
                            "log_loss": {k: round(float(v.mean()), 4) for k, v in lp.items()},
                            "published_minus_seed": {"mean": round(float((lp["published"] - lp["seed"]).mean()), 4),
                                                     "ci90": interval(lp["published"] - lp["seed"], pub["season"].to_numpy())},
                            "published_minus_ratings": {"mean": round(float((lp["published"] - lp["ratings"]).mean()), 4),
                                                        "ci90": interval(lp["published"] - lp["ratings"], pub["season"].to_numpy())}}
    for s, x in d.groupby("season"):
        ys = x["home_won"].to_numpy()
        out["by_season"][str(int(s))] = {"games": len(x), **{k: round(float(log_loss(x[f"p_{k}"].to_numpy(), ys).mean()), 4)
                                                            for k in ("ratings", "seed")}}
    if any(math.isnan(v) for v in out["log_loss"].values()):
        raise SystemExit("a log loss is not a number")
    return out



def main() -> None:
    doc = build(DevLoader())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    sys.exit(main())
