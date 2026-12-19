"""CBB-RACE-UNC development: carry the ratings' uncertainty into the title-race simulation (cbb_conf_race 1.0.0 treats
the ratings as exact, and its favorites run high: on 2022-2025 teams given 80-90% won 78% of the time).

    python -m cbb.tournament.race_unc_develop   # writes cbb/tournament/output/race_unc_development.json (aggregates)

In each simulation every team gets one offset, drawn once and kept for all its games left: a team the ratings overrate is
overrated in every game it has left, which is what makes a favorite's run less certain than independent games say. The
offset is normal with standard deviation tau / sqrt(1 + g / G0) points of neutral-court margin, g the team's counted
games before the day: the ratings know a team better as its games add up. tau = 0 is 1.0.0.

The settings are chosen on the development seasons only (2022-2025 through the development loader; 2026 has been read
by 1.0.0's test and is never used here). Leave one season out: each season is scored with the setting that is best on
the other three, so the gain reported is not the gain of a setting chosen on the same rows. Measures as 1.0.0's test:
the Brier score per team row against 1.0.0, and the calibration of favorites.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr

from backtest import metrics
from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.ratings.develop import AS_OF, DevLoader
from cbb.tournament import race as R
from cbb.tournament.history import SEASONS, SEED_SEASON
from sparvi.config import ROOT

OUT = ROOT / "cbb" / "tournament" / "output" / "race_unc_development.json"
SIMS = 2000
TAUS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
G0S = [5.0, 15.0, 1e9]          # 1e9: an offset that does not shrink with games
SEED = 7


def setups(loader) -> list[dict]:
    """Everything a simulation needs for each conference and Monday, computed once: the standings, the games left with
    the ratings' margin, each team's counted games, and the outcome."""
    g = M.load_games(loader, [SEED_SEASON, *SEASONS], pd.Timestamp(AS_OF))
    walk = M.walk(g, SEASONS, M.PUBLISHED)
    out = []
    for s in SEASONS:
        before = walk[walk["season"] < s] if s > SEASONS[0] else walk[(walk["season"] == s) & (walk["date"] < pd.Timestamp(f"{s}-01-01"))]
        sd = S.fixed_from(before)["margin_sd"]
        cg = R.conference_games(loader, s, AS_OF)
        gs, teams, prior = R.priors(g[g["season"] <= s], s, np.r_[cg["homeTeamId"].to_numpy(), cg["awayTeamId"].to_numpy()])
        final = {c: R.final_shares(x) for c, x in cg.groupby("homeConference")}
        for on in pd.date_range(f"{s}-{R.FIRST}", f"{s}-{R.LAST}", freq="W-MON"):
            r = M.fit_ratings(gs, on, teams, prior, M.PUBLISHED)
            played_all = gs[gs["date"] < on]
            n_games = pd.Series(np.r_[played_all["home"], played_all["away"]]).value_counts()
            for c, x in cg.groupby("homeConference"):
                left = x[x["day"] >= on]
                if left.empty:
                    continue
                d = pd.DataFrame({"game_id": left["id"].to_numpy(), "home": left["homeTeamId"].to_numpy(), "away": left["awayTeamId"].to_numpy(),
                                  "neutral": left["neutralSite"].fillna(False).to_numpy(bool)})
                tl = sorted(set(x["homeTeamId"]) | set(x["awayTeamId"]))
                out.append({"season": s, "conf": c, "on": on, "x": x, "teams": tl, "sd": sd,
                            "margin": M.forecast(r, teams, d)["pred_margin"].to_numpy(),
                            "games": np.array([float(n_games.get(t, 0)) for t in tl]),
                            "y": np.array([final[c][t] for t in tl])})
    return out


def simulate(st: dict, tau: float, g0: float, rng) -> np.ndarray:
    """Title chances with team offsets of sd tau / sqrt(1 + games / g0) (tau 0: 1.0.0's simulation)."""
    x, on, tl = st["x"], st["on"], st["teams"]
    ix = {t: i for i, t in enumerate(tl)}
    played, left = x[x["day"] < on], x[x["day"] >= on]
    games = np.zeros(len(tl))
    for col in ("homeTeamId", "awayTeamId"):
        np.add.at(games, x[col].map(ix).to_numpy(), 1)
    w0 = np.zeros(len(tl))
    for r in played.itertuples():
        w0[ix[r.homeTeamId] if r.home_won else ix[r.awayTeamId]] += 1
    h, a = left["homeTeamId"].map(ix).to_numpy(), left["awayTeamId"].map(ix).to_numpy()
    scale = tau / np.sqrt(1 + st["games"] / g0)
    off = rng.standard_normal((len(tl), SIMS)) * scale[:, None]
    p = ndtr((st["margin"][:, None] + off[h] - off[a]) / st["sd"])
    home_wins = rng.random((len(left), SIMS)) < p
    wins = np.repeat(w0[:, None], SIMS, axis=1)
    for k in range(len(left)):
        wins[h[k]] += home_wins[k]
        wins[a[k]] += ~home_wins[k]
    return R.shares(wins, games).mean(axis=1)


def rows(sts: list[dict], tau: float, g0: float) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    return pd.DataFrame([{"season": st["season"], "block": f"{st['season']}|{st['conf']}", "month": st["on"].strftime("%b"),
                          "point": p, "y": y}
                         for st in sts for p, y in zip(simulate(st, tau, g0, rng), st["y"], strict=True)])


def calibration(d: pd.DataFrame) -> list[dict]:
    b = pd.cut(d["point"], [0, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0], include_lowest=True)
    return [{"range": f"{k.left:.2f}-{k.right:.2f}", "rows": int(len(x)), "given": round(float(x["point"].mean()), 4),
             "won": round(float(x["y"].mean()), 4)} for k, x in d.groupby(b, observed=True) if k.left >= 0.5]


def main() -> None:
    sts = setups(DevLoader())
    grid = {(tau, g0): rows(sts, tau, g0) for tau in TAUS for g0 in (G0S if tau else [G0S[0]])}
    by = {k: {int(s): metrics.brier(x["point"], x["y"]) for s, x in d.groupby("season")} for k, d in grid.items()}
    base = grid[(0.0, G0S[0])]
    loso, chosen = [], {}
    for s in SEASONS:                    # choose on the other three seasons, score on this one
        k = min(by, key=lambda k: (np.mean([v for t, v in by[k].items() if t != s]), k))
        chosen[str(s)] = {"tau": k[0], "g0": k[1]}
        loso.append(grid[k][grid[k]["season"] == s].assign(base=base[base["season"] == s]["point"].to_numpy()))
    lo = pd.concat(loso, ignore_index=True)
    paired = metrics.paired_bootstrap(lo, "brier", "point", "base", "y", "block")
    best = min(by, key=lambda k: (np.mean(list(by[k].values())), k))
    doc = {"seasons": SEASONS, "sims": SIMS, "taus": TAUS, "g0s": G0S,
           "brier_by_setting": {f"tau={k[0]},g0={k[1]:g}": {"pooled": round(float(np.mean(list(v.values()))), 5), **{str(s): round(b, 5) for s, b in v.items()}}
                                for k, v in by.items()},
           "best_on_all_four": {"tau": best[0], "g0": best[1]},
           "leave_one_season_out": {"chosen": chosen, "brier": round(metrics.brier(lo["point"], lo["y"]), 5),
                                    "brier_1_0_0": round(metrics.brier(lo["base"], lo["y"]), 5),
                                    "minus_1_0_0": {"est": round(paired["est"], 5), "ci90": [round(v, 5) for v in paired["ci90"]]},
                                    "calibration": calibration(lo), "calibration_1_0_0": calibration(lo.assign(point=lo["base"])),
                                    "calibration_jan": calibration(lo[lo["month"] == "Jan"]),
                                    "calibration_jan_1_0_0": calibration(lo[lo["month"] == "Jan"].assign(point=lambda z: z["base"]))}}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    sys.exit(main())
