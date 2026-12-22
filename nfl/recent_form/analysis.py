"""Recent form in the NFL (NFL-FORM): does a team's last four games say more about the rest of its season than its
whole season so far does?

    python -m nfl.recent_form.analysis      # writes nfl/recent_form/output/results.json (aggregates only)

Measure. Net EPA per play: a team's offense less what its defense allowed, on every pass and run, weighted by plays
(the raw number the team ratings start from, before any schedule adjustment). It is computed over a team's whole season
to date and over its last four games played.

Outcome. The team's scoring margin per game over the rest of the regular season.

Rows. For a cut of k games (CUTS), one row per team-season with at least MIN_REST games after it. Rows of one
team-season overlap, so every interval resamples team-seasons, not rows.

Three questions, the first two answered on FIT and repeated on CHECK:
1. Which number goes more closely with the rest of the season: the season's or the last four games'? (correlations,
   and their difference)
2. Does recent form add anything once the season's number is known? The rest of the season is regressed on the
   season's number and on the gap between the last four games and the season. A slope of zero on the gap means every
   game so far counts the same; above zero, the recent ones count more.
3. The test. The weights fitted on FIT predict the rest of each CHECK team-season three ways: from the season alone,
   from the last four games alone, and from both. Mean absolute error in points per game, with the league average
   (a margin of zero) beside them.

Seasons: FIT and CHECK are completed seasons; the current one is never read here (nfl/recent_form/export.py reads it
for the table of teams). Input: the per-game team aggregates the site already publishes
(site/data/nfl/team_games_<season>.json). Only aggregates are written.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparvi.config import ROOT

OUT = ROOT / "nfl" / "recent_form" / "output" / "results.json"
DATA = ROOT / "site" / "data" / "nfl"
FIT, CHECK = list(range(2016, 2023)), [2023, 2024, 2025]
CUTS = [8, 9, 10, 11, 12, 13]
SHOW_CUT = 10                   # the cut the article's chart uses
RECENT = 4                      # games in "recent form" (the window the team tool offers)
MIN_REST = 4                    # games after the cut for a team-season to count
BOOT, SEED = 2000, 17


def games(season: int, data: Path = DATA) -> pd.DataFrame:
    """One row per team and game of `season`, in the order played, with the game's number in the team's season."""
    teams = json.loads((data / f"team_games_{season}.json").read_text(encoding="utf-8"))["teams"]
    rows = [{"season": season, "team": t, "week": g["week"], "off": g["off_epa"] * g["off_plays"], "off_n": g["off_plays"],
             "def": g["def_epa"] * g["def_plays"], "def_n": g["def_plays"], "margin": g["pf"] - g["pa"]}
            for t, gs in teams.items() for g in gs]
    x = pd.DataFrame(rows).sort_values(["team", "week"], kind="stable").reset_index(drop=True)
    x["g"] = x.groupby("team").cumcount() + 1
    return x


def net(x: pd.DataFrame) -> float:
    """Net EPA per play over the games in `x`, weighted by plays."""
    return float(x["off"].sum() / x["off_n"].sum() - x["def"].sum() / x["def_n"].sum())


def split(tg: pd.DataFrame, cut: int, recent: int = RECENT, min_rest: int = MIN_REST) -> pd.DataFrame:
    """One row per team-season with `cut` games behind it and at least `min_rest` ahead: its season and recent numbers
    and the rest of its season."""
    rows = []
    for (season, team), x in tg.groupby(["season", "team"], sort=True):
        if len(x) < cut + min_rest:
            continue
        a, b = x[x["g"] <= cut], x[x["g"] > cut]
        rows.append({"season": season, "team": team, "cut": cut, "all": net(a), "recent": net(a[a["g"] > cut - recent]),
                     "rest": float(b["margin"].mean()), "rest_games": int(len(b))})
    out = pd.DataFrame(rows, columns=["season", "team", "cut", "all", "recent", "rest", "rest_games"])
    out["gap"] = out["recent"] - out["all"]
    return out


def table(tg: pd.DataFrame, cuts: list[int] = CUTS) -> pd.DataFrame:
    return pd.concat([split(tg, k) for k in cuts], ignore_index=True)


def ols(x: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Intercept and slopes of the rest of the season on `cols`."""
    X = np.column_stack([np.ones(len(x)), *(x[c].to_numpy() for c in cols)])
    return np.linalg.lstsq(X, x["rest"].to_numpy(), rcond=None)[0]


def predict(b: np.ndarray, x: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return b[0] + sum(b[i + 1] * x[c].to_numpy() for i, c in enumerate(cols))


def r(x: pd.DataFrame, col: str) -> float:
    return float(np.corrcoef(x[col], x["rest"])[0, 1])


def boot(x: pd.DataFrame, stat, n: int = BOOT, seed: int = SEED) -> list[float]:
    """90% interval of `stat` over resamples of team-seasons (every row of a drawn team-season comes with it)."""
    rng = np.random.default_rng(seed)
    keys = x[["season", "team"]].drop_duplicates().to_numpy()
    groups = {k: v for k, v in x.groupby(["season", "team"], sort=False)}
    vals = []
    for _ in range(n):
        draw = keys[rng.integers(0, len(keys), size=len(keys))]
        vals.append(stat(pd.concat([groups[(int(s), t)] for s, t in draw], ignore_index=True)))
    lo, hi = np.quantile(np.array(vals, float), [0.05, 0.95], axis=0)
    return [lo.tolist(), hi.tolist()] if np.ndim(lo) else [float(lo), float(hi)]


def part(x: pd.DataFrame) -> dict:
    """Questions 1 and 2 on the rows `x`."""
    both = ols(x, ["all", "gap"])
    diff = lambda d: r(d, "all") - r(d, "recent")                       # noqa: E731
    return {"rows": int(len(x)), "team_seasons": int(len(x[["season", "team"]].drop_duplicates())),
            "r_all": round(r(x, "all"), 4), "r_all_ci90": [round(v, 4) for v in boot(x, lambda d: r(d, "all"))],
            "r_recent": round(r(x, "recent"), 4), "r_recent_ci90": [round(v, 4) for v in boot(x, lambda d: r(d, "recent"))],
            "r_diff": round(diff(x), 4), "r_diff_ci90": [round(v, 4) for v in boot(x, diff)],
            "slope_all": round(float(both[1]), 3), "slope_gap": round(float(both[2]), 3),
            "slope_gap_ci90": [round(v, 3) for v in boot(x, lambda d: float(ols(d, ["all", "gap"])[2]))],
            "gap_sd": round(float(x["gap"].std(ddof=0)), 4), "all_sd": round(float(x["all"].std(ddof=0)), 4),
            "by_cut": [{"cut": int(k), "team_seasons": int(len(d)), "r_all": round(r(d, "all"), 3), "r_recent": round(r(d, "recent"), 3)}
                       for k, d in x.groupby("cut")]}


def weights(x: pd.DataFrame) -> dict:
    """The three sets of weights the test uses, fitted on `x`."""
    return {"all": [round(float(v), 4) for v in ols(x, ["all"])], "recent": [round(float(v), 4) for v in ols(x, ["recent"])],
            "both": [round(float(v), 4) for v in ols(x, ["all", "gap"])]}


def errors(w: dict, x: pd.DataFrame) -> pd.DataFrame:
    """Each row's absolute miss, in points per game, under the three sets of weights and the league average."""
    y = x["rest"].to_numpy()
    return x[["season", "team"]].assign(
        all=np.abs(y - predict(np.array(w["all"]), x, ["all"])), recent=np.abs(y - predict(np.array(w["recent"]), x, ["recent"])),
        both=np.abs(y - predict(np.array(w["both"]), x, ["all", "gap"])), league=np.abs(y))


def test(w: dict, x: pd.DataFrame) -> dict:
    """Question 3: mean absolute error on rows the weights were not fitted on."""
    e = errors(w, x)
    m = lambda d, a: float(d[a].mean())                                 # noqa: E731
    d2 = lambda a, b: {"est": round(m(e, a) - m(e, b), 3), "ci90": [round(v, 3) for v in boot(e, lambda d: m(d, a) - m(d, b))]}  # noqa: E731
    return {"rows": int(len(x)), "team_seasons": int(len(x[["season", "team"]].drop_duplicates())),
            **{k: round(m(e, k), 3) for k in ("all", "recent", "both", "league")},
            "recent_vs_all": d2("recent", "all"), "both_vs_all": d2("both", "all"), "all_vs_league": d2("all", "league")}


def main() -> dict:
    tg = pd.concat([games(s) for s in [*FIT, *CHECK]], ignore_index=True)
    x = table(tg)
    fit, check = x[x["season"].isin(FIT)], x[x["season"].isin(CHECK)]
    w = weights(fit)
    show = x[x["cut"] == SHOW_CUT]
    res = {"seasons": {"fit": FIT, "check": CHECK}, "cuts": CUTS, "show_cut": SHOW_CUT, "recent": RECENT, "min_rest": MIN_REST,
           "boot": BOOT, "seed": SEED, "games": {"fit": int(tg["season"].isin(FIT).sum() // 2), "check": int(tg["season"].isin(CHECK).sum() // 2)},
           "fit": part(fit), "check": part(check), "weights": w, "test": test(w, check),
           "points": {"fields": ["season", "team", "all", "recent", "rest"],
                      "rows": [[int(d.season), d.team, round(d.all, 4), round(d.recent, 4), round(d.rest, 2)] for d in show.itertuples()]}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    out = main()
    print(json.dumps({k: out[k] for k in ("fit", "check", "weights", "test")}, indent=1))
