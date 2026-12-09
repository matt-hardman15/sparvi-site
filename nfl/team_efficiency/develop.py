"""The NFL rating's search, rerun forward (A5-port, step 1: development; nothing here is published or registered).

The published search (adjusted.py) chose its forecast penalty on every complete season at once, and fit the margin
line for each season on the other seasons, later ones included. Here each development season t is forecast as it
would have been before it was played:

1. The penalty is chosen by the published rule applied to the seasons before t (the lowest next-week margin error,
   each of those seasons predicted from the others among them).
2. The margin line (home field and a slope on the rating gap) is fit on every season before t at that penalty.
3. Season t's games from week MIN_WEEK + 1 on are forecast from ratings through the week before each.

The same is done for the comparisons a gate could name: home field alone, raw EPA/play, and the schedule-corrected
numbers the site shows (their penalties chosen on held-out games of the seasons before t, as the published rule does
on all of them). A second reading holds the published penalty (adjustment.json) for every season: it was chosen with
these seasons in view, so it is not a forward test and is shown only to size what choosing forward costs.

The registered test will be the 2026 season. This module does not read it: seasons from TEST on are dropped where
the plays and the games are loaded, and `dev-nfl` builds the plays table without them.

    python nfl/team_efficiency/develop.py        # writes output/development.json (aggregates only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from football.common.adjust import cell_cv, pool_cv  # noqa: E402
from nfl.team_efficiency import adjusted as A  # noqa: E402

TEST = 2026            # the season the registered test will score: never read here
FIRST_FOLD = 2019      # three seasons (2016 to 2018) before the first one forecast
DRAWS, SEED = 2000, 7
OUT = A.OUT / "development.json"
COMPARED = {"ridge": ["d_ridge"], "home": [], "raw": ["d_raw"], "adjusted": ["d_adj"]}


def dev_only(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the seasons before the test season."""
    return df[df["season"] < TEST]


def load_plays() -> pd.DataFrame:
    con = duckdb.connect(str(A.DB), read_only=True)
    df = con.sql(f"""select season, week, game_id, offense, defense, is_home::int as is_home, is_pass, is_garbage, epa
                     from stg_nfl_plays where season < {TEST} order by season, week, game_id""").df()
    con.close()
    return df


def choose(grid: dict[float, pd.DataFrame], seasons: list[int]) -> float:
    """The published rule on `seasons`: the penalty whose ratings give the lowest next-week margin error, each season
    predicted from the others; ties to the lighter penalty."""
    score = {lam: A.loso_mae(p[p["season"].isin(seasons)], ["d_ridge"]) for lam, p in grid.items()}
    return min(score, key=lambda lam: (round(score[lam], 6), lam))


def choose_schedule(parts: dict[int, dict], seasons: list[int]) -> tuple[float, float]:
    """The published rule for the schedule correction's penalties on `seasons`: the (offense, defense) pair when it
    predicts held-out games better than the best single value. `parts[s]` holds season s's `cell_cv` results."""
    single = pool_cv([parts[s]["single"] for s in seasons])
    pairs = pool_cv([parts[s]["pairs"] for s in seasons])
    one = max(single, key=lambda r: (round(r["skill"], 6), -r["lambda"]))
    two = max(pairs, key=lambda r: round(r["skill"], 6))
    return tuple(two["lambda"]) if two["skill"] > one["skill"] else (one["lambda"], one["lambda"])


def forward_errors(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Each test game's absolute error of margin ~ home_site + cols, the line fit on `train` only."""
    X = train[["home_site", *cols]].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, train["margin"].to_numpy(float), rcond=None)
    return np.abs(test["margin"].to_numpy(float) - test[["home_site", *cols]].to_numpy(float) @ coef)


def gap(e: pd.DataFrame, a: str, b: str, draws: int = DRAWS, seed: int = SEED) -> dict:
    """Mean absolute error of `a` minus that of `b` on the same games, with two 90% intervals: games resampled, and
    weeks resampled (a week's games share their ratings' date)."""
    d = (e[a] - e[b]).to_numpy(float)
    rng = np.random.default_rng(seed)
    by_game = d[rng.integers(0, len(d), size=(draws, len(d)))].mean(axis=1)
    blocks = [g.to_numpy() for _, g in pd.Series(d).groupby(e["season"].to_numpy() * 100 + e["week"].to_numpy())]
    pick = rng.integers(0, len(blocks), size=(draws, len(blocks)))
    by_week = np.array([np.concatenate([blocks[i] for i in row]).mean() for row in pick])
    q = lambda x: [round(float(np.quantile(x, 0.05)), 4), round(float(np.quantile(x, 0.95)), 4)]  # noqa: E731
    return {"diff": round(float(d.mean()), 4), "ci90_games": q(by_game), "ci90_weeks": q(by_week), "weeks": len(blocks)}


def summary(e: pd.DataFrame) -> dict:
    """Errors and the candidate gates' statistics on the games of `e` (one row a game: an error a comparison)."""
    return {"games": int(len(e)),
            "mae": {k: round(float(e[k].mean()), 4) for k in COMPARED},
            "ridge_minus_home": gap(e, "ridge", "home"), "ridge_minus_raw": gap(e, "ridge", "raw"),
            "adjusted_minus_raw": gap(e, "adjusted", "raw"), "adjusted_minus_home": gap(e, "adjusted", "home")}


def walk(grid: dict[float, pd.DataFrame], adjusted_for, seasons: list[int], lam_for, first: int = FIRST_FOLD) -> tuple[pd.DataFrame, list[dict]]:
    """Forecast each season from `first` on from the seasons before it. `lam_for(train)` gives the forecast penalty;
    `adjusted_for(lam, train, t)` gives (games of every season through t with `d_adj` at the schedule penalties chosen
    on `train`, those penalties). Returns (a row a game with each comparison's error, a row a season)."""
    rows, folds = [], []
    for t in [s for s in seasons if s >= first]:
        train = [s for s in seasons if s < t]
        lam = lam_for(train)
        p, lam_s = adjusted_for(lam, train, t)
        tr, te = p[p["season"].isin(train)], p[p["season"] == t]
        e = te[["season", "week", "game_id"]].assign(**{k: forward_errors(tr, te, cols) for k, cols in COMPARED.items()})
        rows.append(e)
        folds.append({"season": t, "trained_on": [train[0], train[-1]], "lambda": lam, "lambda_schedule": list(lam_s),
                      "games": int(len(e)), "mae": {k: round(float(e[k].mean()), 4) for k in COMPARED},
                      "ridge_minus_home": round(float((e["ridge"] - e["home"]).mean()), 4),
                      "ridge_minus_raw": round(float((e["ridge"] - e["raw"]).mean()), 4)})
    return pd.concat(rows, ignore_index=True), folds


def run(plays: pd.DataFrame, games: pd.DataFrame, published: dict, lams: list | None = None, first: int = FIRST_FOLD,
        schedule_grid: list | None = None, pair_grid: list | None = None) -> dict:
    plays, games = dev_only(plays), dev_only(games)
    assert plays["season"].max() < TEST and games["season"].max() < TEST
    seasons = sorted(int(s) for s in plays["season"].unique())
    base = A.variant(plays, A.SEARCH_GT, "all")
    lams = lams or A.GRID
    grid = {lam: A.predictions(base, games, lam, seasons) for lam in lams}
    parts = {s: {"single": cell_cv(base[base["season"] == s], schedule_grid or A.SCHEDULE_GRID),
                 "pairs": cell_cv(base[base["season"] == s], pair_grid or A.PAIR_GRID)} for s in seasons}
    print(f"seasons {seasons[0]} to {seasons[-1]}: {len(grid[lams[0]]):,} next-week games, {len(lams)} penalties", flush=True)

    def adjusted_for(lam, train, t):
        lam_s = choose_schedule(parts, train)
        return A.predictions(base, games, lam, [*train, t], lam_s), lam_s

    e, folds = walk(grid, adjusted_for, seasons, lambda train: choose(grid, train), first)
    for f in folds:
        print(f"{f['season']}: penalty {f['lambda']}, schedule {f['lambda_schedule']}, {f['games']} games, "
              f"MAE {f['mae']['ridge']:.3f} (home {f['mae']['home']:.3f}, raw {f['mae']['raw']:.3f})", flush=True)
    out = {"test_season_not_read": TEST, "seasons": seasons, "folds_from": first, "min_week": A.MIN_WEEK,
           "variant": {"gt": A.SEARCH_GT, "split": "all"}, "draws": DRAWS, "seed": SEED, "grid": list(lams),
           "forward": {"folds": folds, **summary(e)}}

    # The published penalties for every season (chosen with these seasons in view), the margin line still fit forward.
    lam_p, lam_sp = published["lambda"], tuple(published["lambda_schedule"])
    if lam_p in grid:
        fixed = {}

        def published_for(lam, train, t):
            if "p" not in fixed:
                fixed["p"] = A.predictions(base, games, lam, seasons, lam_sp)
            return fixed["p"], lam_sp

        e2, folds2 = walk(grid, published_for, seasons, lambda train: lam_p, first)
        out["published_penalties"] = {"lambda": lam_p, "lambda_schedule": list(lam_sp), "folds": folds2, **summary(e2),
                                      "forward_minus_this": gap(e.assign(other=e2["ridge"].to_numpy()), "ridge", "other")}
    # What the published search reports on the same games, for scale (each season predicted from all the others).
    pub = grid[lam_p] if lam_p in grid else None
    if pub is not None:
        same = pub[pub["season"] >= first]
        loso = pd.Series(A.loso_abs_err(pub, ["d_ridge"]), index=pub.sort_values("season", kind="stable").index)
        out["published_search_on_these_games"] = {"games": int(len(same)), "mae_ridge": round(float(loso.loc[same.index].mean()), 4)}
    return out


def main() -> None:
    published = json.loads((A.OUT / "adjustment.json").read_text(encoding="utf-8"))
    out = run(load_plays(), A.games(), published)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    f = out["forward"]
    print(json.dumps({k: f[k] for k in f if k != "folds"}, indent=1))


if __name__ == "__main__":
    main()
