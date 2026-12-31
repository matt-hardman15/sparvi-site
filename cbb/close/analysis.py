"""Do close-game records carry over? (CBB-CLOSE): a team's record in games decided by a few points, before February 1,
against what it does from February 1 on.

    python -m cbb.close.analysis      # writes cbb/close/output/results.json (aggregates only)

A close game is one decided by CLOSE points or fewer, overtime games included (they were level after 40 minutes).

The morning of February 1. For each team and season, from the games played before that day only:

    close    the share of its close games it has won
    record   the share of all its games it has won
    rating   its net rating in the published team model that morning (model.fit_ratings on the season's games before
             February 1, last season's final ratings as the prior)

From February 1 on, every game it played (conference tournaments and the postseason included):

    close_after   the share of its close games it won
    win_after     the share of all its games it won
    margin_after  its average margin

The tests. Correlations over team-seasons with a 90% interval from resampling teams (a program's seasons are not
independent). Whether the close record says anything about later close games; whether the rating does; and what the
close record adds once the rating is known (a partial correlation). Then the bands: teams that had won three in four
of their close games or more, and one in four or fewer, and how each did in close games afterwards.

Seasons: 2021 only seeds 2022's prior. FIT is 2022 to 2025; CHECK is 2026, a later season nothing here is chosen on,
described the same way. Everything is read through the point-in-time loader. Only aggregates are written: no team is
named, and a row of the published scatter is a team-season's values with no identity.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from cbb.ratings import model as M
from sparvi.config import RAW, ROOT

OUT = ROOT / "cbb" / "close" / "output" / "results.json"
ROWS = RAW / "cbb" / "research" / "close_rows.parquet"       # team-season rows (private; never committed)
SEED_SEASON, FIT, CHECK = 2021, [2022, 2023, 2024, 2025], 2026
CLOSE = 5                           # points: a game decided by this many or fewer is close
MIN_CLOSE_BEFORE, MIN_CLOSE_AFTER = 4, 3   # close games before February 1, and from then on, for a team to count
MIN_AFTER = 8                       # games from February 1 on
HIGH, LOW = 0.75, 0.25              # the bands: won this share of its close games or more; or this share or fewer
BOOT, SEED = 2000, 7
MEASURES = ["close", "record", "rating"]


def cut_of(season: int) -> pd.Timestamp:
    """February 1 of the season (a season is named by the year it ends)."""
    return pd.Timestamp(f"{season}-02-01")


def long_games(gs: pd.DataFrame) -> pd.DataFrame:
    """Two rows a game, one from each side: team, m (its margin), won, close."""
    long = pd.concat([gs.assign(team=gs["home"], m=gs["margin"]), gs.assign(team=gs["away"], m=-gs["margin"])], ignore_index=True)
    long = long[long["m"] != 0]
    return long.assign(won=(long["m"] > 0).astype(float), close=long["m"].abs() <= CLOSE)


def halves(long: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
    """One row per team: its games, record and close-game record before `cut`, and from `cut` on."""
    def side(d: pd.DataFrame, tag: str) -> pd.DataFrame:
        a = d.groupby("team").agg(**{f"games_{tag}": ("m", "size"), f"win_{tag}": ("won", "mean"), f"margin_{tag}": ("m", "mean")})
        c = d[d["close"]].groupby("team").agg(**{f"close_n_{tag}": ("m", "size"), f"close_{tag}": ("won", "mean")})
        return a.join(c)
    return side(long[long["date"] < cut], "before").join(side(long[long["date"] >= cut], "after"), how="inner").reset_index()


def team_rows(g: pd.DataFrame, ratings: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """One row per counted team and season. `g`: model.load_games rows; `ratings`: by season, team and rating (the
    morning of February 1)."""
    out = []
    for s, gs in g.groupby("season"):
        if s not in ratings:
            continue
        t = halves(long_games(gs), cut_of(int(s))).merge(ratings[s][["team", "rating"]], on="team", how="inner")
        t.insert(0, "season", int(s))
        out.append(t[(t["close_n_before"] >= MIN_CLOSE_BEFORE) & (t["close_n_after"] >= MIN_CLOSE_AFTER) & (t["games_after"] >= MIN_AFTER)])
    t = pd.concat(out, ignore_index=True).rename(columns={"close_before": "close", "win_before": "record"})
    return t.sort_values(["season", "team"]).reset_index(drop=True)


def _r(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def _partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """The correlation of x with y once z is taken out of both."""
    rxy, rxz, ryz = _r(x, y), _r(x, z), _r(y, z)
    return float((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def _ci(draws: list[float]) -> list[float]:
    return [round(float(np.percentile(draws, 5)), 3), round(float(np.percentile(draws, 95)), 3)]


def _picks(t: pd.DataFrame, boot: int, seed: int) -> list[np.ndarray]:
    cl = [ix.to_numpy() for _, ix in t.reset_index(drop=True).groupby("team").groups.items()]
    rng = np.random.default_rng(seed)
    return [np.concatenate([cl[i] for i in rng.integers(0, len(cl), len(cl))]) for _ in range(boot)]


def compare(t: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> dict:
    """Each measure's correlation with the later close-game record and the later record, and what the close record
    adds to the rating. Intervals resample teams."""
    t = t.reset_index(drop=True)
    picks = _picks(t, boot, seed)
    y, w = t["close_after"].to_numpy(), t["win_after"].to_numpy()
    res = {"teams": int(len(t)), "programs": int(t["team"].nunique()), "measures": {}}
    for m in MEASURES:
        x = t[m].to_numpy()
        res["measures"][m] = {"r_close": round(_r(x, y), 3), "ci90_close": _ci([_r(x[ix], y[ix]) for ix in picks]),
                              "r_win": round(_r(x, w), 3), "ci90_win": _ci([_r(x[ix], w[ix]) for ix in picks])}
    c, rat = t["close"].to_numpy(), t["rating"].to_numpy()
    res["partial"] = {
        "close_given_rating_close": {"r": round(_partial(c, y, rat), 3), "ci90": _ci([_partial(c[ix], y[ix], rat[ix]) for ix in picks])},
        "close_given_rating_win": {"r": round(_partial(c, w, rat), 3), "ci90": _ci([_partial(c[ix], w[ix], rat[ix]) for ix in picks])}}
    res["close_with_rating"] = round(_r(c, rat), 3)
    return res


def bands(t: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> list[dict]:
    """Teams by their close record before February 1, and their close games from then on, pooled: games, wins, share."""
    t = t.reset_index(drop=True)
    picks = _picks(t, boot, seed)
    wins_after = (t["close_after"] * t["close_n_after"]).to_numpy()
    n_after = t["close_n_after"].to_numpy()
    wins_before = (t["close"] * t["close_n_before"]).to_numpy()
    n_before = t["close_n_before"].to_numpy()
    out = []
    for name, m in ((f"won {HIGH:.0%} or more", (t["close"] >= HIGH).to_numpy()), ("in between", ((t["close"] < HIGH) & (t["close"] > LOW)).to_numpy()),
                    (f"won {LOW:.0%} or fewer", (t["close"] <= LOW).to_numpy())):
        draws = [wins_after[ix][m[ix]].sum() / max(n_after[ix][m[ix]].sum(), 1) for ix in picks]
        out.append({"band": name, "teams": int(m.sum()),
                    "before": {"games": int(n_before[m].sum()), "wins": int(round(wins_before[m].sum())), "share": round(float(wins_before[m].sum() / n_before[m].sum()), 3)},
                    "after": {"games": int(n_after[m].sum()), "wins": int(round(wins_after[m].sum())), "share": round(float(wins_after[m].sum() / n_after[m].sum()), 3), "ci90": _ci(draws)},
                    "rating": round(float(t.loc[m, "rating"].mean()), 2), "win_after": round(float(t.loc[m, "win_after"].mean()), 3)})
    return out


def describe(t: pd.DataFrame) -> dict:
    return {**compare(t), "bands": bands(t), "close_games_before": round(float(t["close_n_before"].mean()), 1),
            "close_games_after": round(float(t["close_n_after"].mean()), 1),
            "close_share_of_games": round(float((t["close_n_before"].sum() + t["close_n_after"].sum()) / (t["games_before"].sum() + t["games_after"].sum())), 3)}


def points(t: pd.DataFrame) -> list[list[float]]:
    """The scatter the page draws: per team-season, [season, close share before, close games before, close share after,
    close games after, rating]. No team is named; rows are sorted by value."""
    rows = [[int(r.season), round(float(r.close), 3), int(r.close_n_before), round(float(r.close_after), 3), int(r.close_n_after),
             round(float(r.rating), 1)] for r in t.itertuples()]
    return sorted(rows)


def rows(from_cache: bool = False) -> pd.DataFrame:
    if from_cache and ROWS.exists():
        return pd.read_parquet(ROWS)
    from backtest.asof import Loader
    loader, seasons = Loader(), [SEED_SEASON, *FIT, CHECK]
    as_of = pd.Timestamp(f"{CHECK}-10-31")
    g = M.load_games(loader, seasons, as_of)
    p = M.PUBLISHED
    first = g[g["season"] == SEED_SEASON]
    league = {"mu": float(np.r_[first["home_eff"], first["away_eff"]].mean()), "hca": 0.0, "mu_t": float(first["tempo"].mean())}
    ratings, prev, prev_teams = {}, None, None
    for s in seasons:                                    # the same chain of priors as model.walk
        gs = g[g["season"] == s]
        teams = M.teams_of(gs)
        prior = M.season_prior(prev, prev_teams, teams, p.carry, league)
        if s != SEED_SEASON:
            r = M.fit_ratings(gs, cut_of(s), teams, prior, p)
            ratings[s] = pd.DataFrame({"team": teams, "rating": r["off"] + r["def"]})
        prev, prev_teams = M.fit_ratings(gs, gs["date"].max() + pd.Timedelta(days=1), teams, prior, p), teams
    t = team_rows(g, ratings)
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(ROWS, index=False)
    return t


def main(from_cache: bool = False) -> dict:
    t = rows(from_cache)
    fit, check = t[t["season"].isin(FIT)], t[t["season"] == CHECK]
    res = {"seasons": {"seed": SEED_SEASON, "fit": FIT, "check": CHECK}, "boot": BOOT, "seed": SEED, "close": CLOSE,
           "min_close_before": MIN_CLOSE_BEFORE, "min_close_after": MIN_CLOSE_AFTER, "min_after": MIN_AFTER, "high": HIGH, "low": LOW,
           "fit": describe(fit), "check": describe(check),
           "by_season": {str(s): {k: v for k, v in describe(t[t["season"] == s]).items() if k in ("teams", "measures")} for s in [*FIT, CHECK]},
           "points": points(t)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main(from_cache="--cached" in sys.argv)
    for k in ("fit", "check"):
        print(k, json.dumps({x: r[k][x] for x in r[k]}, indent=1)[:3500])
