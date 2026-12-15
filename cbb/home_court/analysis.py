"""Home court in college basketball (CBB-HOME): what it is worth, whether one building is worth more than another,
and whether a building's past edge is worth using in a forecast.

    python -m cbb.home_court.analysis      # writes cbb/home_court/output/results.json (aggregates only)

The yardstick. Each season's games are scored against that season's final team ratings (model.fit_ratings on the whole
season, the published settings) with home court taken out: the margin two teams would be expected to have on a neutral
floor. This describes seasons that are over, so the ratings may know the whole season; the forecast test below does not.

The ratings are fitted with a penalty that pulls every team toward average, so the expectation in a mismatch is a little
too small, and strong teams host more than they visit. Left alone that would be counted as home court. So the
expectation is first rescaled: over FIT, margin = edge x (own floor) + (1 + c) x expectation by least squares, neutral
floors included, and a game's residual is the home team's margin less (1 + c) x expectation.

The league's edge is the mean residual of the games played on a team's own floor, by season, with intervals from
resampling game dates. Home teams also win far more often than that edge alone implies, because stronger teams host more
games; the raw home win rate is given beside it.

A team's edge. For team i over FIT, r_home is its mean residual at home and r_road its mean margin over expectation on
the road. A team that is simply better or worse than its rating moves both the same way, so the difference removes it:

    r_home - r_road = (its own edge) + (the average edge of the buildings it visited) ~ own edge + league edge

so own edge = r_home - r_road - league edge. Its standard error comes from the residual's spread and the two counts of
games. The estimates are then shrunk toward the league's edge by how much of their spread is real: the variance among
teams less the average squared standard error (method of moments), floored at zero.

Does it last? The same estimate made on CHECK alone, against the one from FIT; and within FIT, two halves of the seasons
against each other. And the forecast test: CHECK's walk-forward forecasts (the ratings as they stood each morning) with
the home team's FIT edge in place of the league's, shrunk and unshrunk, by mean absolute error against the forecast as
published. Intervals resample game dates.

Seasons: 2021 is described for the league's edge only (most buildings were empty or nearly so). FIT is 2022 to 2025,
CHECK is 2026, which nothing here is fitted on. Everything is read through the point-in-time loader. Only aggregates
are written: a team's estimate is over at least MIN_GAMES home and MIN_GAMES road games.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from cbb.ratings import model as M
from cbb.ratings import scoring as S
from sparvi.config import RAW, ROOT

OUT = ROOT / "cbb" / "home_court" / "output" / "results.json"
ROWS = RAW / "cbb" / "research" / "home_court_rows.parquet"     # game rows with residuals (private; never committed)
EMPTY, FIT, CHECK = 2021, [2022, 2023, 2024, 2025], 2026
HALVES = ([2022, 2024], [2023, 2025])
MIN_GAMES = 30                  # home games, and road games, over FIT for a team to have an estimate
MIN_CHECK = 8                   # of each in CHECK for the team to count in the persistence test
BOOT, SEED = 2000, 7
Z90 = 1.6448536269514722
CROWD_BANDS = 4


def rows(from_cache: bool = False) -> pd.DataFrame:
    """One row per counted game of 2021 to CHECK: the result, the neutral-floor expectation from that season's final
    ratings (`neutral_exp`), and for FIT and CHECK the walk-forward forecast made that morning (`pred_margin`)."""
    if from_cache and ROWS.exists():
        return pd.read_parquet(ROWS)
    from backtest.asof import Loader
    loader, seasons = Loader(), [EMPTY, *FIT, CHECK]
    as_of = pd.Timestamp(f"{CHECK}-10-31")
    g = M.load_games(loader, seasons, as_of)
    p = M.PUBLISHED
    first = g[g["season"] == EMPTY]
    league = {"mu": float(np.r_[first["home_eff"], first["away_eff"]].mean()), "hca": 0.0, "mu_t": float(first["tempo"].mean())}
    parts, prev, prev_teams = [], None, None
    for s in seasons:                                    # the same chain of priors as model.walk
        gs = g[g["season"] == s]
        teams = M.teams_of(gs)
        prior = M.season_prior(prev, prev_teams, teams, p.carry, league)
        final = M.fit_ratings(gs, gs["date"].max() + pd.Timedelta(days=1), teams, prior, p)
        f = M.forecast(final, teams, gs.assign(neutral=True))
        parts.append(pd.DataFrame({"game_id": f["game_id"].to_numpy(), "neutral_exp": f["pred_margin"].to_numpy()}))
        prev, prev_teams = final, teams
    g = g.merge(pd.concat(parts, ignore_index=True), on="game_id")
    w = M.walk(g.drop(columns=["neutral_exp"]), [*FIT, CHECK], p)[["game_id", "pred_margin"]]
    g = g.merge(w, on="game_id", how="left")
    att = pd.concat([loader.load(f"cbb_games_{s}", as_of, columns=["id", "attendance"]) for s in seasons]).drop_duplicates("id")
    g = g.merge(att.rename(columns={"id": "game_id"}), on="game_id", how="left")
    conf = pd.concat([loader.load(f"cbb_team_games_{s}", as_of, columns=["gameId", "teamId", "conference"]) for s in seasons]).drop_duplicates(["gameId", "teamId"])
    g = g.merge(conf.rename(columns={"gameId": "game_id", "teamId": "home", "conference": "home_conf"}), on=["game_id", "home"], how="left")
    keep = ["game_id", "season", "date", "home", "away", "home_conf", "neutral", "conference_game", "season_type", "margin", "neutral_exp", "pred_margin", "attendance"]
    g = g[keep].sort_values(["date", "game_id"]).reset_index(drop=True)
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    g.to_parquet(ROWS, index=False)
    return g


def compression(d: pd.DataFrame) -> float:
    """c in margin = edge x (own floor) + (1 + c) x expectation, by least squares over `d` (neutral floors included)."""
    X = np.c_[(~d["neutral"]).to_numpy(float), d["neutral_exp"].to_numpy()]
    return float(np.linalg.lstsq(X, d["margin"].to_numpy(), rcond=None)[0][1] - 1)


def prepare(g: pd.DataFrame, c: float | None = None) -> pd.DataFrame:
    g = g.copy()
    c = compression(g[g["season"].isin(FIT)]) if c is None else c
    g.attrs["c"] = c
    g["resid"] = g["margin"] - (1 + c) * g["neutral_exp"]
    g["home_won"] = (g["margin"] > 0).astype(float)
    return g


def boot_mean(d: pd.DataFrame, col: str, boot: int = BOOT, seed: int = SEED) -> list[float]:
    """A 90% interval for the mean of `col` from resampling game dates."""
    x = d.groupby("date")[col].agg(["sum", "size"])
    s, n = x["sum"].to_numpy(), x["size"].to_numpy()
    ix = np.random.default_rng(seed).integers(0, len(s), size=(boot, len(s)))
    draws = s[ix].sum(axis=1) / n[ix].sum(axis=1)
    return [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))]


def edge(d: pd.DataFrame) -> dict:
    """The league's edge over the games in `d` (all on a team's own floor), with the raw home win rate."""
    return {"games": int(len(d)), "edge": round(float(d["resid"].mean()), 3), "ci90": [round(v, 3) for v in boot_mean(d, "resid")],
            "home_win": round(float(d["home_won"].mean()), 4)}


def crowd_of(d: pd.DataFrame) -> dict:
    """The median announced attendance of the games in `d` that have one above zero, and the share of games that do."""
    x = d.loc[d["attendance"].fillna(0) > 0, "attendance"]
    return {"crowd_share": round(len(x) / len(d), 4), "crowd_median": int(round(float(x.median()))) if len(x) else None}


def team_estimates(d: pd.DataFrame, min_games: int) -> pd.DataFrame:
    """One row per team with at least `min_games` home and road games in `d` (own-floor games only): the raw edge, its
    standard error and the counts. `d`'s league edge is taken out of the home-less-road difference."""
    league, sd = float(d["resid"].mean()), float(d["resid"].std())
    h = d.groupby("home")["resid"].agg(mean_h="mean", size_h="size")
    a = (-d["resid"]).groupby(d["away"]).agg(mean_a="mean", size_a="size")
    t = h.join(a, how="inner")
    t = t[(t["size_h"] >= min_games) & (t["size_a"] >= min_games)]
    out = pd.DataFrame({"team": t.index.astype("int64"), "home_games": t["size_h"].astype(int).to_numpy(), "road_games": t["size_a"].astype(int).to_numpy(),
                        "raw": (t["mean_h"] - t["mean_a"] - league).to_numpy(),
                        "se": (sd * np.sqrt(1 / t["size_h"] + 1 / t["size_a"])).to_numpy()})
    return out.sort_values("team").reset_index(drop=True)


def shrink(t: pd.DataFrame, league: float) -> tuple[pd.DataFrame, dict]:
    """Shrink each raw edge toward the league's by the share of the spread among teams that is real."""
    var_obs, noise = float(t["raw"].var()), float((t["se"] ** 2).mean())
    tau2 = max(0.0, var_obs - noise)
    k = tau2 / (tau2 + t["se"] ** 2)
    t = t.assign(weight=k, edge=league + k * (t["raw"] - league), post_sd=np.sqrt(k * t["se"] ** 2))
    return t, {"teams": int(len(t)), "sd_raw": round(math.sqrt(var_obs), 3), "sd_noise": round(math.sqrt(noise), 3), "sd_true": round(math.sqrt(tau2), 3),
               "reliability": round(tau2 / var_obs, 4) if var_obs else 0.0, "mean_weight": round(float(k.mean()), 4)}


def corr_ci(x: np.ndarray, y: np.ndarray, boot: int = BOOT, seed: int = SEED) -> dict:
    """Pearson r with a 90% interval from resampling teams."""
    rng, n = np.random.default_rng(seed), len(x)
    ix = rng.integers(0, n, size=(boot, n))
    draws = [float(np.corrcoef(x[i], y[i])[0, 1]) for i in ix]
    return {"teams": int(n), "r": round(float(np.corrcoef(x, y)[0, 1]), 4), "ci90": [round(float(np.percentile(draws, 5)), 4), round(float(np.percentile(draws, 95)), 4)]}


def persistence(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    m = a.merge(b, on="team", suffixes=("_a", "_b"))
    return corr_ci(m["raw_a"].to_numpy(), m["raw_b"].to_numpy())


def forecast_test(check: pd.DataFrame, t: pd.DataFrame, league: float) -> dict:
    """CHECK's own-floor games with a walk-forward forecast: mean absolute error with the home team's FIT edge in place
    of the league's (shrunk, and unshrunk), against the forecast as published. A team without an estimate keeps the league's."""
    d = check[check["pred_margin"].notna()]
    shrunk = d["home"].map(t.set_index("team")["edge"]).fillna(league).to_numpy() - league
    raw = d["home"].map(t.set_index("team")["raw"]).fillna(league).to_numpy() - league
    base = np.abs(d["margin"] - d["pred_margin"]).to_numpy()
    out = {"games": int(len(d)), "with_estimate": int(d["home"].isin(set(t["team"])).sum()), "mae": round(float(base.mean()), 4)}
    for name, adj in (("shrunk", shrunk), ("raw", raw)):
        diff = S.by_date_diff(d, np.abs(d["margin"].to_numpy() - d["pred_margin"].to_numpy() - adj), base)
        out[name] = {"mae": round(float(base.mean() + diff["est"]), 4), "change": round(diff["est"], 4), "ci90": [round(v, 4) for v in diff["ci90"]]}
    return out


def by_crowd(d: pd.DataFrame) -> dict:
    """The edge in bands of announced attendance (cut points from `d`), for the games that have one."""
    x = d[d["attendance"].fillna(0) > 0]
    cuts = np.quantile(x["attendance"], np.linspace(0, 1, CROWD_BANDS + 1)[1:-1])
    band = np.digitize(x["attendance"], cuts)
    return {"games": int(len(x)), "share": round(len(x) / len(d), 4), "cuts": [int(round(float(c))) for c in cuts],
            "bands": [{"band": i + 1, "crowd": int(round(float(x.loc[band == i, "attendance"].median()))), **edge(x[band == i])} for i in range(CROWD_BANDS)]}


def main(from_cache: bool = False) -> dict:
    g = prepare(rows(from_cache))
    c = g.attrs["c"]
    own = g[~g["neutral"]]
    fit, check = own[own["season"].isin(FIT)], own[own["season"] == CHECK]
    both = own[own["season"].isin([*FIT, CHECK])]
    league = float(fit["resid"].mean())
    t, spread = shrink(team_estimates(fit, MIN_GAMES), league)
    confs = []
    league_games = both[both["conference_game"] & both["season_type"].ne("postseason")]      # each member hosts and visits: a balanced schedule
    for name, x in league_games.groupby("home_conf"):
        confs.append({"conf": name, **edge(x)})
    res = {
        "seasons": {"empty": EMPTY, "fit": FIT, "check": CHECK}, "boot": BOOT, "seed": SEED, "min_games": MIN_GAMES, "min_check": MIN_CHECK,
        "resid_sd": round(float(fit["resid"].std()), 3), "compression": round(c, 4),
        "league": {"fit": edge(fit), "check": edge(check),
                   "by_season": [{"season": int(s), **edge(own[own["season"] == s]), **crowd_of(own[own["season"] == s])} for s in [EMPTY, *FIT, CHECK]],
                   "conference": edge(both[both["conference_game"]]), "non_conference": edge(both[~both["conference_game"] & both["season_type"].ne("postseason")]),
                   "neutral": {"games": int(g.loc[g["neutral"] & g["season"].isin([*FIT, CHECK])].shape[0]),
                               "edge": round(float(g.loc[g["neutral"] & g["season"].isin([*FIT, CHECK]), "resid"].mean()), 3),
                               "ci90": [round(v, 3) for v in boot_mean(g[g["neutral"] & g["season"].isin([*FIT, CHECK])], "resid")]}},
        "crowd": by_crowd(league_games), "crowd_all": by_crowd(both),
        "conferences": sorted(confs, key=lambda r: -r["edge"]),
        "spread": spread,
        "persistence": {"fit_to_check": persistence(team_estimates(fit, MIN_GAMES), team_estimates(check, MIN_CHECK)),
                        "halves": persistence(team_estimates(fit[fit["season"].isin(HALVES[0])], MIN_GAMES // 2),
                                              team_estimates(fit[fit["season"].isin(HALVES[1])], MIN_GAMES // 2))},
        "forecast": forecast_test(check, t, league),
        "teams": [{"team": int(r.team), "home_games": int(r.home_games), "road_games": int(r.road_games), "raw": round(float(r.raw), 2), "se": round(float(r.se), 2),
                   "edge": round(float(r.edge), 2), "lo": round(float(r.edge - Z90 * r.post_sd), 2), "hi": round(float(r.edge + Z90 * r.post_sd), 2)}
                  for r in t.sort_values(["edge", "team"], ascending=[False, True]).itertuples()],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main(from_cache="--from-rows" in sys.argv)
    print(json.dumps({k: r[k] for k in ("league", "crowd", "crowd_all", "spread", "persistence", "forecast", "resid_sd", "compression")}))
    print(json.dumps(r["conferences"][:4]), json.dumps(r["conferences"][-3:]))
    print(json.dumps(r["teams"][:6]), json.dumps(r["teams"][-4:]))
