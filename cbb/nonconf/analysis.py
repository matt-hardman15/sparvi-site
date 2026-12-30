"""What New Year's Day knows about conference play (CBB-NONCONF): of the things known about a team on the morning of
January 1, which says most about how it does in its conference from then on?

    python -m cbb.nonconf.analysis      # writes cbb/nonconf/output/results.json (aggregates only)

The morning. For each team and season, from the games played before January 1 only:

    record   the share of its games it has won (what the standings show)
    margin   its average scoring margin, whoever the opponent was
    rating   its net rating in the published team model that morning (model.fit_ratings on the season's games before
             January 1, last season's final ratings as the prior): points per 100 possessions better than an average
             team, opponents and home court taken out
    prior    its final net rating last season, which is where the model starts it in November

The result. Its average margin, and the share it won, in the regular-season conference games it played on or after
January 1 (conference tournaments are left out: who plays how many of those depends on the results).

Within the conference. A conference game is against a conference opponent, so only how a team compares with the rest of
its own league matters. Every measure and every result is therefore taken as the team's value less its conference's
average that season, and a correlation is over those differences. A measure that only told strong leagues from weak
ones would score zero.

The tests. The correlation of each measure with the conference margin, with a 90% interval from resampling
conference-seasons (a league's teams play each other, so they are not independent). The difference between two
measures' correlations is resampled the same way. Then what the record adds once the rating is known, and the reverse:
the partial correlation of one with the result given the other. And the leader: how often the team with the best
rating in its conference on January 1, or the best record, finished with the best conference record (ties count as a
finish at the top).

Seasons: 2021 only seeds 2022's prior. FIT is 2022 to 2025; CHECK is 2026, a later season nothing here is chosen on,
described the same way. Everything is read through the point-in-time loader. Only aggregates are written: no team is
named, and a row of the published scatter is a team-season's two differences with no identity.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from cbb.ratings import model as M
from sparvi.config import RAW, ROOT

OUT = ROOT / "cbb" / "nonconf" / "output" / "results.json"
ROWS = RAW / "cbb" / "research" / "nonconf_rows.parquet"     # team-season rows (private; never committed)
SEED_SEASON, FIT, CHECK = 2021, [2022, 2023, 2024, 2025], 2026
MIN_BEFORE, MIN_AFTER = 8, 10       # games before January 1, and conference games from then on, for a team to count
MIN_TEAMS = 6                       # counted teams for a conference-season to count
BOOT, SEED = 2000, 7
MEASURES = ["record", "margin", "rating", "prior"]


def cut_of(season: int) -> pd.Timestamp:
    """January 1 of the season (a season is named by the year it ends)."""
    return pd.Timestamp(f"{season}-01-01")


def team_rows(g: pd.DataFrame, conf: pd.DataFrame, ratings: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """One row per counted team and season. `g`: model.load_games rows; `conf`: season, team, conference; `ratings`:
    by season, a frame with team, rating (the morning of January 1) and prior (last season's final; NaN without one)."""
    out = []
    for s, gs in g.groupby("season"):
        if s not in ratings:
            continue
        cut = cut_of(int(s))
        long = pd.concat([
            gs.assign(team=gs["home"], m=gs["margin"]),
            gs.assign(team=gs["away"], m=-gs["margin"])], ignore_index=True)
        long["won"] = (long["m"] > 0).astype(float)
        before = long[long["date"] < cut]
        league = long[long["conference_game"] & long["season_type"].eq("regular") & long["site_type"].ne("TRNMNT")]
        after = league[league["date"] >= cut]
        b = before.groupby("team").agg(games_before=("m", "size"), record=("won", "mean"), margin=("m", "mean"))
        a = after.groupby("team").agg(games_after=("m", "size"), conf_margin=("m", "mean"), conf_win=("won", "mean"))
        full = league.groupby("team").agg(conf_games=("m", "size"), conf_record=("won", "mean"))
        t = b.join(a, how="inner").join(full).join(ratings[s].set_index("team")[["rating", "prior"]], how="inner").reset_index()
        t = t.merge(conf[conf["season"] == s][["team", "conference"]], on="team", how="inner")
        t.insert(0, "season", int(s))
        out.append(t[(t["games_before"] >= MIN_BEFORE) & (t["games_after"] >= MIN_AFTER)])
    t = pd.concat(out, ignore_index=True)
    n = t.groupby(["season", "conference"])["team"].transform("size")
    return t[n >= MIN_TEAMS].sort_values(["season", "conference", "team"]).reset_index(drop=True)


def within(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each column as the team's value less its conference's average that season (`d_<col>`)."""
    t = t.copy()
    grp = t.groupby(["season", "conference"])
    for c in cols:
        t[f"d_{c}"] = t[c] - grp[c].transform("mean")
    return t


def _r(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def _partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """The correlation of x with y once z is taken out of both."""
    rxy, rxz, ryz = _r(x, y), _r(x, z), _r(y, z)
    return float((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def _clusters(t: pd.DataFrame) -> list[np.ndarray]:
    return [ix.to_numpy() for _, ix in t.reset_index(drop=True).groupby(["season", "conference"]).groups.items()]


def _ci(draws: list[float]) -> list[float]:
    return [round(float(np.percentile(draws, 5)), 3), round(float(np.percentile(draws, 95)), 3)]


def compare(t: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> dict:
    """Each measure's within-conference correlation with the conference margin and with the conference win share, the
    differences from the rating's, and what the record and the rating each add to the other. Intervals resample
    conference-seasons. A team with no last season is left out of the prior's rows only."""
    t = t.reset_index(drop=True)
    cl = _clusters(t)
    rng = np.random.default_rng(seed)
    picks = [np.concatenate([cl[i] for i in rng.integers(0, len(cl), len(cl))]) for _ in range(boot)]
    y, w = t["d_conf_margin"].to_numpy(), t["d_conf_win"].to_numpy()
    has_prior = t["d_prior"].notna().to_numpy()
    res = {"teams": int(len(t)), "conferences": int(len(cl)), "measures": {}}
    draws = {}
    for m in MEASURES:
        x = t[f"d_{m}"].to_numpy()
        ok = has_prior if m == "prior" else np.ones(len(t), bool)
        draws[m] = [_r(x[ix][ok[ix]], y[ix][ok[ix]]) for ix in picks]
        res["measures"][m] = {"n": int(ok.sum()), "r": round(_r(x[ok], y[ok]), 3), "ci90": _ci(draws[m]),
                              "r_win": round(_r(x[ok], w[ok]), 3)}
    for m in ("record", "margin", "prior"):
        d = [a - b for a, b in zip(draws["rating"], draws[m], strict=True)]
        res["measures"][m]["rating_less"] = {"diff": round(res["measures"]["rating"]["r"] - res["measures"][m]["r"], 3), "ci90": _ci(d)}
    rec, rat = t["d_record"].to_numpy(), t["d_rating"].to_numpy()
    res["partial"] = {
        "record_given_rating": {"r": round(_partial(rec, y, rat), 3), "ci90": _ci([_partial(rec[ix], y[ix], rat[ix]) for ix in picks])},
        "rating_given_record": {"r": round(_partial(rat, y, rec), 3), "ci90": _ci([_partial(rat[ix], y[ix], rec[ix]) for ix in picks])}}
    # What a point of rating has been worth: the slope of conference margin on the rating's difference, points per game
    # for each point per 100 possessions.
    res["slope"] = {"per_point": round(float(np.polyfit(rat, y, 1)[0]), 3),
                    "ci90": _ci([float(np.polyfit(rat[ix], y[ix], 1)[0]) for ix in picks])}
    res["unexplained"] = round(1 - res["measures"]["rating"]["r"] ** 2, 3)
    res["spread"] = {"rating": round(float(np.std(rat)), 2), "conf_margin": round(float(np.std(y)), 2),
                     "miss": round(float(np.sqrt(np.mean((y - np.polyfit(rat, y, 1)[0] * rat) ** 2))), 2)}
    return res


def leaders(t: pd.DataFrame) -> dict:
    """How often a conference's leader on January 1 finished with its best conference record (a tie at the top counts),
    by the rating and by the record. A tie for the lead on January 1 is settled by the other measure, then by margin."""
    out = {"conferences": 0, "rating": 0, "record": 0, "same_team": 0, "rating_top3": 0, "record_top3": 0}
    for _, c in t.groupby(["season", "conference"]):
        best = c["conf_record"].max()
        third = np.sort(c["conf_record"].to_numpy())[-min(3, len(c))]
        by_rating = c.sort_values(["rating", "record", "margin"], ascending=False).iloc[0]
        by_record = c.sort_values(["record", "rating", "margin"], ascending=False).iloc[0]
        out["conferences"] += 1
        out["rating"] += int(by_rating["conf_record"] == best)
        out["record"] += int(by_record["conf_record"] == best)
        out["rating_top3"] += int(by_rating["conf_record"] >= third)
        out["record_top3"] += int(by_record["conf_record"] >= third)
        out["same_team"] += int(by_rating["team"] == by_record["team"])
    return out


def bands(t: pd.DataFrame) -> list[dict]:
    """Teams whose record and rating disagree: by how far the record's rank in the conference is above or below the
    rating's, the average conference margin against the conference's average. A team the record flatters is in `over`."""
    t = t.copy()
    grp = t.groupby(["season", "conference"])
    t["rank_record"] = grp["record"].rank(ascending=False, method="average")
    t["rank_rating"] = grp["rating"].rank(ascending=False, method="average")
    t["gap"] = t["rank_rating"] - t["rank_record"]            # positive: the record ranks the team higher than the rating
    cuts = [("record ranks it 3 or more places higher", t["gap"] >= 3), ("within 2 places", t["gap"].abs() < 3),
            ("record ranks it 3 or more places lower", t["gap"] <= -3)]
    return [{"band": name, "teams": int(m.sum()), "d_conf_margin": round(float(t.loc[m, "d_conf_margin"].mean()), 2),
             "d_record": round(float(t.loc[m, "d_record"].mean()), 3), "d_rating": round(float(t.loc[m, "d_rating"].mean()), 2),
             "d_conf_win": round(float(t.loc[m, "d_conf_win"].mean()), 3)} for name, m in cuts]


def describe(t: pd.DataFrame) -> dict:
    t = within(t, [*MEASURES, "conf_margin", "conf_win"])
    return {**compare(t), "leaders": leaders(t), "bands": bands(t),
            "games_before": round(float(t["games_before"].mean()), 1), "games_after": round(float(t["games_after"].mean()), 1)}


def points(t: pd.DataFrame) -> list[list[float]]:
    """The scatter the page draws: per team-season, [season, record, margin, rating, prior, conference margin] as
    differences from the conference's average. No team or conference is named; rows are sorted by value."""
    t = within(t, [*MEASURES, "conf_margin"])
    rows = [[int(r.season), round(float(r.d_record), 3), round(float(r.d_margin), 1), round(float(r.d_rating), 1),
             None if pd.isna(r.d_prior) else round(float(r.d_prior), 1), round(float(r.d_conf_margin), 1)] for r in t.itertuples()]
    return sorted(rows, key=lambda r: (r[0], r[5], r[3], r[1]))


def rows(from_cache: bool = False) -> pd.DataFrame:
    if from_cache and ROWS.exists():
        return pd.read_parquet(ROWS)
    from backtest.asof import Loader
    loader, seasons = Loader(), [SEED_SEASON, *FIT, CHECK]
    as_of = pd.Timestamp(f"{CHECK}-10-31")
    g = M.load_games(loader, seasons, as_of)
    conf = pd.concat([loader.load(f"cbb_team_games_{s}", as_of, columns=["season", "teamId", "conference"]) for s in seasons])
    conf = conf.dropna(subset=["conference"]).drop_duplicates(["season", "teamId"]).rename(columns={"teamId": "team"})
    conf["season"], conf["team"] = conf["season"].astype(int), conf["team"].astype("int64")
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
            had = np.isin(teams, prev_teams)
            ratings[s] = pd.DataFrame({"team": teams, "rating": r["off"] + r["def"],
                                       "prior": np.where(had, prior["off"] + prior["def"], np.nan)})
        prev, prev_teams = M.fit_ratings(gs, gs["date"].max() + pd.Timedelta(days=1), teams, prior, p), teams
    t = team_rows(g, conf, ratings)
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(ROWS, index=False)
    return t


def main(from_cache: bool = False) -> dict:
    t = rows(from_cache)
    fit, check = t[t["season"].isin(FIT)], t[t["season"] == CHECK]
    res = {"seasons": {"seed": SEED_SEASON, "fit": FIT, "check": CHECK}, "boot": BOOT, "seed": SEED,
           "min_before": MIN_BEFORE, "min_after": MIN_AFTER, "min_teams": MIN_TEAMS,
           "fit": describe(fit), "check": describe(check),
           "by_season": {str(s): {k: v for k, v in describe(t[t["season"] == s]).items() if k in ("teams", "conferences", "measures", "leaders")}
                         for s in [*FIT, CHECK]},
           "points": points(t)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main(from_cache="--cached" in sys.argv)
    for k in ("fit", "check"):
        print(k, json.dumps({x: r[k][x] for x in r[k] if x != "bands"}, indent=1)[:2600])
        print(json.dumps(r[k]["bands"], indent=1))
