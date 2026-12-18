"""The conference title races in the backtest harness (CBB-CONF-RACE).

Fold (season t, the year it ends): the published spread is fit on the seasons before t, read as of the October 31
before t starts. On each Monday from January 1 to March 10 of season t, every conference with regular-season
conference games left gets each team's title chance from simulating them (cbb/tournament/race.py), with ratings from
season t's games before that Monday. The schedule of the games left is read; their results never are.

Rows: one per team, conference and Monday. `point` is the title chance; `coin` and `leader` are the baselines; y is the
team's final share of the title (1/k when k teams tie). `block` is the conference-season, which the interval resamples.
"""
from __future__ import annotations

import pandas as pd

from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.tournament import race as R

KEEP = ["entity_id", "point", "coin", "leader", "block", "season", "conf", "on", "month", "games_left"]


def _seasons(fold) -> list[int]:
    return [int(s) for s in fold.train_seasons]


def fit(loader, fold) -> dict:
    seasons = _seasons(fold)                         # the first only seeds the next one's prior
    f = M.walk(M.load_games(loader, seasons, fold.train_until), seasons[1:], M.PUBLISHED)
    return {"margin_sd": S.fixed_from(f)["margin_sd"], "fit_games": int(len(f))}


def _rows(loader, fold, as_of, sd) -> pd.DataFrame:
    t = int(fold.test_season)
    g = M.load_games(loader, [*_seasons(fold), t], as_of)
    return R.rows(g, R.conference_games(loader, t, as_of), t, sd)


def predict(fitted, loader, fold) -> pd.DataFrame:
    return _rows(loader, fold, fold.decision_date, fitted["margin_sd"])[KEEP]


def outcome(loader, fold) -> pd.DataFrame:
    t = int(fold.test_season)
    cg = R.conference_games(loader, t, fold.resolve_after)
    final = {c: R.final_shares(x) for c, x in cg.groupby("homeConference")}
    out = [{"entity_id": e, "y": final[c][int(k)]} for e in _ids(cg, t) for c, k in [(e.split("|")[1], e.split("|")[3])]]
    return pd.DataFrame(out)


def _ids(cg: pd.DataFrame, t: int) -> list[str]:
    out = []
    for on in pd.date_range(f"{t}-{R.FIRST}", f"{t}-{R.LAST}", freq="W-MON"):
        day = on.strftime("%Y-%m-%d")
        for c, x in cg.groupby("homeConference"):
            if (x["day"] >= on).any():
                out += [f"{t}|{c}|{day}|{k}" for k in sorted(set(x["homeTeamId"]) | set(x["awayTeamId"]))]
    return out


def secondary(df: pd.DataFrame) -> dict:
    """Reported with the run, never gated: the Brier score summed over a conference's teams per race, by month, and the
    chance the model gave the eventual champion."""
    d = df.assign(**{c: (df[c] - df["y"]) ** 2 for c in ["point", "coin", "leader"]})
    race = d.groupby(["block", "on", "month"])[["point", "coin", "leader"]].sum().reset_index()
    champ = df.assign(pc=df["point"] * df["y"]).groupby(["block", "on"])["pc"].sum()
    return {"races": int(len(race)), "brier_per_race": {c: float(race[c].mean()) for c in ["point", "coin", "leader"]},
            "by_month": {m: {"races": int(len(x)), **{c: float(x[c].mean()) for c in ["point", "coin", "leader"]}}
                         for m, x in race.groupby("month", sort=False)},
            "chance_given_champion": float(champ.mean())}
