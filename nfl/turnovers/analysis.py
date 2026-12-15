"""Turnover margin in the NFL (NFL-TURNOVERS): how much of a team's takeaways and giveaways so far carries over to the
rest of its season, what a turnover is worth, and what that says about a record built on them.

    python -m nfl.turnovers.analysis      # writes nfl/turnovers/output/results.json (aggregates only)

Counting. Regular-season passes and runs only (no kicks, punts or returns): a giveaway is an interception thrown or a
fumble lost by the offense, a takeaway the same seen from the defense. One row per team and game, with the game's
scoring margin from the schedule.

Carry-over. For a cut of k games, each team-season is split into its first k games and the rest. Rates are per game and
measured from that season's league average over the same games. The share kept is the slope of the rest on the start:
1 would mean a team keeps all of its gap from the league, 0 none.

The rule. One number per side says how fast a rate can be trusted: the gap kept after n games is n / (n + m), which is
what adding m games of league-average play to the team's own does. m is fitted to the kept shares at every cut on FIT.

The test. On CHECK, which nothing is fitted on, the rest of each team's season is predicted three ways: the rule, the
team's rate so far as it stands, and the league average. Mean absolute error per game, with intervals from resampling
team-seasons.

Points. A turnover's cost is the offense's average expected points added on turnover plays less its average on every
other pass and run. The results test: the rest of a season's scoring margin per game, regressed on the scoring margin
so far and the turnover margin so far. If turnovers carried over like the rest of a team's play the second coefficient
would be zero.

Seasons: FIT and CHECK are completed seasons; the current one is never read here (nfl/turnovers/export.py reads it
for the table of teams). Only aggregates are written: team-season totals and summaries.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sparvi.config import RAW, ROOT

OUT = ROOT / "nfl" / "turnovers" / "output" / "results.json"
FIT, CHECK = list(range(2016, 2023)), [2023, 2024, 2025]
CUTS = [4, 6, 8, 10, 12]
SHOW_CUT = 8                    # the cut the article's chart and worked numbers use
MIN_REST = 4                    # games after the cut for a team-season to count
SIDES = ("take", "give", "margin")
BOOT, SEED = 2000, 11
COLS = ["season", "week", "season_type", "game_id", "posteam", "defteam", "play_type", "interception", "fumble_lost", "epa"]


def plays(seasons: list[int], raw=RAW) -> pd.DataFrame:
    """Regular-season passes and runs of `seasons`, with each play's turnover flags."""
    p = pd.concat([pd.read_parquet(raw / "nfl" / f"pbp_{s}.parquet", columns=COLS) for s in seasons], ignore_index=True)
    p = p[(p["season_type"] == "REG") & p["play_type"].isin(["pass", "run"]) & p["posteam"].notna() & p["defteam"].notna()].copy()
    p["int"], p["fum"] = p["interception"].fillna(0).astype(int), p["fumble_lost"].fillna(0).astype(int)
    p["to"] = ((p["int"] + p["fum"]) > 0).astype(int)
    return p


def team_games(p: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """One row per team and game: giveaways and takeaways (and the interceptions among each), the scoring margin, and the
    game's number in the team's season."""
    key = ["season", "week", "game_id"]
    g = p.groupby([*key, "posteam"], as_index=False).agg(give=("to", "sum"), give_int=("int", "sum")).rename(columns={"posteam": "team"})
    t = p.groupby([*key, "defteam"], as_index=False).agg(take=("to", "sum"), take_int=("int", "sum")).rename(columns={"defteam": "team"})
    d = g.merge(t, on=[*key, "team"], how="outer").fillna(0)
    s = sched[sched["result"].notna()][["game_id", "home_team", "result"]]
    d = d.merge(s, on="game_id", how="inner")
    d["pts"] = np.where(d["team"] == d["home_team"], d["result"], -d["result"]).astype(float)
    d["margin"] = d["take"] - d["give"]
    d = d.sort_values(["season", "team", "week", "game_id"]).reset_index(drop=True)
    d["n"] = d.groupby(["season", "team"]).cumcount() + 1
    for c in ("give", "take", "give_int", "take_int", "margin"):
        d[c] = d[c].astype(float)
    return d.drop(columns=["home_team", "result"])


def split(tg: pd.DataFrame, cut: int) -> pd.DataFrame:
    """One row per team-season with at least MIN_REST games after `cut`: per-game rates over the first `cut` games
    (`*_a`) and over the rest (`*_b`), each less the season's league average over the same games (`*_da`, `*_db`)."""
    a = tg[tg["n"] <= cut].groupby(["season", "team"])[["take", "give", "margin", "pts"]].mean()
    b = tg[tg["n"] > cut].groupby(["season", "team"])[["take", "give", "margin", "pts"]].agg(["mean", "size"])
    rest = b.xs("mean", axis=1, level=1)
    x = a.add_suffix("_a").join(rest.add_suffix("_b"), how="inner")
    x["rest_games"] = b[("take", "size")]
    x = x[x["rest_games"] >= MIN_REST].reset_index()
    for c in ("take", "give", "margin"):
        for h in ("a", "b"):
            x[f"{c}_d{h}"] = x[f"{c}_{h}"] - x.groupby("season")[f"{c}_{h}"].transform("mean")
    return x


def slope(x: np.ndarray, y: np.ndarray) -> float:
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() else 0.0


def boot(x: pd.DataFrame, stat, n: int = BOOT, seed: int = SEED) -> list[float]:
    """A 90% interval for stat(rows) from resampling team-seasons."""
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), size=(n, len(x)))
    draws = [stat(x.iloc[i]) for i in ix]
    return [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))]


def kept(x: pd.DataFrame, side: str) -> dict:
    s = lambda d: slope(d[f"{side}_da"].to_numpy(), d[f"{side}_db"].to_numpy())  # noqa: E731
    return {"kept": round(s(x), 4), "ci90": [round(v, 4) for v in boot(x, s)],
            "r": round(float(np.corrcoef(x[f"{side}_da"], x[f"{side}_db"])[0, 1]), 4), "team_seasons": int(len(x))}


def fit_m(shares: dict[int, float]) -> float:
    """m in kept(n) = n / (n + m), by least squares over the cuts' kept shares (a grid: the curve is smooth)."""
    grid = np.arange(1.0, 400.0, 0.25)
    err = [sum((v - k / (k + m)) ** 2 for k, v in shares.items()) for m in grid]
    return float(grid[int(np.argmin(err))])


def predict_test(x: pd.DataFrame, cut: int, m: dict[str, float]) -> dict:
    """Mean absolute error per game predicting the rest of the season on `x`: the rule, the rate so far, the league's."""
    out = {"team_seasons": int(len(x))}
    for side in ("take", "give"):
        w = cut / (cut + m[side])
        actual = x[f"{side}_db"].to_numpy()
        err = {"rule": np.abs(actual - w * x[f"{side}_da"].to_numpy()), "so_far": np.abs(actual - x[f"{side}_da"].to_numpy()), "league": np.abs(actual)}
        d = pd.DataFrame(err)
        out[side] = {k: round(float(v.mean()), 4) for k, v in err.items()}
        out[side]["rule_vs_so_far"] = {"est": round(float((d["rule"] - d["so_far"]).mean()), 4),
                                       "ci90": [round(v, 4) for v in boot(d, lambda r: float((r["rule"] - r["so_far"]).mean()))]}
        out[side]["rule_vs_league"] = {"est": round(float((d["rule"] - d["league"]).mean()), 4),
                                       "ci90": [round(v, 4) for v in boot(d, lambda r: float((r["rule"] - r["league"]).mean()))]}
    return out


def results_test(x: pd.DataFrame) -> dict:
    """Rest-of-season scoring margin per game on the scoring margin so far and the turnover margin so far (per game)."""
    def coef(d: pd.DataFrame) -> np.ndarray:
        X = np.c_[np.ones(len(d)), d["pts_a"].to_numpy(), d["margin_da"].to_numpy()]
        return np.linalg.lstsq(X, d["pts_b"].to_numpy(), rcond=None)[0]
    b = coef(x)
    return {"team_seasons": int(len(x)), "points": round(float(b[1]), 4), "points_ci90": [round(v, 4) for v in boot(x, lambda d: float(coef(d)[1]))],
            "turnovers": round(float(b[2]), 4), "turnovers_ci90": [round(v, 4) for v in boot(x, lambda d: float(coef(d)[2]))]}


def value(p: pd.DataFrame) -> dict:
    """What a turnover costs the offense in expected points: the average on turnover plays less the average on the rest."""
    e = p[p["epa"].notna()]
    base = float(e.loc[e["to"] == 0, "epa"].mean())
    cost = lambda mask: round(base - float(e.loc[mask, "epa"].mean()), 3)  # noqa: E731
    return {"turnover": cost(e["to"] == 1), "interception": cost(e["int"] == 1), "fumble": cost((e["fum"] == 1) & (e["int"] == 0)),
            "plays": int(len(e)), "turnovers": int(e["to"].sum())}


def part(tg: pd.DataFrame, m: dict[str, float] | None = None) -> tuple[dict, dict]:
    """Every cut's kept shares on `tg`; with `m`, the prediction test too. Returns (summary, {cut: split rows})."""
    cuts, rows = [], {}
    for k in CUTS:
        x = split(tg, k)
        rows[k] = x
        c = {"cut": k, **{side: kept(x, side) for side in SIDES}, "results": results_test(x)}
        if m is not None:
            c["predict"] = predict_test(x, k, m)
        cuts.append(c)
    per = tg.groupby(["season", "team"])[["take", "give"]].mean()
    return {"games": int(len(tg) // 2), "team_seasons": int(len(per)), "take": round(float(tg["take"].mean()), 4), "give": round(float(tg["give"].mean()), 4),
            "margin_sd_full": round(float((per["take"] - per["give"]).std()), 4), "cuts": cuts}, rows


def next_season(tg: pd.DataFrame) -> dict:
    """A team's full-season turnover margin per game against its next season's."""
    s = tg.groupby(["season", "team"])["margin"].mean().reset_index()
    nxt = s.assign(season=s["season"] - 1).rename(columns={"margin": "next"})
    x = s.merge(nxt, on=["season", "team"])
    st = lambda d: float(np.corrcoef(d["margin"], d["next"])[0, 1])  # noqa: E731
    return {"pairs": int(len(x)), "r": round(st(x), 4), "ci90": [round(v, 4) for v in boot(x, st)]}


def main() -> dict:
    sched = pd.read_parquet(RAW / "nfl" / "schedules.parquet")
    p = plays([*FIT, *CHECK])
    tg = team_games(p, sched)
    fit_tg, check_tg = tg[tg["season"].isin(FIT)], tg[tg["season"].isin(CHECK)]
    fit, fit_rows = part(fit_tg)
    m = {side: fit_m({c["cut"]: c[side]["kept"] for c in fit["cuts"]}) for side in ("take", "give")}
    fit, _ = part(fit_tg, m)
    check, check_rows = part(check_tg, m)
    show = fit_rows[SHOW_CUT]
    points = [[int(r.season), r.team, round(float(r.take_a), 3), round(float(r.take_b), 3), round(float(r.give_a), 3), round(float(r.give_b), 3)]
              for r in pd.concat([show, check_rows[SHOW_CUT]]).sort_values(["season", "team"]).itertuples()]
    res = {"seasons": {"fit": FIT, "check": CHECK}, "cuts": CUTS, "show_cut": SHOW_CUT, "min_rest": MIN_REST, "boot": BOOT, "seed": SEED,
           "m": {k: round(v, 2) for k, v in m.items()}, "value": value(p[p["season"].isin(FIT)]),
           "next_season": next_season(tg), "fit": fit, "check": check,
           "points": {"fields": ["season", "team", "take_start", "take_rest", "give_start", "give_rest"], "rows": points}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("m", "value", "next_season")}))
    for name in ("fit", "check"):
        x = r[name]
        print(name, {k: v for k, v in x.items() if k != "cuts"})
        for c in x["cuts"]:
            print(" ", json.dumps(c))
