"""Three-point luck in college basketball (CBB-3PT): how much of a team's three-point shooting so far, its own and its
opponents', carries into the rest of its season, and what the part that doesn't is worth in points.

    python -m cbb.three_point_luck.analysis      # writes cbb/three_point_luck/output/results.json (aggregates only)

The estimate. A team has made `m` of `a` threes so far and the league as a whole is making them at rate `p0`. Its
expected rate from here is

    (m + K * p0) / (a + K)

so it keeps a / (a + K) of its gap from the league. K is in attempts: the number at which half the gap is kept. One K
for a team's own shooting and one for its opponents', each the value that best predicts the rest of the season (least
squares on the rest-of-season rate, weighted by its attempts) from several points in the season (CUTS, in games played).

Seasons. K is fit on FIT seasons only. CHECK is one later season the fit never reads: the same K are scored on it, and
every claim the article makes is computed there as well as on the fit seasons.

Points. The threes a team has made above its expected rate, less the same for its opponents, times three, per game:
the part of its scoring margin that the estimate does not expect to continue ("fade"). The margin test regresses the
published ratings' walk-forward error in each later game on the two teams' difference in fade that morning.

Everything is read through the point-in-time loader. Only aggregates are written.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from cbb.ratings import model as M
from sparvi.config import ROOT

OUT = ROOT / "cbb" / "three_point_luck" / "output" / "results.json"
FIT, CHECK = [2022, 2023, 2024, 2025], 2026
SEED_SEASON = 2021                     # seeds the 2022 ratings' prior; never analysed
CUTS = [4, 6, 8, 10, 12, 15, 20]       # games played at which the season is split into "so far" and "the rest"
SHOW_CUT = 8                           # the split drawn on the page (about the second week of December)
MIN_REST = 100                         # attempts after a split for a team-season to count at that split
MARGIN_MIN_GAMES = 4                   # games both teams must have played for a game to enter the margin test
BOOT, SEED = 2000, 7
K_BOUNDS = (20.0, 20000.0)
BANDS = [(4, 9), (10, 19), (20, 99)]   # the margin test by the games the less-played team had played
COLS = {"m": "teamStats_threePointFieldGoals_made", "a": "teamStats_threePointFieldGoals_attempted",
        "om": "opponentStats_threePointFieldGoals_made", "oa": "opponentStats_threePointFieldGoals_attempted"}
SIDES = {"own": ("m", "a"), "opp": ("om", "oa")}


def shots(loader, games: pd.DataFrame, seasons: list[int], as_of) -> pd.DataFrame:
    """One row per team per counted game (the games the ratings count: `games` from model.load_games), in date order:
    threes made and attempted by the team and by its opponent, and `k`, the team's games before this one."""
    b = pd.concat([loader.load(f"cbb_team_games_{s}", as_of, columns=["gameId", "teamId", *COLS.values()]) for s in seasons])
    b = b.drop_duplicates(["gameId", "teamId"]).rename(columns={"gameId": "game_id", "teamId": "team", **{v: k for k, v in COLS.items()}})
    g = games[["game_id", "season", "date"]]
    t = b.merge(g, on="game_id", how="inner").dropna(subset=list(COLS))
    t[list(COLS)] = t[list(COLS)].astype(float)
    t = t.sort_values(["season", "team", "date", "game_id"]).reset_index(drop=True)
    t["k"] = t.groupby(["season", "team"]).cumcount()
    return t


def splits(t: pd.DataFrame, cuts: list[int] = CUTS) -> pd.DataFrame:
    """One row per team-season per cut: makes and attempts in its first `cut` games (1) and in the rest (2), for the team
    and its opponents, with the league's rate over every team's first `cut` games that season (`p0`)."""
    rows = []
    for cut in cuts:
        early = t[t["k"] < cut].groupby(["season", "team"])[list(COLS)].sum().add_suffix("1")
        late = t[t["k"] >= cut].groupby(["season", "team"])[list(COLS)].sum().add_suffix("2")
        n = t.groupby(["season", "team"])["k"].max() + 1
        d = early.join(late, how="inner").join(n.rename("games")).reset_index()
        d = d[(d["games"] > cut) & (d["a2"] >= MIN_REST) & (d["oa2"] >= MIN_REST)].assign(cut=cut)
        league = d.groupby("season")[["m1", "a1"]].sum()
        d["p0"] = d["season"].map(league["m1"] / league["a1"])
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def expected(m, a, p0, k: float):
    """The rate expected from here for a team that has made `m` of `a` in a league making `p0`."""
    return (np.asarray(m, float) + k * np.asarray(p0, float)) / (np.asarray(a, float) + k)


def _sse(s: pd.DataFrame, side: str, k: float, w=None) -> float:
    m, a = SIDES[side]
    p = expected(s[f"{m}1"], s[f"{a}1"], s["p0"], k)
    e = (s[f"{a}2"] * (s[f"{m}2"] / s[f"{a}2"] - p) ** 2).to_numpy()
    return float(e.sum() if w is None else (w * e).sum())


def fit_k(s: pd.DataFrame, side: str, w=None) -> float:
    """The K (attempts) that best predicts the rest-of-season rate on the rows of `s` (`w`: a weight per row)."""
    r = minimize_scalar(lambda lk: _sse(s, side, float(np.exp(lk)), w), bounds=tuple(np.log(K_BOUNDS)), method="bounded",
                        options={"xatol": 1e-6})
    return float(np.exp(r.x))


def boot_k(s: pd.DataFrame, side: str, boot: int = BOOT, seed: int = SEED) -> list[float]:
    """A 90% interval for K from resampling team-seasons (every cut of a team-season moves together): each draw
    weights a row by the number of times its team-season was drawn."""
    group = s.groupby(["season", "team"], sort=True).ngroup().to_numpy()
    n = int(group.max()) + 1
    rng = np.random.default_rng(seed)
    draws = [fit_k(s, side, np.bincount(rng.integers(0, n, n), minlength=n)[group].astype(float)) for _ in range(boot)]
    return [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))]


def score(s: pd.DataFrame, side: str, k: float) -> dict:
    """How well three guesses predict the rest-of-season rate on `s` (root mean squared error in percentage points,
    weighted by attempts): the estimate, the rate so far taken at face value, and the league rate for everyone."""
    m, a = SIDES[side]
    y, w = s[f"{m}2"] / s[f"{a}2"], s[f"{a}2"]
    rmse = lambda p: float(100 * np.sqrt((w * (y - p) ** 2).sum() / w.sum()))  # noqa: E731
    return {"estimate": rmse(expected(s[f"{m}1"], s[f"{a}1"], s["p0"], k)), "so_far": rmse(s[f"{m}1"] / s[f"{a}1"]), "league": rmse(s["p0"])}


Z80 = 1.2815515655446004


def rate_sd(m, a, p0, k: float):
    """The spread of a team's underlying rate around the expected one (a beta distribution with K attempts of prior)."""
    p = expected(m, a, p0, k)
    return np.sqrt(p * (1 - p) / (np.asarray(a, float) + k + 1))


def coverage(s: pd.DataFrame, side: str, k: float) -> dict:
    """Share of rest-of-season rates inside the 80% range the estimate implies for them: the spread of the underlying
    rate plus the chance in the rest of the season's attempts."""
    m, a = SIDES[side]
    p = expected(s[f"{m}1"], s[f"{a}1"], s["p0"], k)
    sd = np.sqrt(rate_sd(s[f"{m}1"], s[f"{a}1"], s["p0"], k) ** 2 + p * (1 - p) / s[f"{a}2"])
    z = (s[f"{m}2"] / s[f"{a}2"] - p) / sd
    return {"inside80": float((z.abs() <= Z80).mean()), "rows": int(len(s))}


def kept_by_cut(s: pd.DataFrame, side: str, k: float) -> list[dict]:
    """Per cut: the share of the gap from the league that was kept (slope of the rest-of-season gap on the gap so far,
    weighted by rest-of-season attempts), beside what the estimate says for the mean attempts at that cut."""
    m, a = SIDES[side]
    out = []
    for cut, d in s.groupby("cut"):
        x, y, w = d[f"{m}1"] / d[f"{a}1"] - d["p0"], d[f"{m}2"] / d[f"{a}2"] - d["p0"], d[f"{a}2"]
        att = float(d[f"{a}1"].mean())
        out.append({"cut": int(cut), "team_seasons": int(len(d)), "attempts": round(att, 1),
                    "kept": float((w * x * y).sum() / (w * x * x).sum()), "kept_estimate": att / (att + k)})
    return out


def fade(t: pd.DataFrame, p0: pd.Series, k_own: float, k_opp: float) -> pd.DataFrame:
    """Per team-game row of `t`, from its earlier games that season only: season-to-date makes and attempts (for and
    against), and `fade`: points per game of its margin that came from threes above the expected rate, for less against.
    `p0` is the league rate each row may use (aligned to `t`)."""
    g = t.groupby(["season", "team"])
    cum = {c: (g[c].cumsum() - t[c]) for c in COLS}
    own = cum["m"] - cum["a"] * expected(cum["m"], cum["a"], p0, k_own)
    opp = cum["om"] - cum["oa"] * expected(cum["om"], cum["oa"], p0, k_opp)
    k = t["k"].where(t["k"] > 0)
    return t.assign(m_td=cum["m"], a_td=cum["a"], om_td=cum["om"], oa_td=cum["oa"],
                    fade_own=(3 * own / k).fillna(0.0), fade_opp=(-3 * opp / k).fillna(0.0)).assign(fade=lambda d: d["fade_own"] + d["fade_opp"])


def league_before(t: pd.DataFrame) -> pd.Series:
    """For each row, the league's three-point rate over that season's games on earlier dates (the first day takes the
    whole first day)."""
    day = t.groupby(["season", "date"])[["m", "a"]].sum().sort_index()
    c = day.groupby(level="season").cumsum() - day
    rate = (c["m"] / c["a"]).groupby(level="season").bfill()
    first = (day["m"] / day["a"])
    rate = rate.fillna(first)
    return pd.Series(pd.MultiIndex.from_frame(t[["season", "date"]]).map(rate).to_numpy(float), index=t.index)


def slope_by_date(d: pd.DataFrame, x: str, y: str, boot: int = BOOT, seed: int = SEED) -> dict:
    """Least-squares slope of `y` on `x` (with an intercept), and a 90% interval from resampling game dates."""
    sums = pd.DataFrame({"date": d["date"].to_numpy(), "n": 1.0, "x": d[x].to_numpy(float), "y": d[y].to_numpy(float)})
    sums["xx"], sums["xy"] = sums["x"] ** 2, sums["x"] * sums["y"]
    s = sums.groupby("date")[["n", "x", "y", "xx", "xy"]].sum().to_numpy()

    def b(v):
        n, sx, sy, sxx, sxy = v
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)
    ix = np.random.default_rng(seed).integers(0, len(s), size=(boot, len(s)))
    draws = [b(s[i].sum(axis=0)) for i in ix]
    return {"est": float(b(s.sum(axis=0))), "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))],
            "games": int(len(d)), "dates": int(len(s))}


def margin_rows(f: pd.DataFrame, td: pd.DataFrame, min_games: int = MARGIN_MIN_GAMES) -> pd.DataFrame:
    """Each forecast game with the two teams' difference in fade that morning (home less away) and the ratings' error
    (actual margin less the ratings' forecast). Games where either team had played fewer than `min_games` are left out."""
    side = td.set_index(["game_id", "team"])[["fade", "k"]]
    h = side.reindex(pd.MultiIndex.from_frame(f[["game_id", "home"]])).to_numpy()
    a = side.reindex(pd.MultiIndex.from_frame(f[["game_id", "away"]])).to_numpy()
    out = f.assign(fade_diff=h[:, 0] - a[:, 0], kmin=np.minimum(h[:, 1], a[:, 1]), err=f["margin"] - f["pred_margin"])
    return out[out["kmin"] >= min_games].dropna(subset=["fade_diff"])


def extremes(d: pd.DataFrame, share: float = 0.1) -> dict:
    """Games whose fade difference is in the top `share` by size: how far the favoured-by-shooting side's margin came
    in under the ratings' forecast, on average."""
    cut = d["fade_diff"].abs().quantile(1 - share)
    x = d[d["fade_diff"].abs() >= cut]
    signed = np.sign(x["fade_diff"]) * x["err"]
    by_date = pd.DataFrame({"date": x["date"].to_numpy(), "v": signed.to_numpy()}).groupby("date")["v"].agg(["sum", "size"])
    s, n = by_date["sum"].to_numpy(), by_date["size"].to_numpy()
    ix = np.random.default_rng(SEED).integers(0, len(s), size=(BOOT, len(s)))
    draws = s[ix].sum(axis=1) / n[ix].sum(axis=1)
    return {"games": int(len(x)), "min_gap": float(cut), "mean_gap": float(x["fade_diff"].abs().mean()), "mean_error": float(signed.mean()),
            "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))]}


def points(s: pd.DataFrame, cut: int = SHOW_CUT) -> list[list]:
    """The scatter on the page: per team-season at `cut`, the gap from the league so far and over the rest of the
    season, in percentage points, for the team's own shooting and its opponents' ([season, own so far, own rest,
    opponents so far, opponents rest]). Team-season aggregates without names."""
    d = s[s["cut"] == cut]
    r = lambda v: [round(float(x), 1) for x in 100 * v]  # noqa: E731
    return [list(x) for x in zip(d["season"].astype(int).tolist(), r(d["m1"] / d["a1"] - d["p0"]), r(d["m2"] / d["a2"] - d["p0"]),
                                 r(d["om1"] / d["oa1"] - d["p0"]), r(d["om2"] / d["oa2"] - d["p0"]), strict=True)]


def now(loader, played: pd.DataFrame, season: int, as_of, k_own: float, k_opp: float) -> tuple[pd.DataFrame, float]:
    """(one row per team, the league's rate so far) from `played`, the counted games of `season` so far: threes made
    and attempted for and against, the rate expected from here on each side with the 80% range of the underlying rate,
    and the points per game of margin not expected to continue (`fade` = `fade_own` + `fade_opp`)."""
    t = shots(loader, played, [season], as_of)
    d = t.groupby("team")[list(COLS)].sum().join(t.groupby("team").size().rename("games")).reset_index()
    p0 = float(d["m"].sum() / d["a"].sum())
    for side, (m, a), k in (("own", SIDES["own"], k_own), ("opp", SIDES["opp"], k_opp)):
        e, sd = expected(d[m], d[a], p0, k), rate_sd(d[m], d[a], p0, k)
        d[f"{side}_pct"], d[f"{side}_exp"], d[f"{side}_lo"], d[f"{side}_hi"] = d[m] / d[a], e, e - Z80 * sd, e + Z80 * sd
        d[f"fade_{side}"] = (1 if side == "own" else -1) * 3 * (d[m] - d[a] * e) / d["games"]
    d["fade"] = d["fade_own"] + d["fade_opp"]
    return d, p0


def main() -> None:
    from backtest.asof import Loader
    loader, seasons = Loader(), [SEED_SEASON, *FIT, CHECK]
    as_of = pd.Timestamp(f"{CHECK}-10-31")
    games = M.load_games(loader, seasons, as_of)
    t = shots(loader, games[games["season"] != SEED_SEASON], seasons[1:], as_of)
    s = splits(t)
    fit, check = s[s["season"].isin(FIT)], s[s["season"] == CHECK]
    K = {side: fit_k(fit, side) for side in SIDES}
    res = {"seasons": {"fit": FIT, "check": CHECK}, "cuts": CUTS, "show_cut": SHOW_CUT, "min_rest_attempts": MIN_REST,
           "bootstrap": {"samples": BOOT, "seed": SEED}, "margin_min_games": MARGIN_MIN_GAMES,
           "team_games": {str(k): int(v) for k, v in t.groupby("season").size().items()},
           "team_seasons": {"fit": int(fit.groupby(["season", "team"]).ngroups), "check": int(check.groupby(["season", "team"]).ngroups)},
           "league_rate": {str(k): round(float(v), 4) for k, v in (t.groupby("season")["m"].sum() / t.groupby("season")["a"].sum()).items()},
           "attempts_per_game": round(float(t["a"].mean()), 2), "sides": {}}
    for side in SIDES:
        res["sides"][side] = {"k": K[side], "k_ci90": boot_k(fit, side), "k_check_season": fit_k(check, side),
                              "rmse_fit": score(fit, side, K[side]), "rmse_check": score(check, side, K[side]),
                              "coverage_fit": coverage(fit, side, K[side]), "coverage_check": coverage(check, side, K[side]),
                              "kept_by_cut_fit": kept_by_cut(fit, side, K[side]), "kept_by_cut_check": kept_by_cut(check, side, K[side])}
    # The margin test: the published ratings' walk-forward forecasts, and each team's fade that morning.
    f = M.walk(games, [*FIT, CHECK], M.PUBLISHED)
    td = fade(t, league_before(t), K["own"], K["opp"])
    mr = margin_rows(f, td)
    res["margin"] = {}
    for name, d in (("fit", mr[mr["season"].isin(FIT)]), ("check", mr[mr["season"] == CHECK])):
        res["margin"][name] = {"slope": slope_by_date(d, "fade_diff", "err"), "top_tenth": extremes(d),
                               "fade_sd": float(td.loc[td["season"].isin(d["season"].unique()) & (td["k"] >= MARGIN_MIN_GAMES), "fade"].std()),
                               "by_games_played": [{"from": lo, "to": hi, **slope_by_date(d[d["kmin"].between(lo, hi)], "fade_diff", "err")}
                                                   for lo, hi in BANDS]}
    # Fade for one team at a time: its spread across teams at the shown cut (what "a lot" means), fit seasons.
    at = td[(td["k"] == SHOW_CUT) & td["season"].isin(FIT)]
    res["fade_at_show_cut"] = {"teams": int(len(at)), "sd": float(at["fade"].std()), "p90_abs": float(at["fade"].abs().quantile(0.9)),
                               "max_abs": float(at["fade"].abs().max())}
    res["points"] = {"cut": SHOW_CUT, "fields": ["season", "own_so_far", "own_rest", "opp_so_far", "opp_rest"], "rows": points(s)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for side in SIDES:
        x = res["sides"][side]
        print(side, f"K {x['k']:.0f} ({x['k_ci90'][0]:.0f} to {x['k_ci90'][1]:.0f}); check-season K {x['k_check_season']:.0f}; rmse check {x['rmse_check']}")
    print("margin", json.dumps(res["margin"], indent=1))


if __name__ == "__main__":
    main()
