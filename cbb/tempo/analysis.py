"""Tempo and upsets in college basketball (CBB-TEMPO): does the spread of results around the forecast margin shrink with
the number of possessions, and how much does an underdog gain from a shorter game?

    python -m cbb.tempo.analysis      # writes cbb/tempo/output/results.json (aggregates only)

The forecasts. Every game of FIT and CHECK with the published team rating's walk-forward forecast that morning
(model.walk: the season's games before that date, last season's final ratings as the prior): the margin, and the
possessions expected from the two teams' tempos. The error is the result's margin less the forecast's.

The spread rule. The daily forecast's win probability (cbb/ratings/daily.py) puts one fixed spread around every game's
margin. The pace-aware alternative lets it grow with expected possessions N:

    sd(N) = s0 * (N / P0) ** b

fit by maximum likelihood of a normal error. Pure chance in a game of N possessions would give b = 0.5 (the square-root
rule); error in the ratings themselves grows with N, so it would push b toward 1. The test: each FIT season is scored with
the rule fit on the other FIT seasons, CHECK with the rule fit on all of FIT, by the win probability's log loss against
the fixed spread fit on the same seasons. Intervals resample game dates.

The underdog. The team the forecast has behind. Its gap is the forecast margin per 100 expected possessions (home court
included): how much worse it is per trip, whatever the pace. Within gap bands, games are split into thirds by expected
possessions (cut points from FIT), and the underdog's win rate in the slowest third is compared with the fastest. The rule
gives what a shorter game is worth at any gap; the bands check it against what happened.

Seasons: FIT is fit and described; CHECK is one later season the fit never reads, scored and described the same way.
Everything is read through the point-in-time loader. Only aggregates are written.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erf

from cbb.ratings import model as M
from cbb.ratings import scoring as S
from sparvi.config import RAW, ROOT

OUT = ROOT / "cbb" / "tempo" / "output" / "results.json"
ROWS = RAW / "cbb" / "research" / "tempo_walk.parquet"     # the walk-forward rows (private; never committed)
SEED_SEASON, FIT, CHECK = 2021, [2022, 2023, 2024, 2025], 2026
P0 = 68.0                       # the reference pace the rule's s0 is quoted at (about the league's average)
BOOT, SEED = 2000, 7
Z90 = 1.6448536269514722
QUINTILES = 5
GAP_BANDS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 100)]
CURVE_POSS = list(range(60, 77))                # the explorer's paces (possessions) for each band's curve
EXAMPLE_GAP, EXAMPLE_CUT = 10, 5                # the prose's worked example: an underdog by 10 per 100, five fewer trips


def rows(from_cache: bool = False) -> pd.DataFrame:
    if from_cache and ROWS.exists():
        return pd.read_parquet(ROWS)
    from backtest.asof import Loader
    loader, seasons = Loader(), [SEED_SEASON, *FIT, CHECK]
    g = M.load_games(loader, seasons, pd.Timestamp(f"{CHECK}-10-31"))
    f = M.walk(g, [*FIT, CHECK], M.PUBLISHED)
    f = f[["game_id", "season", "date", "neutral", "margin", "poss", "pred_margin", "pred_poss"]].sort_values(["date", "game_id"])
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(ROWS, index=False)
    return f.reset_index(drop=True)


def prepare(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    f["e"] = f["margin"] - f["pred_margin"]
    f["home_won"] = (f["margin"] > 0).astype(float)
    f["gap"] = 100 * f["pred_margin"].abs() / f["pred_poss"]
    f["dog_won"] = (np.sign(f["margin"]) == -np.sign(f["pred_margin"])).astype(float)
    return f


def fit_rule(d: pd.DataFrame, w: np.ndarray | None = None) -> tuple[float, float]:
    """(s0, b) by maximum likelihood of a normal error with sd s0 * (N / P0) ** b; `w` weights each row."""
    x, e = np.log(d["pred_poss"].to_numpy() / P0), d["e"].to_numpy()
    w = np.ones(len(e)) if w is None else w

    def nll(t):
        ls = t[0] + t[1] * x
        return float(np.sum(w * (ls + 0.5 * e ** 2 * np.exp(-2 * ls))))

    def grad(t):
        ls = t[0] + t[1] * x
        r = w * (1 - e ** 2 * np.exp(-2 * ls))
        return np.array([r.sum(), (r * x).sum()])

    t = minimize(nll, [math.log(float(np.sqrt(np.average(e ** 2, weights=w)))), 0.5], jac=grad, method="BFGS", options={"gtol": 1e-9}).x
    return float(math.exp(t[0])), float(t[1])


def rule_sd(n, s0: float, b: float):
    return s0 * (np.asarray(n, float) / P0) ** b


def p_win(margin, sd):
    return 0.5 * (1 + erf(np.asarray(margin, float) / (np.asarray(sd, float) * math.sqrt(2))))


def dog_p(gap, n, s0: float, b: float):
    """The underdog's chance under the rule: behind by `gap` per 100 possessions in a game of `n`."""
    return 1 - p_win(np.asarray(gap, float) * np.asarray(n, float) / 100, rule_sd(n, s0, b))


def by_date_boot(d: pd.DataFrame, stat, boot: int = BOOT, seed: int = SEED) -> list[float]:
    """A 90% interval for stat(d, w) from resampling game dates (`w`: each row's weight, the times its date was drawn)."""
    codes = pd.factorize(d["date"])[0]
    n = codes.max() + 1
    rng = np.random.default_rng(seed)
    draws = [stat(d, np.bincount(rng.integers(0, n, n), minlength=n)[codes].astype(float)) for _ in range(boot)]
    return [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))]


def wilson(k: float, n: int) -> list[float]:
    p = k / n
    c = (p + Z90 ** 2 / (2 * n)) / (1 + Z90 ** 2 / n)
    h = Z90 * math.sqrt(p * (1 - p) / n + Z90 ** 2 / (4 * n * n)) / (1 + Z90 ** 2 / n)
    return [c - h, c + h]


def _sd(d, w):
    return float(np.sqrt(np.average(d["e"].to_numpy() ** 2, weights=w) - np.average(d["e"].to_numpy(), weights=w) ** 2))


def spread_by_pace(d: pd.DataFrame, cuts: np.ndarray, s0: float, b: float, sd_fixed: float) -> list[dict]:
    """The error's spread in each fifth of expected possessions (cut points from FIT), with the rule's and the fixed spread."""
    q = np.digitize(d["pred_poss"], cuts)
    out = []
    for i in range(QUINTILES):
        x = d[q == i]
        n = float(x["pred_poss"].mean())
        out.append({"band": i + 1, "games": int(len(x)), "poss": round(n, 2), "poss_actual": round(float(x["poss"].mean()), 2),
                    "sd": round(_sd(x, np.ones(len(x))), 3), "ci90": [round(v, 3) for v in by_date_boot(x, _sd)],
                    "rule": round(float(rule_sd(n, s0, b)), 3), "fixed": round(sd_fixed, 3)})
    return out


def scored(d: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Rows of `d` with both win probabilities, each fit on `train` (never on `d`)."""
    s0, b = fit_rule(train)
    sd = float(train["e"].std())
    return d.assign(p_fixed=p_win(d["pred_margin"], sd), p_pace=p_win(d["pred_margin"], rule_sd(d["pred_poss"], s0, b)),
                    dog_rule=dog_p(d["gap"], d["pred_poss"], s0, b))


def out_of_sample(f: pd.DataFrame) -> pd.DataFrame:
    fit = f[f["season"].isin(FIT)]
    parts = [scored(f[f["season"] == s], fit[fit["season"] != s]) for s in FIT]
    parts.append(scored(f[f["season"] == CHECK], fit))
    return pd.concat(parts, ignore_index=True)


def log_loss_test(d: pd.DataFrame) -> dict:
    y = d["home_won"].to_numpy()
    ll = lambda p: -(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))  # noqa: E731
    diff = S.by_date_diff(d, ll(d["p_pace"].to_numpy()), ll(d["p_fixed"].to_numpy()))
    return {"games": int(len(d)), "fixed": round(S.log_loss(d["p_fixed"].to_numpy(), y), 5), "pace": round(S.log_loss(d["p_pace"].to_numpy(), y), 5),
            "gain": round(-diff["est"], 6), "gain_ci90": [round(-diff["ci90"][1], 6), round(-diff["ci90"][0], 6)],
            "max_change": round(float((d["p_pace"] - d["p_fixed"]).abs().max()), 4),
            "p95_change": round(float((d["p_pace"] - d["p_fixed"]).abs().quantile(0.95)), 4)}


def pooled(x: pd.DataFrame, w: np.ndarray, col: str, thirds: np.ndarray) -> float:
    """Slowest third less fastest third of the mean of `col` within each gap band, pooled over bands (each weighted by its
    games in the two thirds); `w` weights each row."""
    tt = np.digitize(x["pred_poss"], thirds)
    v = x[col].to_numpy()
    tot, wsum = 0.0, 0.0
    for lo, hi in GAP_BANDS:
        g = ((x["gap"] > lo) & (x["gap"] <= hi)).to_numpy()
        s, fst = g & (tt == 0), g & (tt == 2)
        ws, wf = w[s].sum(), w[fst].sum()
        if ws == 0 or wf == 0:
            continue
        tot += (ws + wf) * (np.average(v[s], weights=w[s]) - np.average(v[fst], weights=w[fst]))
        wsum += ws + wf
    return tot / wsum


def underdogs(d: pd.DataFrame, thirds: np.ndarray) -> dict:
    """The underdog's win rate in the slowest and fastest third of expected possessions, within each gap band, beside
    the rule's (out-of-sample) chance for the same games; and the difference slow less fast pooled over bands (each band
    weighted by its games), observed and under the rule."""
    t = np.digitize(d["pred_poss"], thirds)
    bands = []
    for lo, hi in GAP_BANDS:
        g = (d["gap"] > lo) & (d["gap"] <= hi)
        row = {"from": lo, "to": hi}
        for name, k in (("slow", 0), ("mid", 1), ("fast", 2)):
            x = d[g & (t == k)]
            row[name] = {"games": int(len(x)), "rate": round(float(x["dog_won"].mean()), 4),
                         "ci90": [round(v, 4) for v in wilson(float(x["dog_won"].sum()), len(x))],
                         "rule": round(float(x["dog_rule"].mean()), 4), "poss": round(float(x["pred_poss"].mean()), 2),
                         "gap": round(float(x["gap"].mean()), 2)}
        bands.append(row)

    one = np.ones(len(d))
    return {"bands": bands, "slow_minus_fast": round(pooled(d, one, "dog_won", thirds), 4),
            "slow_minus_fast_ci90": [round(v, 4) for v in by_date_boot(d, lambda x, w: pooled(x, w, "dog_won", thirds))],
            "rule_slow_minus_fast": round(pooled(d, one, "dog_rule", thirds), 4),
            "slow_poss": round(float(d.loc[t == 0, "pred_poss"].mean()), 2), "fast_poss": round(float(d.loc[t == 2, "pred_poss"].mean()), 2)}


def calibration_by_pace(d: pd.DataFrame, thirds: np.ndarray) -> list[dict]:
    """The underdog's predicted chance under each spread against how often it won, by third of expected possessions."""
    t = np.digitize(d["pred_poss"], thirds)
    out = []
    for name, k in (("slow", 0), ("mid", 1), ("fast", 2)):
        x = d[t == k]
        fav_home = x["pred_margin"] > 0
        dog_fixed = np.where(fav_home, 1 - x["p_fixed"], x["p_fixed"])
        dog_pace = np.where(fav_home, 1 - x["p_pace"], x["p_pace"])
        out.append({"third": name, "games": int(len(x)), "won": round(float(x["dog_won"].mean()), 4),
                    "ci90": [round(v, 4) for v in wilson(float(x["dog_won"].sum()), len(x))],
                    "fixed": round(float(dog_fixed.mean()), 4), "pace": round(float(dog_pace.mean()), 4)})
    return out


def trade(s0: float, b: float, gap: float, n: float = P0, cut: float = EXAMPLE_CUT) -> dict:
    """What `cut` fewer possessions are worth to an underdog behind by `gap` per 100 at pace `n`, under the rule, and the
    improvement in efficiency (points per 100) that would gain the same."""
    p0, p1 = float(dog_p(gap, n, s0, b)), float(dog_p(gap, n - cut, s0, b))
    lo, hi = 0.0, gap
    for _ in range(60):                     # the smaller gap at pace n with the same chance as p1
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if float(dog_p(mid, n, s0, b)) > p1 else (lo, mid)
    return {"gap": gap, "poss": n, "cut": cut, "p": round(p0, 4), "p_short": round(p1, 4), "gain": round(p1 - p0, 4),
            "same_as_points": round(gap - (lo + hi) / 2, 3), "poss_per_point": round(n / ((1 - b) * gap), 2)}


def same_as_points(s0: float, b: float, gain: float, gap: float = EXAMPLE_GAP, n: float = P0) -> float:
    """The improvement in efficiency (points per 100 possessions) that raises an underdog behind by `gap` at pace `n` by
    `gain` in win chance, under the rule."""
    target, lo, hi = float(dog_p(gap, n, s0, b)) + gain, -gap, 2 * gap
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if float(dog_p(mid, n, s0, b)) > target else (lo, mid)
    return round(gap - (lo + hi) / 2, 3)


def excess(d: pd.DataFrame, thirds: np.ndarray) -> dict:
    """Slow less fast in the underdog's results beyond what the rule expects for the same games."""
    x = d.assign(beyond=d["dog_won"] - d["dog_rule"])
    return {"est": round(pooled(x, np.ones(len(x)), "beyond", thirds), 4),
            "ci90": [round(v, 4) for v in by_date_boot(x, lambda y, w: pooled(y, w, "beyond", thirds))]}


def curves(d: pd.DataFrame, s0: float, b: float, sd_fixed: float) -> list[dict]:
    """For each gap band, the underdog's chance across CURVE_POSS at the band's average gap: the rule and the fixed spread."""
    out = []
    for lo, hi in GAP_BANDS:
        g = float(d.loc[(d["gap"] > lo) & (d["gap"] <= hi), "gap"].mean())
        out.append({"from": lo, "to": hi, "gap": round(g, 2),
                    "rule": [round(float(dog_p(g, n, s0, b)), 4) for n in CURVE_POSS],
                    "fixed": [round(float(1 - p_win(g * n / 100, sd_fixed)), 4) for n in CURVE_POSS]})
    return out


def summary(d: pd.DataFrame, cuts, thirds, s0, b, sd_fixed) -> dict:
    return {"games": int(len(d)), "sd": round(float(d["e"].std()), 3),
            "spread": spread_by_pace(d, cuts, s0, b, sd_fixed),
            "underdogs": underdogs(d, thirds), "beyond_rule": excess(d, thirds), "calibration": calibration_by_pace(d, thirds), "log_loss": log_loss_test(d)}


def main(from_cache: bool = False) -> dict:
    f = prepare(rows(from_cache))
    oos = out_of_sample(f)
    fit = oos[oos["season"].isin(FIT)]
    check = oos[oos["season"] == CHECK]
    s0, b = fit_rule(f[f["season"].isin(FIT)])
    sd_fixed = float(f.loc[f["season"].isin(FIT), "e"].std())
    fit_raw = f[f["season"].isin(FIT)]
    b_ci = by_date_boot(fit_raw, lambda x, w: fit_rule(x, w)[1])
    cuts = np.quantile(fit_raw["pred_poss"], np.linspace(0, 1, QUINTILES + 1)[1:-1])
    thirds = np.quantile(fit_raw["pred_poss"], [1 / 3, 2 / 3])
    res = {
        "seasons": {"seed": SEED_SEASON, "fit": FIT, "check": CHECK},
        "p0": P0, "boot": BOOT, "seed": SEED,
        "rule": {"s0": round(s0, 4), "b": round(b, 4), "b_ci90": [round(v, 4) for v in b_ci], "sd_fixed": round(sd_fixed, 4),
                 "by_season": {int(s): dict(zip(("s0", "b"), (round(v, 4) for v in fit_rule(f[f["season"] == s])), strict=True))
                               for s in [*FIT, CHECK]}},
        "pace": {"p05": round(float(fit_raw["pred_poss"].quantile(0.05)), 2), "p95": round(float(fit_raw["pred_poss"].quantile(0.95)), 2),
                 "mean": round(float(fit_raw["pred_poss"].mean()), 2), "actual_sd": round(float((fit_raw["poss"] - fit_raw["pred_poss"]).std()), 2),
                 "quintile_cuts": [round(float(c), 2) for c in cuts], "third_cuts": [round(float(c), 2) for c in thirds]},
        "fit": summary(fit, cuts, thirds, s0, b, sd_fixed),
        "check": summary(check, cuts, thirds, s0, b, sd_fixed),
        "trade": {str(g): trade(s0, b, g) for g in (5, EXAMPLE_GAP, 15)},
        "curve_poss": CURVE_POSS,
        "curves": curves(fit_raw, s0, b, sd_fixed),
    }
    for part in ("fit", "check"):
        u = res[part]["underdogs"]
        res[part]["same_as_points"] = {"est": same_as_points(s0, b, u["slow_minus_fast"]),
                                       "ci90": [same_as_points(s0, b, v) for v in u["slow_minus_fast_ci90"]]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main(from_cache="--from-rows" in sys.argv)
    print(json.dumps({k: r[k] for k in ("rule", "pace", "trade")}, indent=1))
    for part in ("fit", "check"):
        print(part, json.dumps({k: r[part][k] for k in ("sd", "log_loss", "beyond_rule", "same_as_points")}, indent=1))
        print(json.dumps(r[part]["spread"]), json.dumps({k: v for k, v in r[part]["underdogs"].items() if k != "bands"}))
