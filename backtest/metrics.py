"""Scoring for backtests (PLAN-backtest §3): point metrics and paired comparisons with a block bootstrap.

Blocks are whatever groups make the resamples honest: a player for season targets (his rows move
together), a week for game targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pearson(x, y) -> float:
    return float(pd.Series(np.asarray(x, float)).corr(pd.Series(np.asarray(y, float))))


def spearman(x, y) -> float:
    """Rank correlation: Pearson on the ranks, ties sharing their average rank. Ranks are taken within the rows given,
    so a bootstrap draw is re-ranked."""
    return float(pd.Series(np.asarray(x, float)).rank().corr(pd.Series(np.asarray(y, float)).rank()))


def mae(pred, y) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(pred, float))))


def rmse(pred, y) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(pred, float)) ** 2)))


def recall(credit, y) -> float:
    """Board recall: the mean hit credit (0-1, e.g. the chance of ranking in a board's top 10) over the positive rows."""
    c, y = np.asarray(credit, float), np.asarray(y, float)
    return float(c[y == 1].mean())


def brier(p, y) -> float:
    """Mean squared error of a probability against a 0/1 outcome (lower is better)."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def log_loss(p, y) -> float:
    """Mean negative log likelihood of a 0/1 outcome; probabilities are clipped to [1e-6, 1 - 1e-6]."""
    p, y = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration(p, y, bins: int = 10) -> list[dict]:
    """Reliability table (reported, not gating): equal-count bins of the prediction, mean predicted vs. observed."""
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    g = d.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return [{k: (int(v) if k == "n" else round(float(v), 4)) for k, v in r.items()} for r in g.to_dict("records")]


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error: the count-weighted mean |predicted - observed| over equal-count bins."""
    t = calibration(p, y, bins)
    n = sum(r["n"] for r in t)
    return float(sum(r["n"] * abs(r["predicted"] - r["observed"]) for r in t) / n)


FAVORITE_EDGES = (0.8, 0.9, 0.95, 1.0)


def favorite_calibration(p, y, edges=FAVORITE_EDGES) -> float:
    """How far a model's favorites are from how often they came true: rows the model gives more than edges[0], in the
    bins (edges[i], edges[i+1]], the row-weighted mean |mean predicted - mean observed| (lower is better). CBB-RACE-UNC
    (Matt, Dec 18 2026): a candidate whose reason is calibration is judged on it."""
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    d = d[d["p"] > edges[0]]
    if d.empty:
        return float("nan")
    b = pd.cut(d["p"], list(edges), include_lowest=False)
    g = d.groupby(b, observed=True).agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return float((g["n"] * (g["predicted"] - g["observed"]).abs()).sum() / g["n"].sum())


def ece_noise(p, q: float = 0.9, draws: int = 2000, seed: int = 7, bins: int = 10) -> dict:
    """The ECE that perfectly calibrated predictions would show on these same rows: outcomes drawn as Bernoulli(p),
    `draws` times. Returns the q-quantile (the calibration gate's bar) and the median."""
    p = np.asarray(p, float)
    rng = np.random.default_rng(seed)
    sims = np.array([ece(p, (rng.random(len(p)) < p).astype(float), bins) for _ in range(draws)])
    return {"q": q, "draws": draws, "bar": float(np.quantile(sims, q)), "median": float(np.median(sims))}


CORRELATIONS = ("pearson_r", "spearman_r")       # judged against zero in the leakage tests, like each other
METRICS = {"pearson_r": (pearson, True), "spearman_r": (spearman, True), "mae": (mae, False), "rmse": (rmse, False), "recall": (recall, True),
           "brier": (brier, False), "log_loss": (log_loss, False), "ece": (ece, False)}


def score(metric: str, pred, y) -> float:
    fn, _ = METRICS[metric]
    return fn(pred, y)


WITHIN_MIN_ROWS = 20


def score_in(df: pd.DataFrame, metric: str, pred: str, y: str, within: list[str] | None = None) -> float:
    """The metric on a frame. With `within` (a block's `within:` columns), the metric inside each cell those columns
    form, averaged with each cell's rows as its weight: it then rewards telling rows apart inside a cell and nothing
    for knowing which cell runs higher. A cell under WITHIN_MIN_ROWS rows, or with no spread, is left out."""
    if not within:
        return score(metric, df[pred], df[y])
    total, n = 0.0, 0
    for _, g in df.groupby(list(within), sort=False):
        if len(g) < WITHIN_MIN_ROWS:
            continue
        r = score(metric, g[pred], g[y])
        if np.isfinite(r):
            total, n = total + r * len(g), n + len(g)
    return total / n if n else float("nan")


def higher_is_better(metric: str) -> bool:
    return METRICS[metric][1]


def partial_r(x, y, z) -> float:
    """Correlation of x with y once z is taken out of both."""
    rxy, rxz, ryz = pearson(x, y), pearson(x, z), pearson(y, z)
    return float((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def partial_bootstrap(df: pd.DataFrame, a: str, given: str, y: str, block: str | None, n: int = 2000, seed: int = 7) -> dict:
    """partial_r(a, y | given) with a 90% interval from resampling blocks (rows if None)."""
    rng = np.random.default_rng(seed)
    groups = [df.index[df[block] == g].to_numpy() for g in df[block].unique()] if block else [np.array([i]) for i in df.index]
    draws = np.empty(n)
    for i in range(n):
        s = df.loc[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])]
        draws[i] = partial_r(s[a], s[y], s[given])
    return {"given": given, "est": partial_r(df[a], df[y], df[given]),
            "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))], "n": int(len(df)),
            "blocks": len(groups), "bootstrap": n, "seed": seed}


def paired_bootstrap(df: pd.DataFrame, metric: str, a: str, b: str, y: str, block: str | None,
                     n: int = 2000, seed: int = 7, within: list[str] | None = None) -> dict:
    """metric(a) - metric(b) on the same rows, with a 90% interval from resampling blocks (rows if None).
    Positive means `a` is better for metrics where higher is better; negative otherwise. `within`: see score_in."""
    rng = np.random.default_rng(seed)
    groups = [df.index[df[block] == g].to_numpy() for g in df[block].unique()] if block else [np.array([i]) for i in df.index]
    est = score_in(df, metric, a, y, within) - score_in(df, metric, b, y, within)
    draws = np.empty(n)
    for i in range(n):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        s = df.loc[idx]
        draws[i] = score_in(s, metric, a, y, within) - score_in(s, metric, b, y, within)
    return {"est": est, "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))], "n": int(len(df)),
            "blocks": len(groups), "bootstrap": n, "seed": seed}
