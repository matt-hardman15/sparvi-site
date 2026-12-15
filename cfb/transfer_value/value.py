"""What a transfer returns for what his position and ranking cost (TV-2): quarterbacks, running backs, receivers and tight
ends who joined an FBS program, classes 2021 to 2025, in their first season there.

    python -m cfb.transfer_value.value [--rows FILE]      # writes cfb/transfer_value/output/value.json

No one's pay is known, and nothing here says what a player was paid. Price is the range a published survey of general
managers and agents gave for a starter at the position (prices/survey_bands.csv). Ranking is a player's portal rating
among the transfers at his position in his class.

Return is value over replacement: opponent-adjusted expected points above what a backup at his position and level
produces, over the season (cfb/fit/labels.py). A player who did not play returned zero.

  tiers      return by position and ranking: the first ten, 11 to 25, 26 to 50, and everyone else
  positions  return of the 25 best-ranked at each position who joined a power-conference program, against the survey's price
  class      the 2025 class by name: what he returned against the average for his position and ranking in 2021 to 2024
  signals    ranking against last season's play as a guide to return, fitted on 2021 to 2024, checked on 2025
  second     second seasons, and players who had transferred before

Aggregates only, plus season-level facts about the 2025 class's named players. Intervals are 90%, resampling players.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cfb.transfer_value.value_rows import ROWS
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "transfer_value" / "output" / "value.json"
PRICES = ROOT / "cfb" / "transfer_value" / "prices" / "survey_bands.csv"
GROUPS = ["QB", "RB", "WR", "TE"]
TIERS = [("top10", 1, 10), ("11to25", 11, 25), ("26to50", 26, 50), ("rest", 51, 10 ** 6)]
TOP = 25
PAST, NAMED = [2021, 2022, 2023, 2024], 2025
NAMES = {"Quarterback": "QB", "Running back": "RB", "Wide receiver": "WR", "Tight end": "TE"}
BOOT, SEED = 2000, 11


def rank_tiers(d: pd.DataFrame) -> pd.DataFrame:
    """Rank by portal rating within position and class. An unrated player has no rank and falls in the last group."""
    d = d.copy()
    d["rank"] = d.groupby(["transfer_season", "group"])["rating"].rank(ascending=False, method="min")
    d["tier"] = "rest"
    for name, lo, hi in TIERS[:-1]:
        d.loc[d["rank"].between(lo, hi), "tier"] = name
    return d


def mean_ci(v, boot=BOOT, seed=SEED) -> dict:
    v = np.asarray(v, float)
    if len(v) < 2:
        return {"est": None, "ci90": None}
    draws = v[np.random.default_rng(seed).integers(0, len(v), (boot, len(v)))].mean(axis=1)
    return {"est": round(float(v.mean()), 3), "ci90": [round(float(x), 3) for x in np.quantile(draws, [0.05, 0.95])]}


def summary(x: pd.DataFrame) -> dict:
    return {"n": int(len(x)), "vor": mean_ci(x["vor"]), "median": round(float(x["vor"].median()), 1),
            "won_role": mean_ci(x["won_role"]), "above_average": mean_ci(x["success"]), "played": round(float(x["played"].mean()), 3)}


def bands(path: Path = PRICES) -> dict:
    """position -> {survey: [low, high]} in dollars; CBS Sports by its three levels."""
    out: dict = {g: {} for g in GROUPS}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = NAMES.get(r["position"].removesuffix("s"))
            if g:
                out[g][f"{r['source']} {r['cycle']} {r['tier']}"] = [int(r["low"]), int(r["high"]) if r["high"] else None]
    return out


def positions(d: pd.DataFrame, price: dict) -> dict:
    out = {}
    for g in GROUPS:
        x = d[(d["group"] == g) & (d["rank"] <= TOP) & (d["dest_tier"] == "Power")]
        s = summary(x)
        per = {}
        for survey in SURVEYS:
            lo, hi = price[g][survey]
            mid = (lo + hi) / 2e6
            per[survey] = {"low": lo, "high": hi, "per_million": round(s["vor"]["est"] / mid, 1), "ci90": [round(v / mid, 1) for v in s["vor"]["ci90"]]}
        out[g] = {**s, "price": per}
    return out


SURVEYS = ["ESPN 2025 typical", "CBS Sports 2026 average", "ESPN 2026 typical"]


def mid_price(price: dict, g: str, survey: str) -> float:
    """Middle of a survey's range in millions of dollars."""
    lo, hi = price[g][survey]
    return (lo + hi) / 2e6


def contrasts(d: pd.DataFrame, price: dict, boot=BOOT, seed=SEED) -> dict:
    """Quarterbacks' return per $1 million less each other position's, survey by survey."""
    rng, means = np.random.default_rng(seed), {}
    for g in GROUPS:
        v = d.loc[(d["group"] == g) & (d["rank"] <= TOP) & (d["dest_tier"] == "Power"), "vor"].to_numpy()
        means[g] = (v.mean(), v[rng.integers(0, len(v), (boot, len(v)))].mean(axis=1))
    out = {}
    for survey in SURVEYS:
        per = {g: (m / mid_price(price, g, survey), b / mid_price(price, g, survey)) for g, (m, b) in means.items()}
        out[survey] = {g: {"est": round(float(per["QB"][0] - per[g][0]), 1), "ci90": [round(float(x), 1) for x in np.quantile(per["QB"][1] - per[g][1], [0.05, 0.95])]}
                       for g in GROUPS[1:]}
    return out


def concentration(d: pd.DataFrame) -> dict:
    """Of the best-ranked at each position who joined power-conference programs: how much of the group's positive return
    the top tenth of them made, and how many returned less than a backup would have or nothing."""
    out = {}
    for g in GROUPS:
        v = np.sort(d.loc[(d["group"] == g) & (d["rank"] <= TOP) & (d["dest_tier"] == "Power"), "vor"].to_numpy())[::-1]
        k = max(1, round(len(v) / 10))
        out[g] = {"n": int(len(v)), "top_tenth": k, "top_tenth_share": round(float(v[:k].sum() / v[v > 0].sum()), 3), "at_or_below_zero": round(float((v <= 0).mean()), 3)}
    return out


def expected(past: pd.DataFrame) -> dict:
    return past.groupby(["group", "tier"])["vor"].mean().to_dict()


def named(d: pd.DataFrame) -> tuple[list[dict], dict]:
    exp = expected(d[d["transfer_season"].isin(PAST)])
    c = d[d["transfer_season"] == NAMED].copy()
    c["expected"] = [exp[(g, t)] for g, t in zip(c["group"], c["tier"], strict=True)]
    c["diff"] = c["vor"] - c["expected"]
    shown = c[(c["rank"] <= 50) | c["won_role"]]
    rows = [{"player": r.player, "pid": str(r.player_id), "pos": r.group, "from": r.team_from, "team": r.team_to, "level": r.dest_tier, "rank": None if pd.isna(r.rank) else int(r.rank),
             "tier": r.tier, "won_role": bool(r.won_role), "share": round(float(r.share), 3) if r.played and pd.notna(r.share) else 0.0,
             "vor": round(float(r.vor), 1), "expected": round(float(r.expected), 1), "diff": round(float(r.diff), 1)}
            for r in shown.itertuples(index=False)]
    rows.sort(key=lambda r: (-r["diff"], r["player"], r["pid"]))
    beat = {t: {"n": int((c["tier"] == t).sum()), "beat": round(float((c.loc[c["tier"] == t, "diff"] > 0).mean()), 3)} for t, _, _ in TIERS}
    return rows, {"class": int(len(c)), "beat": beat}


def zscore(d: pd.DataFrame, c: str) -> pd.Series:
    g = d.groupby(["transfer_season", "group"])[c]
    return (d[c] - g.transform("mean")) / g.transform("std")


def signals(d: pd.DataFrame, outcome: str = "vor", boot=BOOT, seed=SEED) -> dict:
    """Rated players who left an FBS program and have a season there: how far does each signal go with the return?"""
    x = d[d["rating"].notna() & d["prior_vor"].notna() & (d["from_tier"] != "FCS or lower")].copy()
    for c in ("rating", "prior_vor", "prior_share"):
        x[f"z_{c}"] = zscore(x, c)
    x[outcome] = x[outcome].astype(float)
    x["y"], x["up"] = zscore(x, outcome), (x["dest_tier"] == "Power").astype(float)
    x = x.dropna(subset=["z_rating", "z_prior_vor", "z_prior_share", "y"])
    sets = {"ranking": ["z_rating"], "last season": ["z_prior_vor", "z_prior_share"], "both": ["z_rating", "z_prior_vor", "z_prior_share"]}
    fit, chk = x[x["transfer_season"].isin(PAST)], x[x["transfer_season"] == NAMED]
    A = lambda q, cols: np.column_stack([np.ones(len(q)), q["up"], *[q[c] for c in cols]])  # noqa: E731
    pred = {k: A(chk, cols) @ np.linalg.lstsq(A(fit, cols), fit["y"].to_numpy(), rcond=None)[0] for k, cols in sets.items()}
    y, rng = chk["y"].to_numpy(), np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (boot, len(y)))
    r = lambda p, i: np.corrcoef(p[i], y[i])[0, 1]  # noqa: E731
    full = np.arange(len(y))
    out = {"n_fit": int(len(fit)), "n_check": int(len(chk)), "r": {}}
    for k, p in pred.items():
        b = np.array([r(p, i) for i in idx])
        out["r"][k] = {"est": round(float(r(p, full)), 3), "ci90": [round(float(v), 3) for v in np.quantile(b, [0.05, 0.95])]}
    gap = np.array([r(pred["last season"], i) - r(pred["ranking"], i) for i in idx])
    out["last_minus_ranking"] = {"est": round(float(r(pred["last season"], full) - r(pred["ranking"], full)), 3), "ci90": [round(float(v), 3) for v in np.quantile(gap, [0.05, 0.95])]}
    return out


def second(d: pd.DataFrame) -> dict:
    """Year two for classes with one observed, and players who had transferred in either of the two classes before."""
    x = d[d["year2_seen"]]
    k = x[x["stayed"]]
    out = {"n": int(len(x)), "stayed": mean_ci(x["stayed"]), "year1": mean_ci(k["vor"]), "year2": mean_ci(k["vor_2"].fillna(0)),
           "change": mean_ci(k["vor_2"].fillna(0) - k["vor"]), "by_role": {}}
    for won, g in x.groupby("won_role"):
        s = g[g["stayed"]]
        out["by_role"]["won" if won else "did_not"] = {"n": int(len(g)), "stayed": mean_ci(g["stayed"]), "won_role_2": mean_ci(s["won_role_2"].fillna(False).astype(float))}
    q = d[d["earlier_transfer"].notna() & d["prior_vor"].notna()].copy()
    q["again"] = q["earlier_transfer"].astype(bool)
    cell = ["transfer_season", "group", "tier", "dest_tier", "prior_won_role"]          # alike on position, ranking, level and last season's role
    q["prior_won_role"] = q["prior_won_role"].astype(bool)
    first = q[~q["again"]].groupby(cell).agg(vor0=("vor", "mean"), won0=("won_role", "mean"), n0=("vor", "size"))
    m = q[q["again"]].join(first, on=cell)
    m = m[m["n0"] >= 3]
    out["again"] = {"n": int(len(m)), "of": int(q["again"].sum()), "vor_diff": mean_ci(m["vor"] - m["vor0"]), "role_diff": mean_ci(m["won_role"] - m["won0"]), "won_role": mean_ci(m["won_role"])}
    return out


def main(path: Path = ROWS) -> dict:
    d = rank_tiers(pd.read_parquet(path).sort_values(["transfer_season", "player_id"]))
    d["vor"] = d["vor"].fillna(0.0)
    price = bands()
    rows, cls = named(d)
    known = d[d["prior_won_role"].notna() & (d["from_tier"] != "FCS or lower")]          # an FCS player's season is mostly not in the plays
    had = known["prior_won_role"].astype(bool)
    part = {"all": d, "power": d[d["dest_tier"] == "Power"], "g5": d[d["dest_tier"] == "G5"], "had_role": known[had], "no_role": known[~had]}
    res = {"classes": {"first": PAST[0], "past_last": PAST[-1], "named": NAMED}, "n": int(len(d)), "rated": round(float(d["rating"].notna().mean()), 3),
           "by_class": [{"season": int(t), "n": int(len(g)), "rated": int(g["rating"].notna().sum())} for t, g in d.groupby("transfer_season")],
           "tiers": {p: {g: {t: summary(x[(x["group"] == g) & (x["tier"] == t)]) for t, _, _ in TIERS} for g in GROUPS} for p, x in part.items()},
           "bands": price, "positions": positions(d, price), "qb_minus": contrasts(d, price), "concentration": concentration(d), "class": cls, "players": rows, "signals": signals(d), "signals_role": signals(d, "won_role"), "second": second(d)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=ROWS)
    r = main(ap.parse_args().rows)
    print(json.dumps({k: r[k] for k in ("n", "by_class", "positions", "qb_minus", "concentration", "class", "signals", "signals_role", "second")}, indent=1))
