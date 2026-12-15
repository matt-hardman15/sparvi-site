"""Who lives up to his ranking, and could anyone have known (TV-3). Offensive skill transfers to FBS programs, classes
2023 to 2025, the windows the portal fit model's procedure has predicted from earlier windows only.

    python -m cfb.transfer_value.predict [--rows FILE] [--fit FILE]      # writes cfb/transfer_value/output/predict.json

Each player has three things known before the season: his ranking (portal rating within position and class), his role last
season (share of his old team's work at his position) and the projected share at the school he chose (the fit model's
procedure, cfb/research/search.py, walking forward). Two outcomes a season later: his share of the new team's work, and
his return (value over replacement, cfb/fit/labels.py).

Written before any result was seen (Dec 15 2026):
  1. Alone: each signal's rank correlation with each outcome inside position and season.
  2. Beyond ranking: the same correlation once ranking is held equal (partial rank correlation).
  3. The practical version: among the 50 best-ranked at each position, split each ranking group into its higher and lower
     half by the projected share, and compare the return. No model is fitted for this and no cutoff is chosen.
  4. The same split by last season's share, so the model is held to the simple rule.
Intervals are 90%, resampling players. All of these seasons had been seen when the model's procedure was designed, so this
is a screen. The model's one clean test is the 2026 window, opened once and stored (vault_2026_first.json); this file quotes
that result and reads no 2026 outcome.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cfb.transfer_value.value import GROUPS, rank_tiers
from cfb.transfer_value.value_rows import ROWS
from sparvi.config import RAW, ROOT

OUT = ROOT / "cfb" / "transfer_value" / "output" / "predict.json"
VAULT = ROOT / "cfb" / "research" / "output" / "vault_2026_first.json"
FIT = RAW / "cfb" / "transfer_value" / "fit_pred.parquet"
SEASONS = [2023, 2024, 2025]
SIGNALS = {"ranking": "rating0", "last_role": "last_share", "projected": "fit"}
BOOT, SEED = 2000, 13
MIN_CELL = 20


def frame(rows: pd.DataFrame, fit: pd.DataFrame) -> pd.DataFrame:
    """The transfers with a projection. An unrated player ranks below every rated one."""
    d = rank_tiers(rows)
    f = fit.rename(columns={"season": "transfer_season", "entity": "prev_id", "share_before": "last_share", "y": "new_share"})
    d = d.merge(f[["transfer_season", "prev_id", "last_share", "fit", "new_share"]].assign(prev_id=lambda x: x["prev_id"].astype(str)), on=["transfer_season", "prev_id"], how="inner", validate="many_to_one")
    d = d.drop_duplicates(["transfer_season", "prev_id"])
    d["rating0"], d["vor"] = d["rating"].fillna(-1.0), d["vor"].fillna(0.0)
    return d.reset_index(drop=True)


def _z(v: np.ndarray) -> np.ndarray:
    r = pd.Series(v).rank().to_numpy()
    s = r.std()
    return (r - r.mean()) / s if s > 0 else np.zeros(len(r))


def _cells(d: pd.DataFrame, cols: list[str]) -> list[np.ndarray]:
    """Ranked and standardized inside each season and position: one array a cell, players by columns."""
    return [g[cols].to_numpy(float) for _, g in d.groupby(["transfer_season", "group"]) if len(g) >= MIN_CELL]


def _corr(cells: list[np.ndarray], partial: bool) -> float:
    """Column 0 is the outcome, 1 the signal, 2 the ranking (held equal when partial). Averaged with each cell's rows."""
    tot = n = 0.0
    for c in cells:
        z = np.column_stack([_z(c[:, j]) for j in range(c.shape[1])])
        r = z[:, 0] @ z[:, 1] / len(z)
        if partial:
            a, b = z[:, 0] @ z[:, 2] / len(z), z[:, 1] @ z[:, 2] / len(z)
            r = (r - a * b) / np.sqrt(max((1 - a * a) * (1 - b * b), 1e-9))
        tot, n = tot + r * len(z), n + len(z)
    return tot / n


def correlation(d: pd.DataFrame, y: str, signal: str, partial: bool = False, boot: int = BOOT, seed: int = SEED) -> dict:
    cells, rng = _cells(d, [y, signal, "rating0"]), np.random.default_rng(seed)
    draws = [_corr([c[rng.integers(0, len(c), len(c))] for c in cells], partial) for _ in range(boot)]
    return {"est": round(float(_corr(cells, partial)), 3), "ci90": [round(float(v), 3) for v in np.quantile(draws, [0.05, 0.95])]}


def edge(d: pd.DataFrame, y: str, a: str, b: str, boot: int = BOOT, seed: int = SEED) -> dict:
    """Signal a's partial correlation less signal b's, on the same resampled players."""
    cells, rng, out = _cells(d, [y, a, "rating0", b]), np.random.default_rng(seed), []
    f = lambda cs: _corr([c[:, [0, 1, 2]] for c in cs], True) - _corr([c[:, [0, 3, 2]] for c in cs], True)  # noqa: E731
    for _ in range(boot):
        out.append(f([c[rng.integers(0, len(c), len(c))] for c in cells]))
    return {"est": round(float(f(cells)), 3), "ci90": [round(float(v), 3) for v in np.quantile(out, [0.05, 0.95])]}


def halves(d: pd.DataFrame, signal: str, boot: int = BOOT, seed: int = SEED) -> dict:
    """Ranked players (top 50): the higher and lower half by a signal inside each season, position and ranking group."""
    x = d[d["tier"] != "rest"].copy()
    q = x.groupby(["transfer_season", "group", "tier"])[signal].rank(pct=True, method="average")
    x["high"] = q > 0.5
    out = {}
    for g in ["all", *GROUPS]:
        s = x if g == "all" else x[x["group"] == g]
        hi, lo = s[s["high"]], s[~s["high"]]
        rng = np.random.default_rng(seed)
        gap = [hi["vor"].to_numpy()[rng.integers(0, len(hi), len(hi))].mean() - lo["vor"].to_numpy()[rng.integers(0, len(lo), len(lo))].mean() for _ in range(boot)]
        out[g] = {"n_high": int(len(hi)), "n_low": int(len(lo)), "high": round(float(hi["vor"].mean()), 2), "low": round(float(lo["vor"].mean()), 2),
                  "gap": {"est": round(float(hi["vor"].mean() - lo["vor"].mean()), 2), "ci90": [round(float(v), 2) for v in np.quantile(gap, [0.05, 0.95])]},
                  "role_high": round(float(hi["won_role"].mean()), 3), "role_low": round(float(lo["won_role"].mean()), 3)}
    return out


def main(rows: Path = ROWS, fit: Path = FIT) -> dict:
    raw = pd.read_parquet(rows)
    d = frame(raw, pd.read_parquet(fit))
    all_n = int(raw["transfer_season"].isin(SEASONS).sum())
    v = json.loads(VAULT.read_text(encoding="utf-8"))["candidates"]["fit"]["evaluation"]
    res = {"seasons": SEASONS, "n": int(len(d)), "of": all_n, "by_season": {str(k): int(n) for k, n in d["transfer_season"].value_counts().sort_index().items()},
           "alone": {y: {k: correlation(d, c, s) for k, s in SIGNALS.items()} for y, c in (("share", "new_share"), ("return", "vor"))},
           "beyond_ranking": {y: {k: correlation(d, c, SIGNALS[k], True) for k in ("last_role", "projected")} for y, c in (("share", "new_share"), ("return", "vor"))},
           "projected_minus_role": {y: edge(d, c, "fit", "last_share") for y, c in (("share", "new_share"), ("return", "vor"))},
           "by_position": {g: {k: correlation(d[d["group"] == g], "vor", SIGNALS[k], True) for k in ("last_role", "projected")} for g in GROUPS},
           "by_year": {str(t): {k: correlation(d[d["transfer_season"] == t], "vor", SIGNALS[k], True) for k in ("last_role", "projected")} for t in SEASONS},
           "halves": {k: halves(d, SIGNALS[k]) for k in ("last_role", "projected")},
           "vault": {"season": 2026, "n": v["n"], "projected": round(v["point"], 3), **{k: round(v["baselines"][k]["value"], 3) for k in ("transfer_rating", "share_before")}}}
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--fit", type=Path, default=FIT)
    a = ap.parse_args()
    print(json.dumps(main(a.rows, a.fit), indent=1))
