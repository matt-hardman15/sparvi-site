"""Fit and check the value index's weights (BOARD-VALUE 2).

REGISTERED before any fit was run (committed Dec 2 2026; Matt approved the basis the same day):

  Rows      cfb/portal/value_rows.py: portal entrants of the 2022-2025 windows who reached the backup minimum and
            landed at an FBS program, as of May 1 of the window. The projection for window t is trained on seasons
            before t.
  Target    his yards in his position's category in season t.
  Model A   yards = b0 + b1*y1 + b2*y2 + b3*y1*d1 + b4*proj, least squares, one set of weights a position
            (cfb/portal/value.py). Model B is the same without proj (history alone, adjusted for level).
  Check     leave one window out: each window's players are scored by weights fitted on the other three.
  Metric    Spearman rank correlation between the held-out prediction and the target, per position.
  Baseline  last season's raw yards (y1). Also reported, not gating: the projection alone, value over replacement.
  Gate      a model passes if, at every position, its edge over the baseline has a 90% interval above zero
            (bootstrap by player, 2,000 draws, seed 7).
  Decision  A if A passes; else B if B passes; else neither passed and the result is reported as it is. Nothing
            about the model is changed after seeing these numbers: the 2026 window is the clean test.
  Known     these four windows were already looked at once (version 1's check), which is why the clean test is
            2026. Players who land at an FCS school are outside the rows (the play-by-play covers FBS games).

Written to cfb/portal/output/value_fit.json (aggregates and weights only): the check, the chosen model's weights
fitted on all four windows, the 80% range (10th and 90th percentile of held-out errors by position and third of
the prediction), and the discount for later seasons (the share of the 2022-2024 windows' transfers still on the
same program's roster a season later).

    python -m cfb.portal.value_fit
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cfb.portal import value as V
from cfb.portal.value_rows import OUT as ROWS
from sparvi.io import write_json

VERSION = "1.0.0"
BOOT, SEED = 2000, 7


def fit(d: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for g in V.POSITIONS:
        x = d[d["pos"] == g]
        b = np.linalg.lstsq(V.design(x, cols), x["actual"].to_numpy(float), rcond=None)[0]
        out[g] = {"intercept": float(b[0]), **{c: float(v) for c, v in zip(cols, b[1:], strict=True)}}
    return out


def held_out(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Each row's prediction from weights fitted without its window."""
    pred = np.full(len(d), np.nan)
    for t in sorted(d["window"].unique()):
        m = (d["window"] == t).to_numpy()
        pred[m] = V.predict(d[m], fit(d[~m], cols), cols)
    return pred


def _rho(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def check(d: pd.DataFrame, preds: dict[str, np.ndarray], rng: np.random.Generator) -> dict:
    out = {}
    for g in V.POSITIONS:
        m = (d["pos"] == g).to_numpy()
        a, base = d.loc[m, "actual"].to_numpy(float), d.loc[m, "y1"].to_numpy(float)
        n = int(m.sum())
        draws = rng.integers(0, n, size=(BOOT, n))
        r = {"n": n, "rho_last_yards": round(_rho(base, a), 3), "rho_projection": round(_rho(d.loc[m, "proj"].to_numpy(float), a), 3),
             "rho_vor": round(_rho(d.loc[m, "vor"].to_numpy(float), a), 3)}
        for k, p in preds.items():
            x = p[m]
            e = np.array([_rho(x[i], a[i]) - _rho(base[i], a[i]) for i in draws])
            lo, hi = np.nanquantile(e, [0.05, 0.95])
            r[k] = {"rho": round(_rho(x, a), 3), "edge": round(_rho(x, a) - _rho(base, a), 3), "edge_90": [round(float(lo), 3), round(float(hi), 3)],
                    "passes": bool(lo > 0)}
        out[g] = r
    return out


def ranges(d: pd.DataFrame, pred: np.ndarray) -> dict:
    """position -> the thirds of the held-out predictions and the 10th and 90th percentile of the errors in each."""
    out = {}
    for g in V.POSITIONS:
        m = (d["pos"] == g).to_numpy()
        p, e = pred[m], d.loc[m, "actual"].to_numpy(float) - pred[m]
        cuts = np.quantile(p, [1 / 3, 2 / 3])
        k = np.searchsorted(cuts, p, side="right")
        out[g] = {"cuts": [round(float(c), 1) for c in cuts], "lo": [round(float(np.quantile(e[k == i], 0.1)), 1) for i in range(3)],
                  "hi": [round(float(np.quantile(e[k == i], 0.9)), 1) for i in range(3)]}
    return out


def main() -> None:
    d = pd.read_parquet(ROWS)
    rng = np.random.default_rng(SEED)
    preds = {k: held_out(d, V.COLS[k]) for k in ("A", "B")}
    res = check(d, preds, rng)
    passes = {k: all(res[g][k]["passes"] for g in V.POSITIONS) for k in ("A", "B")}
    chosen = "A" if passes["A"] else "B" if passes["B"] else None
    stay = d.loc[d["stayed"].notna(), "stayed"].astype(bool)
    out = {"version": VERSION, "windows": sorted(int(t) for t in d["window"].unique()), "rows": int(len(d)), "boot": BOOT, "seed": SEED,
           "check": res, "passes": passes, "chosen": chosen,
           "discount": round(float(stay.mean()), 2), "discount_n": int(len(stay)),
           "note": "leave-one-window-out on the 2022-2025 windows; the projection for window t is trained on seasons before t; season 2026 is not read"}
    for k in ("A", "B"):
        out[f"weights_{k}"] = {g: {c: round(v, 5) for c, v in w.items()} for g, w in fit(d, V.COLS[k]).items()}
    if chosen:
        out["weights"], out["resid"] = out[f"weights_{chosen}"], ranges(d, preds[chosen])
        p = preds[chosen]
        lo, hi = V.band(p, d["pos"], out["resid"])
        out["coverage80"] = {g: round(float(((d["actual"] >= lo) & (d["actual"] <= hi))[d["pos"] == g].mean()), 3) for g in V.POSITIONS}
    V.FIT.parent.mkdir(parents=True, exist_ok=True)
    write_json(V.FIT, out, indent=1)
    for g in V.POSITIONS:
        print(g, res[g])
    print("passes:", passes, "chosen:", chosen, "discount:", out["discount"], out["discount_n"])


if __name__ == "__main__":
    main()
