"""Candidate 1.1.0 of the conference title races in the backtest harness (CBB-RACE-UNC).

The fold, rows and outcome are 1.0.0's (models/cbb/conf_race/backtest.py, loaded by path, unchanged). `point` is the
candidate's chance (cbb/tournament/race_unc.py: team offsets for the ratings' uncertainty); `champion` is 1.0.0's chance
for the same row; `coin` and `leader` are kept as reported baselines.
"""
from __future__ import annotations

import importlib.util

from cbb.tournament import race_unc as U
from sparvi.config import ROOT

_spec = importlib.util.spec_from_file_location("cbb_conf_race_champion", ROOT / "models" / "cbb" / "conf_race" / "backtest.py")
CHAMPION = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CHAMPION)

fit, outcome = CHAMPION.fit, CHAMPION.outcome


def predict(fitted, loader, fold):
    base = CHAMPION.predict(fitted, loader, fold).rename(columns={"point": "champion"})
    t = int(fold.test_season)
    g = CHAMPION.M.load_games(loader, [*CHAMPION._seasons(fold), t], fold.decision_date)
    cand = U.rows(g, CHAMPION.R.conference_games(loader, t, fold.decision_date), t, fitted["margin_sd"])
    out = base.merge(cand, on="entity_id", how="left", validate="one_to_one")
    if out["candidate"].isna().any():
        raise ValueError("the candidate has no chance for some of 1.0.0's rows")
    return out.rename(columns={"candidate": "point"})


def secondary(df):
    out = CHAMPION.secondary(df)
    from backtest import metrics
    out["favorite_calibration_table"] = {c: [{"range": f"{lo}-{hi}", "rows": int(((df[c] > lo) & (df[c] <= hi)).sum()),
                                              "given": float(df.loc[(df[c] > lo) & (df[c] <= hi), c].mean()),
                                              "won": float(df.loc[(df[c] > lo) & (df[c] <= hi), "y"].mean())}
                                             for lo, hi in zip(metrics.FAVORITE_EDGES[:-1], metrics.FAVORITE_EDGES[1:], strict=True)]
                                         for c in ("point", "champion")}
    return out
