"""SYSTEM-FIT in the backtest harness (card models/cfb/system_fit/card.yml, pre-registered 2026-11-15).

Fold t (the portal window into season t), decision May 1 of season t:
  fit       transfer cohorts 2018 .. t-2 (two-year outcome complete), type and system dimensions refit on 2017 .. t-1;
            one logistic regression per fit group (cfb/fit/model.py)
  predict   every portal entrant filed by May 1 x every FBS program: entity_id "t|player|program"; point = the model's
            probability for the pair; each baseline's own score for the player; `player` is the bootstrap block. The
            board credits (his chance of ranking in that program's top 10 and top 25) ride along for `secondary`
  outcome   the cohort's transfers to FBS programs: y = his share of the team's work at his position in year one
            (0 if he did not play there), with the two-year success label beside it; read after season t+1 completes

Amended Nov 30 2026 (G-FIT, Matt): the primary was recall at 10 over the successes, which Phase 0 found could not
detect an edge under about half the model's whole skill. It is now the rank correlation of the score with year-one
share among the players a program signed off its board. Recall at 10 is reported by `secondary`, unchanged.

"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.fit import model as M


def fit(loader, fold, permute_seed: int | None = None) -> dict:
    return M.fit_fold(loader, fold.test_season, fold.train_until, permute_seed)


def predict(fitted, loader, fold) -> pd.DataFrame:
    t = fold.test_season
    b = M.board(fitted, loader, t, fold.decision_date)
    by = [b["team"], b["group"]]
    share = M.player_frame(loader, t, fold.decision_date, fitted["dims"])["share"]
    out = pd.DataFrame({
        "entity_id": b["season"].astype(str) + "|" + b["player"] + "|" + b["team"],
        "point": b["p"],
        # Each baseline's score for the player, the same at every program (missing ranks last).
        "transfer_rating": b["stars"].fillna(0) + b["rating"].fillna(0) / 10,
        "raw_production": b["yards"].fillna(0.0),
        "profile_only": b["eff"].fillna(b["eff"].min() - 1.0),
        "share_before": b["player"].map(share).fillna(0.0).to_numpy(),
        "player": b["player"], "group": b["group"], "team": b["team"],
        # Board credits for the secondary scores (recall at 10 was the primary until Nov 30 2026).
        "fit_credit": b["fit_credit"], "transfer_rating_credit": b["transfer_rating_credit"],
        "raw_production_credit": b["raw_production_credit"], "profile_only_credit": b["profile_only_credit"],
        "random_credit": b["random_credit"],
        "fit_credit25": M.credit(b["p"], by, 25), "random_credit25": np.minimum(1.0, 25 / b["board_size"]),
    })
    return out


def outcome(loader, fold) -> pd.DataFrame:
    t = fold.test_season
    lab = M.cohort_outcomes(loader, t, t + 1)
    s = lab[lab["fbs"]].drop_duplicates("entity_id")
    return pd.DataFrame({"entity_id": s["entity_id"], "y": s["share"].fillna(0.0).astype(float),
                         "success2": s["success2"].fillna(False).astype(bool)})


def secondary(df: pd.DataFrame) -> dict:
    """Reported with every run, never gated: the registered board scores over the successes among the scored signees
    (recall at 10, the primary until Nov 30 2026, and recall at 25), and how well each score separates the two-year
    label among signees."""
    from sklearn.metrics import roc_auc_score
    s = df[df["success2"]]
    y = df["success2"].astype(float)
    cols = {"fit": "point", "transfer_rating": "transfer_rating", "raw_production": "raw_production", "profile_only": "profile_only",
            "share_before": "share_before"}
    return {"signees": int(len(df)), "successes": int(len(s)),
            "recall_at_10": {"fit": float(s["fit_credit"].mean()), "transfer_rating": float(s["transfer_rating_credit"].mean()),
                             "raw_production": float(s["raw_production_credit"].mean()), "profile_only": float(s["profile_only_credit"].mean()),
                             "random": float(s["random_credit"].mean())},
            "recall_at_25": {"fit": float(s["fit_credit25"].mean()), "random": float(s["random_credit25"].mean())},
            "auc_two_year_success": {k: float(roc_auc_score(y, df[c])) for k, c in cols.items()} if 0 < y.sum() < len(y) else None}
