"""The portal fit procedure's walk-forward predictions for the 2023 to 2025 windows, a row a transfer (TV-3).

    python -m cfb.transfer_value.fit_pred [--out FILE]      # player-level, never committed; on a runner, dev-cfb task `transfer-predict`

The procedure is the published model's (cfb_system_fit 2.0.0: search space v1, 40 trials, seed 1), and each window is
predicted from the windows before it, by trials ranked on earlier windows. It must land on the search's result on record
(cfb/research/output/search_fit.json) or nothing is written. No 2026 outcome is read: the rows stop at 2025.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cfb.research import matrix_problems as MP
from cfb.research import search as S
from cfb.transfer_value.predict import FIT
from sparvi.config import ROOT

RECORD = ROOT / "cfb" / "research" / "output" / "search_fit.json"
LAST, TRIALS, SEED, TOLERANCE = 2025, 40, 1, 0.01


def reproduced(got: dict, record: dict) -> bool:
    """The same rows and, within the tolerance across machines, the same score in every test season."""
    return got["rows"] == record["rows"] and got["trials"] == record["trials"] and all(abs(got["by_season"][s] - v) <= TOLERANCE for s, v in record["by_season"].items())


def predictions() -> pd.DataFrame:
    # Built exactly as the search of record built it, from 2018 on. Loading only the portal seasons (2021 on) changes the
    # order of the input columns, the boosted trees draw columns by position, and the scores moved by up to 0.014.
    p = MP.build("fit")
    if int(p.rows["season"].max()) != LAST:
        raise SystemExit(f"the rows run to {int(p.rows['season'].max())}; this study stops at {LAST}")
    r = S.run(p, TRIALS, SEED)
    got, record = r["summary"], json.loads(RECORD.read_text(encoding="utf-8"))["summary"]
    print("fit procedure by season:", got["by_season"], "on record:", record["by_season"], "rows", got["rows"], record["rows"], flush=True)
    if not reproduced(got, record):
        raise SystemExit("the walk-forward predictions do not reproduce the search on record")
    pred = r["_predictions"]
    return p.rows.loc[pred.index, ["season", "entity", "segment", "y", "share_before"]].assign(fit=pred)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=FIT)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    predictions().to_parquet(a.out, index=False)
