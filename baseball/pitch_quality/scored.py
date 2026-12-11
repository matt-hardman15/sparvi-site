"""A past season's pitch-level predictions are stored, not scored again on every refresh (SCORE-CUR).

Since Location+ 4.0.0 a pitch goes through about 180,000 trees (20-model bags at rate 0.005), and scoring the five
season-levels train.py grades takes over an hour on GitHub's runner; three of the five are past seasons whose pitches
and models do not change all season. Each past season-level's predictions are kept under a key made from everything
they depend on:

    key = sha256(the model set's key (artifacts.py: train.py, features.py, lightgbm, the training data),
                 level, season, that season's raw file, the listed heights of the batters in it)

`get()` returns them from, in order: the local store (output/predictions/store/, gitignored), the private R2 bucket
(predictions/pitch_quality/<set>/<level>_<season>/<key>.parquet, append-only: a key is written once), or `predict_all`
on the spot. The current season is always scored (its file changes every day). Stored values are float64 and come back
bit for bit, so the rebuilt data is identical whichever route a season took (tests/test_training.py).

The refresh's models step (ensure_models.py, which holds the bucket's keys) fills the local store; the build that
follows reads it there. Off the refresh (a laptop, a pull request) nothing is uploaded. Pitch-level data: the bucket is
private, and nothing here is ever published.
"""
from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path

import artifacts
import pandas as pd

from sparvi.config import RAW

HERE = Path(__file__).resolve().parent
STORE = HERE / "output" / "predictions" / "store"
PREFIX = "predictions/pitch_quality"
ID = ["game_pk", "at_bat_number", "pitch_number"]          # checked on the way back: same pitches, same order
FORMAT = 1                                                 # a change to what is stored changes every key


def inputs(model_key: str, level: str, season: int, raw: Path = RAW) -> dict:
    f = raw / f"statcast_{level}_{season}.parquet"
    batters = sorted(pd.read_parquet(f, columns=["batter"])["batter"].dropna().astype(int).unique())
    h = pd.read_parquet(raw / "batter_heights.parquet").set_index("batter")["height_in"].reindex(batters).astype(float)
    return {"format": FORMAT, "model_key": model_key, "level": level, "season": int(season), "raw": artifacts._file_sha(f),
            "heights": artifacts._sha(json.dumps([[int(b), None if pd.isna(v) else float(v)] for b, v in h.items()]).encode())}


def _to_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def get(name: str, level: str, season: int, df: pd.DataFrame, score: Callable[[pd.DataFrame], None], cols: list[str], *,
        store=None, raw: Path = RAW, local: Path = STORE, log=print) -> None:
    """Add `cols` (the prediction columns `score` writes) to `df`, the pitches of `level` `season` as train.load gives
    them: from the store when this season was scored by the same models before, otherwise by `score(df)`."""
    model_key = artifacts.KEYS[name]
    key = artifacts.key_of(inputs(model_key, level, season, raw))
    path = local / f"{name}-{level}_{season}-{key[:20]}.parquet"
    obj = f"{PREFIX}/{name}/{level}_{season}/{key}.parquet"
    data, source = (path.read_bytes(), "local store") if path.exists() else (None, None)
    if data is None and store is not None:
        data = store.get(obj)
        source = "bucket" if data is not None else None
    if data is not None:
        got = pd.read_parquet(io.BytesIO(data))
        if len(got) != len(df) or not all((got[c].to_numpy() == df[c].to_numpy()).all() for c in ID):
            raise RuntimeError(f"stored predictions {obj} are not for these pitches; the key should have changed")
        for c in cols:
            df[c] = got[c].to_numpy()
    else:
        score(df)
        data, source = _to_bytes(df[ID + cols].reset_index(drop=True)), "scored"
        if store is not None and artifacts.official():
            from ingest.common.snapshots import SnapshotExists
            try:
                store.put_new(obj, data)
                log(f"predictions[{name} {level} {season}]: uploaded {obj}")
            except SnapshotExists:
                pass                                # another run stored the same key first: same models, same pitches
    if not path.exists():
        local.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    log(f"predictions[{name} {level} {season}]: {source}, key {key[:12]}")
