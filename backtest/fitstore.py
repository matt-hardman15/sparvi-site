"""Fits a backtest module keeps, so an unchanged model is not trained again (LOC-BT-STORE, Dec 1 2026).

A backtest fits its model once for the fold and again for each leak test, on every run, and most runs that include a
model change nothing it depends on. A module may hand a fit to `stored()` with everything that fit reads; the same
inputs give the same stored fit back without training.

    key = sha256(what, the training data's hash, the spec, the code files named, library versions)

The module is responsible for the key being complete: it must cover every value the fit reads, or a reused fit could
differ from a fresh one. `frame_sha` hashes every value of a training frame, column names, types and order included.
With a complete key nothing is relaxed: a refit on different data (shuffled labels, a corrupted future that reached
the training rows) has a different key and is fitted; a refit on identical data would have produced the identical
model, which is what the store returns.

The store is data/raw/backtest_fits/<model>/ (private, never committed; fitted models are treated like raw data). The
backtest workflow carries it between runs in the repository's cache and drops what no run uses any more.
SPARVI_BACKTEST_REFIT=1 ignores the store.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from sparvi.config import RAW

ROOT_DIR = RAW / "backtest_fits"


def frame_sha(df: pd.DataFrame) -> str:
    """One hash of every value in a frame, column names, types and order included."""
    h = hashlib.sha256(json.dumps([[str(c), str(t)] for c, t in df.dtypes.items()]).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def text_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()      # a Windows checkout and CI must agree


def fit_key(what: str, data_sha: str, spec: dict, code: list[Path], versions: dict) -> str:
    inp = {"what": what, "data": data_sha, "spec": spec, "versions": versions, "code": {f.name: text_sha(f) for f in code}}
    return hashlib.sha256(json.dumps(inp, sort_keys=True).encode()).hexdigest()


def stored(model: str, what: str, key: str, fit: Callable[[], object], dump: Callable[[object], bytes],
           load: Callable[[bytes], object], root: Path | None = None, log=print):
    """One fit of `model`, named `what`: from the store when `key` is there, else fitted and stored. Either way what
    is handed back is `load(dump(fit))`, so scoring does not depend on the route taken."""
    path = (root or ROOT_DIR) / model / f"{what}-{key[:24]}.bin"
    if path.exists() and os.environ.get("SPARVI_BACKTEST_REFIT") != "1":
        data, source = path.read_bytes(), "stored"
        os.utime(path)                                   # used in this run: the workflow drops what no run uses any more
    else:
        data, source = dump(fit()), "fitted"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    log(f"{model} fits[{what}]: {source}, key {key[:12]}, {len(data) / 1e6:.0f} MB")
    return load(data)
