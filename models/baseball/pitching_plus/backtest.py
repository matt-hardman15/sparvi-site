"""Pitching+ in the backtest harness: 3.0.0, the same grade as 2.0.x trained to move less between seeds (LOC-STABLE
part 2).

Location+ is this model's prediction minus the same model's without location, and its candidate training (4.0.0: both
models at learning rate 0.005 in bags of 20) passed its own test on December 1, 2026. train.py cannot train the two
models that way for Location+ and leave Pitching+ as it was: the full model is one model, so the change is a new
Pitching+ too. This module tests that Pitching+ (CANDIDATE) under Pitching+'s own gate. It passed on Dec 10 2026 and
train.py trains it since; CANDIDATE keeps its name, the setup the block was registered with. Stuff+ is not part of the change and is fitted as train.py fits it.

Fold (season t): fit on the two seasons ending at t-2, grade season t-1 pitchers as of the decision date (March 1 of
season t), and score against season t run value per 100 pitches. Pitchers with MIN_PITCHES+ pitches in both seasons.

The gate is the partial correlation with the outcome given Stuff+ (Matt, Nov 25 2026): Pitching+ is Stuff+'s
features plus location and count, so the question is what it knows that Stuff+ doesn't. Stuff+ is fit on the same
fold for that. Reported baselines: last season's results, Stuff+, and the same grade as 2.0.x trains it (V2: the
direct comparison, not part of the gate).

Fitted bags are kept and reused, as Location+'s are (backtest/fitstore.py; the reasoning is in
models/baseball/location_plus/backtest.py): each set under a key made from every value of the training frame as the
loader served it, the setup, this file, train.py, features.py and the LightGBM version. SPARVI_BACKTEST_REFIT=1
ignores the store.
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from backtest import fitstore
from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "baseball" / "pitch_quality"))
import artifacts  # noqa: E402, I001  (the bundle format of the published models: one zip of LightGBM text models)
from features import PITCHING_FEATURES, build_features  # noqa: E402
from train import (  # noqa: E402, F401  (MIN_PITCHES: query strings)
    GROUPS,
    MIN_PITCHES,
    SEED,
    bag_folds,
    fit_group,
    fit_kinds,
    pitcher_season,
    predict_all,
    xrv100,
)
from train import predict as bag_predict  # noqa: E402

GIVEN = ["stuff"]                # what the gate takes out of both sides, fitted as train.py fits it
# (learning rate, bag members) for the Pitching+ model. Written out here, not read from train.py, so the test of a
# proposed training setup doesn't change when train.py does.
CANDIDATE = (0.005, 20)
V2 = (0.03, 10)                  # Pitching+ 2.0.x

KEY_FILES = [ROOT / "models" / "baseball" / "pitching_plus" / "backtest.py", ROOT / "baseball" / "pitch_quality" / "train.py",
             ROOT / "baseball" / "pitch_quality" / "features.py"]


def _heights(loader, as_of) -> pd.Series:
    h = loader.load("batter_heights", as_of)
    return (h.set_index("batter")["height_in"] / 12).astype(float)


def _pitches(loader, season: int, as_of) -> pd.DataFrame:
    return build_features(loader.load(f"statcast_mlb_{season}", as_of), _heights(loader, as_of))


def _bag(tr: pd.DataFrame, setup: tuple[float, int]) -> dict:
    """{"pitching": {group: bag}}, trained as train.fit_kinds trains Pitching+, at this setup's learning rate and bag size."""
    rate, n_bags = setup
    fold = bag_folds(tr["pitcher"], SEED, n_bags)
    return {"pitching": {g: [fit_group(tr[tr["group"].eq(g) & fold.ne(f)], tr[tr["group"].eq(g) & fold.eq(f)], PITCHING_FEATURES,
                                       seed=SEED * 100 + f, learning_rate=rate) for f in range(n_bags)] for g in GROUPS}}


def stored(what: str, data_sha: str, spec: dict, fit, root: Path | None = None, log=print) -> dict:
    """{kind: {group: [boosters]}} for one set of bags, kept by backtest/fitstore.py under a key made from the training
    frame's hash, the spec, this file, train.py, features.py and the LightGBM version."""
    key = fitstore.fit_key(what, data_sha, spec, KEY_FILES, {"lightgbm": lgb.__version__})
    return fitstore.stored("pitching_plus", what, key, fit, artifacts.bundle, artifacts.unbundle, root=root, log=log)


def fit(loader, fold, permute_seed: int | None = None) -> dict:
    tr = pd.concat([_pitches(loader, s, fold.train_until) for s in fold.train_seasons], ignore_index=True)
    if permute_seed is not None:   # label-permutation leakage test: the target shuffled across pitches
        tr["rv_x"] = np.random.default_rng(permute_seed).permutation(tr["rv_x"].to_numpy())
    data = fitstore.frame_sha(tr)
    fitted = {"candidate": stored("candidate", data, {"setup": CANDIDATE, "features": PITCHING_FEATURES}, lambda: _bag(tr, CANDIDATE))}
    # The leakage refits check the candidate's own grade ("point"), so they skip Stuff+ (the slow one) and the 2.0.x training.
    if permute_seed is None and loader.poison is None:
        fitted["given"] = stored("given", data, {"kinds": GIVEN}, lambda: fit_kinds(tr, kinds=GIVEN))
        fitted["v2"] = stored("v2", data, {"setup": V2, "features": PITCHING_FEATURES}, lambda: _bag(tr, V2))
    return fitted


def predict(fitted, loader, fold) -> pd.DataFrame:
    d = _pitches(loader, fold.test_season - 1, fold.decision_date)
    d["value"] = bag_predict(fitted["candidate"]["pitching"], d, PITCHING_FEATURES)
    d["value_v2"] = bag_predict(fitted["v2"]["pitching"], d, PITCHING_FEATURES) if "v2" in fitted else np.nan
    if "given" in fitted:
        predict_all(fitted["given"], d)
    ps = pitcher_season(d).query("pitches >= @MIN_PITCHES")
    grade = (100 * d.groupby("pitcher")[["value", "value_v2"]].mean()).rename(columns={"value": "point", "value_v2": "v2_setup"})
    ps = ps.merge(grade.reset_index(), on="pitcher")
    nan = pd.Series(np.nan, index=ps.index)
    return pd.DataFrame({"entity_id": ps["pitcher"], "point": ps["point"], "v2_setup": ps["v2_setup"],
                         "stuff": ps.get(xrv100("stuff"), nan), "last_season": ps["rv100"], "name": ps["name"],
                         "pitches_prev": ps["pitches"]})


def outcome(loader, fold) -> pd.DataFrame:
    d = _pitches(loader, fold.test_season, fold.resolve_after)
    ps = pitcher_season(d).query("pitches >= @MIN_PITCHES")
    return pd.DataFrame({"entity_id": ps["pitcher"], "y": ps["rv100"]})
