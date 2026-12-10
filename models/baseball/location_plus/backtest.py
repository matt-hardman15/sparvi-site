"""Location+ in the backtest harness: 4.0.0, the same grade as 3.0.x trained to move less between seeds (LOC-STABLE).

Location+ (3.0.0, LOC-TYPE) grades the location given the pitch: the prediction of a model on shape, count, batter side
and location, minus the prediction of the same model without location, averaged over a pitcher's pitches. As a
difference of two models it carries the seed noise of both: 0.70 points between two seeds on the development folds,
24% of pitchers moving more than 1 (baseball/pitch_quality/output/development_location_stability.json). The candidate
trains both models at learning rate 0.005 in bags of 20 (CANDIDATE), which cut that to 0.29 points and 2% with the same
r against next-season results. It passed this test on Dec 1 2026 and train.py trains it since Dec 10 (LOC-STABLE
part 2); CANDIDATE keeps its name, the setup the block was registered with.

Fold (season t): fit on the two seasons ending at t-2, grade season t-1 pitchers as of March 1 of season t, score
against season t run value per 100 pitches. Baselines on the same pitchers: the location-only features of Location+
2.0.0 (the gate), Stuff+ and last season's results (reported), and the same grade as 3.0.x trains it (V3: reported,
the direct comparison). Pitchers with MIN_PITCHES+ pitches in both seasons.

Fitted bags are kept and reused (LOC-BT-STORE, Dec 1 2026). The candidate's two models are 120 boosters at a slow
learning rate, about 70 minutes to fit, and the harness fits three times a run (the fold, and the two leak tests).
Most runs that include this model change nothing it depends on. So each set of bags is stored under a key made from
everything its fit reads: every value of the training frame as the loader served it (after any shuffling of the
target), the features, the setup, this file, train.py, features.py and the LightGBM version. Same key, same bags:
training is repeatable bit for bit (tests/test_training.py) and a reloaded booster predicts exactly what the fitted
one did. Nothing about the tests is relaxed by this:
  - the shuffled-label refit has a different training frame, so a different key, and is fitted (and stored) itself;
  - the corrupted-future refit reuses the fold's bags only if its training frame is identical, value for value. If
    any later row reached the training frame the key changes and it is refitted; and its predictions are still made
    from the corrupted data, which is what that test compares.
Set SPARVI_BACKTEST_REFIT=1 to ignore the store. The store itself is the harness's (backtest/fitstore.py: private,
never committed); the backtest workflow carries it between runs in the repository's cache.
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
from features import FEATURES, PITCHING_FEATURES, build_features  # noqa: E402
from train import (  # noqa: E402, F401  (MIN_PITCHES: query strings)
    GROUPS,
    MIN_PITCHES,
    SEED,
    bag_folds,
    fit_group,
    fit_kinds,
    pitcher_season,
    predict_all,
)
from train import predict as bag_predict  # noqa: E402

NO_LOC = FEATURES + ["balls", "strikes", "same_hand"]        # everything the full model sees except the location
PARTS = {"full": PITCHING_FEATURES, "no_loc": NO_LOC}
BASELINE_KINDS = ["stuff", "loc"]                            # Stuff+ and the location-only model, as train.py fits them
# (learning rate, bag members) for both models. Written out here, not read from train.py, so the test of a proposed
# training setup doesn't change when train.py does.
CANDIDATE = (0.005, 20)
V3 = (0.03, 10)                                              # Location+ 3.0.x


def _heights(loader, as_of) -> pd.Series:
    h = loader.load("batter_heights", as_of)
    return (h.set_index("batter")["height_in"] / 12).astype(float)


def _pitches(loader, season: int, as_of) -> pd.DataFrame:
    return build_features(loader.load(f"statcast_mlb_{season}", as_of), _heights(loader, as_of))


def _bag(tr: pd.DataFrame, feats: list[str], setup: tuple[float, int]) -> dict:
    """{group: bag}, trained as train.fit_kinds trains a model family, at this setup's learning rate and bag size."""
    rate, n_bags = setup
    fold = bag_folds(tr["pitcher"], SEED, n_bags)
    return {g: [fit_group(tr[tr["group"].eq(g) & fold.ne(f)], tr[tr["group"].eq(g) & fold.eq(f)], feats,
                          seed=SEED * 100 + f, learning_rate=rate) for f in range(n_bags)] for g in GROUPS}


KEY_FILES = [ROOT / "models" / "baseball" / "location_plus" / "backtest.py", ROOT / "baseball" / "pitch_quality" / "train.py",
             ROOT / "baseball" / "pitch_quality" / "features.py"]


def stored(what: str, data_sha: str, spec: dict, fit, root: Path | None = None, log=print) -> dict:
    """{kind: {group: [boosters]}} for one set of bags, kept by backtest/fitstore.py under a key made from the training
    frame's hash, the spec, this file, train.py, features.py and the LightGBM version."""
    key = fitstore.fit_key(what, data_sha, spec, KEY_FILES, {"lightgbm": lgb.__version__})
    return fitstore.stored("location_plus", what, key, fit, artifacts.bundle, artifacts.unbundle, root=root, log=log)


def _value(parts: dict, d: pd.DataFrame) -> pd.Series:
    return bag_predict(parts["full"], d, PARTS["full"]) - bag_predict(parts["no_loc"], d, PARTS["no_loc"])


def fit(loader, fold, permute_seed: int | None = None) -> dict:
    tr = pd.concat([_pitches(loader, s, fold.train_until) for s in fold.train_seasons], ignore_index=True)
    if permute_seed is not None:   # label-permutation leakage test: the target shuffled across pitches
        tr["rv_x"] = np.random.default_rng(permute_seed).permutation(tr["rv_x"].to_numpy())
    data = fitstore.frame_sha(tr)
    fitted = {"parts": stored("candidate", data, {"setup": CANDIDATE, "parts": PARTS},
                              lambda: {name: _bag(tr, feats, CANDIDATE) for name, feats in PARTS.items()})}
    # The leakage refits check the candidate's own grade ("point"), so they skip the baselines' models.
    if permute_seed is None and loader.poison is None:
        fitted["baselines"] = stored("baselines", data, {"kinds": BASELINE_KINDS}, lambda: fit_kinds(tr, kinds=BASELINE_KINDS))
        fitted["v3"] = stored("v3", data, {"setup": V3, "parts": PARTS}, lambda: {name: _bag(tr, feats, V3) for name, feats in PARTS.items()})
    return fitted


def predict(fitted, loader, fold) -> pd.DataFrame:
    d = _pitches(loader, fold.test_season - 1, fold.decision_date)
    d["value"] = _value(fitted["parts"], d)
    d["value_v3"] = _value(fitted["v3"], d) if "v3" in fitted else np.nan
    if "baselines" in fitted:
        predict_all(fitted["baselines"], d)
    ps = pitcher_season(d).query("pitches >= @MIN_PITCHES")
    grade = (100 * d.groupby("pitcher")[["value", "value_v3"]].mean()).rename(columns={"value": "point", "value_v3": "v3_setup"})
    ps = ps.merge(grade.reset_index(), on="pitcher")
    nan = pd.Series(np.nan, index=ps.index)
    return pd.DataFrame({"entity_id": ps["pitcher"], "point": ps["point"], "v3_setup": ps["v3_setup"],
                         "published_location": ps.get("xrv100_loc", nan), "stuff": ps.get("xrv100", nan),
                         "last_season": ps["rv100"], "name": ps["name"], "pitches_prev": ps["pitches"]})


def outcome(loader, fold) -> pd.DataFrame:
    d = _pitches(loader, fold.test_season, fold.resolve_after)
    ps = pitcher_season(d).query("pitches >= @MIN_PITCHES")
    return pd.DataFrame({"entity_id": ps["pitcher"], "y": ps["rv100"]})
