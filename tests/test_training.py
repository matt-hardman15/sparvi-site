"""Stuff+/Location+/Pitching+ training must be repeatable: same data, same model, same numbers.

The published model numbers (Stuff+, Location+, Pitching+, and the article figures built on them)
come from LightGBM. Multithreaded training without deterministic settings can round differently from
run to run, which moved prose numbers between two refreshes on unchanged data. These train the real
fit functions twice on synthetic rows and require identical models, and check the bag's folds (v2.0.0):
every pitcher in exactly one held-out fold, each model early-stopping on pitchers it never trained on.
"""
import sys

import numpy as np
import pandas as pd

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "baseball" / "pitch_quality"))
import train  # noqa: E402


def _rows(n: int, seed: int, n_pitchers: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(train.FEATURES))), columns=train.FEATURES)
    df[train.TARGET] = 0.02 * df[train.FEATURES[0]] + rng.normal(0, 0.25, n)
    df["pitcher"] = rng.integers(0, n_pitchers, n)
    df["group"] = rng.choice(train.GROUPS, n)
    return df


def test_params_pin_determinism():
    p = train.PARAMS
    assert p["deterministic"] is True
    assert p.get("force_row_wise") or p.get("force_col_wise")
    assert isinstance(p.get("num_threads"), int) and p["num_threads"] > 0


def test_same_data_same_model():
    tr, va = _rows(20_000, 1), _rows(4_000, 2)
    a = train.fit_group(tr, va).model_to_string()
    b = train.fit_group(tr, va).model_to_string()
    assert a == b


def test_bag_folds_hold_out_each_pitcher_once():
    df = _rows(5_000, 3)
    fold = train.bag_folds(df["pitcher"], seed=7, n_bags=5)
    per_pitcher = fold.groupby(df["pitcher"]).nunique()
    assert (per_pitcher == 1).all(), "a pitcher's pitches must all sit in one fold"
    assert sorted(fold.unique()) == [0, 1, 2, 3, 4]
    sizes = df.groupby(fold)["pitcher"].nunique()
    assert sizes.max() - sizes.min() <= 1, "folds split the pitchers evenly"
    assert fold.equals(train.bag_folds(df["pitcher"], seed=7, n_bags=5))
    assert not fold.equals(train.bag_folds(df["pitcher"], seed=8, n_bags=5))


def test_same_data_same_bag():
    df = _rows(30_000, 4)
    a = train.fit_kinds(df, kinds=["stuff"], n_bags=3)
    b = train.fit_kinds(df, kinds=["stuff"], n_bags=3)
    for g in train.GROUPS:
        assert [m.model_to_string() for m in a["stuff"][g]] == [m.model_to_string() for m in b["stuff"][g]]
    pa, pb = train.predict(a["stuff"], df, train.FEATURE_SETS["stuff"]), train.predict(b["stuff"], df, train.FEATURE_SETS["stuff"])
    assert pa.notna().all() and pa.equals(pb)



def test_each_family_trains_its_own_bag_size(monkeypatch):
    """LOC-STABLE: Stuff+ keeps its bag of 10; no_loc and pitching train in bags of 20. Each family gets its own pitcher
    split of its own size, model f early-stops on fold f of that split, and its seed is seed * 100 + f."""
    monkeypatch.setattr(train, "N_BAGS", {"stuff": 2, "no_loc": 3, "pitching": 3})
    calls = []

    def fake_fit(tr, va, feats, seed, learning_rate):
        calls.append((feats is train.FEATURE_SETS["stuff"], seed, learning_rate,
                      set(tr["pitcher"]) & set(va["pitcher"])))
        return seed

    monkeypatch.setattr(train, "fit_group", fake_fit)
    df = _rows(5_000, 8)
    bags = train.fit_kinds(df, kinds=["stuff", "no_loc", "pitching"], seed=7)
    assert {k: len(bags[k]["fastball"]) for k in bags} == {"stuff": 2, "no_loc": 3, "pitching": 3}
    assert bags["no_loc"]["breaking"] == [700, 701, 702]
    assert all(not overlap for *_, overlap in calls), "a model never early-stops on a pitcher it trained on"
    assert {rate for is_stuff, _, rate, _ in calls if is_stuff} == {train.LEARNING_RATE["stuff"]}
    assert train.fit_kinds(df, kinds=["pitching"], seed=7, n_bags=2)["pitching"]["offspeed"] == [700, 701]


def test_published_setups_are_the_ones_that_passed_their_backtests():
    """train.py trains Location+'s two parts and Pitching+ as the candidates their backtests passed (LOC-STABLE), and
    Stuff+ as before (its 2.0.x results stand)."""
    sys.path.insert(0, str(ROOT))
    from models.baseball.location_plus import backtest as loc
    from models.baseball.pitching_plus import backtest as pitching
    setup = {k: (train.LEARNING_RATE[k], train.N_BAGS[k]) for k in train.MODELS}
    assert setup == {"stuff": (0.005, 10), "no_loc": loc.CANDIDATE, "pitching": pitching.CANDIDATE}
    assert loc.CANDIDATE == pitching.CANDIDATE

def test_location_value_is_the_full_model_minus_the_model_without_location():
    """Location+ 3.0.0: predict_all derives xrv_loc from the two fitted parts, and only when both are there."""
    rng = np.random.default_rng(5)
    df = _rows(30_000, 5)
    for c in set(train.FEATURE_SETS["pitching"]) - set(train.FEATURES):
        df[c] = rng.normal(size=len(df))
    df[train.TARGET] += 0.05 * df["loc_x"]
    assert set(train.FEATURE_SETS["pitching"]) - set(train.FEATURE_SETS["no_loc"]) == {"loc_x", "loc_z"}
    assert "loc" not in train.MODELS and "loc" in train.KINDS
    train.predict_all(train.fit_kinds(df, kinds=["no_loc", "pitching"], n_bags=3), df)
    assert df["xrv_loc"].equals(df["xrv_pitching"] - df["xrv_no_loc"])
    assert df["xrv_loc"].corr(df["loc_x"]) > 0.5, "the location's value should follow the location"
    only = _rows(5_000, 6)
    train.predict_all(train.fit_kinds(only, kinds=["stuff"], n_bags=3), only)
    assert "xrv_loc" not in only


# ---- stored models (MODEL-ARTIFACTS) ---------------------------------------------------------------
def _raw(tmp_path, seasons=(2024, 2025), extra_batter=None):
    """A stand-in data/raw: one small file per season with the batters in it, and the heights file."""
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    for y in seasons:
        pd.DataFrame({"batter": [1, 2, 3, y], "x": [0.1, 0.2, 0.3, 0.4]}).to_parquet(raw / f"statcast_mlb_{y}.parquet", index=False)
    batters = [1, 2, 3, *seasons] + ([extra_batter] if extra_batter else [])
    pd.DataFrame({"batter": batters, "height_in": [70.0 + i for i in range(len(batters))]}).to_parquet(raw / "batter_heights.parquet", index=False)
    return raw


def _get(tmp_path, monkeypatch, fit, raw, official=False, store=None, **kw):
    import artifacts
    monkeypatch.setenv("SPARVI_MODELS", "official" if official else "")
    return artifacts.get("production", [2024, 2025], fit, store=store, raw=raw, local=tmp_path / "store",
                         record=tmp_path / "model_artifacts.json", log=lambda s: None, **kw)


def test_stored_models_predict_exactly_what_the_fitted_ones_did(tmp_path, monkeypatch):
    """A fit is kept and reused: the second call never trains, and the reloaded bags predict bit for bit what the
    in-memory ones did, with the same trees and the same gain importance."""
    df = _rows(30_000, 5)
    for i, c in enumerate(sorted({c for cols in train.FEATURE_SETS.values() for c in cols} - set(df.columns))):
        df[c] = np.random.default_rng(50 + i).normal(size=len(df))
    fresh = train.fit_kinds(df, kinds=["stuff", "no_loc", "pitching"], n_bags=3)
    raw = _raw(tmp_path)
    first = _get(tmp_path, monkeypatch, lambda: fresh, raw)

    def no_fit():
        raise AssertionError("trained although a stored fit exists")
    again = _get(tmp_path, monkeypatch, no_fit, raw)
    for models in (first, again):
        a, b = df.copy(), df.copy()
        train.predict_all(fresh, a)
        train.predict_all(models, b)
        for col in ("xrv", "xrv_no_loc", "xrv_pitching", "xrv_loc"):
            assert np.array_equal(a[col].to_numpy(), b[col].to_numpy()), col
        for k in fresh:
            for g in train.GROUPS:
                for m, r in zip(fresh[k][g], models[k][g], strict=True):
                    assert r.best_iteration == r.num_trees() == m.best_iteration
                    assert np.array_equal(m.feature_importance("gain", iteration=m.best_iteration), r.feature_importance("gain", iteration=r.best_iteration))


def test_model_key_follows_training_inputs_only(tmp_path):
    """The key changes with a training season's file, the model code or a training batter's height, and not with a
    batter who joins the heights file later (a call-up during the season)."""
    import artifacts
    raw = _raw(tmp_path)
    code = tmp_path / "code"
    code.mkdir()
    for f in artifacts.KEY_CODE:
        (code / f).write_text("x = 1\n", encoding="utf-8")
    key = lambda: artifacts.key_of(artifacts.inputs("production", [2024, 2025], raw, code))  # noqa: E731
    base = key()
    assert key() == base and artifacts.key_of(artifacts.inputs("oos", [2024], raw, code)) != base
    _raw(tmp_path, extra_batter=999)                                   # a new batter in the heights file only
    assert key() == base
    (code / "features.py").write_text("x = 2\n", encoding="utf-8")
    changed = key()
    assert changed != base
    (code / "features.py").write_text("x = 1\r\n", encoding="utf-8", newline="")   # line endings don't count
    assert key() == base
    h = pd.read_parquet(raw / "batter_heights.parquet")
    h.loc[h["batter"].eq(2), "height_in"] = 99.0
    h.to_parquet(raw / "batter_heights.parquet", index=False)
    assert key() != base
    _raw(tmp_path)
    pd.DataFrame({"batter": [1, 2, 3, 2025], "x": [0.1, 0.2, 0.3, 0.5]}).to_parquet(raw / "statcast_mlb_2025.parquet", index=False)
    assert key() != base


def test_official_runs_upload_record_and_refuse_a_different_model(tmp_path, monkeypatch):
    """The refresh: a new fit goes to the bucket and onto the record; the next run loads it from the bucket without
    training; a bundle that doesn't match the record stops the run; nothing is uploaded or recorded elsewhere."""
    import json

    import artifacts

    from ingest.common.snapshots import LocalStore
    df = _rows(20_000, 6)
    a = train.fit_kinds(df, kinds=["stuff"], n_bags=2)
    b = train.fit_kinds(_rows(20_000, 7), kinds=["stuff"], n_bags=2)
    raw, bucket, record = _raw(tmp_path), LocalStore(tmp_path / "bucket"), tmp_path / "model_artifacts.json"

    _get(tmp_path, monkeypatch, lambda: a, raw)                                    # a laptop: local store only
    assert not record.exists() and bucket.list("models") == []
    (tmp_path / "store").rename(tmp_path / "laptop_store")

    fits = []
    def fit():  # noqa: E306
        fits.append(1)
        return a
    _get(tmp_path, monkeypatch, fit, raw, official=True, store=bucket, verify=True)
    rec = json.loads(record.read_text(encoding="utf-8"))["production"]
    assert len(fits) == 2, "an official fit with verify=True trains twice"
    assert bucket.list("models") == [rec["object"]] and rec["sha256"] == artifacts._sha(bucket.get(rec["object"]))

    for f in (tmp_path / "store").iterdir():                                         # a new runner: empty local store
        f.unlink()
    got = _get(tmp_path, monkeypatch, lambda: (_ for _ in ()).throw(AssertionError("trained")), raw, official=True, store=bucket)
    assert got["stuff"]["fastball"][0].model_to_string() == artifacts.unbundle(bucket.get(rec["object"]))["stuff"]["fastball"][0].model_to_string()

    for f in (tmp_path / "store").iterdir():                                         # a different model under the recorded key
        f.write_bytes(artifacts.bundle(b))
    import pytest
    with pytest.raises(artifacts.ModelMismatch, match="only scores with the model on record"):
        _get(tmp_path, monkeypatch, fit, raw, official=True, store=None)

    flip = iter([a, b])
    for f in (tmp_path / "store").iterdir():
        f.unlink()
    (tmp_path / "bucket2").mkdir()
    record.unlink()
    with pytest.raises(artifacts.ModelMismatch, match="not repeatable"):
        _get(tmp_path, monkeypatch, lambda: next(flip), raw, official=True, store=LocalStore(tmp_path / "bucket2"), verify=True)


def test_the_location_backtest_reuses_a_fit_only_when_nothing_it_reads_changed(tmp_path, monkeypatch):
    """LOC-BT-STORE: Location+'s backtest keeps its fitted bags. The same training frame, features and setup give the
    stored bags back without training, predicting bit for bit the same; one changed value anywhere in the frame, a
    different setup, or a change to the code it runs gives a different key and a fresh fit."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("loc_bt", ROOT / "models" / "baseball" / "location_plus" / "backtest.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    df = _rows(20_000, 11)
    calls = []

    def fit():
        calls.append(1)
        return train.fit_kinds(df, kinds=["stuff"], n_bags=2)

    from backtest import fitstore
    sha = fitstore.frame_sha(df)
    a = bt.stored("x", sha, {"setup": [0.03, 2]}, fit, root=tmp_path, log=lambda *_: None)
    b = bt.stored("x", sha, {"setup": [0.03, 2]}, fit, root=tmp_path, log=lambda *_: None)
    assert len(calls) == 1                                                      # the second call did not train
    pa, pb = train.predict(a["stuff"], df), train.predict(b["stuff"], df)
    assert np.array_equal(pa.to_numpy(), pb.to_numpy())

    # The key follows every value the fit reads.
    assert fitstore.frame_sha(df.copy()) == sha
    poked = df.copy()
    poked.loc[poked.index[123], train.FEATURES[3]] += 1e-9
    assert fitstore.frame_sha(poked) != sha                                           # one value, however small
    shuffled = df.assign(**{train.TARGET: np.random.default_rng(1).permutation(df[train.TARGET].to_numpy())})
    assert fitstore.frame_sha(shuffled) != sha                                        # the shuffled-label refit is its own fit
    assert fitstore.frame_sha(df[list(df.columns[::-1])]) != sha                      # the columns and their order count
    key = lambda what, d, spec, v="4.6": fitstore.fit_key(what, d, spec, bt.KEY_FILES, {"lightgbm": v})  # noqa: E731
    k = key("x", sha, {"setup": [0.03, 2]})
    assert key("x", sha, {"setup": [0.005, 20]}) != k and key("y", sha, {"setup": [0.03, 2]}) != k
    assert key("x", sha, {"setup": [0.03, 2]}, v="4.7") != k                    # the library version
    assert [f.name for f in bt.KEY_FILES] == ["backtest.py", "train.py", "features.py"]
    monkeypatch.setattr(fitstore, "text_sha", lambda f: "changed")
    assert key("x", sha, {"setup": [0.03, 2]}) != k                             # the code it runs
    monkeypatch.undo()

    # Asked to refit, it trains whatever the store holds.
    monkeypatch.setenv("SPARVI_BACKTEST_REFIT", "1")
    bt.stored("x", sha, {"setup": [0.03, 2]}, fit, root=tmp_path, log=lambda *_: None)
    assert len(calls) == 2



# ---- stored predictions of past seasons (SCORE-CUR) ------------------------------------------------
def _season_raw(tmp_path, n=3_000):
    """A stand-in data/raw for scored.py: one season's pitches (with the ids it checks) and the heights file."""
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    df = _rows(n, 11)
    rng = np.random.default_rng(13)
    for c in sorted(set(train.FEATURE_SETS["pitching"]) - set(train.FEATURES)):
        df[c] = rng.normal(size=len(df))
    df = df.assign(batter=lambda d: d["pitcher"] % 50, game_pk=lambda d: d.index // 300,
                             at_bat_number=lambda d: d.index // 4, pitch_number=lambda d: d.index % 4 + 1)
    df.to_parquet(raw / "statcast_mlb_2025.parquet", index=False)
    pd.DataFrame({"batter": range(60), "height_in": [70.0 + i % 8 for i in range(60)]}).to_parquet(raw / "batter_heights.parquet", index=False)
    return raw, df


def test_stored_past_season_predictions_are_exactly_the_scored_ones(tmp_path, monkeypatch):
    """A past season's predictions come back from the local store or the bucket bit for bit, without scoring again; the
    key follows the models, the season's pitches and its batters' heights; pitches that don't match are refused."""
    import artifacts
    import pytest
    import scored

    from ingest.common.snapshots import LocalStore
    raw, df = _season_raw(tmp_path)
    models = train.fit_kinds(df, kinds=["stuff", "no_loc", "pitching"], n_bags=2)
    monkeypatch.setitem(artifacts.KEYS, "production", "k1")
    cols = ["xrv", "xrv_no_loc", "xrv_pitching", "xrv_loc"]
    calls = []

    def score(d):
        calls.append(1)
        train.predict_all(models, d)

    def get(d, **kw):
        kw = {"store": None, "local": tmp_path / "store"} | kw
        scored.get("production", "mlb", 2025, d, score, cols, raw=raw, log=lambda s: None, **kw)
        return d

    direct = df.copy()
    train.predict_all(models, direct)
    first = get(df.copy())
    again = get(df.copy())
    assert len(calls) == 1                                                      # the second call read the store
    for c in cols:
        assert np.array_equal(first[c].to_numpy(), direct[c].to_numpy())
        assert np.array_equal(again[c].to_numpy(), direct[c].to_numpy())

    # An official run uploads; another machine with an empty local store reads the bucket and scores nothing.
    monkeypatch.setenv("SPARVI_MODELS", "official")
    bucket = LocalStore(tmp_path / "bucket")
    get(df.copy(), store=bucket, local=tmp_path / "store2")
    assert len(calls) == 2 and len(bucket.list("predictions")) == 1
    other = get(df.copy(), store=bucket, local=tmp_path / "store3")
    assert len(calls) == 2 and all(np.array_equal(other[c].to_numpy(), direct[c].to_numpy()) for c in cols)
    monkeypatch.setenv("SPARVI_MODELS", "")

    # The key: the model set's key, the season's file, and the heights of its own batters only.
    key = lambda mk="k1": artifacts.key_of(scored.inputs(mk, "mlb", 2025, raw))  # noqa: E731
    base = key()
    assert key("k2") != base
    h = pd.read_parquet(raw / "batter_heights.parquet")
    pd.concat([h, pd.DataFrame({"batter": [999], "height_in": [75.0]})]).to_parquet(raw / "batter_heights.parquet", index=False)
    assert key() == base                                                        # a call-up added in another season
    h.assign(height_in=h["height_in"] + (h["batter"] == 3)).to_parquet(raw / "batter_heights.parquet", index=False)
    assert key() != base                                                        # one of this season's batters
    h.to_parquet(raw / "batter_heights.parquet", index=False)
    df.iloc[:-1].to_parquet(raw / "statcast_mlb_2025.parquet", index=False)
    assert key() != base                                                        # the season's pitches

    # Stored predictions for other pitches under the same key are refused, never attached.
    df.to_parquet(raw / "statcast_mlb_2025.parquet", index=False)
    with pytest.raises(RuntimeError, match="not for these pitches"):
        get(df.iloc[::-1].reset_index(drop=True))


def test_the_current_season_is_always_scored(monkeypatch):
    import scored
    monkeypatch.setattr(scored, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("stored")))
    df = _rows(2_000, 12)
    models = train.fit_kinds(df, kinds=["stuff"], n_bags=2)
    train.score_season("production", models, "mlb", train.CFG.season, df)
    assert df["xrv"].notna().all()
    assert ("mlb", train.CFG.season) not in train.past_seasons()
