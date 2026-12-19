"""Backtest harness (A5) on synthetic Statcast: the point-in-time loader, the gate, and the leakage
tests, including that the future-poisoning test catches a deliberately leaky model."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from synthetic_statcast import write_fixture

import ingest.snapshot as snap
from backtest import ci, leakage, metrics, runner
from backtest.asof import SNAPSHOTS_START, Loader
from backtest.splits import season_folds
from sparvi.config import ROOT, baseball

SEASON = baseball().season
FOLD = season_folds(SEASON, SEASON, train_window=1)[0]


@pytest.fixture(scope="module", autouse=True)
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    write_fixture(d, SEASON)
    mp = pytest.MonkeyPatch()
    mp.setattr(snap, "RAW", d)
    yield d
    mp.undo()


def _season_rv(loader, season, as_of):
    p = loader.load(f"statcast_mlb_{season}", as_of)
    return p.groupby("pitcher")["release_speed"].mean()      # a column the fixture fills


def honest_model():
    def fit(loader, fold, permute_seed=None):
        return {}

    def predict(fitted, loader, fold):
        prev = _season_rv(loader, fold.test_season - 1, fold.decision_date)
        return pd.DataFrame({"entity_id": prev.index, "point": prev.to_numpy(), "last_season": prev.to_numpy()})

    def outcome(loader, fold):
        cur = _season_rv(loader, fold.test_season, fold.resolve_after)
        return pd.DataFrame({"entity_id": cur.index, "y": cur.to_numpy()})
    return SimpleNamespace(fit=fit, predict=predict, outcome=outcome)


def leaky_model():
    m = honest_model()

    def predict(fitted, loader, fold):          # peeks at the season it's supposed to predict
        cur = _season_rv(loader, fold.test_season, fold.resolve_after)
        return pd.DataFrame({"entity_id": cur.index, "point": cur.to_numpy(), "last_season": cur.to_numpy()})
    return SimpleNamespace(fit=m.fit, predict=predict, outcome=m.outcome)


def test_loader_serves_only_rows_available_by_as_of():
    lo = Loader()
    full = lo.load(f"statcast_mlb_{SEASON}", f"{SEASON + 1}-01-01")
    mid = lo.load(f"statcast_mlb_{SEASON}", f"{SEASON}-06-01")
    assert 0 < len(mid) < len(full)
    assert pd.to_datetime(mid["game_date"]).max() < pd.Timestamp(f"{SEASON}-06-01")
    assert lo.max_available_at() <= pd.Timestamp(f"{SEASON + 1}-01-01")
    assert not lo.revision_safe()                     # local files before snapshots began
    lo.load("batter_heights", f"{SEASON}-03-01")
    assert lo.approximate_tables() == ["batter_heights"] and SNAPSHOTS_START > pd.Timestamp(f"{SEASON}-03-01")


def test_honest_model_passes_every_leakage_test():
    mod, lo = honest_model(), Loader()
    df, audit = runner.run_fold(mod, lo, FOLD)
    assert audit["passes"]
    out = leakage.run_all("toy", mod, {"group_by": "none"}, FOLD, df)
    assert out["future_poisoning"]["passed"] and out["label_permutation"]["passed"] is not None
    assert df["point"].notna().all() and len(df) > 20


def test_leakage_tests_reuse_the_folds_predictions():
    """BT-REUSE: given the fold's clean predictions, run_all fits once less and reports the same thing."""
    m, fits = honest_model(), []

    def fit(loader, fold, permute_seed=None):
        fits.append((loader.poison is not None, permute_seed))
        return m.fit(loader, fold, permute_seed)
    mod, lo = SimpleNamespace(fit=fit, predict=m.predict, outcome=m.outcome), Loader()
    pred, audit = runner.fold_predictions(mod, lo, FOLD)
    df = runner.score_fold(mod, lo, FOLD, pred)
    assert audit["passes"] and len(pred) >= len(df) and fits == [(False, None)]
    fits.clear()
    given = leakage.run_all("toy", mod, {"group_by": "entity_id"}, FOLD, df, clean=pred)
    assert (False, None) not in fits and (True, None) in fits, "the clean fit is not repeated; the poisoned one still runs"
    n_given = len(fits)
    fits.clear()
    refit = leakage.run_all("toy", mod, {"group_by": "entity_id"}, FOLD, df)
    assert len(fits) == n_given + 1 and fits[0] == (False, None)
    assert given == refit and given["future_poisoning"]["passed"] and given["future_poisoning"]["n"] == len(pred)


def test_reused_predictions_still_catch_a_leaky_model():
    mod, lo = leaky_model(), Loader()
    pred, _ = runner.fold_predictions(mod, lo, FOLD)
    out = leakage.run_all("toy", mod, {"group_by": "none"}, FOLD, runner.score_fold(mod, lo, FOLD, pred), clean=pred)
    assert not out["future_poisoning"]["passed"]


def test_future_poisoning_and_timestamp_catch_a_leaky_model():
    mod, lo = leaky_model(), Loader()
    df, audit = runner.run_fold(mod, lo, FOLD)
    assert not audit["passes"], "the timestamp audit must see data after the decision date"
    clean = mod.predict(mod.fit(Loader(), FOLD), Loader(), FOLD)
    assert not leakage.future_poisoning(mod, FOLD, clean)["passed"]


def test_label_permutation_needs_the_hook():
    m = honest_model()
    no_hook = SimpleNamespace(fit=lambda loader, fold: {}, predict=m.predict, outcome=m.outcome)
    assert not leakage.label_permutation(no_hook, FOLD)["passed"]


def test_gate_is_strict_about_the_interval():
    ev = {"metric": "pearson_r", "point": 0.30, "baselines": {"last_season": {"value": 0.19, "paired": {"est": 0.11, "ci90": [-0.002, 0.216]}}}}
    assert not runner.gate(ev, {"beats_baseline": "last_season", "ci_excludes_zero": True})["passed"]
    assert runner.gate(ev, {"beats_baseline": "last_season", "ci_excludes_zero": False})["passed"]
    ev_mae = {"metric": "mae", "point": 12.5, "baselines": {"elo": {"value": 12.7, "paired": {"est": -0.13, "ci90": [-0.20, -0.07]}}}}
    assert runner.gate(ev_mae, {"beats_baseline": "elo", "ci_excludes_zero": True})["passed"]


def test_no_worse_than_gate_reads_the_worse_end_of_the_interval():
    """REV-8: log loss lower is better, so a difference (model minus baseline) of +0.015 at its worst is within 0.02."""
    ev = {"metric": "log_loss", "point": 0.566, "baselines": {"seed": {"value": 0.579, "paired": {"est": -0.013, "ci90": [-0.036, 0.015]}}}}
    g = runner.gate(ev, {"no_worse_than": "seed", "margin": 0.02})
    assert g["passed"] and abs(g["per_baseline"]["seed"]["ci90_low"] + 0.015) < 1e-12 and abs(g["gap"] - 0.013) < 1e-12
    ev["baselines"]["seed"]["paired"]["ci90"] = [-0.01, 0.025]
    assert not runner.gate(ev, {"no_worse_than": "seed", "margin": 0.02})["passed"]
    with pytest.raises(ValueError):
        runner.gate(ev, {"no_worse_than": "seed", "margin": 0.02, "beats_baseline": "seed"})


def test_no_worse_than_gate_can_also_ask_for_better_calibrated_favorites():
    ev = {"metric": "brier", "point": 0.034, "baselines": {"champion": {"value": 0.0344, "paired": {"est": -0.0004, "ci90": [-0.001, 0.0002]}}},
          "favorite_calibration": {"point": 0.029, "champion": 0.037}}
    g = {"no_worse_than": "champion", "margin": 0.0005, "favorites_better_calibrated": True}
    assert runner.gate(ev, g)["passed"]
    ev["favorite_calibration"]["point"] = 0.04
    r = runner.gate(ev, g)
    assert not r["passed"] and r["checks"] == {"no_worse_than": True, "favorites_better_calibrated": False}


def test_favorite_calibration_reads_only_the_favorites():
    p = [0.1, 0.2, 0.85, 0.85, 0.97, 0.97]
    y = [1, 1, 1, 0, 1, 1]                      # the underdogs' misses don't count
    assert abs(metrics.favorite_calibration(p, y) - (2 * 0.35 + 2 * 0.03) / 4) < 1e-12


def test_gate_against_several_baselines_needs_every_one():
    ev = {"metric": "recall", "point": 0.30, "baselines": {
        "a": {"value": 0.20, "paired": {"est": 0.10, "ci90": [0.04, 0.16]}},
        "b": {"value": 0.27, "paired": {"est": 0.03, "ci90": [-0.01, 0.07]}}}}
    assert runner.gate(ev, {"beats_baseline": ["a"], "ci_excludes_zero": True})["passed"]
    g = runner.gate(ev, {"beats_baseline": ["a", "b"], "ci_excludes_zero": True})
    assert not g["passed"] and g["gap"] == 0.03 and g["per_baseline"]["b"]["ci90_low"] == -0.01


def test_recall_metric_and_training_cutoff():
    assert metrics.recall([1.0, 0.5, 0.0, 0.9], [1, 1, 1, 0]) == 0.5          # mean credit over the positive rows
    assert metrics.higher_is_better("recall")
    f = season_folds(2023, 2023, train_window=1, decision_month_day="05-01", train_until_month_day="05-01")[0]
    assert f.train_until == pd.Timestamp("2023-05-01") and f.decision_date == pd.Timestamp("2023-05-01")
    assert season_folds(2023, 2023, train_window=1)[0].train_until == pd.Timestamp("2021-12-31 23:59:59")
    # a season named for the year it ends (college basketball): training stops before it starts, in the year before
    b = season_folds(2026, 2026, None, "05-01", predictor_lag=0, train_until_month_day="-1:10-31", resolve_month_day="05-01", first_train=2021)[0]
    assert b.train_until == pd.Timestamp("2025-10-31") and b.train_seasons == (2021, 2022, 2023, 2024, 2025)
    assert b.decision_date == b.resolve_after == pd.Timestamp("2026-05-01")


def test_ci_compares_a_fast_run_with_the_same_fold():
    full = {"kind": "full", "folds": [2021, 2022], "evaluation": {"metric": "recall", "point": 0.15, "by_fold": {"2021": 0.18, "2022": 0.12}}}
    fast = {"kind": "fast", "folds": [2022], "evaluation": {"metric": "recall", "point": 0.12}, "leakage": {}, "gate": {"passed": True}}
    m = SimpleNamespace(card={"backtest": {}, "experimental": None})
    assert ci.comparable_point(fast, full) == 0.12
    assert ci.judge(m, fast, full) == (True, [])                       # not "worse than 0.15": that's two folds pooled
    old = {"kind": "full", "folds": [2021, 2022], "evaluation": {"metric": "recall", "point": 0.15}}
    ok, notes = ci.judge(m, fast, old)                                   # older report without per-fold scores
    assert ok and "skipped" in notes[0]
    assert ci.comparable_point({**fast, "evaluation": {"metric": "recall", "point": 0.10}}, full) == 0.12
    assert not ci.judge(m, {**fast, "evaluation": {"metric": "recall", "point": 0.10}}, full)[0]


def test_paired_bootstrap_is_seeded_and_blocked():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"entity_id": np.repeat(range(50), 3), "y": rng.normal(size=150)})
    df["a"], df["b"] = df["y"] + rng.normal(0, 0.5, 150), rng.normal(size=150)
    r1 = metrics.paired_bootstrap(df, "pearson_r", "a", "b", "y", "entity_id", n=300)
    r2 = metrics.paired_bootstrap(df, "pearson_r", "a", "b", "y", "entity_id", n=300)
    assert r1 == r2 and r1["blocks"] == 50 and r1["ci90"][0] > 0


def _stamp(days_ago: float) -> str:
    from datetime import UTC, datetime, timedelta
    return (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _toy_card(tmp_path, **extra):
    import yaml
    d = tmp_path / "models" / "test" / "toy"
    (d / "backtest").mkdir(parents=True, exist_ok=True)
    card = {"name": "toy", "title": "Toy", "sport": "test", "status": "champion", "version": "1.0.0"} | extra
    (d / "card.yml").write_text(yaml.safe_dump(card), encoding="utf-8")
    return d


def _toy_report(d, version: str, days_ago: float | None, passed: bool = True) -> None:
    import json
    rep = {"version": version, "passed": passed, "folds": [2026], "revision_safe": False, "gate": {"passed": passed},
           "leakage": {"timestamp": {"passed": True}},
           "evaluation": {"metric": "pearson_r", "n": 10, "point": 0.2, "baselines": {
               "published": {"value": 0.0, "paired": {"est": 0.2, "ci90": [0.1, 0.3]}}}}}
    rep |= {"ran_at": "unknown   "} if days_ago is None else {"ran_at": _stamp(days_ago)}
    (d / "backtest" / f"{version}.json").write_text(json.dumps(rep), encoding="utf-8")


def test_publish_gate_needs_a_recent_backtest(tmp_path, monkeypatch):
    """A5-next: a pass older than the limit doesn't count, and the export stops."""
    from backtest.gate import MAX_AGE_DAYS, BacktestRequired, require_passing, status
    from sparvi import registry
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    d = _toy_card(tmp_path)
    _toy_report(d, "1.0.0", MAX_AGE_DAYS - 1)
    assert require_passing("toy", root=tmp_path) == {"model": "toy", "version": "1.0.0", "state": "validated", "report": "1.0.0.json"}
    _toy_report(d, "1.0.0", MAX_AGE_DAYS + 1)
    st = status("toy", tmp_path)
    assert st["state"] == "blocked" and st["stale"] and f"{MAX_AGE_DAYS + 1} days ago" in st["reason"]
    with pytest.raises(BacktestRequired, match="last ran"):
        require_passing("toy", root=tmp_path)
    assert registry.site_numbers(tmp_path)["toy_status"] == "backtest out of date"
    _toy_report(d, "1.0.0", None)                                        # a report without a run date is not current
    with pytest.raises(BacktestRequired, match="no run date"):
        require_passing("toy", root=tmp_path)
    # nothing is published from a pull request's checks, and the one that repairs the backtest must be able to pass
    _toy_report(d, "1.0.0", MAX_AGE_DAYS + 1)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    assert require_passing("toy", root=tmp_path)["state"] == "validated"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    with pytest.raises(BacktestRequired):
        require_passing("toy", root=tmp_path)


def test_stale_backtest_with_a_candidate_or_an_experimental_flag(tmp_path, monkeypatch):
    from backtest.gate import MAX_AGE_DAYS, BacktestRequired, require_passing
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    # While a candidate is tested, the weekly run rewrites the candidate's report: the newer date counts...
    d = _toy_card(tmp_path, backtest={"candidate": "2.0.0"})
    _toy_report(d, "1.0.0", MAX_AGE_DAYS + 20)
    _toy_report(d, "2.0.0", 2, passed=False)
    assert require_passing("toy", root=tmp_path)["state"] == "validated"
    _toy_report(d, "2.0.0", MAX_AGE_DAYS + 3)
    with pytest.raises(BacktestRequired, match=f"{MAX_AGE_DAYS + 3} days ago"):
        require_passing("toy", root=tmp_path)
    # ...but a candidate's pass never stands in for the published version's own
    _toy_report(d, "1.0.0", 1, passed=False)
    _toy_report(d, "2.0.0", 1)
    with pytest.raises(BacktestRequired, match="failed its gate"):
        require_passing("toy", root=tmp_path)
    # a model flagged experimental publishes with its label, stale pass or not
    d = _toy_card(tmp_path, experimental="old test")
    _toy_report(d, "1.0.0", MAX_AGE_DAYS + 5)
    assert require_passing("toy", root=tmp_path)["state"] == "experimental"


def test_a_restated_pass_keeps_a_flagged_card_experimental(tmp_path, monkeypatch):
    """Matt, Dec 10 2026: a card with `restated_stays_experimental` keeps its experimental label while its passing report
    only restates a stored result; a run of the folds validates it, and a card without the flag is validated as before."""
    import json

    from backtest.gate import require_passing
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)

    def kind(d, k):
        f = d / "backtest" / "1.0.0.json"
        f.write_text(json.dumps(json.loads(f.read_text(encoding="utf-8")) | {"kind": k}), encoding="utf-8")

    d = _toy_card(tmp_path, experimental="the served model is not the tested one", restated_stays_experimental=True)
    _toy_report(d, "1.0.0", 1)
    kind(d, "stored")
    st = require_passing("toy", root=tmp_path)
    assert st["state"] == "experimental" and st["reason"] == "the served model is not the tested one"
    kind(d, "folds")
    assert require_passing("toy", root=tmp_path)["state"] == "validated"
    d = _toy_card(tmp_path, experimental="the served model is not the tested one")
    _toy_report(d, "1.0.0", 1)
    kind(d, "stored")
    assert require_passing("toy", root=tmp_path)["state"] == "validated"


def test_only_the_share_card_keeps_a_restated_pass_experimental():
    """The flag is set where Matt decided it (cfb_player_share 2.0.0); the other stored-result cards stay as decided on
    Dec 9 ("validated stands"). Adding it to another card is his decision, and this test changes with it."""
    from sparvi import registry
    flagged = sorted(m.name for m in registry.models() if m.card.get("restated_stays_experimental"))
    assert flagged == ["cfb_player_share"]
    assert all(registry.get(n).card.get("experimental") for n in flagged)


def test_publish_gate(tmp_path):
    import json

    import yaml

    from backtest.gate import BacktestRequired, require_passing
    from sparvi import registry
    d = tmp_path / "models" / "test" / "toy"
    (d / "backtest").mkdir(parents=True)
    (tmp_path / "toy.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "m.json").write_text('{"mae": 1.0}', encoding="utf-8")
    card = {"name": "toy", "title": "Toy", "sport": "test", "status": "champion", "version": "1.0.0", "code": ["toy.py"],
            "validation": {"file": "m.json", "metrics": {"mae": "mae"}},
            "eval": {"set": "s", "set_keys": {}, "primary": "mae", "higher_is_better": False}}
    (d / "card.yml").write_text(yaml.safe_dump(card), encoding="utf-8")
    with pytest.raises(BacktestRequired):
        require_passing("toy", root=tmp_path)                               # no backtest, not flagged
    (d / "backtest" / "1.0.0.json").write_text(json.dumps({"version": "1.0.0", "passed": False}), encoding="utf-8")
    with pytest.raises(BacktestRequired, match="failed its gate"):
        require_passing("toy", root=tmp_path)
    card["experimental"] = "not yet validated"
    (d / "card.yml").write_text(yaml.safe_dump(card), encoding="utf-8")
    assert require_passing("toy", root=tmp_path)["state"] == "experimental"
    (d / "backtest" / "1.0.0.json").write_text(json.dumps({"version": "1.0.0", "passed": True, "ran_at": _stamp(0)}), encoding="utf-8")
    assert require_passing("toy", root=tmp_path)["state"] == "validated"
    (d / "backtest" / "1.0.0.json").write_text(json.dumps({"version": "0.9.0", "passed": True, "ran_at": _stamp(0)}), encoding="utf-8")
    del card["experimental"]
    (d / "card.yml").write_text(yaml.safe_dump(card), encoding="utf-8")
    with pytest.raises(BacktestRequired):
        require_passing("toy", root=tmp_path)                               # a report for another version doesn't count
    assert registry.get("toy", tmp_path).version == "1.0.0"


def test_model_code_reads_data_only_through_the_loader():
    """PLAN-backtest §2: no direct raw-table reads in models/ (or a future features/)."""
    import re

    from sparvi.config import ROOT
    bad = []
    model_code = [ROOT / "cfb" / "fit" / "model.py"]          # feature code that lives beside its sport
    for p in list((ROOT / "models").rglob("*.py")) + list((ROOT / "features").rglob("*.py") if (ROOT / "features").exists() else [])             + [q for q in model_code if q.exists()]:
        text = p.read_text(encoding="utf-8")
        for pat in (r"read_parquet\(", r"read_csv\(", r"\bRAW\b", r"data/raw", r"duckdb\.(sql|connect)\("):
            if re.search(pat, text):
                bad.append(f"{p.relative_to(ROOT)}: {pat}")
    assert not bad, "read through backtest.asof.Loader instead:\n" + "\n".join(bad)


def _toy_perm(signal: float):
    """A model whose shuffled-label predictions correlate with the outcome by `signal` (a leak) plus seed noise."""
    ids = [f"e{i}" for i in range(200)]
    y = np.random.default_rng(0).normal(size=200)

    def fit(loader, fold, permute_seed=None):
        return {"seed": permute_seed}

    def predict(fitted, loader, fold):
        noise = np.random.default_rng(fitted["seed"] or 0).normal(size=200)
        return pd.DataFrame({"entity_id": ids, "point": signal * y + noise})

    return SimpleNamespace(fit=fit, predict=predict, outcome=lambda loader, fold: pd.DataFrame({"entity_id": ids, "y": y}))


def test_label_permutation_over_several_seeds():
    """permutation_seeds (Matt, Nov 15): the mean shuffled-label r across seeds must include zero; a leak present in
    every seed still fails."""
    spec = {"primary_metric": "pearson_r", "permutation_seeds": 10}
    clean = leakage.label_permutation(_toy_perm(0.0), FOLD, spec=spec)
    assert clean["passed"] is True and clean["seeds"] == 10 and len(clean["r_by_seed"]) == 10
    assert leakage.label_permutation(_toy_perm(0.5), FOLD, spec=spec)["passed"] is False


def _toy_loss_perm(shared_sd: float, leak: float = 0.0):
    """A shuffled-label model for an error metric. Every shuffle's fit is off by one amount all test rows share (a
    random slope on a real predictor x), which is what a regression fit to noise does. `leak` is skill that survives
    the shuffle in every seed."""
    n = 400
    ids = [f"e{i}" for i in range(n)]
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    y = 0.6 * x + rng.normal(size=n)

    def fit(loader, fold, permute_seed=None):
        return {"slope": np.random.default_rng(permute_seed).normal(0.0, shared_sd)}

    def predict(fitted, loader, fold):
        return pd.DataFrame({"entity_id": ids, "point": (fitted["slope"] + leak) * x, "flat": 0.0})

    return SimpleNamespace(fit=fit, predict=predict, outcome=lambda loader, fold: pd.DataFrame({"entity_id": ids, "y": y}))


def test_loss_permutation_counts_the_chance_in_the_shuffles():
    """A5-PERM: with a handful of shuffles whose errors every row shares, the average can beat the null by chance. The
    rows-only bootstrap called that a leak for some seeds; the interval that also counts shuffle-to-shuffle variance
    does not, and a real leak still fails."""
    spec = {"primary_metric": "rmse", "permutation_seeds": 5, "null_baseline": "flat"}
    clean = [leakage.label_permutation(_toy_loss_perm(0.08), FOLD, seed=s, n_boot=300, spec=spec) for s in range(1, 41)]
    assert all(r["passed"] for r in clean), [r["per_seed"] for r in clean if not r["passed"]]
    # the old interval (rows only) is still reported, and on this toy it would have failed at least one clean seed
    assert any(r["ci90_rows_only"][1] < 0 for r in clean)
    for r in clean:
        assert r["ci90"][0] <= r["ci90_rows_only"][0] and r["ci90"][1] >= r["ci90_rows_only"][1] and r["half_width_shuffles"] > 0
    leaky = [leakage.label_permutation(_toy_loss_perm(0.08, leak=0.4), FOLD, seed=s, n_boot=300, spec=spec) for s in range(1, 41)]
    assert not any(r["passed"] for r in leaky)


def test_gate_in_every_segment():
    """pass_gate.each_segment (CFB-PROJ, Matt): one weak segment fails the model even if the pooled rows pass."""
    rng = np.random.default_rng(3)
    rows = []
    for seg, skill in (("QB", 0.8), ("RB", 0.8), ("TE", 0.0)):
        y = rng.normal(size=300)
        base = y * 0.3 + rng.normal(size=300)
        rows.append(pd.DataFrame({"seg": seg, "y": y, "point": y * skill + rng.normal(size=300) * 0.5, "carry": base,
                                  "player": [f"{seg}{i}" for i in range(300)], "fold": 2021}))
    df = pd.concat(rows, ignore_index=True)
    spec = {"primary_metric": "pearson_r", "baselines": ["carry"], "block": "player", "segment": "seg", "bootstrap": 300}
    ev = runner.evaluate(df, spec)
    assert set(ev["segments"]) == {"QB", "RB", "TE"}
    g = {"beats_baseline": ["carry"], "ci_excludes_zero": True}
    assert runner.gate_all(ev, g)["passed"]                                   # pooled: passes
    each = runner.gate_all(ev, {**g, "each_segment": True})
    assert not each["passed"] and each["checks"] == {"QB": True, "RB": True, "TE": False}


def test_not_applicable_needs_a_reason_and_never_waives_timing():
    """A card may declare label permutation not applicable only with a written reason; timing tests can't be waived."""
    ok = leakage.not_applicable("label_permutation", {"label_permutation": "structural model: skill comes from roster composition"})
    assert ok["passed"] is True and "roster" in ok["not_applicable"]
    assert leakage.not_applicable("label_permutation", {"label_permutation": ""})["passed"] is False
    assert leakage.not_applicable("future_poisoning", {"future_poisoning": "a long enough reason to pass the length check"})["passed"] is False
    assert leakage.not_applicable("label_permutation", {}) is None


def test_ci_runs_only_the_models_a_change_touches():
    """backtest.ci --changed (Matt, Nov 16): a PR runs the backtests of the models whose code or folder it touches;
    harness files run every model; site files and committed reports run none."""
    pick = lambda files: ci.selected(files)  # noqa: E731
    names = lambda files: sorted(m.name for m in pick(files))  # noqa: E731
    assert names(["site/index.qmd", "README.md"]) == []
    assert names(["models/cfb/system_fit/backtest/1.1.8.json", "backtest/runs/runs.jsonl"]) == []
    assert names(["cfb/proj/pit.py"]) == ["cfb_player_projection"]
    assert names(["baseball/pitch_quality/train.py"]) == ["location_plus", "pitching_plus", "stuff_plus"]
    assert names(["baseball/aaa_translation/develop.py"]) == ["aaa_translation"]      # the candidate's code (M5-EB)
    assert "cfb_player_profile" in names(["cfb/profile/features.yml"]) and "stuff_plus" not in names(["cfb/profile/features.yml"])
    assert pick(["backtest/leakage.py"]) is None and pick(["uv.lock"]) is None
    assert pick(["ingest/snapshot.py"]) is None                 # the table definitions, with nothing to compare them with


def test_a_new_table_runs_its_own_sports_models_only():
    """BT-CI-FAST: every sport's raw tables are defined in ingest/snapshot.py. Given the file before and after, a
    change inside one sport's definitions selects that sport's models; a change anywhere else selects every model."""
    src = (ROOT / "ingest" / "snapshot.py").read_text(encoding="utf-8")
    assert ci.table_sports(src, src) == set()
    assert ci.table_sports(src, "# a comment\n" + src) == set()                       # comments and layout do not count
    inside = lambda fn: src.replace(f"def {fn}(", f"def {fn}(__probe, ", 1)  # noqa: E731
    assert ci.table_sports(src, inside("cfb_extra_tables")) == {"cfb"}                # reached from cfb_tables
    assert ci.table_sports(src, inside("_coach_available")) == {"cfb"}                # a date rule only CFB tables use
    assert ci.table_sports(src, inside("baseball_tables")) == {"baseball"}
    assert ci.table_sports(src, inside("cbb_history_tables")) == {"cbb"}
    assert ci.table_sports(src, inside("main")) is None                               # the command line: everything
    assert ci.table_sports(src, src.replace("import argparse", "import argparse, os", 1)) is None
    assert ci.table_sports(src, src.replace('"nfl": nfl_tables, ', "", 1)) is None    # the set of sports changed
    assert ci.table_sports(src, "def broken(:") is None and ci.table_sports("x = 1", src) is None

    names = lambda new, files: sorted(m.name for m in ci.selected(files, None, src, new))  # noqa: E731
    cfb = ["cfb_defender_profile", "cfb_player_profile", "cfb_player_projection", "cfb_player_share", "cfb_system_fit"]
    assert names(inside("cfb_extra_tables"), ["ingest/snapshot.py", "cfb/research/store.py"]) == cfb
    assert names(src, ["ingest/snapshot.py"]) == []                                   # a comment-only edit: nothing
    assert names(inside("cfb_extra_tables"), ["ingest/snapshot.py", "baseball/aaa_translation/develop.py"]) == ["aaa_translation", *cfb]
    assert ci.selected(["ingest/snapshot.py", "backtest/runner.py"], None, src, src) is None    # a harness file still wins
    assert ci.selected(["ingest/snapshot.py"], None, src, inside("main")) is None


def test_the_merged_summary_blocks_on_a_failed_or_missing_model(tmp_path, monkeypatch, capsys):
    """BT-CI-FAST: one job per model writes its result; the last job reads them all. A model that blocked, or one that
    was meant to run and left no result, fails the check, and the summary names it."""
    row = lambda n, ci_: {"model": n, "version": "1.0.0", "kind": "fast", "metric": "pearson_r", "now": "0.5000", "prev": "0.5000",  # noqa: E731
                          "edge": "x: +0.0100 (+0.001 to +0.020)", "gate": "pass", "leakage": "pass", "status": "passing", "ci": ci_}
    good = {"model": "a", "ok": True, "row": row("a", "ok"), "notes": []}
    bad = {"model": "b", "ok": False, "row": row("b", "BLOCK"), "notes": ["**b**: leakage test failed: timestamp"]}
    md, ok = ci.summary([good], ["a"], ["a", "b", "c"], ["z"])
    assert ok and "| a |" in md and "Not run (this change doesn't touch them): b, c." in md and "A5-port): z." in md
    md, ok = ci.summary([bad, good], ["a", "b"], ["a", "b"], [])
    assert not ok and md.index("| a |") < md.index("| b |") and "leakage test failed" in md      # in the order selected
    md, ok = ci.summary([good], ["a", "b"], ["a", "b"], [])
    assert not ok and "**b**: no result" in md

    for name, r in (("backtest-a", good), ("backtest-b", bad)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps(r), encoding="utf-8")
    (tmp_path / "backtest-a" / "runs.jsonl").write_text("{}\n", encoding="utf-8")       # not a result: ignored
    out = tmp_path / "summary.md"
    monkeypatch.setattr("sys.argv", ["ci", "--merge", str(tmp_path), "--ran", "a,b", "--summary", str(out)])
    assert ci.main() == 1 and "| b |" in out.read_text(encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["ci", "--merge", str(tmp_path), "--ran", "a", "--summary", str(out)])
    assert ci.main() == 0 and "| b |" not in out.read_text(encoding="utf-8")
    capsys.readouterr()


def test_partial_r_is_reported_with_an_interval():
    """LOC-TYPE: a grade that adds to a baseline has a partial r above zero; a noisy copy of the baseline doesn't."""
    rng = np.random.default_rng(0)
    z, extra = rng.normal(size=400), rng.normal(size=400)
    df = pd.DataFrame({"entity_id": range(400), "stuff": z, "y": z + extra + rng.normal(size=400)})
    df["adds"], df["copy"] = extra + rng.normal(0, 0.5, 400), z + rng.normal(0, 0.5, 400)
    a = metrics.partial_bootstrap(df, "adds", "stuff", "y", "entity_id", n=300)
    b = metrics.partial_bootstrap(df, "copy", "stuff", "y", "entity_id", n=300)
    assert a == metrics.partial_bootstrap(df, "adds", "stuff", "y", "entity_id", n=300) and a["ci90"][0] > 0
    assert b["ci90"][0] < 0 < b["ci90"][1] and abs(b["est"]) < 0.1
    spec = {"primary_metric": "pearson_r", "baselines": ["stuff"], "report_partial_given": "stuff", "bootstrap": 100}
    ev = runner.evaluate(df.rename(columns={"adds": "point"}).assign(fold=1), spec)
    assert ev["partial_r"]["given"] == "stuff" and ev["partial_r"]["est"] == a["est"]


def test_partial_gate_asks_what_the_grade_adds():
    """A5-port-PITCHING: the gate passes a grade that knows something the named column doesn't, and fails a noisy copy
    of that column even though the copy predicts the outcome well on its own."""
    rng = np.random.default_rng(0)
    z, extra = rng.normal(size=400), rng.normal(size=400)
    df = pd.DataFrame({"entity_id": range(400), "stuff": z, "y": z + extra + rng.normal(size=400), "fold": 1})
    spec = {"primary_metric": "pearson_r", "baselines": ["stuff"], "bootstrap": 300,
            "pass_gate": {"partial_given": "stuff", "ci_excludes_zero": True}}
    adds = runner.evaluate(df.assign(point=extra + rng.normal(0, 0.5, 400)), spec)
    copy = runner.evaluate(df.assign(point=z + rng.normal(0, 0.5, 400)), spec)
    g = runner.gate(adds, spec["pass_gate"])
    assert g["passed"] and g["partial"]["given"] == "stuff" and g["gap"] == adds["partial_r"]["est"] and g["partial"]["ci90_low"] > 0
    assert copy["point"] > 0.4 and not runner.gate(copy, spec["pass_gate"])["passed"]
    # an interval that reaches zero fails the strict form and passes the lenient one
    ev = {"metric": "pearson_r", "point": 0.3, "baselines": {}, "partial_r": {"given": "stuff", "est": 0.09, "ci90": [-0.01, 0.18]}}
    assert not runner.gate(ev, {"partial_given": "stuff", "ci_excludes_zero": True})["passed"]
    assert runner.gate(ev, {"partial_given": "stuff"})["passed"]
    # the block can't name two columns, and the gate is one kind or the other
    with pytest.raises(ValueError):
        runner.evaluate(df.assign(point=z, other=z), {**spec, "report_partial_given": "other"})
    with pytest.raises(ValueError):
        runner.gate(ev, {"partial_given": "stuff", "beats_baseline": "stuff"})
    with pytest.raises(ValueError):
        runner.gate(ev, {"partial_given": "last_season"})


def test_a_candidate_report_never_validates_the_published_version(tmp_path):
    """LOC-TYPE: a block with `candidate` writes its report under that version, so the champion stays experimental."""
    import json

    import yaml

    from backtest.gate import status
    from sparvi import registry
    d = tmp_path / "models" / "test" / "toy"
    (d / "backtest").mkdir(parents=True)
    card = {"name": "toy", "title": "Toy", "sport": "test", "status": "champion", "version": "1.0.0", "experimental": "old test",
            "backtest": {"candidate": "2.0.0", "vault": {}}}
    (d / "card.yml").write_text(yaml.safe_dump(card), encoding="utf-8")
    m = registry.get("toy", tmp_path)
    assert runner.tested_version(m) == "2.0.0" and ci.last_report(m) is None
    rep = {"version": "2.0.0", "passed": True, "ran_at": _stamp(1), "folds": [2026], "revision_safe": False,
           "gate": {"passed": True}, "leakage": {"timestamp": {"passed": True}},
           "evaluation": {"metric": "pearson_r", "n": 10, "point": 0.2, "baselines": {
               "published": {"value": 0.0, "paired": {"est": 0.2, "ci90": [0.1, 0.3]}}}}}
    (d / "backtest" / "2.0.0.json").write_text(json.dumps(rep), encoding="utf-8")
    assert ci.last_report(m)["version"] == "2.0.0"
    assert status("toy", tmp_path)["state"] == "experimental"             # the published 1.0.0 has no report of its own
    text = registry.site_numbers(tmp_path)["toy_backtest"]
    assert text.startswith("Backtest of the proposed v2.0.0 (not the published version)")
    # Once the candidate is the published version, the page says which part of the model the test covers (M5-EB: the
    # small-sample line passed; the line for 150+ was never in the harness).
    card["version"], card["backtest"]["covers"] = "2.0.0", "the small part only"
    (d / "card.yml").write_text(yaml.safe_dump(card), encoding="utf-8")
    assert status("toy", tmp_path)["state"] == "validated"
    assert registry.site_numbers(tmp_path)["toy_status"] == "validated in the backtest harness: the small part only"


def _toy_pitches(level, season, batters, rng, start="04-01"):
    """One-pitch plate appearances: each batter bats once a day for 80 days."""
    days = pd.date_range(f"{season}-{start}", periods=80)
    n = len(batters) * len(days)
    k = rng.random(n) < 0.25
    return pd.DataFrame({
        "game_pk": np.arange(n) + season * 1_000_000 + (0 if level == "aaa" else 500_000), "game_date": np.repeat(days, len(batters)),
        "game_year": season, "game_type": "R", "pitcher": 900_000 + rng.integers(0, 40, n) + (0 if level == "aaa" else 100),
        "batter": np.tile(batters, len(days)), "at_bat_number": 1, "pitch_number": 1, "zone": rng.integers(1, 15, n).astype(float),
        "description": np.where(k, "swinging_strike", "hit_into_play"), "events": np.where(k, "strikeout", "field_out"),
        "launch_speed": np.where(k, np.nan, rng.normal(90, 8, n)), "estimated_woba_using_speedangle": np.where(k, np.nan, rng.random(n)),
        "woba_value": np.where(k, 0.0, rng.random(n)), "woba_denom": 1.0, "plate_x": rng.normal(0, 0.8, n), "plate_z": rng.normal(2.5, 0.8, n)})


def test_translation_candidates_read_no_outcome_and_nothing_after_the_call_up():
    """M5-EB: a within-season prediction is made on the day of the call-up, a date the harness's one-date-per-fold
    checks can't see. The module's own rule: from the outcome season's MLB pitches only what defines a first game, and
    no Triple-A pitch on or after it."""
    mod = runner.load_module("models/baseball/aaa_translation/backtest.py")
    t, rng = SEASON, np.random.default_rng(3)
    batters = np.arange(1, 9)
    aaa, prev = _toy_pitches("aaa", t, batters, rng), _toy_pitches("aaa", t - 1, batters, rng)
    mlb = _toy_pitches("mlb", t, batters, rng, start="06-10")            # everyone's first MLB game: June 10
    debut = pd.Timestamp(f"{t}-06-10")
    heights = pd.DataFrame({"batter": batters, "height_in": 72.0})

    class Fake:
        def __init__(self, tables):
            self.tables, self.asked = tables, {}

        def load(self, table, as_of, columns=None):
            self.asked[table] = columns
            d = self.tables[table]
            return d[columns].reset_index(drop=True) if columns else d.reset_index(drop=True)

    fold = SimpleNamespace(test_season=t, decision_date=pd.Timestamp(f"{t}-12-31"))
    names = {f"statcast_aaa_{t}": aaa, f"statcast_aaa_{t - 1}": prev, f"statcast_mlb_{t}": mlb, "batter_heights": heights}
    clean = Fake(names)
    a = mod._candidates(clean, fold)
    hit = a[a["side"].eq("hitter")]
    assert set(hit["cohort"]) == {"across", "within"} and (hit[hit["cohort"].eq("within")]["pa"] == 70).all()   # Apr 1 - Jun 9
    assert clean.asked[f"statcast_mlb_{t}"] == mod.DEBUT_COLS
    assert not {"events", "launch_speed", "woba_value", "estimated_woba_using_speedangle", "plate_x", "plate_z", "zone"} & set(mod.DEBUT_COLS)

    def scramble(d, late):
        d = d.copy()
        d.loc[late, "description"] = "hit_into_play"
        d.loc[late, "events"] = "home_run"
        d.loc[late, ["launch_speed", "woba_value", "estimated_woba_using_speedangle", "plate_x", "plate_z"]] = 1e6
        return d

    after = pd.to_datetime(aaa["game_date"]) >= debut
    b = mod._candidates(Fake(names | {f"statcast_aaa_{t}": scramble(aaa, after), f"statcast_mlb_{t}": scramble(mlb, mlb.index >= 0)}), fold)
    hb = b[b["side"].eq("hitter")]
    pd.testing.assert_frame_equal(hit.reset_index(drop=True), hb.reset_index(drop=True))
    c = mod._candidates(Fake(names | {f"statcast_aaa_{t}": scramble(aaa, ~after)}), fold)         # the test can see a change
    assert not c[c["side"].eq("hitter") & c["cohort"].eq("within")]["k_pct"].equals(hit[hit["cohort"].eq("within")]["k_pct"])


def test_small_sample_translation_formula_and_committed_constants():
    """M5-EB 2.0.0: the constants the site applies. A rate from few plate appearances is pulled most of the way to the
    Triple-A mean, one from many hardly at all; the range widens as the sample shrinks; and the published file carries
    exactly the committed constants (the pages apply the same formula: tests/test_site.py compares the two)."""
    import json
    import sys

    from sparvi.config import ROOT
    sys.path.insert(0, str(ROOT / "baseball" / "aaa_translation"))
    import small_sample
    P = json.loads(small_sample.PARAMS.read_text(encoding="utf-8"))
    c = P["hitter"]["k_pct"]
    x = c["mean"] + 0.10
    t, half = small_sample.apply(c, [x, x, x], [1, P["min_pa"], 100000])
    at_mean = c["intercept"] + c["slope"] * c["mean"]
    assert abs(t[0] - at_mean) < 0.2 * abs(t[2] - at_mean) and at_mean < t[1] < t[2]
    assert abs(t[2] - (c["intercept"] + c["slope"] * x)) < 1e-3 and half[0] > half[1] > half[2] > 0
    assert P["max_pa"] == 149 and P["min_pa"] == 50
    pub = json.loads((ROOT / "site" / "data" / "baseball" / "translation_fits.json").read_text(encoding="utf-8"))
    assert pub["min_aaa"] == P["max_pa"] + 1
    for side in ("hitter", "pitcher"):
        assert set(pub["small"][side]) == set(P[side]) and not {"stuff_plus", "loc_plus", "pitching_plus", "rv_plus"} & set(P[side])
        for m, k in P[side].items():
            assert all(abs(pub["small"][side][m][f] - k[f]) < 1e-7 for f in ("mean", "k", "talent", "intercept", "slope", "base"))


def test_pitching_plus_module_fits_stuff_only_for_the_clean_run(monkeypatch, tmp_path):
    """A5-port-PITCHING: the gate needs Stuff+ fit on the same fold; the leakage refits check Pitching+'s own grade
    and skip that fit. Since LOC-STABLE part 2 the module tests a candidate training, written out in the module, and
    fits the 2.0.x training beside it on the clean run only. Training is stubbed: this checks the module's wiring."""
    mod = runner.load_module("models/baseball/pitching_plus/backtest.py")
    assert mod.CANDIDATE == (0.005, 20) and mod.V2 == (0.03, 10) and [f.name for f in mod.KEY_FILES] == ["backtest.py", "train.py", "features.py"]
    card = ci.registry.get("pitching_plus").card
    # 3.0.0 passed (Dec 10) and train.py trains it: the block tests the published version, with no candidate line.
    assert card["version"] == "3.0.0" and "candidate" not in card["backtest"] and card["backtest"]["candidate_training"].startswith("3.0.0")
    pitches = pd.DataFrame({"pitcher": [1] * 3 + [2] * 3, "game_year": 2025, "player_name": ["a"] * 3 + ["b"] * 3, "p_throws": "R",
                            "team": "X", "rv": [0.1, 0.2, 0.3, -0.1, -0.2, -0.3], "rv_x": 0.0})
    asked = []
    monkeypatch.setattr(mod, "_pitches", lambda loader, season, as_of: pitches.copy())
    monkeypatch.setattr(mod, "stored", lambda what, data, spec, fit, **k: fit())
    monkeypatch.setattr(mod, "_bag", lambda tr, setup: asked.append(setup) or {"pitching": {"scale": 2 if setup == mod.CANDIDATE else 3}})
    monkeypatch.setattr(mod, "fit_kinds", lambda tr, kinds: asked.append(list(kinds)) or dict.fromkeys(kinds))
    monkeypatch.setattr(mod, "bag_predict", lambda models, d, feats: d["rv"] * models["scale"])
    monkeypatch.setattr(mod, "predict_all", lambda models, d: [d.__setitem__({"stuff": "xrv"}[k], d["rv"] * 5) for k in models])
    monkeypatch.setattr(mod, "MIN_PITCHES", 3)
    fold = SimpleNamespace(train_seasons=[2023, 2024], train_until="2024-12-31", test_season=2026, decision_date="2026-03-01")
    clean = mod.predict(mod.fit(SimpleNamespace(poison=None), fold), None, fold)
    assert asked == [mod.CANDIDATE, ["stuff"], mod.V2]
    assert np.allclose(clean["point"], [40.0, -40.0]) and np.allclose(clean["v2_setup"], [60.0, -60.0]) and np.allclose(clean["stuff"], [100.0, -100.0])
    for fitted in (mod.fit(SimpleNamespace(poison=None), fold, permute_seed=1), mod.fit(SimpleNamespace(poison=object()), fold)):
        assert asked[-1] == mod.CANDIDATE and set(fitted) == {"candidate"}
        again = mod.predict(fitted, None, fold)
        assert again["point"].tolist() == clean["point"].tolist() and again["stuff"].isna().all() and again["v2_setup"].isna().all()


def test_a_harness_change_runs_every_model_unless_the_file_or_the_owner_narrows_it():
    """BT-CI-SCOPE (Matt, Dec 4 2026). The files that decide and report run one quick model; sparvi.toml runs the sports
    whose sections changed; every other harness file runs every model unless the owner's label names sports, and then
    those sports and any model whose own files changed run, and the summary says who narrowed it."""
    every = sorted(m.name for m in ci.registry.models() if "backtest" in m.card)
    names = lambda *a, **k: sorted(m.name for m in ci.selection(*a, **k)[0])  # noqa: E731
    cfb = sorted(n for n in every if n.startswith("cfb_"))
    # The default is unchanged for the files that can reach a model's numbers.
    for f in ("backtest/runner.py", "backtest/metrics.py", "backtest/leakage.py", "uv.lock", "ingest/common/asof.py", "sparvi/registry.py"):
        assert names([f]) == every and ci.selection([f])[1] == []
    # The files that decide and report: one quick model, and a note that says why.
    pick, notes = ci.selection(["backtest/ci.py", "backtest/gate.py"])
    assert [m.name for m in pick] == [ci.SMOKE] and "cannot change a model's numbers" in notes[0]
    assert names(["backtest/ci.py", "cfb/proj/pit.py"]) == sorted(["cfb_player_projection", ci.SMOKE])
    assert names(["backtest/ci.py", "backtest/runner.py"]) == every                          # with a file that can: every model
    # sparvi.toml: the sports whose sections changed; anything else in it, or no earlier version, is every model.
    toml = (ci.ROOT / "sparvi.toml").read_text(encoding="utf-8")
    assert "[cfb]" in toml and "[baseball]" in toml
    one = toml.replace("[cfb]", "[cfb]\nnew_setting = 1", 1)
    assert names(["sparvi.toml"], config_base=toml, config_now=one) == cfb
    assert names(["sparvi.toml"], config_base=toml, config_now=toml) == []
    assert names(["sparvi.toml"]) == every and names(["sparvi.toml"], config_base=toml, config_now="top = 1\n" + toml) == every
    assert names(["sparvi.toml"], config_base=toml, config_now=toml + "\n[soccer]\nseason = 2027\n") == every      # a section no model has
    assert names(["sparvi.toml"], config_base=toml, config_now="not toml [") == every
    # The owner's label narrows an every-model run, never a model's own change, and an unknown sport is ignored.
    pick, notes = ci.selection(["backtest/runner.py", "baseball/aaa_translation/develop.py"], scope=["cfb"], scope_by="matt")
    assert sorted(m.name for m in pick) == sorted([*cfb, "aaa_translation"])
    assert "Narrowed by label" in notes[0] and "matt set `backtest-scope:cfb`" in notes[0] and "stuff_plus" in notes[0] and "every model in full" in notes[0]
    assert names(["cfb/proj/pit.py"], scope=["nfl"]) == ["cfb_player_projection"]            # nothing to narrow
    pick, notes = ci.selection(["backtest/runner.py"], scope=["cfb", "hockey"])
    assert sorted(m.name for m in pick) == every and "ignored" in notes[0]
    assert ci.selected(["sparvi.toml"]) is None                                              # asked directly, the old answer


def test_a_block_with_a_stored_result_reports_the_record_and_fits_nothing():
    """runner.stored (Matt, Dec 4 2026): a version whose registered test was one opening of a sealed season reports
    that record: its evaluation, gate and verdict, with the record's hash. Here, the fit candidate's 2026 opening."""
    import hashlib
    from types import SimpleNamespace

    from backtest import runner
    from sparvi.config import ROOT
    rel = "cfb/research/output/vault_2026_first.json"
    rec = json.loads((ROOT / rel).read_text(encoding="utf-8"))["candidates"]["fit"]
    m = SimpleNamespace(name="cfb_system_fit", version="2.0.0", card={"backtest": {}})
    spec = {"preregistered_at": "2026-11-15", "stored_result": {"record": rel, "candidate": "fit"}}
    rep = runner.stored(m, spec)
    assert rep["kind"] == "stored" and rep["version"] == "2.0.0" and rep["folds"] == [2026] and rep["leakage"] == {}
    assert rep["passed"] is bool(rec["passed"]) and rep["evaluation"] == rec["evaluation"] and rep["gate"] == rec["gate"]
    assert rep["primary"]["point"] == rec["evaluation"]["point"] and set(rep["primary"]) >= set(rec["evaluation"]["baselines"])
    assert rep["stored"]["sha256"] == hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def test_a_stored_result_in_the_research_scorers_shape_is_restated_and_its_verdict_must_follow():
    """runner._research_scored (cfb_player_share 1.0.0): the share candidate's opening holds its score, each baseline's
    and the edges, not a harness evaluation. The report arranges them and computes nothing; a verdict the edges on
    record do not give is refused."""
    import copy
    from types import SimpleNamespace

    from backtest import runner
    from sparvi.config import ROOT
    rel = "cfb/research/output/vault_2026_first.json"
    rec = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    c = rec["candidates"]["share"]
    m = SimpleNamespace(name="cfb_player_share", version="1.0.0", card={"backtest": {}})
    spec = {"preregistered_at": "2026-12-02", "primary_metric": "spearman_r", "stored_result": {"record": rel, "candidate": "share"}}
    rep = runner.stored(m, spec)
    ev = rep["evaluation"]
    assert rep["kind"] == "stored" and rep["folds"] == [2026] and rep["passed"] is True and rep["gate"]["passed"] is True
    assert ev["point"] == c["within"] and ev["n"] == c["rows_scored"] and set(ev["baselines"]) == set(c["baselines"])
    for b, v in c["baselines"].items():
        assert ev["baselines"][b]["value"] == v["within"] and ev["baselines"][b]["paired"]["ci90"] == v["edge"]["ci90"]
        assert rep["gate"]["per_baseline"][b] == {"gap": v["edge"]["est"], "ci90_low": v["edge"]["ci90"][0]}
        assert rep["primary"][b] == v["within"]
    bad = copy.deepcopy(c)
    bad["baselines"]["continues"]["edge"]["ci90"][0] = -0.01               # an interval that reaches zero, and a pass claimed
    with pytest.raises(ValueError, match="does not follow"):
        runner._research_scored(bad, spec, 2026)


def test_a_stored_result_under_its_own_key_is_restated_as_the_candidates_are():
    """cfb_player_share 2.0.0: a test registered after the opening keeps its result under its own key (`entry`)."""
    from types import SimpleNamespace

    from backtest import runner
    rel = "cfb/research/output/vault_2026_share_back_first.json"
    m = SimpleNamespace(name="cfb_player_share", version="2.0.0", card={"backtest": {}})
    spec = {"preregistered_at": "2026-12-09", "primary_metric": "spearman_r", "stored_result": {"record": rel, "entry": "share_back"}}
    rep = runner.stored(m, spec)
    rec = json.loads((runner.ROOT / rel).read_text(encoding="utf-8"))
    assert rep["kind"] == "stored" and rep["passed"] == rec["share_back"]["passed"] is True
    assert rep["evaluation"]["point"] == rec["share_back"]["within"] and rep["stored"]["candidate"] == "share_back"
    assert rep["stored"]["run"] == rec["opening"]["run"] and set(rep["evaluation"]["baselines"]) == {"continues", "three_season", "translated"}
