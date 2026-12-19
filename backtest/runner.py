"""Run a model's pre-registered backtest (its card's `backtest:` block) through the harness.

    python -m backtest.runner stuff_plus            # full backtest of the current version
    python -m backtest.runner stuff_plus --fast     # the most recent fold(s) only (pull requests)

The model module implements fit(loader, fold), predict(fitted, loader, fold) -> entity_id, point,
<baselines...>, and outcome(loader, fold) -> entity_id, y; optionally secondary(scored rows) -> dict, aggregate
scores reported with the run and never gated. The harness owns the dates: a model only
ever sees data through the point-in-time loader, as of the dates in its fold, and the timestamp audit
fails the run if anything later slipped into a prediction.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from backtest import metrics, report
from backtest.asof import Loader
from backtest.splits import season_folds
from sparvi import registry
from sparvi.config import ROOT


def load_module(path: str):
    spec = importlib.util.spec_from_file_location(f"bt_{abs(hash(path))}", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def folds_for(spec: dict, fast: bool):
    s = spec["splits"]
    fs = season_folds(s["first_test"], s["last_test"], s.get("train_window"), s.get("decision", "03-01"), s.get("predictor_lag", 1),
                      s.get("train_until"), s.get("resolve"), s.get("first_train"))
    return fs[-s.get("fast_folds", 1):] if fast else fs


def fold_predictions(mod, loader: Loader, fold) -> tuple[pd.DataFrame, dict]:
    """Fit and predict one fold: the model's predictions (every entity, before outcomes are joined) and the timestamp audit."""
    start = len(loader.served)
    fitted = mod.fit(loader, fold)
    fit_max = loader.max_available_at(start)
    mid = len(loader.served)
    pred = mod.predict(fitted, loader, fold)
    pred_max = loader.max_available_at(mid)
    audit = {"fit_max_available_at": fit_max, "train_until": fold.train_until,
             "predict_max_available_at": pred_max, "decision_date": fold.decision_date,
             "passes": (fit_max is None or fit_max <= fold.train_until) and (pred_max is None or pred_max <= fold.decision_date)}
    return pred, audit


def score_fold(mod, loader: Loader, fold, pred: pd.DataFrame) -> pd.DataFrame:
    return pred.merge(mod.outcome(loader, fold), on="entity_id", how="inner").assign(fold=fold.test_season)


def run_fold(mod, loader: Loader, fold) -> tuple[pd.DataFrame, dict]:
    pred, audit = fold_predictions(mod, loader, fold)
    return score_fold(mod, loader, fold, pred), audit


def evaluate(df: pd.DataFrame, spec: dict, segments: bool = True) -> dict:
    """The primary metric and each baseline's paired comparison; with the spec's `segment` (a prediction column, e.g.
    position group), the same per segment under "segments". With the spec's `within` (columns of the scored rows, e.g.
    the fold and the profile component), the metric is taken inside each cell and averaged by rows (metrics.score_in),
    for the point, every baseline and the paired comparisons; the pooled figure is reported beside it."""
    metric = spec["primary_metric"]
    block = spec.get("block", "entity_id")
    within = spec.get("within")
    out = {"metric": metric, "n": int(len(df)), "point": metrics.score_in(df, metric, "point", "y", within), "baselines": {},
           "by_fold": {int(f): metrics.score_in(g, metric, "point", "y", within) for f, g in df.groupby("fold")}}
    if within:
        out["within"] = list(within)
        out["pooled"] = {"point": metrics.score(metric, df["point"], df["y"]), **{b: metrics.score(metric, df[b], df["y"]) for b in spec["baselines"]}}
    for b in spec["baselines"]:
        out["baselines"][b] = {"value": metrics.score_in(df, metric, b, "y", within),
                               "paired": metrics.paired_bootstrap(df.reset_index(drop=True), metric, "point", b, "y", block,
                                                                  n=spec.get("bootstrap", 2000), seed=spec.get("seed", 7), within=within)}
    # Pre-registered either way: reported beside the gate (Location+: `report_partial_given`), or the gate itself
    # (Pitching+: `pass_gate.partial_given`).
    given = {x for x in (spec.get("report_partial_given"), (spec.get("pass_gate") or {}).get("partial_given")) if x}
    if len(given) > 1:
        raise ValueError(f"report_partial_given and pass_gate.partial_given name different columns: {sorted(given)}")
    if given:
        out["partial_r"] = metrics.partial_bootstrap(df.reset_index(drop=True), "point", given.pop(), "y", block,
                                                     n=spec.get("bootstrap", 2000), seed=spec.get("seed", 7))
    if (spec.get("pass_gate") or {}).get("favorites_better_calibrated"):
        out["favorite_calibration"] = {c: metrics.favorite_calibration(df[c], df["y"]) for c in ["point", *spec["baselines"]]}
    noise = (spec.get("pass_gate") or {}).get("calibration_noise")
    if noise:   # F4's calibration gate: the ECE must sit below what perfect calibration shows on these rows by chance
        out["ece_noise"] = metrics.ece_noise(df["point"], q=noise.get("quantile", 0.9), draws=noise.get("draws", 2000),
                                             seed=spec.get("seed", 7))
    if segments and spec.get("segment"):
        out["segments"] = {str(k): evaluate(g.reset_index(drop=True), spec, segments=False) for k, g in df.groupby(spec["segment"])}
    return out


def gate(ev: dict, g: dict) -> dict:
    """The pre-registered pass gate. Comparisons are oriented so 'better' is positive. beats_baseline is one baseline
    or a list; with a list, every check must hold against each of them (gap and lower bound are the worst). A gate with
    no beats_baseline (a calibration gate, e.g. F4's lookup-table components) checks min_point alone.
    A gate with partial_given (Pitching+; Matt, Nov 25 2026) asks whether the prediction knows something a named
    column doesn't: its partial correlation with the outcome given that column must be above zero, and with
    ci_excludes_zero so must the low end of its 90% interval. It can't be combined with beats_baseline."""
    sign = 1 if metrics.higher_is_better(ev["metric"]) else -1
    if g.get("no_worse_than"):
        # Non-inferiority (Matt, Dec 18 2026, REV-8's tournament forecasts): the worse end of the 90% interval of the
        # paired difference must stay within `margin` of the baseline, in the metric's units. For a test too small to
        # show an edge (one tournament), it asks whether the forecasts are at least about as good, not whether better.
        if g.get("beats_baseline") or g.get("partial_given"):
            raise ValueError("a gate has one of beats_baseline, partial_given or no_worse_than")
        base = ev["baselines"][g["no_worse_than"]]
        gap = sign * base["paired"]["est"]
        lo = min(sign * base["paired"]["ci90"][0], sign * base["paired"]["ci90"][1])
        checks = {"no_worse_than": lo >= -float(g["margin"])}
        out = {"per_baseline": {g["no_worse_than"]: {"gap": gap, "ci90_low": lo}}, "margin": float(g["margin"])}
        if g.get("favorites_better_calibrated"):
            # CBB-RACE-UNC (Matt, Dec 18 2026): and the favorites' calibration error is lower than the baseline's.
            fc = ev["favorite_calibration"]
            checks["favorites_better_calibrated"] = fc["point"] < fc[g["no_worse_than"]]
            out["favorite_calibration"] = fc
        return {"checks": checks, "passed": all(checks.values()), "gap": gap, **out}
    if g.get("partial_given"):
        if g.get("beats_baseline"):
            raise ValueError("a gate has partial_given or beats_baseline, not both")
        p = ev["partial_r"]
        if p["given"] != g["partial_given"]:
            raise ValueError(f"the partial r was computed given {p['given']}, the gate names {g['partial_given']}")
        lo = min(p["ci90"])
        checks = {"partial_above_zero": p["est"] > 0, "ci_excludes_zero": (lo > 0) if g.get("ci_excludes_zero") else True}
        return {"checks": checks, "passed": all(checks.values()), "gap": p["est"], "per_baseline": {},
                "partial": {"given": p["given"], "est": p["est"], "ci90_low": lo}}
    if not g.get("beats_baseline"):
        if g.get("calibration_noise"):
            bar = ev["ece_noise"]["bar"]
            ok = ev["point"] < bar
            return {"checks": {"calibration_noise": ok}, "passed": ok, "gap": bar - ev["point"], "per_baseline": {},
                    "noise_bar": bar}
        if "min_point" not in g:
            raise ValueError("a gate without beats_baseline needs min_point or calibration_noise")
        ok = ev["point"] >= g["min_point"] if sign > 0 else ev["point"] <= g["min_point"]
        return {"checks": {"min_point": ok}, "passed": ok, "gap": sign * (ev["point"] - g["min_point"]), "per_baseline": {}}
    names = g["beats_baseline"] if isinstance(g["beats_baseline"], list) else [g["beats_baseline"]]
    gaps, los = [], []
    for b in names:
        base = ev["baselines"][b]
        gaps.append(sign * base["paired"]["est"])
        los.append(min(sign * base["paired"]["ci90"][0], sign * base["paired"]["ci90"][1]))
    gap, lo = min(gaps), min(los)
    checks = {"beats_baseline": gap > 0,
              "min_skill": gap >= g.get("min_skill", 0.0),
              "ci_excludes_zero": (lo > 0) if g.get("ci_excludes_zero") else True}
    if "min_point" in g:
        checks["min_point"] = ev["point"] >= g["min_point"] if metrics.higher_is_better(ev["metric"]) else ev["point"] <= g["min_point"]
    return {"checks": checks, "passed": all(checks.values()), "gap": gap,
            "per_baseline": {b: {"gap": x, "ci90_low": y} for b, x, y in zip(names, gaps, los, strict=True)}}


def gate_all(ev: dict, g: dict) -> dict:
    """The gate on the pooled rows, or with pass_gate.each_segment (Matt, CFB-PROJ: strict in every position group) on
    every segment, each against every baseline; the overall result is the worst segment's."""
    if not g.get("each_segment"):
        return gate(ev, g)
    per = {k: gate(v, g) for k, v in ev["segments"].items()}
    worst = min(per, key=lambda k: per[k]["gap"])
    return {"checks": {k: v["passed"] for k, v in per.items()}, "passed": all(v["passed"] for v in per.values()),
            "gap": per[worst]["gap"], "per_segment": per}


def tested_version(m) -> str:
    """The version a card's backtest block tests: the champion's, unless the block names a `candidate` (a proposed
    version tested before it replaces anything; its report never validates the published version)."""
    return str(m.card.get("backtest", {}).get("candidate", m.version))


def check_candidate(spec: dict) -> None:
    """G-CAND (Matt, Nov 30 2026): where a block sets `candidate_must_beat_champion`, a candidate is judged against
    the champion as well as the registered baselines. The block must list `champion` (the published version's
    prediction for the same rows, supplied by the candidate's module) among its baselines and in the gate, and the
    gate must be the strict one. A block without a candidate is not affected."""
    if not spec.get("candidate") or not spec.get("candidate_must_beat_champion"):
        return
    g = spec.get("pass_gate") or {}
    beats = g.get("beats_baseline") or []
    beats = beats if isinstance(beats, list) else [beats]
    if "champion" not in spec.get("baselines", []) or "champion" not in beats or not g.get("ci_excludes_zero"):
        raise ValueError("this block tests a candidate under G-CAND: `champion` must be in baselines and in "
                         "pass_gate.beats_baseline, with ci_excludes_zero")


def stored(m, spec: dict, root=ROOT) -> dict:
    """The report of a block that names a `stored_result` (Matt, Dec 4 2026; first used by cfb_system_fit 2.0.0): the
    version's registered test was run once, on a season sealed until then, and its result is on record. Such a model is
    a search's procedure: running it through the folds every week would rerun the search, and its one clean test
    cannot be run twice. The report restates the record: the same evaluation, gate and verdict, the record's hash, and
    when it was read. Nothing is fitted and no fold is run, so `kind` is "stored" and there is no leakage section to
    pass or fail (the record's own run made those checks). The gate is the block's and is not re-decided here."""
    import hashlib
    s = spec["stored_result"]
    path = Path(root, s["record"])
    data = path.read_bytes()
    rec = json.loads(data)
    # A test registered after the opening keeps its result under its own key (`entry`; cfb_player_share 2.0.0), not
    # among the opening's candidates.
    c = rec[s["entry"]] if s.get("entry") else rec["candidates"][s["candidate"]]
    if "evaluation" not in c:
        c = {**c, **_research_scored(c, spec, rec["opening"]["season"])}
    ev = c["evaluation"]
    return {
        "run_id": uuid.uuid4().hex[:12], "model": m.name, "version": tested_version(m), "kind": "stored",
        "ran_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "code_sha": report.code_sha(), "lockfile": report.lock_hash(),
        "preregistered_at": spec["preregistered_at"], "spec": spec, "folds": [int(k) for k in ev["by_fold"]],
        "evaluation": ev, "gate": c["gate"], "leakage": {}, "passed": bool(c["passed"]),
        "primary": {"metric": ev["metric"], "point": ev["point"], **{b: v["value"] for b, v in ev["baselines"].items()}},
        "stored": {"record": s["record"], "candidate": s.get("entry") or s["candidate"], "sha256": hashlib.sha256(data).hexdigest(),
                   "run": rec["opening"].get("run") if s.get("entry") else c.get("run")},
        "revision_safe": None, "approximate_tables": [],
    }


def _research_scored(c: dict, spec: dict, season: int) -> dict:
    """A stored result in the research scorer's own shape, restated in a report's (first used by cfb_player_share 1.0.0,
    CFBM-PUBLISH 4). A component with no published version behind it (the share model) was scored by the vault without
    the harness's evaluation: its record holds the score (`within`: rank correlation within position group), each
    baseline's score and the edge over it with a 90% interval, and the verdict. Nothing is computed here but the
    arrangement, and the verdict is the record's: if the edges on record do not give it, this stops."""
    base = {b: {"value": v["within"], "paired": {"est": v["edge"]["est"], "ci90": list(v["edge"]["ci90"]), "n": c["rows_scored"]}}
            for b, v in c["baselines"].items()}
    per = {b: {"gap": v["paired"]["est"], "ci90_low": v["paired"]["ci90"][0]} for b, v in base.items()}
    checks = {"beats_baseline": all(v["gap"] > 0 for v in per.values()), "ci_excludes_zero": all(v["ci90_low"] > 0 for v in per.values()),
              "min_skill": True}
    if all(checks.values()) != bool(c["passed"]):
        raise ValueError("the stored result's verdict does not follow from the edges on record")
    return {"evaluation": {"metric": spec["primary_metric"], "n": c["rows_scored"], "point": c["within"], "by_fold": {str(season): c["within"]},
                           "baselines": base},
            "gate": {"checks": checks, "gap": min(v["gap"] for v in per.values()), "passed": bool(c["passed"]), "per_baseline": per}}


def run(name: str, fast: bool = False, loader: Loader | None = None, write: bool = True, leakage: bool = True) -> dict:
    m = registry.get(name)
    spec = m.card["backtest"]
    check_candidate(spec)
    if spec.get("stored_result"):
        rep = stored(m, spec)
        if write:
            report.write(m.dir, tested_version(m), rep)
        return rep
    mod = load_module(spec["module"])
    loader = loader or Loader()
    frames, audits, preds = [], [], {}
    for fold in folds_for(spec, fast):
        preds[fold.test_season], audit = fold_predictions(mod, loader, fold)
        frames.append(score_fold(mod, loader, fold, preds[fold.test_season]))
        audits.append({"fold": fold.test_season, **audit})
    df = pd.concat(frames, ignore_index=True)
    ev = evaluate(df, spec)
    if hasattr(mod, "secondary"):   # a module's own pre-registered secondary scores (reported with the run, never gated)
        ev["secondary"] = mod.secondary(df)
    g = gate_all(ev, spec["pass_gate"])
    leak = {"timestamp": {"passed": all(a["passes"] for a in audits), "folds": audits}}
    if leakage:
        from backtest import leakage as lk
        last = folds_for(spec, True)[-1]
        # The leakage tests compare against this fold's clean predictions, which the loop above just made: training is
        # deterministic, so they are passed in and not refit (BT-REUSE). Not from a loader that corrupts what it serves.
        leak.update(lk.run_all(name, mod, spec, last, df, clean=preds.get(last.test_season) if loader.poison is None else None))
    passed = g["passed"] and all(v["passed"] for v in leak.values())
    rep = {
        "run_id": uuid.uuid4().hex[:12], "model": name, "version": tested_version(m), "kind": "fast" if fast else "full",
        "ran_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "code_sha": report.code_sha(), "lockfile": report.lock_hash(),
        "preregistered_at": spec["preregistered_at"], "spec": spec, "folds": [a["fold"] for a in audits],
        "evaluation": ev, "gate": g, "leakage": leak, "passed": passed,
        "primary": {"metric": ev["metric"], "point": ev["point"], **{b: v["value"] for b, v in ev["baselines"].items()}},
        "revision_safe": loader.revision_safe(), "approximate_tables": loader.approximate_tables(),
    }
    if write:
        report.write(m.dir, tested_version(m), rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-leakage", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="don't write the report or the run log")
    a = ap.parse_args()
    rep = run(a.model, fast=a.fast, write=not a.dry_run, leakage=not a.no_leakage)
    show = {k: rep[k] for k in ("model", "version", "kind", "folds", "passed", "revision_safe", "approximate_tables")}
    show["evaluation"] = {k: rep["evaluation"][k] for k in ("metric", "n", "point")}
    show["baselines"] = {b: {"value": v["value"], "gap": v["paired"]["est"], "ci90": v["paired"]["ci90"]} for b, v in rep["evaluation"]["baselines"].items()}
    if "partial_r" in rep["evaluation"]:
        show["partial_r"] = rep["evaluation"]["partial_r"]
    show["gate"], show["leakage"] = rep["gate"], {k: v["passed"] for k, v in rep["leakage"].items()}
    print(json.dumps(show, indent=2, default=str))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
