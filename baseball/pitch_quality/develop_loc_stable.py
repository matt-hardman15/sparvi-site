"""Development folds for Location+'s seed sensitivity (LOC-STABLE): where does the noise come from, and which
training change removes it without costing what the grade predicts?

DEVELOPMENT ONLY, on the folds of develop_loc.py (outcome seasons before the current one; nothing here reads the
current season at all, not even its pitches). Location+ is the full model's prediction minus the same model's without
location, so a pitcher's grade carries the seed noise of two models. For each training setup below and for two seeds
(the published 7 and 8: other pitcher folds, other LightGBM seeds), both models are fitted on each fold's two training
seasons and grade the season after.

Per setup, per fold and averaged over folds:
    points            mean absolute difference between the two seeds' grades, in Location+ points (10 points = one SD
                      of the qualified pitchers' location value in that fold), with the max and the shares over 1 and 2
    parts             the same for each model's prediction on its own, in the same points, and the correlation of the
                      two models' seed differences (shared noise cancels in the grade; independent noise adds)
    r_next_rv         correlation with next-season RV/100 (each seed, and their mean): the reason the grade ships
    trees             boosting rounds at the early stop, min and max over the bag, per model and pitch group

Setups: (learning rate full model, learning rate no-location model, bag members). "published" is 0.03 / 0.03 / 10.

    python baseball/pitch_quality/develop_loc_stable.py published            # one or more setup names
    python baseball/pitch_quality/develop_loc_stable.py                      # all of them
    python baseball/pitch_quality/develop_loc_stable.py gate both_slow_bags_20   # the pass gate's statistic for a setup
    python baseball/pitch_quality/develop_loc_stable.py pitching_gate both_slow_bags_20   # Pitching+'s gate, same setup

`gate` is for the setup chosen as a candidate, before its test is registered: on each development fold, at the seed
the test will use, its r with next-season RV/100 minus the r of the registered gate's baseline (the location-only
features of Location+ 2.0.0, trained on the same fold), with the harness's paired bootstrap over pitchers. Reported
beside it: the same against the published setup, and the full model on its own (it is Pitching+) under both setups.

`pitching_gate` (LOC-STABLE part 2, Dec 9 2026): the setup's full model is Pitching+, and Pitching+ has its own
registered gate (the partial correlation with next-season RV/100 given Stuff+, 90% interval above zero), which `gate`
does not compute. Before a Pitching+ trained this way is registered as a candidate, this gives that statistic on each
development fold: the full model at the test's seed, Stuff+ fitted on the same fold as train.py fits it, and the
bootstrap over pitchers that develop_pitching_gates.py uses. Only the full model is fitted (no no-location model, no
second seed).

`timing` (LOC-STABLE part 2, Dec 10 2026): what the retrain would cost the refresh, before it is built. The published
grades train on every MLB season before the current one, not a fold's two, so the development fits don't say how long
the refresh would take. (They train on two seasons too, it turned out: CFG.train_seasons.) For each model the retrain would fit (Stuff+ unchanged: 0.005, a bag of 10; Pitching+ and the
no-location model at the candidate's 0.005 in a bag of 20) and each training set train.py fits (the published set and
robustness.py's one-season set), it fits bag member 0 of every pitch group and records seconds, trees and rows; a
bag's members train on the same number of rows, so a bag costs about its size times one member. Nothing is graded or
scored and no outcome is read: the training seasons are the published model's own.

    python baseball/pitch_quality/develop_loc_stable.py timing

`register` (LOC-STABLE part 2, Dec 10 2026): the retrain's version records, made on a runner because the laptop cannot
train them. Runs train.py and robustness.py as build.sh runs them (nothing uploaded: not official mode),
registers Stuff+ 2.0.3, Location+ 4.0.0 and Pitching+ 3.0.0 from what they wrote, and puts the records (code, data and
model hashes and the validation metrics, all aggregate) and the trees per bag in
output/development_registration.json. Since SCORE-CUR it also runs train.py and robustness.py a second time, as a
refresh does once the past seasons' predictions are stored, and records each script's minutes and whether the second
pass wrote every output byte for byte as the first (`rerun`). stability.py is not run again: SCORE-CUR changed no
fitting code, and with the second pass the job would pass the runner's limit; stability.json is run 48463515059's. The pull request commits the records from that file; the refresh after the
merge trains the same models from the same data and commits the outputs.

    python baseball/pitch_quality/develop_loc_stable.py register

Writes output/development_location_stability.json (setups not yet run are left out).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from develop import BOOT, CACHE, CFG, OUT, _code_key, _pitches, folds
from develop_loc import NO_LOC, WINDOW
from develop_loc_gates import _edge
from features import FEATURES, LOC_FEATURES, PITCHING_FEATURES
from train import GROUPS, MIN_PITCHES, SEED, bag_folds, fit_group, fit_kinds, pitcher_season, predict  # noqa: F401  (MIN_PITCHES: query strings)

from backtest.asof import Loader
from backtest.metrics import partial_r

SEEDS = [SEED, SEED + 1]
MIN_STABLE = 300                            # as stability.py: pitchers with 300+ pitches in the graded season
FEATS = {"full": PITCHING_FEATURES, "no_loc": NO_LOC}
SETUPS = {                                  # name: (lr full, lr no_loc, bag members)
    "published": (0.03, 0.03, 10),
    "no_loc_slow": (0.03, 0.005, 10),
    "both_slow": (0.005, 0.005, 10),
    "bags_20": (0.03, 0.03, 20),
    "both_slow_bags_20": (0.005, 0.005, 20),
}


def _fit(tr: pd.DataFrame, feats: list[str], lr: float, n_bags: int, seed: int) -> dict:
    """{group: bag}, trained as train.fit_kinds trains each family, with this setup's rate, bag size and seed."""
    fold = bag_folds(tr["pitcher"], seed, n_bags)
    return {g: [fit_group(tr[tr["group"].eq(g) & fold.ne(f)], tr[tr["group"].eq(g) & fold.eq(f)], feats,
                          seed=seed * 100 + f, learning_rate=lr) for f in range(n_bags)] for g in GROUPS}


def _predictions(loader: Loader, t: int, seasons: list[int], heights: pd.Series, setup: str,
                 models: tuple[str, ...] = ("full", "no_loc"), seeds: tuple[int, ...] = tuple(SEEDS)) -> tuple[pd.DataFrame, dict]:
    """The graded season's pitches with p_{model}_{seed} for both models and seeds (or those asked for), and the trees
    each bag used."""
    lr_full, lr_no, n_bags = SETUPS[setup]
    d = _pitches(loader, t - 1, f"{t}-03-01", heights)
    tr, trees = None, {}
    for model, lr in (("full", lr_full), ("no_loc", lr_no)):
        if model not in models:
            continue
        for seed in seeds:
            # Keyed by what the fit depends on, so setups that share a model's rate and bag size share its fit.
            tag = f"locst_{t}_{'-'.join(map(str, seasons))}_{model}_lr{lr}_b{n_bags}_s{seed}_{_code_key()}"
            f_p, f_t = CACHE / f"{tag}.parquet", CACHE / f"{tag}.json"
            if not f_p.exists():
                if tr is None:
                    keep = sorted(set(PITCHING_FEATURES)) + ["pitcher", "group", "rv_x"]
                    tr = pd.concat([_pitches(loader, s, f"{t - 1}-03-01", heights)[keep] for s in seasons], ignore_index=True)
                bags = _fit(tr, FEATS[model], lr, n_bags, seed)
                CACHE.mkdir(exist_ok=True)
                pd.DataFrame({"p": predict(bags, d, FEATS[model])}).to_parquet(f_p, index=False)
                f_t.write_text(json.dumps({g: [m.best_iteration for m in bag] for g, bag in bags.items()}), encoding="utf-8")
                print(f"  outcome {t}, {setup}: fit {model} seed {seed}", flush=True)
            d[f"p_{model}_{seed}"] = pd.read_parquet(f_p)["p"].to_numpy()
            its = json.loads(f_t.read_text(encoding="utf-8"))
            trees[f"{model}_{seed}"] = {g: [min(v), max(v)] for g, v in its.items()}
    return d, trees


def _diff(a: pd.Series, b: pd.Series) -> dict:
    x = (a - b).abs()
    return {"mean_abs": round(float(x.mean()), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3),
            "share_over_1": round(float((x > 1).mean()), 4), "share_over_2": round(float((x > 2).mean()), 4)}


def _fold(loader: Loader, t: int, seasons: list[int], heights: pd.Series, setup: str) -> dict:
    d, trees = _predictions(loader, t, seasons, heights, setup)
    g = d.groupby("pitcher")
    ps = pd.DataFrame({"pitches": g.size()})
    for s in SEEDS:
        for model in FEATS:
            ps[f"{model}_{s}"] = 100 * g[f"p_{model}_{s}"].mean()
        ps[f"loc_{s}"] = ps[f"full_{s}"] - ps[f"no_loc_{s}"]
    # Location+ points: 10 per SD of the location value among the season's qualified pitchers (the frozen scale's rule).
    sd = float(ps.loc[ps["pitches"] >= MIN_PITCHES, f"loc_{SEEDS[0]}"].std())
    st = ps[ps["pitches"] >= MIN_STABLE]
    pts = {k: 10 * (st[f"{k}_{SEEDS[0]}"] - st[f"{k}_{SEEDS[1]}"]) / sd for k in ("loc", "full", "no_loc")}
    outcome = pitcher_season(_pitches(loader, t, f"{t + 1}-03-01", heights)).query("pitches >= @MIN_PITCHES")
    q = ps[ps["pitches"] >= MIN_PITCHES].reset_index().merge(outcome[["pitcher", "rv100"]].rename(columns={"rv100": "y"}), on="pitcher")
    r = [float(q[f"loc_{s}"].corr(q["y"])) for s in SEEDS]
    return {"train_seasons": seasons, "grade_season": t - 1, "n_stability": int(len(st)), "n_outcome": int(len(q)),
            "points": _diff(st[f"loc_{SEEDS[0]}"] * 10 / sd, st[f"loc_{SEEDS[1]}"] * 10 / sd),
            "parts": {"full": _diff(st[f"full_{SEEDS[0]}"] * 10 / sd, st[f"full_{SEEDS[1]}"] * 10 / sd),
                      "no_loc": _diff(st[f"no_loc_{SEEDS[0]}"] * 10 / sd, st[f"no_loc_{SEEDS[1]}"] * 10 / sd),
                      "r_between_models_seed_differences": round(float(pts["full"].corr(pts["no_loc"])), 3)},
            "r_next_rv": {"by_seed": [round(x, 4) for x in r], "mean": round(float(np.mean(r)), 4)},
            "r_between_seeds": round(float(st[f"loc_{SEEDS[0]}"].corr(st[f"loc_{SEEDS[1]}"])), 4),
            "trees": trees}


def _published_location(loader: Loader, t: int, seasons: list[int], heights: pd.Series, d: pd.DataFrame) -> np.ndarray:
    """The gate's baseline on the graded season's pitches: the location-only model, trained as train.py trains it."""
    f_p = CACHE / f"locst_{t}_{'-'.join(map(str, seasons))}_locbase_{_code_key()}.parquet"
    if not f_p.exists():
        keep = sorted(set(PITCHING_FEATURES)) + ["pitcher", "group", "rv_x"]
        tr = pd.concat([_pitches(loader, s, f"{t - 1}-03-01", heights)[keep] for s in seasons], ignore_index=True)
        CACHE.mkdir(exist_ok=True)
        pd.DataFrame({"p": predict(fit_kinds(tr, kinds=["loc"])["loc"], d, LOC_FEATURES)}).to_parquet(f_p, index=False)
        print(f"  outcome {t}: fit the location-only baseline", flush=True)
    return pd.read_parquet(f_p)["p"].to_numpy()


def _gate_fold(loader: Loader, t: int, seasons: list[int], heights: pd.Series, setup: str, rng) -> dict:
    cand, _ = _predictions(loader, t, seasons, heights, setup)
    cur, _ = _predictions(loader, t, seasons, heights, "published")
    assert cand[["pitcher", "game_pk"]].equals(cur[["pitcher", "game_pk"]])
    s = SEED                                # the seed train.py and the backtest use
    v = pd.DataFrame({"pitcher": cand["pitcher"],
                      "candidate": cand[f"p_full_{s}"] - cand[f"p_no_loc_{s}"], "current": cur[f"p_full_{s}"] - cur[f"p_no_loc_{s}"],
                      "published_location": _published_location(loader, t, seasons, heights, cand),
                      "pitching_candidate": cand[f"p_full_{s}"], "pitching_current": cur[f"p_full_{s}"]})
    g = v.groupby("pitcher")
    ps = (100 * g.mean()).assign(pitches=g.size()).query("pitches >= @MIN_PITCHES").reset_index()
    outcome = pitcher_season(_pitches(loader, t, f"{t + 1}-03-01", heights)).query("pitches >= @MIN_PITCHES")
    q = ps.merge(outcome[["pitcher", "rv100"]].rename(columns={"rv100": "y"}), on="pitcher").reset_index(drop=True)

    def edge(a: str, b: str) -> dict:
        e = _edge(q, a, b, rng)
        return {k: ([round(x, 4) for x in x_] if isinstance(x_ := e[k], list) else x_ if isinstance(x_, bool) else round(x_, 4)) for k in e}
    return {"n": int(len(q)), "seed": s,
            "vs_published_location": edge("candidate", "published_location"),      # the registered gate
            "vs_current_setup": edge("candidate", "current"),
            "pitching_vs_current_setup": edge("pitching_candidate", "pitching_current")}


def _stuff(loader: Loader, t: int, seasons: list[int], heights: pd.Series, d: pd.DataFrame) -> np.ndarray:
    """Stuff+'s prediction for the graded pitches, trained on the fold as train.py trains it (the gate's conditioning grade)."""
    f_p = CACHE / f"locst_{t}_{'-'.join(map(str, seasons))}_stuffbase_{_code_key()}.parquet"
    if not f_p.exists():
        assert set(FEATURES) <= set(PITCHING_FEATURES)
        keep = sorted(set(PITCHING_FEATURES)) + ["pitcher", "group", "rv_x"]
        tr = pd.concat([_pitches(loader, s, f"{t - 1}-03-01", heights)[keep] for s in seasons], ignore_index=True)
        CACHE.mkdir(exist_ok=True)
        pd.DataFrame({"p": predict(fit_kinds(tr, kinds=["stuff"])["stuff"], d, FEATURES)}).to_parquet(f_p, index=False)
        print(f"  outcome {t}: fit Stuff+", flush=True)
    return pd.read_parquet(f_p)["p"].to_numpy()


def _pitching_gate_fold(loader: Loader, t: int, seasons: list[int], heights: pd.Series, setup: str, rng) -> dict:
    """Pitching+'s registered gate statistic on one development fold, for the full model trained as `setup` trains it."""
    s = SEED                                # the seed train.py and the backtest use
    d, trees = _predictions(loader, t, seasons, heights, setup, models=("full",), seeds=(s,))
    v = pd.DataFrame({"pitcher": d["pitcher"], "pitching": d[f"p_full_{s}"], "stuff": _stuff(loader, t, seasons, heights, d)})
    g = v.groupby("pitcher")
    ps = (100 * g.mean()).assign(pitches=g.size()).query("pitches >= @MIN_PITCHES").reset_index()
    outcome = pitcher_season(_pitches(loader, t, f"{t + 1}-03-01", heights)).query("pitches >= @MIN_PITCHES")
    q = ps.merge(outcome[["pitcher", "rv100"]].rename(columns={"rv100": "y"}), on="pitcher").reset_index(drop=True)
    draws = [partial_r(b["pitching"], b["y"], b["stuff"]) for b in (q.iloc[rng.integers(0, len(q), len(q))] for _ in range(BOOT))]
    lo, hi = float(np.percentile(draws, 5)), float(np.percentile(draws, 95))
    return {"n": int(len(q)), "seed": s, "trees": trees[f"full_{s}"],
            "r": {"pitching": round(float(q["pitching"].corr(q["y"])), 4), "stuff": round(float(q["stuff"].corr(q["y"])), 4)},
            "r_pitching_with_stuff": round(float(q["pitching"].corr(q["stuff"])), 4),
            "partial_r_given_stuff": {"est": round(partial_r(q["pitching"], q["y"], q["stuff"]), 4),
                                      "ci90": [round(lo, 4), round(hi, 4)], "strict_gate": bool(lo > 0)}}


RETRAIN = {"stuff": (0.005, 10), "no_loc": (0.005, 20), "pitching": (0.005, 20)}     # kind: (learning rate, bag members)


def _timing() -> dict:
    import time

    from features import FEATURE_SETS
    from train import load
    out = {"setup": {k: {"learning_rate": r, "bag_members": n} for k, (r, n) in RETRAIN.items()}, "sets": {}}
    for name, seasons in {"production": CFG.train_seasons, "oos": [CFG.prev - 1]}.items():
        tr = pd.concat([load("mlb", y) for y in seasons], ignore_index=True)
        per = {}
        for k, (rate, n) in RETRAIN.items():
            fold = bag_folds(tr["pitcher"], SEED, n)
            for g in GROUPS:
                t0 = time.perf_counter()
                m = fit_group(tr[tr["group"].eq(g) & fold.ne(0)], tr[tr["group"].eq(g) & fold.eq(0)], FEATURE_SETS[k],
                              seed=SEED * 100, learning_rate=rate)
                sec = time.perf_counter() - t0
                per[f"{k}/{g}"] = {"seconds_one_member": round(sec, 1), "trees": int(m.best_iteration),
                                   "rows": int(tr["group"].eq(g).sum()), "estimated_bag_minutes": round(sec * n / 60, 1)}
                print(f"timing {name} {k}/{g}: {sec:.0f} s, {m.best_iteration} trees; bag of {n} about {sec * n / 60:.0f} min", flush=True)
        out["sets"][name] = {"seasons": seasons, "fits": per,
                             "estimated_minutes": round(sum(v["estimated_bag_minutes"] for v in per.values()), 1)}
    return out


REGISTER = {"stuff_plus": "2.0.3", "location_plus": "4.0.0", "pitching_plus": "3.0.0"}


def _register() -> dict:
    import hashlib
    import subprocess
    import time

    from sparvi.config import ROOT
    from sparvi.registry import register

    def run(script: str) -> float:
        t0 = time.perf_counter()
        subprocess.run([sys.executable, f"baseball/pitch_quality/{script}"], cwd=ROOT, check=True)
        return round((time.perf_counter() - t0) / 60, 1)

    def outputs() -> dict:
        files = sorted(p for p in OUT.iterdir() if p.is_file() and not p.name.startswith("development"))
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    minutes = {"first": {s: run(s) for s in ["train.py", "robustness.py"]}}
    first = outputs()
    # SCORE-CUR's rehearsal: the build as a refresh runs it once the past seasons' predictions are stored. The second
    # pass reads them (and the fitted models) from the local stores, scores only the current season, and must write
    # every output byte for byte as the first did.
    minutes["second"] = {s: run(s) for s in ["train.py", "robustness.py"]}
    second = outputs()
    rerun = {"identical": first == second, "files": len(first),
             "differ": sorted(k for k in set(first) | set(second) if first.get(k) != second.get(k))}
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    return {"records": {name: register(name, v) for name, v in REGISTER.items()},
            "n_bags": metrics["n_bags"], "learning_rate": metrics["learning_rate"], "trees": metrics["trees"],
            "minutes": minutes, "rerun": rerun}


def main() -> None:
    names = sys.argv[1:] or list(SETUPS)
    if names[0] == "register":
        res = _register()
        (OUT / "development_registration.json").write_text(json.dumps(res, indent=1, default=str) + "\n",
                                                           encoding="utf-8", newline="\n")
        print(json.dumps({"minutes": res["minutes"], "rerun": res["rerun"]}, indent=1))
        return
    if names[0] == "timing":
        out_file = OUT / "development_location_stability.json"
        res = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
        res["retrain_timing"] = _timing()
        out_file.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        print({k: v["estimated_minutes"] for k, v in res["retrain_timing"]["sets"].items()})
        return
    loader = Loader()
    h = loader.load("batter_heights", f"{CFG.season}-03-01")
    heights = (h.set_index("batter")["height_in"] / 12).astype(float)
    F = {t: w[WINDOW] for t, w in folds().items() if WINDOW in w}
    assert all(t < CFG.season for t in F), "a development fold may not use the current season's outcomes"
    out_file = OUT / "development_location_stability.json"
    res = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    res |= {"seeds": SEEDS, "min_pitches_stability": MIN_STABLE, "min_pitches_outcome": MIN_PITCHES, "window": WINDOW}
    res.setdefault("setups", {})
    if names[0] == "pitching_gate":
        rng = np.random.default_rng(SEED)
        for name in names[1:]:
            per = {str(t): _pitching_gate_fold(loader, t, seasons, heights, name, rng) for t, seasons in F.items()}
            res.setdefault("pitching_gate", {})[name] = {"bootstrap_samples": BOOT, "folds": per}
            for t, f in per.items():
                p = f["partial_r_given_stuff"]
                print(f"Pitching+ gate {name}, outcome {t} (n {f['n']}): partial r given Stuff+ {p['est']:+.3f} "
                      f"({p['ci90'][0]:+.3f} to {p['ci90'][1]:+.3f}), strict gate {'passes' if p['strict_gate'] else 'fails'}; "
                      f"r {f['r']['pitching']:+.3f}, Stuff+ {f['r']['stuff']:+.3f}", flush=True)
        out_file.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        return
    if names[0] == "gate":
        rng = np.random.default_rng(SEED)
        for name in names[1:]:
            per = {str(t): _gate_fold(loader, t, seasons, heights, name, rng) for t, seasons in F.items()}
            res.setdefault("gate", {})[name] = {"bootstrap_samples": BOOT, "folds": per}
            for t, f in per.items():
                a, b, c = f["vs_published_location"], f["vs_current_setup"], f["pitching_vs_current_setup"]
                print(f"gate {name}, outcome {t} (n {f['n']}): r {a['r']:+.3f} against the location-only features' {a['r_baseline']:+.3f}, "
                      f"edge {a['edge']:+.3f} ({a['ci90'][0]:+.3f} to {a['ci90'][1]:+.3f}), strict gate {'passes' if a['strict_gate'] else 'fails'}; "
                      f"against the published setup {b['edge']:+.3f} ({b['ci90'][0]:+.3f} to {b['ci90'][1]:+.3f}); "
                      f"Pitching+ r {c['r']:+.3f} against {c['r_baseline']:+.3f}, {c['edge']:+.3f} ({c['ci90'][0]:+.3f} to {c['ci90'][1]:+.3f})", flush=True)
        out_file.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        return
    for name in names:
        lr_full, lr_no, n_bags = SETUPS[name]
        per = {str(t): _fold(loader, t, seasons, heights, name) for t, seasons in F.items()}
        res["setups"][name] = {
            "learning_rate": {"full": lr_full, "no_loc": lr_no}, "bag_members": n_bags, "folds": per,
            "mean_abs_points": round(float(np.mean([f["points"]["mean_abs"] for f in per.values()])), 3),
            "share_over_1": round(float(np.mean([f["points"]["share_over_1"] for f in per.values()])), 4),
            "r_next_rv": round(float(np.mean([f["r_next_rv"]["mean"] for f in per.values()])), 4)}
        s = res["setups"][name]
        print(f"{name}: {s['mean_abs_points']} points between seeds ({s['share_over_1']:.0%} over 1); r next-season {s['r_next_rv']:+.3f}; "
              + "; ".join(f"{t}: full {f['parts']['full']['mean_abs']}, no_loc {f['parts']['no_loc']['mean_abs']}, "
                          f"r of the two {f['parts']['r_between_models_seed_differences']}" for t, f in per.items()), flush=True)
        res["setups"] = {k: res["setups"][k] for k in SETUPS if k in res["setups"]}
        out_file.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
