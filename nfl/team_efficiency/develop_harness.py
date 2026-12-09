"""A rehearsal of the NFL rating's registered backtest on its development seasons (A5-port, step 2).

Runs the registered block's own module (models/nfl/team_efficiency/backtest.py) through the harness's fold, scoring,
gate and leakage code, with the block's settings, on the seasons 2019 to 2025 in place of the test season: what the
one run on 2026 will do, on seasons the search has already seen. It also holds the module's forecasts against the
development module's (output/development.json, the reading at the published penalties): the same games, read through
the loader here and through the dbt table there.

The 2026 season is not read: the folds stop before it.

    python nfl/team_efficiency/develop_harness.py        # writes output/development_harness.json (aggregates only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtest import leakage, runner  # noqa: E402
from backtest.asof import Loader  # noqa: E402
from backtest.splits import season_folds  # noqa: E402
from nfl.team_efficiency import develop as D  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

CARD = ROOT / "models" / "nfl" / "team_efficiency" / "card.yml"
OUT = D.OUT.with_name("development_harness.json")
FIRST, LAST = D.FIRST_FOLD, D.TEST - 1


def main() -> None:
    card = yaml.safe_load(CARD.read_text(encoding="utf-8"))
    spec = card.get("backtest_registered") or card["backtest"]
    s = spec["splits"]
    assert s["first_test"] == s["last_test"] == D.TEST
    folds = season_folds(FIRST, LAST, s.get("train_window"), s["decision"], s["predictor_lag"], s["train_until"], s["resolve"], s["first_train"])
    assert all(f.test_season < D.TEST and max(f.train_seasons) < f.test_season for f in folds)
    mod = runner.load_module(spec["module"])
    loader = Loader()
    frames, audits, preds = [], [], {}
    for fold in folds:
        preds[fold.test_season], audit = runner.fold_predictions(mod, loader, fold)
        frames.append(runner.score_fold(mod, loader, fold, preds[fold.test_season]))
        audits.append({"fold": fold.test_season, "passes": bool(audit["passes"]),
                       **{k: str(audit[k]) for k in ("fit_max_available_at", "train_until", "predict_max_available_at", "decision_date")}})
        print(f"{fold.test_season}: {len(frames[-1])} games", flush=True)
    df = pd.concat(frames, ignore_index=True)
    ev = runner.evaluate(df, spec)
    each = {}
    for t, g in df.groupby("fold"):          # the registered run has one season: the gate on each development season alone
        e = runner.evaluate(g.reset_index(drop=True), spec)
        each[int(t)] = {"games": e["n"], "mae": round(e["point"], 4), **{b: round(v["value"], 4) for b, v in e["baselines"].items()},
                        "against_home": {"est": round(e["baselines"]["home"]["paired"]["est"], 4),
                                         "ci90": [round(x, 4) for x in e["baselines"]["home"]["paired"]["ci90"]]},
                        "gate_passed": bool(runner.gate_all(e, spec["pass_gate"])["passed"]),
                        "secondary": mod.secondary(g)}
    last = folds[-1]
    leak = leakage.run_all("nfl_team_efficiency", mod, spec, last, df, clean=preds[last.test_season])
    dev = {f["season"]: f for f in json.loads(D.OUT.read_text(encoding="utf-8"))["published_penalties"]["folds"]}
    same = {int(t): {"games_here": c["games"], "games_there": dev[int(t)]["games"],
                     **{k: round(c[a] - dev[int(t)]["mae"][b], 4) for k, a, b in (("rating", "mae", "ridge"), ("home", "home", "home"),
                                                                                 ("raw", "raw", "raw"), ("adjusted", "adjusted", "adjusted"))}}
            for t, c in each.items()}
    out = {"test_season_not_read": D.TEST, "folds": [f.test_season for f in folds], "games": int(len(df)),
           "pooled": {"mae": round(ev["point"], 4),
                      "baselines": {b: {"mae": round(v["value"], 4), "est": round(v["paired"]["est"], 4),
                                        "ci90": [round(x, 4) for x in v["paired"]["ci90"]], "blocks": v["paired"]["blocks"]}
                                    for b, v in ev["baselines"].items()},
                      "gate": json.loads(json.dumps(runner.gate_all(ev, spec["pass_gate"]), default=float)),
                      "secondary": mod.secondary(df)},
           "by_season": each,
           "timestamps": {"passed": all(a["passes"] for a in audits), "folds": audits},
           "leakage_on_last_fold": json.loads(json.dumps(leak, default=str)),
           "mae_minus_the_development_modules": same,
           "revision_safe": loader.revision_safe()}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("games", "pooled", "timestamps", "mae_minus_the_development_modules")}, indent=1, default=str)[:6000])
    print(json.dumps({k: (v.get("passed"), {x: v[x] for x in v if x not in ("passed",)} if k != "universe" else "") for k, v in out["leakage_on_last_fold"].items()}, indent=1)[:3000])


if __name__ == "__main__":
    main()
