"""Backtests in CI (PLAN-backtest §5): run every model that has a pre-registered `backtest:` block,
compare with the last recorded report, and decide.

    python -m backtest.ci --fast --summary summary.md      # pull requests: blocks on leaks or regressions
    python -m backtest.ci --write --summary summary.md     # push to main / weekly: full runs, reports + run log
    python -m backtest.ci --changed files.txt --select     # which models a change touches (CI picks what to run)
    python -m backtest.ci --fast --only NAME --rows r.json # one model, its result as a file (one CI job per model)
    python -m backtest.ci --merge DIR --summary summary.md # the table from every job's file; decides the check

BT-CI-FAST (Dec 1 2026): the workflow runs one job per selected model in parallel and a last job merges them. A change
to the table definitions (ingest/snapshot.py) selects the sports whose tables changed, not every model, when the
workflow can show the file as it was (--snapshot-base).

A run fails CI if any leakage test fails, if the primary metric got worse than the last recorded report by
more than the model's tolerance (`regression_tolerance`, default 0.01: the cross-machine reproduction
tolerance), or if the gate fails for a model that isn't flagged experimental. A model already flagged
experimental can fail its gate without failing CI (the site labels it); it can't get worse or leak.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

from backtest import metrics, runner
from backtest.gate import status
from sparvi import registry
from sparvi.config import ROOT

# Files every backtest depends on: a change here runs every model.
HARNESS = ("backtest/", ".github/workflows/backtest.yml", "pyproject.toml", "uv.lock", "sparvi/registry.py",
           "sparvi/config.py", "ingest/common/asof.py")
# BT-CI-SCOPE (Matt, Dec 4 2026). Two kinds of harness file do not have to run every model:
# 1. The files that decide and report (this one and the publish gate) cannot change a number any model produces. Their
#    own tests cover their logic; one quick model runs as a check that the job still works end to end.
VERDICT = ("backtest/ci.py", "backtest/gate.py")
SMOKE = "nfl_fourth_conversion"            # under a minute
# 2. sparvi.toml holds one section a sport. A change inside sports' sections runs those sports' models (config_sports).
CONFIG_FILE = "sparvi.toml"
# For every other harness file (the runner, metrics, splits, leakage tests, loaders, the lockfile) nothing can show
# from the file alone which models a change reaches, so the default stays every model. The repository's owner can
# narrow a pull request's check to named sports with the label `backtest-scope:<sport>[,<sport>]` (the workflow reads
# it and passes --scope). That is a person's judgment and the summary says so; the push to main after the merge runs
# every model in full, so a wrong call shows the same day.
# Every sport's raw tables are defined in this one file. A change to it runs the models of the sports whose
# definitions changed (table_sports), or every model when that cannot be shown.
TABLE_FILE = "ingest/snapshot.py"


def table_sports(old_src: str, new_src: str) -> set[str] | None:
    """Which sports' table definitions differ between two versions of ingest/snapshot.py. A sport's definitions are the
    function TABLES names for it and every top-level function that one reaches by name (its date rules and the table
    lists it joins). None when anything else in the file differs (imports, TABLES itself, the command line), when the
    set of sports differs, or when either version cannot be read this way: then every model runs. Comments and
    formatting do not count."""
    def read(src: str):
        tree = ast.parse(src)
        defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        entry = None
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TABLES" for t in n.targets):
                entry = {k.value: v.id for k, v in zip(n.value.keys, n.value.values, strict=True)}
        if not entry or any(f not in defs for f in entry.values()):
            raise ValueError("no TABLES mapping of sports to functions")
        reach = {}
        for sport, fn in entry.items():
            seen, todo = {fn}, [fn]
            while todo:
                for x in ast.walk(defs[todo.pop()]):
                    if isinstance(x, ast.Name) and x.id in defs and x.id not in seen:
                        seen.add(x.id)
                        todo.append(x.id)
            reach[sport] = seen
        owned = set().union(*reach.values())
        rest = [ast.dump(n) for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in owned)]
        return {k: sorted((f, ast.dump(defs[f])) for f in names) for k, names in reach.items()}, rest

    try:
        (old, old_rest), (new, new_rest) = read(old_src), read(new_src)
    except (SyntaxError, ValueError, AttributeError, TypeError):
        return None
    if old_rest != new_rest or set(old) != set(new):
        return None
    return {k for k in new if old[k] != new[k]}


def config_sports(old_src: str, new_src: str, sports: set[str]) -> set[str] | None:
    """Which sports' sections differ between two versions of sparvi.toml. None (every model) when a section that is
    not one of `sports` differs or exists in only one version, when anything outside the sections differs, or when
    either version cannot be read."""
    import tomllib
    try:
        old, new = tomllib.loads(old_src), tomllib.loads(new_src)
    except (tomllib.TOMLDecodeError, TypeError):
        return None
    differ = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
    return differ if differ <= sports and all(isinstance(old.get(k), dict) and isinstance(new.get(k), dict) for k in differ) else None


def selection(changed: list[str], models=None, snapshot_base: str | None = None, snapshot_now: str | None = None,
              config_base: str | None = None, config_now: str | None = None, scope: list[str] | None = None,
              scope_by: str = "") -> tuple[list, list[str]]:
    """The models a change runs, and what to say about how they were chosen (BT-CI-SCOPE). `selected` gives the rule
    for a model's own files and the table definitions. On top of it: a change to sparvi.toml runs the sports whose
    sections changed (config_base and config_now: the file before and after); a change only to the files that decide
    and report (VERDICT) runs one quick model; and when the answer is still every model, `scope` (the sports named on
    the owner's label) narrows it to those sports plus any model whose own files changed."""
    models = models or [m for m in registry.models() if "backtest" in m.card]
    files = [c.strip().replace(chr(92), "/") for c in changed if c.strip()]
    known = {m.card["sport"] for m in models}
    notes: list[str] = []
    verdict = [c for c in files if c in VERDICT]
    rest = [c for c in files if c not in VERDICT and c != CONFIG_FILE]
    sports: set[str] = set()
    everything = False
    if CONFIG_FILE in files:
        got = config_sports(config_base, config_now, known) if config_base is not None and config_now is not None else None
        everything, sports = got is None, got or set()
    base = selected(rest, models, snapshot_base, snapshot_now)
    everything = everything or base is None
    direct = (base or []) + [m for m in models if m.card["sport"] in sports and m not in (base or [])]
    if not everything:
        pick = direct
    else:
        asked = [x for x in (scope or []) if x in known]
        if scope and len(asked) != len(scope):
            notes.append(f"The scope label names no sport of a model ({', '.join(x for x in scope if x not in known)}): ignored, every model runs.")
            asked = []
        if asked:
            # What only this change's own files select (a harness file selects nothing by itself).
            own = selected([c for c in rest if not (c.startswith(HARNESS) and not c.startswith("backtest/runs/")) and c != TABLE_FILE], models) or []
            pick = [m for m in models if m.card["sport"] in asked or m in own]
            left = sorted(m.name for m in models if m not in pick)
            notes.append(f"**Narrowed by label.** This change touches the harness, which by default runs every model. "
                         f"{scope_by or 'The owner'} set `backtest-scope:{','.join(asked)}`, so only those sports' models ran here"
                         + (f" (not run: {', '.join(left)})" if left else "") + ". The push to main after the merge runs every model in full.")
        else:
            pick = list(models)
    if verdict and not everything and not any(m.name == SMOKE for m in pick):
        smoke = [m for m in models if m.name == SMOKE]
        pick = pick + smoke
        if smoke:
            notes.append(f"{', '.join(verdict)} changed: the code that decides and reports, which cannot change a model's numbers. "
                         f"`{SMOKE}` ran as a check that the job works; the logic is held by tests/test_backtest.py.")
    return pick, notes


def selected(changed: list[str], models=None, snapshot_base: str | None = None, snapshot_now: str | None = None) -> list | None:
    """The models a change touches: a file in a model's card `code` list, in its backtest block's `code` list (a
    candidate's own files) or in its folder (not its committed reports); and, when the table definitions changed, every
    model of a sport whose tables changed (snapshot_base and snapshot_now: the file before and after).
    None means every model (a harness file changed, or the table file changed and the two versions were not given or
    differ outside the sports' definitions). Paths are repo-relative with forward slashes."""
    changed = [c.strip().replace(chr(92), "/") for c in changed if c.strip()]
    if any((c.startswith(HARNESS) and not c.startswith("backtest/runs/")) or c == CONFIG_FILE for c in changed):
        return None                  # (selection() takes the config file and the VERDICT files out before it asks)
    sports: set[str] = set()
    if TABLE_FILE in changed:
        got = table_sports(snapshot_base, snapshot_now) if snapshot_base is not None and snapshot_now is not None else None
        if got is None:
            return None
        sports = got
    out = []
    for m in models or [m for m in registry.models() if "backtest" in m.card]:
        own = {p.relative_to(m.root).as_posix() for p in m.files("code")}
        own |= set(m.card["backtest"].get("code", []))      # a candidate's code that the champion's `code` list doesn't hold
        folder = m.dir.relative_to(m.root).as_posix() + "/"
        reports = folder + "backtest/"
        if m.card["sport"] in sports or any(c in own or (c.startswith(folder) and not c.startswith(reports)) for c in changed):
            out.append(m)
    return out


def last_report(m) -> dict | None:
    from backtest.runner import tested_version
    p = m.dir / "backtest" / f"{tested_version(m)}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def comparable_point(rep: dict, prev: dict | None) -> float | None:
    """The recorded score on the same folds as this run: the pooled score when the folds match, else (a fast run
    against a full report) that fold's score from the report's by_fold. None when there is nothing comparable."""
    if prev is None:
        return None
    if list(prev.get("folds", [])) == list(rep["folds"]):
        return prev["evaluation"]["point"]
    by = prev["evaluation"].get("by_fold", {})
    if len(rep["folds"]) == 1 and str(rep["folds"][0]) in {str(k) for k in by}:
        return {str(k): v for k, v in by.items()}[str(rep["folds"][0])]
    return None


def judge(m, rep: dict, prev: dict | None) -> tuple[bool, list[str]]:
    spec = m.card["backtest"]
    notes, ok = [], True
    leaks = [k for k, v in rep["leakage"].items() if not v["passed"]]
    if leaks:
        ok = False
        notes.append(f"leakage test failed: {', '.join(leaks)}")
    before = comparable_point(rep, prev)
    if prev is not None and before is None:
        notes.append(f"no recorded score for fold(s) {rep['folds']} to compare this {rep['kind']} run with; regression check skipped")
    if before is not None:
        tol = spec.get("regression_tolerance", 0.01)
        sign = 1 if metrics.higher_is_better(rep["evaluation"]["metric"]) else -1
        delta = sign * (rep["evaluation"]["point"] - before)
        if delta < -tol:
            ok = False
            notes.append(f"{rep['evaluation']['metric']} got worse: {before:.4f} → {rep['evaluation']['point']:.4f} (tolerance {tol})")
    if not rep["gate"]["passed"] and not m.card.get("experimental"):
        ok = False
        notes.append("failed its pre-registered gate and isn't flagged experimental")
    return ok, notes


def table(rows: list[dict]) -> str:
    out = ["| Model | Version | Run | Metric | Now | Last recorded | vs. baseline (90% CI) | Gate | Leakage | Status | CI |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| " + " | ".join(str(r[k]) for k in ("model", "version", "kind", "metric", "now", "prev", "edge", "gate", "leakage", "status", "ci")) + " |")
    return "\n".join(out)


def run_one(m, fast: bool, write: bool) -> dict:
    """One model's backtest and CI's verdict on it, as plain data (a job writes it to a file; the merge reads it)."""
    prev = last_report(m)
    rep = runner.run(m.name, fast=fast, write=write)
    ok, notes = judge(m, rep, prev)
    notes = [f"**{m.name}**: {n}" for n in notes]
    ev = rep["evaluation"]
    if ev["baselines"]:
        b = next(iter(ev["baselines"].items()))
        edge = f"{b[0]}: {b[1]['paired']['est']:+.4f} ({b[1]['paired']['ci90'][0]:+.3f} to {b[1]['paired']['ci90'][1]:+.3f})"
    else:   # calibration gate (F4's lookup tables): the ECE against the noise bar
        nb = ev.get("ece_noise", {})
        edge = f"noise bar {nb['bar']:.4f} (q{nb['q']:.2f})" if nb else "no baseline"
    if "partial_r" in ev:   # pre-registered: the gate itself (pass_gate.partial_given) or reported beside it
        p = ev["partial_r"]
        role = "the gate" if "partial" in rep["gate"] else "reported, not gated"
        notes.append(f"**{m.name}**: partial r given {p['given']} {p['est']:+.3f} (90% interval {p['ci90'][0]:+.3f} to "
                     f"{p['ci90'][1]:+.3f}; {role})")
    before = comparable_point(rep, prev)
    row = {"model": m.name, "version": rep["version"], "kind": rep["kind"], "metric": rep["evaluation"]["metric"],
           "now": f"{rep['evaluation']['point']:.4f}", "prev": f"{before:.4f}" if before is not None else "none",
           "edge": edge,
           "gate": "pass" if rep["gate"]["passed"] else "fail",
           "leakage": "pass" if all(v["passed"] for v in rep["leakage"].values()) else "FAIL",
           "status": status(m.name)["state"], "ci": "ok" if ok else "BLOCK"}
    return {"model": m.name, "ok": ok, "row": row, "notes": notes}


def summary(results: list[dict], ran: list[str], ported: list[str], not_ported: list[str]) -> tuple[str, bool]:
    """The table and the verdict. `ran` is every model that was meant to run: one with no result (its job died before
    it could write one) blocks, and the summary says so."""
    by = {r["model"]: r for r in results}
    missing = [n for n in ran if n not in by]
    rows = [by[n]["row"] for n in ran if n in by]
    notes = [x for n in ran if n in by for x in by[n]["notes"]]
    notes += [f"**{n}**: no result (its job failed before the backtest finished)" for n in missing]
    skipped = [n for n in ported if n not in ran]
    nl = chr(10)
    md = "## Backtests" + nl * 2 + table(rows) + nl * 2 + (nl.join(f"- {n}" for n in notes) + nl * 2 if notes else "")
    md += f"Not run (this change doesn't touch them): {', '.join(skipped)}.{nl * 2}" if skipped else ""
    md += f"Not yet in the harness (A5-port): {', '.join(not_ported)}.{nl}" if not_ported else ""
    return md, not missing and all(by[n]["ok"] for n in ran)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--write", action="store_true", help="write reports and append to the run log")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--changed", help="file listing changed paths: only the models they touch run (default: all)")
    ap.add_argument("--snapshot-base", help="ingest/snapshot.py as it was before the change (with --changed)")
    ap.add_argument("--config-base", help="sparvi.toml as it was before the change (with --changed)")
    ap.add_argument("--scope", default="", help="sports named on the owner's backtest-scope label, comma-separated (with --changed)")
    ap.add_argument("--scope-by", default="", help="who set the label (for the summary)")
    ap.add_argument("--note", default="", help="with --merge: a file of lines to put above the table (how the models were chosen)")
    ap.add_argument("--select", action="store_true", help="print models=..., sports=..., matrix=... and note=... for CI, run nothing")
    ap.add_argument("--only", help="run this one model (a CI job per model)")
    ap.add_argument("--rows", help="with --only: write the model's result here for --merge")
    ap.add_argument("--merge", help="a folder of --rows files (searched recursively): write the summary, run nothing")
    ap.add_argument("--ran", help="with --merge: the models that were meant to run, comma-separated")
    a = ap.parse_args()
    ported = [m for m in registry.models() if "backtest" in m.card]
    not_ported = [m.name for m in registry.models() if "backtest" not in m.card]
    pick, how = ported, []
    if a.changed:
        base = Path(a.snapshot_base).read_text(encoding="utf-8") if a.snapshot_base and Path(a.snapshot_base).exists() else None
        now = (ROOT / TABLE_FILE).read_text(encoding="utf-8") if base is not None else None
        cbase = Path(a.config_base).read_text(encoding="utf-8") if a.config_base and Path(a.config_base).exists() else None
        cnow = (ROOT / CONFIG_FILE).read_text(encoding="utf-8") if cbase is not None else None
        with open(a.changed, encoding="utf-8") as f:
            pick, how = selection(f.read().splitlines(), ported, base, now, cbase, cnow, [x for x in a.scope.split(",") if x], a.scope_by)
    if a.select:
        print("note=" + " ".join(how).replace(chr(10), " "))
        print(f"models={','.join(m.name for m in pick)}")
        print(f"sports={','.join(sorted({m.card['sport'] for m in pick}))}")
        print("matrix=" + json.dumps([{"model": m.name, "sport": m.card["sport"]} for m in pick], separators=(",", ":")))
        return 0
    if a.merge:
        results = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(a.merge).rglob("*.json"))]
        results = [r for r in results if isinstance(r, dict) and {"model", "ok", "row", "notes"} <= set(r)]
        ran = [n for n in (a.ran or "").split(",") if n] or [r["model"] for r in results]
        md, all_ok = summary(results, ran, [m.name for m in ported], not_ported)
        how = Path(a.note).read_text(encoding="utf-8").strip() if a.note and Path(a.note).exists() else ""
        if how:
            md = md.replace("## Backtests" + chr(10) * 2, "## Backtests" + chr(10) * 2 + how + chr(10) * 2, 1)
    else:
        if a.only:
            pick = [m for m in ported if m.name == a.only]
            if not pick:
                raise SystemExit(f"{a.only} is not a model with a registered backtest")
        results = [run_one(m, a.fast, a.write) for m in pick]
        if a.rows:
            Path(a.rows).write_text(json.dumps(results[0] if a.only else results, indent=1) + chr(10), encoding="utf-8")
        md, all_ok = summary(results, [m.name for m in pick], [m.name for m in ported], not_ported)
    print(md)
    if a.summary:
        with open(a.summary, "w", encoding="utf-8") as f:
            f.write(md)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
