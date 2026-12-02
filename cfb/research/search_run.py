"""Run a search and write its aggregate result and report (CFBM-3a onward).

    python -m cfb.research.search_run profile --trials 60 --seeds 1 2 3     # needs the raw tables and the matrices
    python -m cfb.research.search_run profile --report                       # the report again from the committed result
    python -m cfb.research.search_run share --trials 40 --part 2             # one piece: a seed's run, or `--part shuffled`
    python -m cfb.research.search_run share --combine DIR                    # the result and report from the pieces in DIR

Writes cfb/research/output/search_<problem>.json (the summary, the spread between seeds, the shuffled-outcome run and
one line a trial) and review/cfb-models/search_<problem>.md. No prediction and no row is written.

A search result is a screen on seasons that have been seen before. It says which procedure to freeze as a candidate; the
sealed season is the test.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from cfb.research import search as S
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output"
DOCS = ROOT / "review" / "cfb-models"


def problem(name: str) -> S.Problem:
    if name == "profile":
        from cfb.research import profile_problem
        return profile_problem.build()
    from cfb.research import matrix_problems
    if name in matrix_problems.BUILDERS:
        return matrix_problems.build(name)
    raise SystemExit(f"no search problem named {name}")


def describe(p: S.Problem) -> dict:
    """What the search was run on: counts and names only."""
    r = p.rows
    return {"rows": int(len(r)), "players": int(r["entity"].nunique()), "segments": int(r["segment"].nunique()),
            "seasons": [int(r["season"].min()), int(r["season"].max())], "first_train": p.first_train,
            "groups": {g: len(c) for g, c in p.groups.items()}, "baselines": list(p.baselines),
            "space": {k: v for k, v in p.space.items()}, "inner": S.INNER, "keep": S.KEEP}


def report(res: dict) -> str:
    m, d, name = res["summary"], res["problem"], res["summary"]["problem"]
    picked = [n for v in m["selected"].values() for n in v]
    by_number = {t["number"]: t for t in res["trials"]}
    fam = Counter(by_number[n]["family"] for n in picked)
    grp = Counter(g for n in picked for g in by_number[n]["groups"] if g != "core")
    seg = Counter("a model a segment" if by_number[n]["segmented"] else "one model" for n in picked)
    chosen_blind = m["selected_within"] if m["rank_by"] == "within" else m["selected_r"]
    L = [f"# CFB player models: the {name} search", "",
         f"*Written by `python -m cfb.research.search_run {name}` from `cfb/research/output/search_{name}.json`. Aggregates only.*", "",
         f"**{m['trials']} trials** drawn from space `{m['space']}` (seed {m['seed']}), on {d['rows']:,} rows ({d['players']:,} players, "
         f"{d['segments']} segments, outcome seasons {d['seasons'][0]} to {d['seasons'][1]}). Each trial predicts every season from the "
         f"seasons before it. For each test season the trials are ranked on the {d['inner']} seasons before it and the best "
         f"{d['keep']} are averaged, so no test season's result comes from a choice that saw it.", "",
         "## The result", "",
         f"Trials are ranked on the **{'within-segment' if m['rank_by'] == 'within' else 'pooled'}** measure. On test seasons "
         f"{m['test_seasons'][0]} to {m['test_seasons'][-1]} ({m['rows']:,} rows, {m['players']:,} players), the selected procedure's "
         f"rank correlation with the outcome is **{m['selected_within']:.3f} within segment** (telling players apart inside a "
         f"segment and season) and {m['selected_r']:.3f} pooled (which also rewards knowing which segment runs higher).", "",
         "| Against | Within segment | Edge | 90% interval | Pooled | Edge | 90% interval | Clear of the seed spread |",
         "|---|---|---|---|---|---|---|---|"]
    for b, v in m["baselines"].items():
        L.append(f"| `{b}` | {v['within']:.3f} | {v['edge_within']['est']:+.4f} | {v['edge_within']['ci90'][0]:+.4f} to "
                 f"{v['edge_within']['ci90'][1]:+.4f} | {v['r']:.3f} | {v['edge']['est']:+.4f} | {v['edge']['ci90'][0]:+.4f} to "
                 f"{v['edge']['ci90'][1]:+.4f} | {'yes' if v.get('clear') else 'no'} |")
    L += ["", "By test season, on the ranking measure: " + ", ".join(f"{s} {r:.3f}" for s, r in m["by_season"].items()) + ".", "",
          "## How much of that is luck", "",
          f"- **Other seeds.** The same search with other trials drawn: {', '.join(f'{r:.3f}' for r in res['seeds']['selected_r'])} "
          f"(seeds {', '.join(str(s) for s in res['seeds']['seeds'])}; the ranking measure). The spread is {res['seeds']['spread']:.4f}; "
          "an edge smaller than that is a tie.",
          f"- **Shuffled outcomes.** The whole procedure on outcomes moved among players of the same season and segment finds "
          f"**{res['shuffled']['selected_within']:+.3f} within segment** and {res['shuffled']['selected_r']:+.3f} pooled. Within "
          "segment there is nothing left to find, so that figure should be near zero; the pooled one keeps whatever the "
          "segments' own averages give away, which is why it is not the measure to rank on where it is far from zero.",
          f"- **Peeking.** The best single trial chosen with the test seasons in view scores {m['best_trial_in_hindsight_r']:.3f} on "
          f"the ranking measure, against {chosen_blind:.3f} for the selected procedure, chosen blind. The gap "
          f"({m['best_trial_in_hindsight_r'] - chosen_blind:+.3f}) is what peeking would have overstated.",
          "- **Probability the search overfit.** " + (
              f"{m['overfit']['pbo']:.2f} over {m['overfit']['splits']:,} ways of splitting {m['overfit']['blocks']} blocks in half "
              f"({m['overfit']['trials']} trials): how often the trial that is best on one half is below the median on the other. "
              "Near one half means the ranking of trials is luck." if m["overfit"].get("pbo") is not None else "not enough blocks to say."),
          "", "## What the selected trials have in common", "",
          f"Across the test seasons, {len(picked)} selections. Family: " + ", ".join(f"{k} {v}" for k, v in fam.most_common()) + ". "
          + ", ".join(f"{k} {v}" for k, v in seg.most_common()) + ". Feature groups beside the core: "
          + (", ".join(f"`{k}` {v}" for k, v in grp.most_common()) if grp else "none") + ".", "",
          "| Group | Columns |", "|---|---|"]
    L += [f"| `{g}` | {n} |" for g, n in d["groups"].items()]
    L += ["", "## Limits", "",
          "- These seasons have been seen before. This chooses a procedure to freeze; the sealed season tests it.",
          "- The procedure is the candidate: the ranking rule and the space, not the trials it happened to pick here.",
          "- A row is a player who had the opportunities in both seasons: how well he plays if he plays.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--part", help="run one piece: a seed's number, or 'shuffled'")
    ap.add_argument("--combine", help="a folder holding the pieces search_<problem>_part_*.json")
    a = ap.parse_args()
    out, doc = OUT / f"search_{a.problem}.json", DOCS / f"search_{a.problem}.md"
    if a.combine:
        from pathlib import Path
        pieces = {f.stem.rsplit("_part_", 1)[1]: json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(a.combine).glob(f"search_{a.problem}_part_*.json"))}
        if "shuffled" not in pieces or len(pieces) < 2:
            raise SystemExit(f"need a piece a seed and the shuffled one; found {sorted(pieces)}")
        seeds = sorted((k for k in pieces if k != "shuffled"), key=int)
        if len({json.dumps(v["problem"], sort_keys=True) for v in pieces.values()}) != 1:
            raise SystemExit("the pieces were not run on the same problem")
        res = S.combine([pieces[k] for k in seeds], pieces["shuffled"])
        res["problem"] = pieces[seeds[0]]["problem"]
        out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        doc.write_text(report(res), encoding="utf-8", newline="\n")
        print(f"wrote {out.relative_to(ROOT)} and {doc.relative_to(ROOT)} from pieces {', '.join(seeds)} and shuffled")
        return
    if a.report:
        doc.write_text(report(json.loads(out.read_text(encoding="utf-8"))), encoding="utf-8", newline="\n")
        print(f"wrote {doc.relative_to(ROOT)} from {out.relative_to(ROOT)}")
        return
    p = problem(a.problem)
    print(f"{p.name}: {len(p.rows):,} rows, groups {', '.join(f'{g} {len(c)}' for g, c in p.groups.items())}", flush=True)
    if a.part:
        if a.part != "shuffled" and not a.part.isdigit():
            raise SystemExit("--part is a seed's number or 'shuffled'")
        res = S.part(p, a.trials, a.part, log=lambda s: print(s, flush=True))
        res["problem"] = describe(p)
        clean = json.loads(json.dumps(res, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o))
        piece = OUT / f"search_{a.problem}_part_{a.part}.json"
        piece.write_text(json.dumps(clean, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {piece.relative_to(ROOT)}")
        return
    res = S.search(p, a.trials, tuple(a.seeds), log=lambda s: print(s, flush=True))
    res.pop("_predictions")
    res["problem"] = describe(p)
    clean = json.loads(json.dumps(res, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o))
    out.write_text(json.dumps(clean, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    doc.write_text(report(clean), encoding="utf-8", newline="\n")
    m = res["summary"]
    print(f"wrote {out.relative_to(ROOT)} and {doc.relative_to(ROOT)}: selected within {m['selected_within']:.4f} pooled {m['selected_r']:.4f}; "
          + "; ".join(f"{b} within {v['within']:.4f} edge {v['edge_within']['est']:+.4f}" for b, v in m["baselines"].items())
          + f"; shuffled within {res['shuffled']['selected_within']:+.4f}")


if __name__ == "__main__":
    main()
