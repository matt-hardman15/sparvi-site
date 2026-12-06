"""The vault opening's report, written from its aggregate file (CFBM-V, VAULT-1). Its shape was fixed on Dec 2 2026,
before the 2026 season was opened, on the dress rehearsals' 2025 records: the same tables whatever the result.

    python -m cfb.research.vault_report cfb/research/output/vault_2026_first.json
        -> review/cfb-models/vault_2026_first.md

Reads the one JSON file and nothing else. Every number in the report is in that file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from sparvi.config import ROOT

DOCS = ROOT / "review" / "cfb-models"
TEST = {"profile": "its card's test, on the card's rows (the published version is a baseline)",
        "fit": "its card's test, on the card's rows (the published version is a baseline)",
        "share": "component test: rank correlation within position group",
        "stay": "component test: rank correlation within position group"}


def num(x, digits: int = 4, sign: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def edges(c: dict) -> dict[str, dict]:
    """baseline -> {value, est, low, high}, from either kind of candidate result."""
    if "evaluation" in c:                                    # under its card
        return {b: {"value": v["value"], "est": v["paired"]["est"], "low": v["paired"]["ci90"][0], "high": v["paired"]["ci90"][1]}
                for b, v in c["evaluation"]["baselines"].items()}
    return {b: {"value": v["within"], "est": v["edge"]["est"], "low": v["edge"]["ci90"][0], "high": v["edge"]["ci90"][1]}
            for b, v in c.get("baselines", {}).items()}


def score(c: dict):
    return c["evaluation"]["point"] if "evaluation" in c else c.get("within")


def rows(c: dict):
    return c["evaluation"]["n"] if "evaluation" in c else c.get("rows_scored")


def verdict(c: dict) -> str:
    if c.get("run") is False:
        return "not run"
    return "passed" if c["passed"] else "not passed"


def report(res: dict, source: str) -> str:
    o = res["opening"]
    which = "first score" if o["which"] == "first" else "rescore on the finished season"
    out = [f"# CFB player models: the {o['season']} vault, {which}", "",
           f"*Written by `python -m cfb.research.vault_report` from `{source}`. Aggregates only. A season is read once for its first "
           "score and once more when it is finished; each candidate's predictions were stored and hashed before either.*", "",
           f"Season {o['season']} read as of **{o['as_of']}**: {o['games']['completed_games']:,} finished games on file, the last on {o['games']['last']}. "
           f"Commit `{o.get('code', '')[:8]}`, run {o.get('run', '')}.", ""]
    if o.get("resumed"):
        out += ["**This opening was resumed.** The first attempt was recorded and did not produce a result:", ""]
        out += [f"- Resume {a['n']} (commit `{a['code'][:8]}`, run {a['run']}; first attempt commit `{a['first_code'][:8]}`, run {a['first_run']}): {a['reason']}"
                for a in o["resumed"]]
        out.append("")
    out += ["## What passed", "",
            "| Candidate | Test | Rows scored | Score | Best baseline | Smallest edge | Its 90% interval | Result |", "|---|---|---|---|---|---|---|---|"]
    for name in ("profile", "fit", "share", "stay"):
        c = res["candidates"][name]
        e = edges(c)
        if not e:
            out.append(f"| `{name}` | {TEST[name]} | {rows(c) or 0:,} | n/a | n/a | n/a | n/a | **{verdict(c)}** |")
            continue
        best = max(e, key=lambda b: e[b]["value"])
        tight = min(e, key=lambda b: e[b]["low"])
        out.append(f"| `{name}` | {TEST[name]} | {rows(c):,} | {num(score(c))} | `{best}` {num(e[best]['value'])} | {num(e[tight]['est'], sign=True)} over `{tight}` "
                   f"| {num(e[tight]['low'], sign=True)} to {num(e[tight]['high'], sign=True)} | **{verdict(c)}** |")
    out += ["", "A candidate passes when the low end of the 90% interval of its edge is above zero against every registered baseline "
            "(the smallest low end is shown). \"Not passed\" covers both a candidate that is worse and one whose edge the season's rows cannot "
            "separate from zero: read the interval.", ""]
    for name in ("profile", "fit"):
        c = res["candidates"][name]
        out.append(f"`{name}`: {c['rows_with_a_frozen_prediction']:,} of the card's {c['rows_in_the_cards_test']:,} rows have a frozen prediction "
                   f"(coverage {c['coverage']:.1%}; the registered minimum is {c['min_coverage']:.0%})." + ("" if c.get("run", True) else f" {c['reason']}."))
    for name in ("share", "stay"):
        c = res["candidates"][name]
        out.append(f"`{name}`: {c.get('rows_scored', 0):,} of {c['rows_frozen']:,} frozen rows have an outcome"
                   + (f"; pooled across position groups the rank correlation is {num(c['pooled'])}." if c.get("pooled") is not None else "."))
    out += ["", "## Each candidate against its baselines", ""]
    for name in ("profile", "fit", "share", "stay"):
        c = res["candidates"][name]
        e = edges(c)
        out += [f"### `{name}`: {verdict(c)}", ""]
        if not e:
            out += ["Nothing was scored.", ""]
            continue
        out += [f"Score {num(score(c))} on {rows(c):,} rows.", "", "| Baseline | Its score | Edge | 90% interval | Clear of zero |", "|---|---|---|---|---|"]
        out += [f"| `{b}` | {num(v['value'])} | {num(v['est'], sign=True)} | {num(v['low'], sign=True)} to {num(v['high'], sign=True)} | {'yes' if v['low'] > 0 else 'no'} |"
                for b, v in sorted(e.items(), key=lambda kv: -kv[1]["value"])]
        out.append("")
    out += ["## The published versions, by their own registered tests", "",
            "| Model | Rows | Score | Best baseline | Gate |", "|---|---|---|---|---|"]
    for model, p in res["published"].items():
        ev = p["evaluation"]
        b = max(ev["baselines"], key=lambda k: ev["baselines"][k]["value"]) if ev.get("baselines") else None
        out.append(f"| `{model}` | {p['rows']:,} | {num(ev['point'])} | " + (f"`{b}` {num(ev['baselines'][b]['value'])}" if b else "n/a")
                   + f" | {'passed' if p['gate']['passed'] else 'not passed'} |")
    out += ["", "## How to read this", "",
            "- **First score and rescore.** The first score reads the regular season (as amended on December 3, 2026, before the season was read; "
            "it was first registered through the conference championship games). Title games, bowls and the playoff are not in it. The same "
            "frozen files are scored again on the finished season, and both are reported. The first score decides the gate.",
            "- **A pass is for the procedure.** A candidate that passes is refitted with this season in its training data before anything is published.",
            "- **One season.** Each test here is one season's rows. The searches' own estimates, over several seasons, are in the search reports beside this one.",
            "- **Nothing here was tuned on this season.** The candidates, their baselines and their gates were registered, and the predictions "
            "stored under the hashes below, before the season was read.", "",
            "| Candidate | sha256 of its frozen file |", "|---|---|"]
    out += [f"| `{p}` | `{h}` |" for p, h in sorted(o["frozen"].items())]
    return "\n".join(out) + "\n"


def main() -> int:
    src = Path(sys.argv[1])
    res = json.loads(src.read_text(encoding="utf-8"))
    o = res["opening"]
    doc = DOCS / f"vault_{o['season']}_{o['which']}.md"
    doc.write_text(report(res, src.as_posix()), encoding="utf-8", newline="\n")
    print(f"wrote {doc.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
