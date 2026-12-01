"""The reading report (CFBM-R), written from cfb/research/literature.yml.

    python -m cfb.research.literature_report        # -> review/cfb-models/literature.md

The source file holds one entry per source that was read, three lists and the notes for Matt. This script only lays
them out and counts them; it adds no claim of its own. Every count in the report is computed here.
"""
from __future__ import annotations

from collections import Counter

import yaml

from sparvi.config import ROOT

SRC = ROOT / "cfb" / "research" / "literature.yml"
DOC = ROOT / "review" / "cfb-models" / "literature.md"
PLANNED_HOURS = 440            # PLAN-cfb-models section 6: runner-hours before the freeze, as approved on Nov 30, 2026
READ = {"full": "Read in full", "part": "Read in part", "abstract": "Abstract only",
        "secondary": "Not read: a piece about it was"}
COUNTED = {"full": "read in full", "part": "read in part", "abstract": "known from the abstract only",
           "secondary": "known only through a press piece or an encyclopedia article"}
TOPICS = {"credit": "Splitting credit among teammates; player value from play-by-play",
          "development": "Development and aging", "selection": "Selection: who is observed",
          "translation": "Translation between levels", "transfers": "Transfers",
          "recruiting": "Recruiting ratings", "reliability": "What persists; small samples",
          "baseline": "Baselines", "similar": "Similar-player methods", "projection": "College to professional",
          "coaching": "Coaches, programs and scheme", "intervals": "Intervals",
          "ml": "Machine learning, quantitative finance and sports models outside football"}
KIND = {"group": "Feature group", "choice": "Trial choice", "check": "Report or check"}
FREEZE = {"yes": "Yes", "part": "In part", "waits": "Waits"}


def load() -> dict:
    d = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    keys = [s["key"] for s in d["sources"]]
    if len(keys) != len(set(keys)):
        raise ValueError("a source key is repeated")
    for s in d["sources"]:
        if s["read"] not in READ or s["topic"] not in TOPICS or s["strength"] not in ("strong", "moderate", "weak", "none"):
            raise ValueError(f"{s['key']}: read, topic or strength is not one of the allowed values")
        if s["read"] in ("abstract", "secondary") and s["strength"] != "none":
            raise ValueError(f"{s['key']}: evidence cannot be graded from an abstract or a piece about the work")
    for section in ("supported", "doubtful", "unanswerable", "ideas"):
        for x in d[section]:
            for k in x.get("sources") or x["prompted_by"]:
                if k not in keys:
                    raise ValueError(f"{section}: unknown source {k}")
    return d


def cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "/")


def refs(keys: list[str], n: dict[str, int]) -> str:
    return ", ".join(f"[{n[k]}]" for k in sorted(keys, key=n.get))


def main() -> None:
    d = load()
    src = sorted(d["sources"], key=lambda s: list(TOPICS).index(s["topic"]))        # stable: file order within a topic
    n = {s["key"]: i + 1 for i, s in enumerate(src)}
    how = Counter(s["read"] for s in src)
    sup = d["supported"]
    added = sum(x["hours"] for x in sup)
    by_freeze = Counter(str(x["freeze"]) for x in sup)
    top = sorted(sup, key=lambda x: -x["hours"])[:3]
    nov = d["novel"]
    nov_hours = nov["per_entry_hours"] * nov["entries_assumed"]

    L = ["# CFB player models: what the published research says, and what it changes here", "",
         "*Written by `python -m cfb.research.literature_report` from `cfb/research/literature.yml` (row CFBM-R). "
         "Numbers in the table are the sources' own, copied from the text that was read. The counts are computed by the "
         "script.*", "",
         "## How it was read", "",
         f"{len(src)} rows: " + ", ".join(f"{how[k]} {COUNTED[k]}" for k in READ if how[k]) + ". "
         "A row marked in part says which part. A detail appears only if it was in the text read; a paper known "
         "through another paper's description is listed under \"Named and not read\" and its findings are not stated. "
         "Free, public pages only; a site that refused a script was not worked around.", "",
         "The reading was done in two passes. The first followed the topics in the brief. The second (Dec 1, at Matt's "
         "direction) went outside football: machine learning, quantitative finance and sports models in other sports, "
         "both for methods and as the starting point for ideas of our own.", "",
         "Most of the public work on these questions is about professional leagues, baseball, basketball or hockey. "
         "Little is about college football players, and the college football sources are mostly weak. Where a row is "
         "from another sport, the row says so and the change proposed here is a design to test on our data, not a "
         "number to import.", "",
         "## For Matt", ""]
    for x in d["for_matt"]:
        L.append(f"- **{x['title']}** {cell(x['text'])}")

    L += ["", "## The sources", ""]
    for topic, title in TOPICS.items():
        rows = [s for s in src if s["topic"] == topic]
        if not rows:
            continue
        L += [f"### {title}", "",
              "| # | Source | Read | Data and sample | What it found | Evidence | What it changes here |", "|---|---|---|---|---|---|---|"]
        for s in rows:
            read = READ[s["read"]] + (f". {cell(s['read_note'])}" if s.get("read_note") else "")
            ev = ("Cannot be judged" if s["strength"] == "none" else s["strength"].capitalize()) + f". {cell(s['strength_note'])}"
            L.append(f"| {n[s['key']]} | {cell(s['cite'])}. *{cell(s['where'])}* | {read} | {cell(s['data'])} | {cell(s['found'])} | {ev} | {cell(s['changes'])} |")
        L.append("")

    L += ["## List 1: supported by the reading, and missing from the store or the search space", "",
          "Each is a named feature group, a named choice for a trial, or a report. Hours are runner-hours added, as "
          "estimates of the same kind as the plan's.", "",
          "| Name | Kind | What | From | By the freeze | Hours |", "|---|---|---|---|---|---|"]
    for x in sup:
        fz = FREEZE[str(x["freeze"])] + (f". {cell(x['freeze_note'])}" if x.get("freeze_note") else "")
        L.append(f"| **{x['name']}** | {KIND[x['kind']]} | {cell(x['what'])} | {refs(x['sources'], n)} | {fz} | {x['hours']} |")

    L += ["", "## List 2: planned or built, and the reading says it does not work as it stands", "",
          "Nothing is removed by this report. Each row gives the evidence and a proposal; keeping or dropping is Matt's "
          "decision, and the nested search decides what any model uses.", "",
          "| What | The evidence | From | Proposal |", "|---|---|---|---|"]
    for x in d["doubtful"]:
        L.append(f"| {cell(x['what'])} | {cell(x['evidence'])} | {refs(x['sources'], n)} | {cell(x['proposal'])} |")

    L += ["", "## List 3: what free data cannot answer", "",
          "In order of how much the reading suggests each would add. The order rests on thin evidence: one vendor's "
          "paper, one public system's stated weights, and tables without intervals. It feeds the vendor quotes "
          "(decision 6). **Nothing here is a purchase, and none is proposed.**", "",
          "| Rank | Question | What the reading says it would add | From | Evidence for the size |", "|---|---|---|---|---|"]
    for i, x in enumerate(d["unanswerable"], 1):
        ev = "None" if x["evidence"] == "none" else x["evidence"].capitalize()
        L.append(f"| {i} | {cell(x['question'])} | {cell(x['adds'])} | {refs(x['sources'], n)} | {ev} |")

    L += ["", "## Ideas of our own that the reading prompted", "",
          f"{len(d['ideas'])} ideas for the register of new signals (CFBM-N). None is an entry yet and none has been "
          "looked at in the data: each is written into the register with its exact definition before it is tested, and "
          "every one counts toward the number of tries the register reports.", "",
          "| Idea | The football reason | Prompted by |", "|---|---|---|"]
    for x in d["ideas"]:
        L.append(f"| **{x['name']}** | {cell(x['reason'])} | {refs(x['prompted_by'], n)} |")

    L += ["", "## Runner-hours and the freeze", "",
          f"The plan approved on Nov 30 holds about {PLANNED_HOURS} runner-hours before the freeze. List 1 adds about "
          f"{added} ({added / PLANNED_HOURS:.0%}); the three largest items ({', '.join(x['name'] for x in top)}) are "
          f"{sum(x['hours'] for x in top)} of it. "
          f"Of its {len(sup)} items, {by_freeze['yes']} can be in place for the January 15 freeze, "
          f"{by_freeze['part']} in part and {by_freeze['waits']} wait; the table says which part. "
          "The freeze date does not move: an item that is not ready is left out of the search and recorded as not run.", "",
          f"The register of new signals (CFBM-N) is costed at {nov['per_entry_hours']} runner-hours an entry; at "
          f"{nov['entries_assumed']} entries that is about {nov_hours:.0f}. {cell(nov['note'])}", "",
          "The search space of CFBM-2a is not yet fixed, so the trial choices above go into it directly and no "
          "extension with its own trial numbers is needed.", "",
          "## Named and not read", "",
          "| What | Why not | Why it matters |", "|---|---|---|"]
    for x in d["not_read"]:
        L.append(f"| {cell(x['what'])} | {cell(x['why'])} | {cell(x['matters'])} |")
    L.append("")
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(f"wrote {DOC.relative_to(ROOT)}: {len(src)} sources, {len(sup)} supported items, {added} runner-hours added")


if __name__ == "__main__":
    main()
