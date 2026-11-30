"""The feature store's report, written from cfb/research/output/features.json (aggregates only).

    python -m cfb.research.features_report        # -> review/cfb-models/features.md
"""
from __future__ import annotations

import json
from collections import defaultdict

from sparvi.config import ROOT

CATALOG = ROOT / "cfb" / "research" / "output" / "features.json"
DOC = ROOT / "review" / "cfb-models" / "features.md"
SUFFIX = {"": "other", "l1": "last season", "l2": "two seasons back", "l3": "three seasons back", "trend": "trend",
          "best": "best season", "career": "career", "seasons": "seasons played"}


def main() -> None:
    c = json.loads(CATALOG.read_text(encoding="utf-8"))
    ts = sorted(c["targets"], key=int)
    last = c["targets"][ts[-1]]
    L = ["# CFB player models: the feature store", "",
         "*Written by `python -m cfb.research.features_report` from `cfb/research/output/features.json`. Column names and "
         "aggregates only; the matrices themselves stay in `data/raw/cfb/research/features/`.*", "",
         "A row is a player and a target season: what was public about him on the decision date for that season. "
         f"The store reads through the research loader, which refuses any date after {c['seal']}, so no feature of any "
         "target season, the vault season included, can hold an outcome of the vault season.", "",
         f"**{len(c['names']):,} features** across {len(ts)} target seasons ({ts[0]} to {ts[-1]}).", "",
         "## Groups and blocks", ""]
    for g, doc in c["groups"].items():
        L.append(f"- **{g}**: {doc}")
    L.append("")
    L += ["| Block | What it holds |", "|---|---|"] + [f"| `{b}` | {doc} |" for b, doc in sorted(c["blocks"].items())]

    L += ["", "## Rows and features by target season", "",
          "Rows are every player with a roster row or a box-score line in the three seasons before. \"Skill, rostered\" "
          "is quarterbacks, backs, receivers and tight ends on a roster the season before: the players the three models "
          "score today.", "",
          "| Target season | Rows | Skill, rostered | Features | Not yet available | Always empty |", "|---|---|---|---|---|---|"]
    for t in ts:
        r = c["targets"][t]
        L.append(f"| {t} | {r['rows']:,} | {r['skill_rows']:,} | {r['features']:,} | {r['missing_names']:,} | {r['empty_features']:,} |")
    L += ["", "\"Not yet available\" counts features that exist for some other target season and not this one "
          "(a third season back before enough seasons are held; a statistic the source began carrying later).", ""]

    L += [f"## Features by block, target season {ts[-1]}", "",
          "Share filled: the mean, over the block's features, of the share of rows that hold a value. Most features describe "
          "one kind of opportunity (dropbacks, carries or targets), so a player holds the features of his own position.", "",
          "| Block | Columns for | Features | Filled, all rows | Filled, skill and rostered |", "|---|---|---|---|---|"]
    tot = defaultdict(int)
    for r in sorted(last["by_block"], key=lambda r: (r["block"], r["suffix"])):
        tot[r["block"]] += r["n"]
        L.append(f"| `{r['block']}` | {SUFFIX.get(r['suffix'], r['suffix'])} | {r['n']:,} | {r['filled']:.1%} | {r['filled_skill']:.1%} |")
    L += ["", "Features per block: " + ", ".join(f"`{b}` {n:,}" for b, n in sorted(tot.items())) + ".", ""]

    L += ["## Invariance on the real data", ""]
    if c.get("invariance"):
        L += ["The matrix for a target season, rebuilt from scratch with every table of that season or later taken away from "
              "the loader and every row dated after a read overwritten (`python -m cfb.research.features_build --invariance "
              "<season>`). Numbers are compared exactly. The store reads a season after it ends, so few real rows are dated "
              "after a read: on real data the removed tables are the test, and the planted-leak test on a made-up league in "
              "CI (`tests/test_cfb_store.py`) is the one that exercises the overwriting, with a second test that a deliberate "
              "leak does change the features.", "",
              "| Target season | Rows | Features | Later tables removed | Reads | Later rows overwritten | Identical |", "|---|---|---|---|---|---|---|"]
        L += [f"| {t} | {v['rows']:,} | {v['features']:,} | {v['tables_removed']:,} | {v['reads']:,} | {v['rows_overwritten']:,} | "
              f"{'yes' if v['identical'] else '**NO**'} |" for t, v in sorted(c["invariance"].items())]
    else:
        L.append("Not run yet.")
    notes = ROOT / "cfb" / "research" / "features_notes.md"
    if notes.exists():
        L += [""] + notes.read_text(encoding="utf-8").splitlines()
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
