"""CFBM-D1/D2 report: what the endpoint probe found and which tables were built, written from the two aggregate files
(cfb/research/output/probe.json, extra_tables.json). No number here is typed by hand.

    python -m cfb.research.data_report        # -> review/cfb-models/data.md
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output"
DOC = ROOT / "review" / "cfb-models" / "data.md"
DETAIL = ("/passing/players/season", "/rushing/players/season", "/passing/plays", "/rushing/plays")


def _share(detail: str) -> float:
    hit, n = (int(x.replace(",", "")) for x in re.match(r"([\d,]+) of ([\d,]+)", detail).groups())
    return hit / n if n else 1.0


def _lowest(d: dict[str, str]) -> tuple[str, float]:
    s = min(d, key=lambda k: _share(d[k]))
    return s, _share(d[s])


def main() -> None:
    probe = json.loads((OUT / "probe.json").read_text(encoding="utf-8"))
    ex = json.loads((OUT / "extra_tables.json").read_text(encoding="utf-8"))
    reqs = probe["requests"]
    ok = [r for r in reqs if r["status"] == 200]
    refused = [r for r in reqs if r["status"] != 200]

    by_season = defaultdict(dict)                       # endpoint -> season -> rows, for plain per-season requests
    for r in ok:
        p = r["params"]
        y = p.get("year", p.get("startYear"))
        if y is not None and set(p) <= {"year", "week", "startYear", "endYear"} and p.get("startYear") == p.get("endYear"):
            key = r["endpoint"] + (" (one week)" if "week" in p else "")
            by_season[key][y] = max(by_season[key].get(y, 0), r["rows"])
    detail_first = {}
    for e in DETAIL:
        rows = {}
        for k in (e, e + " (one week)"):
            for y, n in by_season.get(k, {}).items():
                rows[y] = max(rows.get(y, 0), n)
        have = sorted(y for y, n in rows.items() if n)
        detail_first[e] = (have[0] if have else None, sorted(y for y, n in rows.items() if not n))
    firsts = {v[0] for v in detail_first.values()}
    empty = sorted({y for v in detail_first.values() for y in v[1]})

    L = ["# CFB player models: the data pull (CFBM-D1, CFBM-D2)", "",
         "*Written by `python -m cfb.research.data_report` from `cfb/research/output/probe.json` and `extra_tables.json`. "
         "Aggregates only: no row of the source's data is in this file or the repository.*", "",
         "## What the probe found", "",
         f"{len(reqs)} requests were made by the probe ({len(ok)} answered, {len(refused)} refused for a missing parameter). "
         f"With the pull that followed, {ex['calls_logged']:,} calls were logged against the monthly quota.", ""]
    if len(firsts) == 1 and None not in firsts:
        first = firsts.pop()
        L += [f"**The pass and rush detail starts in {first}.** Depth of target, yards after catch, completion probability, run "
              f"direction and line yards by player come back empty for every earlier season asked ({', '.join(map(str, empty))}). "
              f"A feature for a decision before season t reads season t-1, so no development fold up to {first} can train on "
              f"these fields; the first season a model could be scored with them is the one after {first}, the vault season, "
              "with no earlier season to learn their weights from. "
              "They are pulled and recorded so the history starts now, and they are not candidates' inputs before the freeze.", ""]
    L += ["Rows returned by season, for the endpoints asked in more than one season:", "",
          "| Endpoint | " + " | ".join(str(y) for y in sorted({y for d in by_season.values() for y in d})) + " |",
          "|---|" + "---|" * len({y for d in by_season.values() for y in d})]
    years = sorted({y for d in by_season.values() for y in d})
    for e in sorted(by_season):
        if len(by_season[e]) > 1:
            L.append(f"| `{e}` | " + " | ".join(f"{by_season[e][y]:,}" if y in by_season[e] else "" for y in years) + " |")
    capped = sorted({r["endpoint"] for r in ok if r.get("at_a_round_count")})
    L += ["", "Responses that stopped at a round count (a cap, so the endpoint cannot be pulled in bulk): "
          + (", ".join(f"`{e}`" for e in capped) if capped else "none") + ".", ""]
    if refused:
        L += ["Refused requests (each needs a team or a week, so it costs a call a week or more):", ""]
        L += [f"- `{r['endpoint']}` with {r['params'] or 'no parameters'}" for r in refused]
        L.append("")

    L += ["## Tables built", "",
          f"Seasons {ex['seasons'][0]} to {ex['seasons'][1]}, from {ex['requests']:,} cached responses. The current season is not "
          "requested: it is the sealed vault season until VAULT-1. Files are in `data/raw/cfb/extra/` (not committed), held "
          "to `contracts/cfb_extra_ingest.yml`, and recorded in the private snapshots with the date each became public.", "",
          "| Table | What | Seasons | Rows | Columns | Public from |", "|---|---|---|---|---|---|"]
    for name, t in ex["tables"].items():
        ss = sorted(t["rows"])
        span = ss[0] if len(ss) == 1 else f"{ss[0]}-{ss[-1]}" + ("" if len(ss) == int(ss[-1]) - int(ss[0]) + 1 else f" ({len(ss)})")
        L.append(f"| `{name}` | {t['description']} | {span} | {sum(t['rows'].values()):,} | {t['columns']} | {t['public']} |")
    cs, cv = _lowest(ex["box_coverage"])
    as_, av = _lowest(ex["box_agreement"])
    ds, dv = _lowest(ex["draft_linked"])
    full = sum(_share(v) == 1.0 for v in ex["box_agreement"].values())
    L += ["", "## Checks", "",
          f"{ex['n_checks']:,} checks, {ex['n_failed']} failed (`python -m ingest.cfb.extra --check`): every file against the contract "
          "(columns, types, one row per key, no missing key), and three that the tables mean what the features will assume:", "",
          f"- **Box scores cover the schedule.** The lowest season is {cs}: {ex['box_coverage'][cs].split(' (')[0]} completed FBS games "
          f"have a player box score ({cv:.1%}).",
          f"- **Box-score player ids are the season tables' ids.** Receiving yards summed from box scores match the season table "
          f"within 5% for every player with 100 or more yards in {full} of {len(ex['box_agreement'])} seasons; the lowest is {as_} "
          f"({ex['box_agreement'][as_].split(' players')[0]}, {av:.1%}).",
          f"- **Draft picks link to rosters.** The lowest season is {ds}: {ex['draft_linked'][ds].split(' (')[0]} picks from programs "
          f"we hold a roster for carry an athlete id on that roster ({dv:.1%}).", ""]
    L += (ROOT / "cfb" / "research" / "data_notes.md").read_text(encoding="utf-8").splitlines()
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
