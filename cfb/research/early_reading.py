"""What reading a season before its conference championship games changes, measured on 2025 (VAULT-1, Dec 3 2026).

    python -m cfb.research.early_reading        -> review/cfb-models/early_reading.md

The vault's first score was registered on games through the conference championships. Before that was amended to the
regular season (Matt, Dec 3 2026), the dress rehearsals and the vault rehearsal on 2025 were run twice: read as of
December 8, 2025 (after that season's title games; the files in cfb/research/output/) and as of December 3, 2025
(before them; the same files in cfb/research/output/early_reading/). This sets the two side by side. It reads those
aggregate files and nothing else; every number in the report is in them. No 2026 outcome is involved.
"""
from __future__ import annotations

import json

from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output"
EARLY = OUT / "early_reading"
DOC = ROOT / "review" / "cfb-models" / "early_reading.md"
PROBLEMS = ("profile", "fit", "share", "stay")


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def candidate(d: dict) -> dict:
    """One dress rehearsal as the report needs it: rows, score, the smallest low end of an edge, the verdict."""
    o = d["opening"]
    if o["path"] == "under_card":
        ev = o["evaluation"]
        lows = {b: v["paired"]["ci90"][0] for b, v in ev["baselines"].items()}
        return {"rows": ev["n"], "score": ev["point"], "tightest": min(lows, key=lows.get), "low": min(lows.values()), "passed": o["passed"], "dated": True}
    e = o["early"]
    lows = {b: v["edge"]["ci90"][0] for b, v in e["baselines"].items()}
    return {"rows": e["rows_scored"], "score": e["within"], "tightest": min(lows, key=lows.get), "low": min(lows.values()), "passed": e["passed"],
            "finished_score": o["finished"]["within"], "dated": True}


def report() -> str:
    a, b = read(EARLY, "vault_rehearsal_2025.json"), read(OUT, "vault_rehearsal_2025.json")
    out = ["# The 2025 season read before and after its conference championship games", "",
           "*Written by `python -m cfb.research.early_reading` from the aggregate files in `cfb/research/output/` and "
           "`cfb/research/output/early_reading/`. Season 2025 only; no 2026 outcome is involved.*", "",
           f"Two readings of the same season with the same code: as of **{a['as_of']}** ({a['games']['completed_games']:,} finished games, "
           f"the last on {a['games']['last']}) and as of **{b['as_of']}** ({b['games']['completed_games']:,} finished games, the last on "
           f"{b['games']['last']}). The second is the reading the opening was first registered for.", "",
           "## Each candidate through the opening's scoring", "",
           f"| Candidate | Rows, {a['as_of']} | Score | Lowest edge's low end | Result | Rows, {b['as_of']} | Score | Lowest edge's low end | Result |",
           "|---|---|---|---|---|---|---|---|---|"]
    same = []
    for p in PROBLEMS:
        da, db = read(EARLY, f"dress_{p}.json"), read(OUT, f"dress_{p}.json")
        x, y = candidate(da), candidate(db)
        if da["opening"] == db["opening"]:
            same.append(p)
        v = lambda c: "passed" if c["passed"] else "not passed"                                    # noqa: E731
        out.append(f"| `{p}` | {x['rows']:,} | {x['score']:.4f} | {x['low']:+.4f} (`{x['tightest']}`) | {v(x)} | {y['rows']:,} | {y['score']:.4f} | "
                   f"{y['low']:+.4f} (`{y['tightest']}`) | {v(y)} |")
    out += ["", "A candidate passes when the low end of the 90% interval of its edge is above zero against every baseline."]
    if same:
        out += ["", "Identical at both dates: " + ", ".join(f"`{p}`" for p in same) + ". The fit card's outcome is read as held on the day "
                "the code runs, not by date, so on a finished season the two readings are the same reading and this rehearsal cannot show "
                "what the title games change for it. The nearest evidence is the share-at-destination outcome below. At the opening itself "
                "the data on file is the data of that day."]
    out += ["", "Each reading is its own run: the candidates are fitted again on the runner it gets, and two runners have given scores a "
            "few ten-thousandths apart from the same inputs (the trials selected were the same). Where an outcome below is unchanged between "
            "the dates and the score still differs (`stay`), that difference is the runner's, not the date's."]
    out += ["", "## The outcomes themselves: the early reading against the finished season", "",
            f"| Outcome | Players | Rank correlation with the finished season, {a['as_of']} | Unchanged | Rank correlation, {b['as_of']} | Unchanged |", "|---|---|---|---|---|---|"]
    for col, label in (("y_share", "Share of the team's work"), ("y_stay", "Stayed with his team"), ("y_share_dst", "Share at the destination (transfers)")):
        out.append(f"| {label} | {a[col]['scored_final']:,} | {a[col]['rank_correlation_early_with_final']:.4f} | {a[col]['equal']:.1%} | "
                   f"{b[col]['rank_correlation_early_with_final']:.4f} | {b[col]['equal']:.1%} |")
    out += ["", "## The published versions, by their own registered tests", "",
            f"| Model | Rows, {a['as_of']} | Score | Rows, {b['as_of']} | Score |", "|---|---|---|---|---|"]
    for m in b["published"]:
        out.append(f"| `{m}` | {a['published'][m]['rows']:,} | {a['published'][m]['point']:.4f} | {b['published'][m]['rows']:,} | {b['published'][m]['point']:.4f} |")
    if "as_opened" in a["y_share"]:
        out += ["", "## The same season read as the 2026 opening held it", "",
                "The research pull (box scores by game, FCS games and rosters, game- and team-level tables) never requests a season "
                "while it is sealed, so the 2026 opening held none of its tables for 2026. The readings above held them for 2025. "
                f"Here the {a['as_of']} reading is made once more with 2025's research tables hidden, and set against the reading that had them.", "",
                "| Outcome | Players scored | Same value as with the tables | Rank correlation with that reading | Rank correlation with the finished season |",
                "|---|---|---|---|---|"]
        for col, label in (("y_share", "Share of the team's work"), ("y_stay", "Stayed with his team"), ("y_share_dst", "Share at the destination (transfers)")):
            o = a[col]["as_opened"]
            out.append(f"| {label} | {o['scored']:,} | {o['equal_to_early']:.2%} | {o['rank_correlation_with_early']:.4f} | {o['rank_correlation_with_final']:.4f} |")
        out += ["", "| Candidate | Score with the tables | Score without them | Lowest edge's low end without them | Result without them |", "|---|---|---|---|---|"]
        for name in ("share", "stay"):
            o = read(EARLY, f"dress_{name}.json")["opening"]
            if "as_opened" not in o:
                continue
            c = o["as_opened"]
            lows = {k: v["edge"]["ci90"][0] for k, v in c["baselines"].items()}
            out.append(f"| `{name}` | {o['early']['within']:.4f} | {c['within']:.4f} | {min(lows.values()):+.4f} (`{min(lows, key=lows.get)}`) | "
                       f"{'passed' if c['passed'] else 'not passed'} |")
        out += ["", "The profile and the fit are scored through their cards' own modules, which read none of these tables. "
                "The registered rescore after the final reads 2026 with them (pulled on December 3, 2026, after the opening)."]
    out += ["", "## How to read this", "",
            "- One season. It says what the title games changed in 2025, not what they will change in another season.",
            "- The title games add a game for a small share of teams; the outcomes are season-long shares and rates.",
            "- Neither reading includes bowls or the playoff. The finished season is scored separately in both, and for 2026 it is the registered rescore."]
    return "\n".join(out) + "\n"


def main() -> int:
    DOC.write_text(report(), encoding="utf-8", newline="\n")
    print(f"wrote {DOC.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
