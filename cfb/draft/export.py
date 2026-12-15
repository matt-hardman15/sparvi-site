"""NFL draft picks by program (CFB-DRAFT): counts only, for the draft page and each team page's draft section.

    python -m cfb.draft.export

Reads the draft tables the research pull writes (data/raw/cfb/extra/draft_<season>.parquet: the draft held the spring
after that season), so it is run by hand on a machine that has them, once a year after the draft; no workflow runs it
and a build without those tables keeps the published file. Writes site/data/cfb/draft.json:

    first, last     the first and last draft counted
    years, groups   the order of every by_year and by_group list
    picks           every pick in those drafts; elsewhere = picks from colleges without a Sparvi team page
    programs        one row per team page: total, first_round, rank (by total; ties share a rank), by_year, by_round
                    (rounds 1 to 7), by_group, and first_picks: its first-round picks as [draft, overall pick, name,
                    position group], newest first. A program with no pick is listed with zeros.

Counts, and the first-round picks by name (Matt, Dec 15 2026): about one pick in eight. No other player is named and
no other field of a pick's row is published (terms: no bulk redistribution of the source's tables).
A position the grouping does not know stops the export.
"""
from __future__ import annotations

import json

import pandas as pd

from sparvi.config import RAW, ROOT
from sparvi.io import SchemaError, write_json

SRC = RAW / "cfb" / "extra"
OUT = ROOT / "site" / "data" / "cfb"
GROUPS = ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "ST"]
GROUP_OF = {"Quarterback": "QB", "Running Back": "RB", "Fullback": "RB", "Wide Receiver": "WR", "Tight End": "TE",
            "Offensive Tackle": "OL", "Offensive Guard": "OL", "Center": "OL",
            "Defensive Tackle": "DL", "Defensive End": "DL", "Defensive Edge": "DL",
            "Outside Linebacker": "LB", "Inside Linebacker": "LB", "Linebacker": "LB",
            "Cornerback": "DB", "Safety": "DB", "Punter": "ST", "Place Kicker": "ST", "Long Snapper": "ST"}
ROUNDS = list(range(1, 8))
PICKS_A_DRAFT = (240, 270)          # a seven-round draft with compensatory picks: 253 to 262 in the drafts of 2015 to 2026


def load() -> pd.DataFrame:
    files = sorted(SRC.glob("draft_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no draft tables in {SRC}")
    d = pd.concat([pd.read_parquet(f, columns=["draftYear", "overall", "round", "position", "collegeTeam", "name"]) for f in files], ignore_index=True)
    return d.astype({"draftYear": int, "overall": int, "round": int})


def document(d: pd.DataFrame, teams: list[dict]) -> dict:
    """The published file from the picks table and the team pages' list (site/data/cfb/teams.json)."""
    if d.duplicated(["draftYear", "overall"]).any() or d["collegeTeam"].isna().any():
        raise SchemaError("cfb draft: a pick is listed twice or has no college")
    if d.loc[d["round"] == 1, "name"].fillna("").str.strip().eq("").any():
        raise SchemaError("cfb draft: a first-round pick has no name")
    unknown = sorted(set(d["position"].dropna()) - set(GROUP_OF)) + (["(none)"] if d["position"].isna().any() else [])
    if unknown:
        raise SchemaError(f"cfb draft: positions the grouping does not know: {unknown}")
    if not d["round"].isin(ROUNDS).all():
        raise SchemaError("cfb draft: a round outside 1 to 7")
    years = sorted(int(y) for y in d["draftYear"].unique())
    if years != list(range(years[0], years[-1] + 1)):
        raise SchemaError(f"cfb draft: a draft is missing between {years[0]} and {years[-1]}")
    size = d.groupby("draftYear").size()
    if not size.between(*PICKS_A_DRAFT).all():
        raise SchemaError(f"cfb draft: a draft with a number of picks outside {PICKS_A_DRAFT}: {size[~size.between(*PICKS_A_DRAFT)].to_dict()}")
    d = d.assign(group=d["position"].map(GROUP_OF))
    ids = [t["id"] for t in teams]
    mine = d[d["collegeTeam"].isin(set(ids))]
    rows = []
    for team in ids:
        x = mine[mine["collegeTeam"] == team]
        rows.append({"team": team, "total": int(len(x)), "first_round": int((x["round"] == 1).sum()),
                     "by_year": [int((x["draftYear"] == y).sum()) for y in years],
                     "by_round": [int((x["round"] == r).sum()) for r in ROUNDS],
                     "by_group": [int((x["group"] == g).sum()) for g in GROUPS],
                     "first_picks": [[int(p.draftYear), int(p.overall), str(p.name).strip(), p.group]
                                     for p in x[x["round"] == 1].sort_values(["draftYear", "overall"], ascending=[False, True])[
                                         ["draftYear", "overall", "name", "group"]].itertuples(index=False)]})
    rows.sort(key=lambda r: (-r["total"], -r["first_round"], r["team"]))
    totals = [r["total"] for r in rows]
    for r in rows:
        r["rank"] = 1 + sum(t > r["total"] for t in totals)
    return {"first": years[0], "last": years[-1], "years": years, "groups": GROUPS, "picks": int(len(d)), "elsewhere": int(len(d) - len(mine)),
            "programs": rows}


def main() -> None:
    teams = json.loads((OUT / "teams.json").read_text(encoding="utf-8"))
    doc = document(load(), teams)
    write_json(OUT / "draft.json", doc)
    top = doc["programs"][0]
    print(f"cfb draft: {doc['picks']:,} picks in the drafts of {doc['first']} to {doc['last']}; {doc['picks'] - doc['elsewhere']:,} from "
          f"{sum(1 for r in doc['programs'] if r['total'])} of {len(doc['programs'])} programs with a page; most: {top['team']} ({top['total']})")


if __name__ == "__main__":
    main()
