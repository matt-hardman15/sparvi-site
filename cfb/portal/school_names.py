"""School spellings the portal entries use that the rosters do not (PORTAL-SCHOOL-NAMES, Dec 11 2026).

An entry placed on a roster by name alone stops the daily board until its two schools are reviewed (`links.py`,
`link_reviewed.csv`). Most such stops are one school spelled two ways ("Central Connecticut State" / "Central
Connecticut"), and each new spelling stopped a run. This lists every entry school seen in any window on file that is not a
team on the latest rosters (the ones the coming window is linked to), with the roster teams the link rule would accept as the same school
(`cfb.fit.portal.same_school`: words added or dropped), and how many entries used it. Reviewing those pairs once, before a
window, keeps the stops for what needs a person: a man whose two schools really differ.

    python -m cfb.portal.school_names            # every window with raw files; aggregate counts only
    python -m cfb.portal.school_names --csv out  # the same, written as a CSV to review

Prints school names and counts only, never a player.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from cfb.fit.portal import same_school
from cfb.portal import links as LK

RAW = Path("data/raw/cfb/players")


def entry_schools(t: int) -> pd.Series:
    """Window t's entry schools with counts: CFBD's entries and, where the file exists, the announced-transfer wire's."""
    parts = []
    for name in (f"portal_{t}", f"announced_{t}"):
        p = RAW / f"{name}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=["origin"])["origin"])
    if not parts:
        return pd.Series(dtype=int)
    s = pd.concat(parts).dropna()
    s = s[s.str.strip() != ""]
    return s.value_counts()


def roster_teams(season: int) -> frozenset:
    p = RAW / f"roster_{season}.parquet"
    return frozenset(pd.read_parquet(p, columns=["team"])["team"].dropna()) if p.exists() else frozenset()


def table(windows: list[int], season: int) -> pd.DataFrame:
    """Every entry school used in any of the windows, against season's roster teams (the rosters the next window's
    entries are linked to): one row per (entry school, roster team the rule would take it for), with the windows it
    appeared in and its entries. An entry school with no such team gets one row with roster_school empty: the rule
    never links it as a spelling."""
    teams = roster_teams(season)
    seen: dict[str, dict] = {}
    for t in windows:
        for origin, n in entry_schools(t).items():
            s = seen.setdefault(origin, {"windows": set(), "entries": 0})
            s["windows"].add(t)
            s["entries"] += int(n)
    rows = []
    for origin, s in seen.items():
        if origin in teams:
            continue
        match = sorted(tm for tm in teams if same_school(origin, tm, teams))
        for tm in match or [""]:
            rows.append({"entry_school": origin, "roster_school": tm, "windows": ",".join(str(w) for w in sorted(s["windows"])),
                         "entries": s["entries"], "candidates": len(match)})
    out = pd.DataFrame(rows, columns=["entry_school", "roster_school", "windows", "entries", "candidates"])
    rev = LK.reviewed()
    done = {(r.entry_school, r.roster_school) for r in rev.itertuples() if not r.player_id}
    out["reviewed"] = [(a, b) in done for a, b in zip(out["entry_school"], out["roster_school"], strict=True)]
    return out.sort_values(["roster_school", "entry_school"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--season", type=int, help="the rosters to check against (default: the latest on file)")
    a = ap.parse_args(argv)
    wins = sorted(int(p.stem.split("_")[1]) for p in RAW.glob("portal_*.parquet"))
    season = a.season or max(int(p.stem.split("_")[1]) for p in RAW.glob("roster_*.parquet"))
    d = table(wins, season)
    pairs = d[d["roster_school"] != ""]
    print(f"entry schools of windows {wins[0]}-{wins[-1]} against the {season} rosters: {len(pairs)} spelling pairs ({int(pairs['reviewed'].sum())} reviewed), "
          f"{int((d['roster_school'] == '').sum())} entry schools with no roster team the rule takes them for")
    if a.csv:
        d.to_csv(a.csv, index=False)
    else:
        with pd.option_context("display.max_rows", None, "display.width", 200):
            print(pairs.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
