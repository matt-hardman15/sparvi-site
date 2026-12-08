"""PORTAL-LINK: how often a rule-3 link (a unique full name at another school) is the right man, and what the check
on it (`cfb.fit.portal.plausible`) keeps and refuses.

A link is counted right when the linked player is on the entry's destination roster the season he transfers into, so
only finished windows with a destination can be scored. Prints counts only, never a name.

    uv run python -m cfb.qa.portal_link [first window] [last window]
"""
from __future__ import annotations

import sys

import pandas as pd

from cfb.fit import portal as P
from sparvi.config import RAW as RAW_ROOT

RAW = RAW_ROOT / "cfb" / "players"


def scored(t: int) -> pd.DataFrame:
    """Window t's rule-3 links with a destination on season t's rosters, as the unchecked rule makes them."""
    entries = pd.read_parquet(RAW / f"portal_{t}.parquet").assign(season=t)
    rosters = {s: pd.read_parquet(RAW / f"roster_{s}.parquet") for s in (t - 2, t - 1)}
    was, P.CHECKED_FROM = P.CHECKED_FROM, 10**6
    try:
        lk = P.link(entries, rosters)
    finally:
        P.CHECKED_FROM = was
    last = rosters[t - 1].assign(id=rosters[t - 1]["id"].astype(str)).drop_duplicates("id").set_index("id")
    nxt = pd.read_parquet(RAW / f"roster_{t}.parquet")
    on = set(zip(nxt["id"].astype(str), nxt["team"], strict=True))
    teams = frozenset(last["team"].dropna())
    d = lk[(lk["link_method"] == "any_t1") & lk["destination"].isin(set(nxt["team"]))].copy()
    d["right"] = [(i, dest) in on for i, dest in zip(d["player_id"], d["destination"], strict=True)]
    team, pos = d["player_id"].map(last["team"]), d["player_id"].map(last["position"])
    d["school"] = ["respelled" if P.same_school(o, tm, teams) else "another" for o, tm in zip(d["origin"], team, strict=True)]
    fam = [(P.FAMILY.get(P._text(a)), P.FAMILY.get(P._text(b))) for a, b in zip(d["position"], pos, strict=True)]
    d["position_check"] = ["missing" if a is None or b is None else "agrees" if a == b else "differs" for a, b in fam]
    d["kept"] = [P.plausible(o, a, tm, b, teams) for o, a, tm, b in zip(d["origin"], d["position"], team, pos, strict=True)]
    return d[["season", "school", "position_check", "kept", "right"]]


def main(first: int = 2021, last: int = 2026) -> int:
    d = pd.concat([scored(t) for t in range(first, last + 1)], ignore_index=True)
    print(f"rule-3 links with a known destination, windows {first} to {last}: {len(d)}, right {int(d['right'].sum())}")
    print(d.groupby(["school", "position_check"])["right"].agg(links="size", right="sum").to_string())
    print(d.groupby("kept")["right"].agg(links="size", right="sum").to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(*(int(a) for a in sys.argv[1:3])))
