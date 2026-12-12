"""Entries linked to a roster player by name alone, and the ones someone has looked at (PORTAL-LINK, Dec 8 2026).

An entry that cannot be placed on its own school's roster is linked to the one roster player in the country with that
full name (`cfb/fit/portal.py`, its third rule, written for a school the two sources spell differently). When the
school really is another one, the site says a man is transferring who has said nothing: on Dec 8 2026 a running back
at SE Louisiana stood in for a Purdue edge the wire calls by another first name, and Iowa's quarterback for a
Division II receiver. The rule is the fit model's code and is not changed here. This module lists what it links
(`by_name_alone`) and holds the list of those that were looked at (`link_reviewed.csv`); the standing test
(`plausibility/cfb.py`) fails if a published player is linked this way and is not on that list. Since PORTAL-LINK-HOLD
(Dec 11 2026) the link itself leaves such an entry out until he is reviewed (`cfb.fit.portal.link`, method `held`), so
the test lists who is held instead of stopping the board.

A reviewed row is either two spellings of one school (no player id: it covers every player there) or one player (his
roster id: the schools differ and he is still the same man, e.g. an entry that names a school he left). A link to the
wrong man is never reviewed: it is corrected where the entry comes from (`ingest/cfb/announced_manual.csv` for the
wire's rows), and then no longer appears here.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REVIEWED = Path(__file__).with_name("link_reviewed.csv")
NAME_ALONE = "any_t1"            # the link method's name in cfb/fit/portal.py
COLUMNS = ["player_id", "name", "position", "entry_school", "roster_school", "roster_position"]


def tables(L, t: int) -> list[Path]:
    """The raw files `by_name_alone` reads for window t (the standing test runs only where they exist)."""
    return [L.tables[f"players_{k}"][1].path for k in (f"portal_{t}", f"roster_{t - 1}", f"roster_{t - 2}") if f"players_{k}" in L.tables]


def by_name_alone(L, t: int, as_of) -> pd.DataFrame:
    """Window t's entries filed by as_of that the name-only rule linked: one row an entry, with the school and
    position its source gives and the ones on the roster it was linked to. L is the board's loader, so the entries
    include the players who have only announced, as the site's board does."""
    from cfb.fit import model as M
    from cfb.fit.portal import link
    as_of = pd.Timestamp(as_of)
    p = M.portal(L, t, as_of)
    if p.empty:
        return pd.DataFrame(columns=COLUMNS)
    filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
    rosters = {s: L.load(f"players_roster_{s}", min(as_of, M.done(s))) for s in (t - 2, t - 1)}
    lk = link(p[(filed <= as_of).to_numpy()].assign(season=t), rosters, hold=False)    # every link the rule makes, held or not
    lk = lk[lk["link_method"] == NAME_ALONE]
    r = rosters[t - 1].assign(id=rosters[t - 1]["id"].astype(str)).drop_duplicates("id").set_index("id")
    return pd.DataFrame({
        "player_id": lk["player_id"].astype(str).to_numpy(),
        "name": (lk["firstName"].fillna("") + " " + lk["lastName"].fillna("")).str.strip().to_numpy(),
        "position": lk["position"].to_numpy(dtype=object), "entry_school": lk["origin"].to_numpy(dtype=object),
        "roster_school": r["team"].reindex(lk["player_id"].astype(str)).to_numpy(dtype=object),
        "roster_position": r["position"].reindex(lk["player_id"].astype(str)).to_numpy(dtype=object)}, columns=COLUMNS)


def reviewed(path: Path | None = None) -> pd.DataFrame:
    """The reviewed list: entry_school, roster_school, player_id ('' for a school's two spellings), reason."""
    df = pd.read_csv(path or REVIEWED, dtype=str, comment="#", keep_default_na=False)
    return df[["entry_school", "roster_school", "player_id", "reason"]]


def held(rows: pd.DataFrame, rev: pd.DataFrame) -> list[str]:
    """The entries linked by name alone that nobody has reviewed: the link leaves them out (PORTAL-LINK-HOLD)."""
    schools = {(r.entry_school, r.roster_school) for r in rev.itertuples() if not r.player_id}
    players = {(r.entry_school, r.roster_school, r.player_id) for r in rev.itertuples() if r.player_id}
    return [f"{r.name} ({r.position} at {r.entry_school}; the roster player is "
            f"{r.roster_position if isinstance(r.roster_position, str) else '(no position)'} at {r.roster_school}, id {r.player_id})"
            for r in rows.itertuples()
            if (r.entry_school, r.roster_school) not in schools and (r.entry_school, r.roster_school, r.player_id) not in players]


def unreviewed(rows: pd.DataFrame, published: set[str], rev: pd.DataFrame) -> tuple[list[str], int]:
    """(the published players linked by name alone whom nobody has reviewed, how many published players are linked
    that way). A player is reviewed when his two schools are on the list as spellings of one school, or when he is
    on it himself with those two schools."""
    schools = {(r.entry_school, r.roster_school) for r in rev.itertuples() if not r.player_id}
    players = {(r.entry_school, r.roster_school, r.player_id) for r in rev.itertuples() if r.player_id}
    bad, n = [], 0
    for r in rows.itertuples():
        if r.player_id not in published:
            continue
        n += 1
        if (r.entry_school, r.roster_school) in schools or (r.entry_school, r.roster_school, r.player_id) in players:
            continue
        bad.append(f"{r.name} ({r.player_id}): his entry says {r.position} at {r.entry_school}, the roster player of that name is "
                   f"{r.roster_position if isinstance(r.roster_position, str) else "(no position)"} at {r.roster_school}")
    return bad, n
