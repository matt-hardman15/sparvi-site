"""Transfer-portal entries linked to CFBD athlete ids (SYSTEM-FIT F0).

CFBD's portal records carry a name, position, origin, destination, date, and rating, but no athlete id. An entry for
season t (the season the player transfers into) is linked to a roster player, in order:
  1. same normalized full name on the origin team's season t-1 roster (unique)
  2. same full name on the origin team's season t-2 roster (players who sat a season out)
  3. same full name, unique among every roster of season t-1 (origin spelled differently, e.g. "Miami (OH)")
  4. same normalized last name and first initial on the origin team's season t-1 roster (unique)
Unlinked entries are kept with player_id None. Name normalization is the play-player parser's (accents, suffixes,
punctuation ignored).

Rule 3 is checked from the 2027 window on (PORTAL-LINK, `plausible`): a unique name alone had put two other men on
the board. The link stands when the entry's school is the roster's with words added or dropped, or when the two
positions are in the same family. The evidence (2021 to 2026 windows, rule-3 links whose destination is known, counted right
when the linked player is on the destination's roster the next season) is in review/model-changes.md. Earlier windows
keep their links as the published models were fitted and tested on them (`CHECKED_FROM`). A refused link ends the
search: the entry is left unlinked, as rule 4 has only ever been tried for a name no roster holds exactly once.

A rule-3 link that passes is held until a person has reviewed it (PORTAL-LINK-HOLD, Dec 11 2026): from the same window
on, it stands only when its two schools, or the player himself, are on `cfb/portal/link_reviewed.csv`. Otherwise the
entry is left unlinked with the method `held`, so every list made from the links (the board, the defenders', the
specialists', the linemen's, the ledger's) leaves him out until the review row is added. The standing test lists who is
held (`plausibility/cfb.py`). Before this, an unreviewed link stopped the whole board until it was reviewed.
"""
from __future__ import annotations

import pandas as pd

from ingest.cfb.play_players import norm

CHECKED_FROM = 2027                # the first window whose rule-3 links must pass `plausible`
HELD = "held"                      # link_method of a rule-3 link left out until it is reviewed (PORTAL-LINK-HOLD)
FAMILY = {"QB": "QB", "PRO": "QB", "DUAL": "QB",
          "RB": "RB", "FB": "RB", "APB": "RB",
          "WR": "REC", "TE": "REC",
          "OL": "OL", "OT": "OL", "OG": "OL", "G": "OL", "C": "OL", "OC": "OL", "IOL": "OL",
          "DL": "FRONT", "DE": "FRONT", "DT": "FRONT", "NT": "FRONT", "EDGE": "FRONT", "SDE": "FRONT", "WDE": "FRONT",
          "LB": "FRONT", "OLB": "FRONT", "ILB": "FRONT",
          "DB": "DB", "CB": "DB", "S": "DB",
          "K": "ST", "PK": "ST", "P": "ST", "LS": "ST"}


def _text(v) -> str:
    return v if isinstance(v, str) else ""


def same_school(origin, team, teams: frozenset | set) -> bool:
    """The entry's school is the roster's team with words added or dropped ("Nicholls State" / "Nicholls"). Never
    when the entry's school is itself a team on that season's rosters: then it is a different school ("Texas" /
    "Texas A&M"). Likeness of spelling is not used: it takes "West Alabama" for "North Alabama"."""
    if origin in teams:
        return False
    a, b = norm(_text(origin)), norm(_text(team))
    if not a or not b:
        return False
    ta, tb = set(a.split()), set(b.split())
    return ta <= tb or tb <= ta


def plausible(origin, position, team, roster_position, teams: frozenset | set) -> bool:
    """Whether a unique full name at another school (rule 3) may be taken for the entry's player."""
    if same_school(origin, team, teams):
        return True
    a, b = FAMILY.get(_text(position)), FAMILY.get(_text(roster_position))
    return a is not None and a == b


def _index(roster: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, dict, frozenset]:
    r = roster.assign(id=roster["id"].astype(str), full=(roster["firstName"].fillna("") + " " + roster["lastName"].fillna("")).map(norm),
                      il=roster["firstName"].fillna("").map(lambda s: norm(s)[:1]) + "|" + roster["lastName"].fillna("").map(norm))
    by_team_full = r.groupby(["team", "full"])["id"].agg(lambda s: sorted(set(s)))
    by_full = r.groupby("full")["id"].agg(lambda s: sorted(set(s)))
    by_team_il = r.groupby(["team", "il"])["id"].agg(lambda s: sorted(set(s)))
    pos = r["position"] if "position" in r.columns else pd.Series([None] * len(r), index=r.index, dtype=object)
    who = dict(zip(r["id"], zip(r["team"], pos, strict=True), strict=True))        # a unique name is one id, so one row
    return by_team_full, by_full, by_team_il, who, frozenset(r["team"].dropna())


def reviewed_keys() -> tuple[set, set]:
    """(school pairs, (entry school, roster school, player id) triples) of `cfb/portal/link_reviewed.csv`."""
    from cfb.portal.links import reviewed
    rev = reviewed()
    return ({(r.entry_school, r.roster_school) for r in rev.itertuples() if not r.player_id},
            {(r.entry_school, r.roster_school, r.player_id) for r in rev.itertuples() if r.player_id})


def link(portal: pd.DataFrame, rosters: dict[int, pd.DataFrame], hold: bool = True) -> pd.DataFrame:
    """portal (one season key or many) + rosters by season -> portal with player_id and link_method. With hold (the
    default), a checked window's rule-3 link that nobody has reviewed is left unlinked with the method `held`;
    `hold=False` gives the link as the rule makes it (the list a person reviews, `cfb/portal/links.py`)."""
    out = []
    cache = {}
    keys = None
    for t, g in portal.groupby("season"):
        for s in (t - 1, t - 2):
            if s in rosters and s not in cache:
                cache[s] = _index(rosters[s])
        prev, prev2 = cache.get(t - 1), cache.get(t - 2)
        for r in g.itertuples():
            full = norm(f"{r.firstName or ''} {r.lastName or ''}")
            il = f"{norm(r.firstName or '')[:1]}|{norm(r.lastName or '')}"
            pid, how = None, None
            for method, idx, key in (("origin_t1", prev and prev[0], (r.origin, full)), ("origin_t2", prev2 and prev2[0], (r.origin, full)),
                                     ("any_t1", prev and prev[1], full), ("initial_last", prev and prev[2], (r.origin, il))):
                if idx is None:
                    continue
                c = idx.get(key, [])
                if len(c) != 1:
                    continue
                if method == "any_t1" and t >= CHECKED_FROM:
                    team, rpos = prev[3][c[0]]
                    if not plausible(r.origin, getattr(r, "position", None), team, rpos, prev[4]):
                        break             # left unlinked: rule 4 never saw a name that is unique in the country
                    if hold:
                        keys = keys or reviewed_keys()
                        if (r.origin, team) not in keys[0] and (r.origin, team, c[0]) not in keys[1]:
                            how = HELD    # left out until a person has looked at him
                            break
                pid, how = c[0], method
                break
            out.append({**r._asdict(), "player_id": pid, "link_method": how})
    if not out:                       # no entries yet (a window shown before it opens)
        return portal.assign(player_id=pd.Series(dtype=object), link_method=pd.Series(dtype=object))
    return pd.DataFrame(out).drop(columns=["Index"])
