"""Players who have said they will transfer, before CFBD lists them (PORTAL-ANNOUNCED).

CFBD's portal records start when a player is formally in the portal, which for most is the day the window opens.
Players say they are leaving weeks earlier, and that is when a staff builds its list. This reads a public tracker of
those announcements and keeps one private table:

    data/raw/cfb/players/announced_{t}.parquet     one row per source x player, for the window into season t

    python -m ingest.cfb.announced                 # the coming window (cfb.season + 1)

Source: On3's transfer wire (Matt, Nov 30 2026: use whatever source has it), read with ordinary requests under a
plain client name; no login, no key. Only facts are kept (who, where from, position, when, status): none of the
source's ratings or valuations. A row in `MANUAL` (a file in this folder) adds a player by hand, or corrects or
leaves out one of the wire's rows (`corrected`).

The wire shows the newest 50 players of a position and its further pages are not reachable this way, so the table is
kept as a union: a player once seen stays, with the status the source last showed for him. Daily pulls miss nothing
unless more than 50 players of one position are added between two of them; `missed` in the summary counts that.
A player no longer on the wire's first page keeps his last status (the source also drops nobody: a withdrawal is a
status). If the source refuses or changes shape, the last table is kept and the run says so.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from sparvi.config import RAW, cfb

OUT = RAW / "cfb" / "players"
MANUAL = Path(__file__).with_name("announced_manual.csv")
WIRE = "https://www.on3.com/transfer-portal/wire/football/{t}/?pos={pos}"
AGENT = "portal-board-reader/1.0"
# The board's positions, and since DEF-ANNOUNCED (Matt, Dec 7 2026) the defenders' list's: one request a position.
POSITIONS = ("QB", "RB", "WR", "TE", "EDGE", "DL", "LB", "CB", "S")
PAGE = 50                                     # players the wire shows for one position
PAUSE = 2.0                                   # seconds between requests
COLUMNS = ["season", "source", "source_id", "firstName", "lastName", "position", "origin", "status", "announced", "withdrawn"]
# The source's status types, as the board uses them. Anything else is refused (a shape change).
STATUS = {"Expected": "announced", "Entered": "entered", "Committed": "entered", "Enrolled": "entered", "Signed": "entered",
          "Withdrawn": "withdrawn"}
# The source's school names where CFBD's differ (the link also falls back to a unique full name).
SCHOOL = {"Miami (FL)": "Miami", "Ole Miss Rebels": "Ole Miss", "UConn": "Connecticut", "Southern Miss": "Southern Mississippi",
          "UL Monroe": "Louisiana Monroe", "ULM": "Louisiana Monroe", "UMass": "Massachusetts", "Hawaii": "Hawai'i",
          "San Jose State": "San José State", "Sam Houston State": "Sam Houston", "Appalachian St.": "Appalachian State",
          "Pitt": "Pittsburgh", "USF": "South Florida", "FIU": "Florida International", "NC State": "NC State"}


class SourceChanged(RuntimeError):
    pass


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "text/html"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def parse(html: str, t: int) -> tuple[list[dict], int]:
    """The wire page's embedded list -> (rows, the count the source reports for this filter)."""
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise SourceChanged("no embedded data on the page")
    try:
        pp = json.loads(m.group(1))["props"]["pageProps"]
        rows = []
        for r in pp["list"]:
            p, s = r["player"], r["status"]
            kind = s["type"]
            if kind not in STATUS:
                raise SourceChanged(f"unknown status {kind!r}")
            school = (s.get("transferredAsset") or {}).get("name")
            if not school:
                continue                      # no school to leave: not a transfer the board can place
            first = (p.get("firstName") or "").strip()
            last = (p.get("lastName") or "").strip() or (p.get("fullName") or "").strip()
            gone = s.get("transferWithdrawn")
            rows.append({"season": t, "source": "on3", "source_id": str(p["key"]), "firstName": first, "lastName": last,
                         "position": p["position"]["abbr"], "origin": SCHOOL.get(school, school),
                         "status": "withdrawn" if gone else STATUS[kind],
                         "announced": str(s.get("transferEntered") or s["date"])[:10], "withdrawn": gone[:10] if gone else None})
        return rows, int(pp["pagination"]["count"])
    except (KeyError, TypeError, ValueError) as e:
        raise SourceChanged(f"the page's data has a different shape ({type(e).__name__}: {e})") from e


FIX = "on3:"            # a hand row whose source_id is on3:<the wire's id> corrects that wire row instead of adding a player
NOT_LISTED = "not_listed"   # ... and with this status the wire's row is left out of the table


def _hand(t: int) -> pd.DataFrame:
    if not MANUAL.exists():
        return pd.DataFrame(columns=COLUMNS)
    m = pd.read_csv(MANUAL, dtype=str, comment="#").assign(source="manual")
    m["season"] = m["season"].astype(int)
    return m[m["season"] == t].reindex(columns=COLUMNS)


def manual(t: int) -> pd.DataFrame:
    """Hand entries for window t: same columns, source 'manual', source_id = any stable text (e.g. name-school)."""
    m = _hand(t)
    return m[~m["source_id"].fillna("").str.startswith(FIX)]


def corrected(df: pd.DataFrame, t: int) -> pd.DataFrame:
    """The table with the hand corrections to wire rows applied (Dec 8 2026). The wire's name or school for a player
    can differ from the roster's, and the board links an entry it cannot place at its school to the one roster player
    in the country with that name: a Purdue edge the wire calls by his first name and the rosters by another became a
    running back somewhere else. A correction row names the wire's id; its filled fields replace the wire's (so he
    matches the entry the board already has), or `not_listed` leaves the wire's row out: for a player from a school
    with no roster here, whose name belongs to someone else on one. Applied on every pull, since the wire's row comes
    back with each read."""
    fix = _hand(t)
    fix = fix[fix["source_id"].fillna("").str.startswith(FIX)]
    if fix.empty or df.empty:
        return df
    out = df.copy()
    for r in fix.itertuples():
        hit = (out["source"] == "on3") & (out["source_id"] == r.source_id[len(FIX):])
        if r.status == NOT_LISTED:
            out = out[~hit]
            continue
        for c in ("firstName", "lastName", "position", "origin", "status", "announced", "withdrawn"):
            v = getattr(r, c)
            if isinstance(v, str) and v:
                out.loc[hit, c] = v
    return frame(out)


def frame(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.astype({c: "string" for c in COLUMNS if c != "season"}).astype({"season": "int64"})
    return df.drop_duplicates(["source", "source_id"], keep="last").sort_values(["source", "source_id"]).reset_index(drop=True)


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Union of what was known and what the source shows now. A player seen again takes the new row, except that his
    first announcement date is kept (the source moves its date when the status changes)."""
    both = pd.concat([old, new], ignore_index=True)
    first = both.groupby(["source", "source_id"])["announced"].min()
    out = frame(both)
    out["announced"] = [first[(s, i)] for s, i in zip(out["source"], out["source_id"], strict=True)]
    return out.astype({"announced": "string"})


def pull(t: int, get=fetch, pause: float = PAUSE) -> dict:
    """Read the wire for window t and rewrite its table. Returns a summary; on a refused or changed source the table
    is left as it was and the summary carries `error`."""
    path = OUT / f"announced_{t}.parquet"
    old = pd.read_parquet(path) if path.exists() else frame([])
    known = set(old.loc[old["source"] == "on3", "source_id"])
    rows, missed = [], 0
    try:
        for i, pos in enumerate(POSITIONS):
            if i:
                time.sleep(pause)
            got, count = parse(get(WIRE.format(t=t, pos=pos)), t)
            got = [r for r in got if r["position"] == pos]
            rows += got
            # Players the source counts that have never been seen here: beyond the page, and added since the last pull.
            missed += max(0, count - len({r["source_id"] for r in got} | {i for i in known if _pos(old, i) == pos}))
    except (SourceChanged, OSError) as e:
        kept = corrected(old, t)              # a correction made by hand does not wait for the source to answer
        if path.exists() and not kept.equals(old):
            kept.to_parquet(path, index=False)
        return {"window": t, "rows": len(kept), "new": 0, "missed": None, "error": f"{type(e).__name__}: {e}"}
    out = corrected(merge(old, pd.concat([frame(rows), frame(manual(t))], ignore_index=True)), t)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return {"window": t, "rows": len(out), "new": len(out) - len(old), "missed": missed, "error": None,
            "status": out["status"].value_counts().sort_index().to_dict()}


def _pos(old: pd.DataFrame, source_id: str) -> str | None:
    r = old.loc[(old["source"] == "on3") & (old["source_id"] == source_id), "position"]
    return r.iloc[0] if len(r) else None


def main() -> int:
    s = pull(cfb().season + 1)
    if s["error"]:
        print(f"announced transfers, {s['window']} window: source not read ({s['error']}); kept the last table ({s['rows']} rows)")
        return 0                              # the board still refreshes from what is known; the data checks report its age
    print(f"announced transfers, {s['window']} window: {s['rows']} players ({s['new']} new), by status {s['status']}"
          + (f"; {s['missed']} the source counts were not reachable" if s["missed"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
