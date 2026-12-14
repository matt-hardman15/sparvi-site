"""Players who have declared for the NFL draft with college eligibility left (PORTAL-DECLARED).

The returning rooms take a player with eligibility left who is not in the portal to be back (Matt, Dec 9 2026; again
Dec 14). The one piece of news that makes that wrong is a draft declaration: he is leaving, and no portal entry will
ever say so. This reads a public tracker of those declarations and keeps one private table:

    data/raw/cfb/players/declared_{t}.parquet      one row per source x player, for the draft before season t

    python -m ingest.cfb.declared                  # the coming season (cfb.season + 1)

Sources (Matt, Dec 14 2026): Pro Football Network's declarations tracker is the one the board uses; NFL.com's list of
underclassmen is read beside it as a cross-check, and a name on one and not the other is printed for a look (the four
public lists disagreed on a quarter of their names that day). Both are read with ordinary requests under a plain
client name; no login, no key. Only facts are kept (who, school, position, class, status, when): none of a source's
rankings, scores or reasons. A row in `MANUAL` (a file in this folder) adds a declaration by hand, or corrects or
leaves out one of the tracker's rows (`corrected`).

The tracker also lists prospects who said they are returning. Those rows are kept for one reason: a player who
declared and then changed his mind has to stop counting as leaving. A return moves no number by itself, since he was
taken to be back already, and nothing here is a list of who is staying. All-star invitations are not decisions and are
skipped. The table is kept as a union, as the announced transfers' is: a player once seen stays, with the status the
source last showed. If the tracker refuses or changes shape, the last table is kept and the run says so.

Nothing here reaches the forecast ledger: its lists are built from portal entries alone.
"""
from __future__ import annotations

import html as htmllib
import re
import sys
import time
from pathlib import Path

import pandas as pd

from ingest.cfb.announced import AGENT, PAUSE, SCHOOL, SourceChanged, fetch
from sparvi.config import RAW, cfb

__all__ = ["AGENT", "SourceChanged", "fetch", "parse", "parse_check", "pull", "leaving", "disagreements"]

OUT = RAW / "cfb" / "players"
MANUAL = Path(__file__).with_name("declared_manual.csv")
TRACKER = "https://www.profootballnetwork.com/nfl-draft-hq/draft-declarations"
CHECK = "https://www.nfl.com/news/{t}-nfl-draft-underclassmen-tracker-which-college-football-players-intend-to-enter"
COLUMNS = ["season", "source", "source_id", "name", "position", "school", "class_year", "status", "announced"]
# The tracker's statuses as the board uses them; None is a row that is not a decision. Anything else is refused.
STATUS = {"Declared": "declared", "Returning": "returning", "All-Star Invite": None}
MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
SUFFIX = {"jr", "sr", "ii", "iii", "iv", "v"}


def _text(cell: str) -> list[str]:
    """The pieces of text in a table cell, in order."""
    return [p for p in (htmllib.unescape(s).strip() for s in re.sub(r"<[^>]+>", "\n", cell).split("\n")) if p]


def _day(s: str) -> str:
    """'Dec. 13, 2026' or 'Sept. 21, 2026' -> '2026-12-13'."""
    m = re.fullmatch(r"([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),\s+(\d{4})", s.strip())
    if not m or m.group(1).lower() not in MONTHS:
        raise ValueError(f"date {s!r}")
    return f"{int(m.group(3)):04d}-{MONTHS[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"


def name_key(name: str) -> str:
    """A name as two lists can be compared: lower case, letters and digits only, no Jr. or III."""
    parts = [re.sub(r"[^a-z0-9]", "", p) for p in name.lower().split()]
    return "".join(p for p in parts if p and p not in SUFFIX)


def _slug(*parts: str) -> str:
    return "-".join(re.sub(r"[^a-z0-9]+", "-", p.lower()).strip("-") for p in parts)


def parse(html: str, t: int) -> list[dict]:
    """The tracker's table -> rows. The draft year must be the one asked for: next winter the same address shows the
    next draft."""
    if f"{t} NFL Draft" not in html:
        raise SourceChanged(f"the page is not the {t} draft's")
    try:
        for table in re.findall(r"<table.*?</table>", html, re.S):
            trs = re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S)
            heads = [" ".join(_text(h)) for h in re.findall(r"<th[^>]*>(.*?)</th>", trs[0], re.S)] if trs else []
            col = {k: next((i for i, h in enumerate(heads) if h.startswith(k)), None)
                   for k in ("Player", "Status", "Pos", "School", "Class", "Announced")}
            if None in col.values():
                continue
            rows = []
            for tr in trs[1:]:
                tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
                kind = " ".join(_text(tds[col["Status"]]))
                if kind not in STATUS:
                    raise SourceChanged(f"unknown status {kind!r}")
                if STATUS[kind] is None:
                    continue
                name, school = _text(tds[col["Player"]])[0], " ".join(_text(tds[col["School"]]))
                own = re.search(r'href="[^"]*/players/([^/"]+)/', tds[col["Player"]])
                rows.append({"season": t, "source": "pfn", "source_id": own.group(1) if own else _slug(name, school),
                             "name": name, "position": " ".join(_text(tds[col["Pos"]])), "school": SCHOOL.get(school, school),
                             "class_year": " ".join(_text(tds[col["Class"]])) or None, "status": STATUS[kind],
                             "announced": _day(" ".join(_text(tds[col["Announced"]])))})
            if not all(r["name"] and r["school"] for r in rows):
                raise SourceChanged("a row has no name or no school")
            return rows
    except (IndexError, ValueError) as e:
        raise SourceChanged(f"the table has a different shape ({type(e).__name__}: {e})") from e
    raise SourceChanged("no declarations table on the page")


def _school_case(s: str) -> str:
    """The second list prints schools in capitals: 'OKLAHOMA STATE' -> 'Oklahoma State', 'LSU' stays."""
    s = s.strip()
    return s if len(s) <= 4 else " ".join(w if w in ("A&M", "NC") else w.capitalize() for w in s.split())


def parse_check(html: str, t: int) -> list[dict]:
    """The second list (school headings, a 'Name, Pos' line per player) -> rows. It has no dates."""
    i = html.find(f"intend to enter the {t} NFL Draft")
    if i < 0:
        raise SourceChanged(f"the second list is not the {t} draft's")
    rows = []
    for school, block in re.findall(r"<h4[^>]*>(.*?)</h4>\s*<ul[^>]*>(.*?)</ul>", html[i:], re.S):
        school = _school_case(" ".join(_text(school)))
        for li in re.findall(r"<li[^>]*>(.*?)</li>", block, re.S):
            line = " ".join(_text(li))
            name, _, pos = line.rpartition(",")
            if not name.strip():
                raise SourceChanged(f"a line of the second list is not 'Name, Pos': {line!r}")
            rows.append({"season": t, "source": "nfl", "source_id": _slug(name, school), "name": name.strip(),
                         "position": pos.strip(), "school": SCHOOL.get(school, school), "class_year": None,
                         "status": "declared", "announced": None})
    if not rows:
        raise SourceChanged("the second list has no players")
    return rows


FIX = "pfn:"                # a hand row whose source_id is pfn:<the tracker's id> corrects that row instead of adding one
NOT_LISTED = "not_listed"   # ... and with this status the tracker's row is left out of the table


def _hand(t: int) -> pd.DataFrame:
    if not MANUAL.exists():
        return pd.DataFrame(columns=COLUMNS)
    m = pd.read_csv(MANUAL, dtype=str, comment="#").assign(source="manual")
    m["season"] = m["season"].astype(int)
    return m[m["season"] == t].reindex(columns=COLUMNS)


def manual(t: int) -> pd.DataFrame:
    m = _hand(t)
    return m[~m["source_id"].fillna("").str.startswith(FIX)]


def corrected(df: pd.DataFrame, t: int) -> pd.DataFrame:
    """The table with the hand corrections to the tracker's rows applied, on every pull (the row comes back with each
    read): filled fields replace the tracker's, and `not_listed` leaves its row out."""
    fix = _hand(t)
    fix = fix[fix["source_id"].fillna("").str.startswith(FIX)]
    if fix.empty or df.empty:
        return df
    out = df.copy()
    for r in fix.itertuples():
        hit = (out["source"] == "pfn") & (out["source_id"] == r.source_id[len(FIX):])
        if r.status == NOT_LISTED:
            out = out[~hit]
            continue
        for c in ("name", "position", "school", "class_year", "status", "announced"):
            v = getattr(r, c)
            if isinstance(v, str) and v:
                out.loc[hit, c] = v
    return frame(out)


def frame(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.astype({c: "string" for c in COLUMNS if c != "season"}).astype({"season": "int64"})
    return df.drop_duplicates(["source", "source_id"], keep="last").sort_values(["source", "source_id"]).reset_index(drop=True)


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Union of what was known and what the sources show now. A player seen again takes the new row (so a reversed
    decision is taken up); a player a source no longer lists keeps his last row."""
    return frame(pd.concat([old, new], ignore_index=True))


def leaving(df: pd.DataFrame) -> pd.DataFrame:
    """The declarations the board acts on: the tracker's and the hand file's, never the second list's alone."""
    return df[df["source"].isin(["pfn", "manual"]) & (df["status"] == "declared")].reset_index(drop=True)


def disagreements(df: pd.DataFrame) -> dict[str, list[str]]:
    """Names declared on one list and not the other, for a look by hand (a reason to add a hand row, or to leave the
    tracker's out). A hand row settles a name on either side."""
    key = lambda d: {name_key(n): f"{n} ({s})" for n, s in zip(d["name"], d["school"], strict=True)}  # noqa: E731
    ours, check = key(leaving(df)), key(df[df["source"] == "nfl"])
    settled = set(key(df[df["source"] == "manual"]))
    return {"tracker_only": sorted(v for k, v in ours.items() if k not in check and k not in settled),
            "check_only": sorted(v for k, v in check.items() if k not in ours and k not in settled)}


def pull(t: int, get=fetch, pause: float = PAUSE) -> dict:
    """Read both lists for the draft before season t and rewrite the table. On a refused or changed tracker the table
    is left as it was and the summary carries `error`; the second list failing only drops the cross-check for the day."""
    path = OUT / f"declared_{t}.parquet"
    old = pd.read_parquet(path) if path.exists() else frame([])
    try:
        rows = parse(get(TRACKER), t)
    except (SourceChanged, OSError) as e:
        kept = corrected(old, t)              # a correction made by hand does not wait for the source to answer
        if path.exists() and not kept.equals(old):
            kept.to_parquet(path, index=False)
        return {"season": t, "rows": len(kept), "new": 0, "error": f"{type(e).__name__}: {e}", "check_error": None}
    check_error = None
    try:
        time.sleep(pause)
        rows += parse_check(get(CHECK.format(t=t)), t)
    except (SourceChanged, OSError) as e:
        check_error = f"{type(e).__name__}: {e}"
    out = corrected(merge(old, pd.concat([frame(rows), frame(manual(t))], ignore_index=True)), t)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return {"season": t, "rows": len(out), "new": len(out) - len(old), "error": None, "check_error": check_error,
            "declared": len(leaving(out)), "status": out.groupby("source")["status"].value_counts().to_dict(),
            **(disagreements(out) if not check_error else {"tracker_only": [], "check_only": []})}


def main() -> int:
    s = pull(cfb().season + 1)
    if s["error"]:
        print(f"draft declarations, {s['season']}: tracker not read ({s['error']}); kept the last table ({s['rows']} rows)")
        return 0                              # the board still refreshes from what is known; the data checks report its age
    print(f"draft declarations, {s['season']}: {s['declared']} declared on the tracker or by hand ({s['new']} new rows)")
    if s["check_error"]:
        print(f"  second list not read ({s['check_error']}): no cross-check today")
    for k, label in (("tracker_only", "on the tracker, not on the second list"), ("check_only", "on the second list, not on the tracker")):
        if s[k]:
            print(f"  {label}: " + "; ".join(s[k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
