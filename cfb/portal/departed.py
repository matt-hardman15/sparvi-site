"""Players who left the portal board keep their pages (GSC-1, PLAN-search-console-dec-2026; Matt's go of Dec 11 2026).

A player's page is made from his record on the board's files. When he leaves them (he withdrew, the source stopped
listing him, or a wrong link was corrected), his page used to go with him and its address redirected to the players
index, throwing away what it had earned in search. This module keeps, for every player who leaves, his last record as
the page showed it, so the page builder (site/build/cfb_players.py) can keep his page at the same address with a status
line in place of the portal parts.

site/data/cfb/portal/departed.json, written only here, only grows (like player_urls.json):
  players   one entry each time a player leaves, in the order they left: id, kind (off, def, sp, ol), window, the day of
            the last board he was on (`as_of`), his status and its date, and his record without what was only for a
            player in the portal (best landing spots, similar players, the value index, projected yards, the profile's
            forecast). A player who comes back and leaves again gets a second entry; the page reads the newest.
  heads     the board's description his page was made with, once per kind and window (the first one kept).
  excluded  ids whose page must not be kept, copied from cfb/portal/departed_excluded.csv with where their addresses go:
            a page that showed the wrong man (a wire row linked to another player of the same name) is not kept.

Status, from what the data supports (GSC-0, Dec 11): "withdrew" only where ingest/cfb/announced_manual.csv says so with a
date; otherwise "not_listed", dated the last board he was on. Nothing here says why a player left the source's list.

The previous state is the committed one (git HEAD): the daily job runs this after it has written the day's files and
before it commits them. More than MAX_LEFT players leaving in one run stops it (a source failure looks like that), unless
--allow-many after the files have been compared by hand. Every registered player must end with a page, an archived page
or an exclusion, or this stops (`problems`).

    python -m cfb.portal.departed [--allow-many]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "site" / "data" / "cfb"
ARCHIVE = DATA / "portal" / "departed.json"
EXCLUDED = ROOT / "cfb" / "portal" / "departed_excluded.csv"
MANUAL = ROOT / "ingest" / "cfb" / "announced_manual.csv"
MAX_LEFT = 25             # players leaving in one run before it stops; the 2027 window lost 2 in its first 12 days, both wrong links
# Only for a player in the portal: where he might go and what he might do there. The profile's forecast goes with them.
DROP = {"off": ("best", "sim", "val", "val_lo", "val_hi", "val_all", "yds"), "def": ("url",), "sp": (), "ol": ()}
PROFILE_DROP = ("proj", "proj_lo", "proj_hi")
HEAD_DROP = ("fit", "proj")
KINDS = ("off", "def", "sp", "ol")
PORTAL_FILES = ("index.json", "board_*.json", "players_*.json", "defense_*.json", "specialists_*.json", "linemen_*.json")


def _builder():
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import cfb_players as CP
    return CP


def have(data: Path) -> dict[str, tuple[str, dict, dict]]:
    """{id: (kind, record, head)} for every player the page builder gives a page from the board's files, by its own
    loaders, so "left the board" means exactly "would lose his page"."""
    CP = _builder()
    out: dict = {}
    players, heads = CP.load(data)
    for p in players:
        out.setdefault(p["id"], ("off", p, heads[p["window"]]))
    for kind, (rows, head) in (("def", CP.def_load(data)), ("sp", CP.sp_load(data)), ("ol", CP.ol_load(data))):
        for p in rows:
            out.setdefault(p["id"], (kind, p, head))
    return out


def strip(kind: str, p: dict) -> dict:
    rec = {k: v for k, v in p.items() if k not in DROP[kind]}
    if "profile" in rec:
        rec["profile"] = [{k: v for k, v in c.items() if k not in PROFILE_DROP} for c in rec["profile"]]
    return rec


def withdrawals(path: Path = MANUAL) -> dict[tuple, str]:
    """{(window, full name): date} from the hand-kept rows marked withdrawn with a date."""
    if not path.exists():
        return {}
    rows = csv.DictReader(line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#"))
    return {(int(r["season"]), f'{r["firstName"].strip()} {r["lastName"].strip()}'.lower()): r["withdrawn"].strip()
            for r in rows if (r.get("status") or "").strip() == "withdrawn" and (r.get("withdrawn") or "").strip()
            and r["firstName"].strip() and r["lastName"].strip()}


def excluded(path: Path = EXCLUDED) -> dict[str, dict]:
    """{id: {"to": path without slashes, "why": reason}} from the hand-kept list."""
    if not path.exists():
        return {}
    rows = csv.DictReader(line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#"))
    return {r["id"].strip(): {"to": r["to"].strip().strip("/"), "why": r["why"].strip()} for r in rows}


def status(p: dict, as_of: str, wd: dict[tuple, str]) -> tuple[str, str]:
    day = wd.get((p["window"], " ".join(p["name"].split()).lower()))
    return ("withdrew", day) if day else ("not_listed", as_of)


def update(before: dict, after: dict, archive: dict, wd: dict[tuple, str], ex: dict[str, dict], allow_many: bool = False) -> dict:
    """The archive with every player who is in `before` and not in `after` added (both from `have`)."""
    out = {"players": list(archive.get("players", [])), "heads": dict(archive.get("heads", {})),
           "excluded": {**archive.get("excluded", {}), **ex}}
    left = sorted(pid for pid in before if pid not in after and pid not in out["excluded"])
    if len(left) > MAX_LEFT and not allow_many:
        raise SystemExit(f"departed: {len(left)} players left the board in one run (more than {MAX_LEFT}); compare the files with the "
                         "last commit, then rerun with --allow-many if they really left")
    for pid in left:
        kind, p, head = before[pid]
        st, day = status(p, head["as_of"], wd)
        key = f"{kind}:{p['window']}"
        out["heads"].setdefault(key, {k: v for k, v in head.items() if k not in HEAD_DROP})
        out["players"].append({"id": pid, "kind": kind, "window": p["window"], "as_of": head["as_of"], "status": st, "date": day,
                               "record": strip(kind, p)})
    return out


def problems(data: Path, archive: dict) -> list[str]:
    """Registered players with neither a page from the board, an archived page nor an exclusion; and archived records
    carrying anything that was only for a player in the portal."""
    reg_f = data / "player_urls.json"
    reg = json.loads(reg_f.read_text(encoding="utf-8")) if reg_f.exists() else {}
    cur = have(data)
    kept = {x["id"] for x in archive.get("players", [])}
    out = [f"{pid} ({paths[-1]}) has no page, no archived page and no exclusion" for pid, paths in reg.items()
           if pid not in cur and pid not in kept and pid not in archive.get("excluded", {})]
    for x in archive.get("players", []):
        bad = [k for k in DROP[x["kind"]] if k in x["record"]] + [k for c in x["record"].get("profile", []) for k in PROFILE_DROP if k in c]
        if bad or x["status"] not in ("withdrew", "not_listed") or not x.get("date"):
            out.append(f"archived {x['id']}: status {x['status']} on {x.get('date')}, carries {bad}")
    return out


def committed(dest: Path) -> Path:
    """The board's files as last committed, in `dest` (a copy of site/data/cfb with only what the loaders read)."""
    portal = dest / "portal"
    portal.mkdir(parents=True)
    names = subprocess.run(["git", "ls-tree", "--name-only", "HEAD", "site/data/cfb/portal/"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.split()
    for name in names:
        f = Path(name).name
        if any(Path(f).match(pat) for pat in PORTAL_FILES):
            blob = subprocess.run(["git", "show", f"HEAD:{name}"], cwd=ROOT, check=True, capture_output=True).stdout
            (portal / f).write_bytes(blob)
    return dest


def main() -> int:
    from sparvi.io import write_json
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-many", action="store_true")
    a = ap.parse_args()
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8")) if ARCHIVE.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        before = have(committed(Path(tmp) / "cfb"))
    out = update(before, have(DATA), archive, withdrawals(), excluded(), a.allow_many)
    bad = problems(DATA, out)
    if bad:
        raise SystemExit("departed: " + "; ".join(bad[:5]))
    write_json(ARCHIVE, out)
    new = len(out["players"]) - len(archive.get("players", []))
    print(f"departed: {new} players left the board this run, {len(out['players'])} kept in all, {len(out['excluded'])} excluded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
