"""Seasons left confirmed by hand (BOARD-ELIG, Dec 7 2026).

The board's seasons left is an estimate: the eligibility clock less the seasons a player has in the data
(`export.seasons_left`). The data starts at FCS, so a player who spent seasons in Division II, at a junior college or
sitting out is given too many: Marcus Stokes, three seasons at West Florida before one at Memphis, read four and has one.
A personnel office knows eligibility cold, so a known error is corrected here and the row says where it came from.

`eligibility_manual.csv`, one row a player and window: `window` (the season he transfers into), `player_id`, `name`,
`left` (seasons he can still play, from that season on), `source` (the public report it was read from) and `checked`
(the day it was read). Only what a report states goes in; a guess stays the estimate. A row for a player not on the
board changes nothing.
"""
from __future__ import annotations

import csv
from pathlib import Path

FILE = Path(__file__).with_name("eligibility_manual.csv")
COLUMNS = ["window", "player_id", "name", "left", "source", "checked"]
MAX_LEFT = 5


def rows(path: Path = FILE) -> list[dict]:
    """The table's rows, checked: every column filled, `left` a whole number from 0 to MAX_LEFT, one row a player and window."""
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    out = list(csv.DictReader(lines))
    seen = set()
    for r in out:
        if list(r) != COLUMNS or any(not (r[c] or "").strip() for c in COLUMNS):
            raise ValueError(f"{path.name}: a row needs every column filled ({COLUMNS}): {r}")
        r["window"], r["left"] = int(r["window"]), int(r["left"])
        if not 0 <= r["left"] <= MAX_LEFT:
            raise ValueError(f"{path.name}: {r['name']} has {r['left']} seasons left (0 to {MAX_LEFT})")
        if (r["window"], r["player_id"]) in seen:
            raise ValueError(f"{path.name}: {r['name']} is listed twice for the {r['window']} window")
        seen.add((r["window"], r["player_id"]))
    return out


def confirmed(t: int, path: Path = FILE) -> dict[str, int]:
    """player_id -> seasons left, for the players confirmed by hand in window t."""
    return {r["player_id"]: r["left"] for r in rows(path) if r["window"] == t}


def apply(row: dict, known: dict[str, int]) -> dict:
    """A board row with a confirmed count in place of its estimate, marked `left_by: hand`. A row without an estimate
    (a window before the rule) is left alone."""
    if "left" in row and str(row["id"]) in known:
        return {**row, "left": known[str(row["id"])], "left_by": "hand"}
    return row
