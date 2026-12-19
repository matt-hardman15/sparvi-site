"""The files the page for writers offers (HAB-4, /writers/): each sport's current team ratings as a CSV, rebuilt from the
committed site data on every deploy. Quarto post-render step; standard library only.

Derived numbers only: Sparvi's own ratings and ranks, never the source's raw data (CollegeFootballData.com and
CollegeBasketballData.com allow no bulk redistribution; nflverse is credited). No baseball (its data license is
noncommercial and the writers' page does not offer it). Each row carries the date its numbers run through.

    docs/writers/sparvi-cbb-team-ratings.csv   rank, team, conference, record, Sparvi Rating, offense, defense, tempo
    docs/writers/sparvi-cfb-power-ratings.csv  rank, team, conference, power, adjusted offense and defense EPA/play
    docs/writers/sparvi-nfl-team-efficiency.csv team, net, adjusted offense and defense EPA/play

The same bytes on every run with the same data.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
DIR = "writers"
FILES = {"cbb": "sparvi-cbb-team-ratings.csv", "cfb": "sparvi-cfb-power-ratings.csv", "nfl": "sparvi-nfl-team-efficiency.csv"}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def cbb(data: Path) -> str | None:
    f = data / "cbb" / "ratings.json"
    if not f.exists():
        return None
    d = _load(f)
    rows = [[t["rank"], t["team"], t["conf"], f"{t['w']}-{t['l']}", t["net"], t["off"], t["def"], t["tempo"], d["through"]]
            for t in sorted(d["teams"], key=lambda t: (t["rank"], t["team"]))]
    return _csv(["rank", "team", "conference", "record", "sparvi_rating", "offense_rating", "defense_rating", "tempo", "through"], rows)


def _latest(data: Path, sport: str) -> tuple[dict, int] | None:
    weeks = sorted(data.glob(f"{sport}/team_week_*.json"), key=lambda p: p.stem)
    weeks = [p for p in weeks if p.stem.rsplit("_", 1)[-1].isdigit()]
    if not weeks:
        return None
    d = _load(max(weeks, key=lambda p: int(p.stem.rsplit("_", 1)[-1])))
    return d, d["weeks"][-1]


def cfb(data: Path) -> str | None:
    got = _latest(data, "cfb")
    if got is None:
        return None
    d, week = got
    rows = []
    for t in d["teams"]:
        s = t["series"]["all"]
        if s.get("power") and s["power"][-1] is not None:
            rows.append([s["rank"][-1], t["id"], t.get("conf") or "", s["power"][-1], s["off_epa_adj"][-1], s["def_epa_adj"][-1],
                         s["games"][-1], d["season"], week])
    rows.sort(key=lambda r: (r[0], r[1]))
    return _csv(["rank", "team", "conference", "power_rating", "offense_adj_epa_per_play", "defense_adj_epa_per_play_allowed",
                 "games", "season", "through_week"], rows)


def nfl(data: Path) -> str | None:
    got = _latest(data, "nfl")
    if got is None:
        return None
    d, week = got
    names = {t["id"]: t["name"] for t in _load(data / "nfl" / "teams.json")}
    rows = []
    for t in d["teams"]:
        s = t["series"]["all"]
        off, de = s["off_epa_adj"][-1], s["def_epa_adj"][-1]
        if off is None or de is None:
            continue
        rows.append([names.get(t["id"], t["id"]), round(off - de, 4), off, de, s["games"][-1], d["season"], week])
    rows.sort(key=lambda r: (-r[1], r[0]))
    return _csv(["team", "net_adj_epa_per_play", "offense_adj_epa_per_play", "defense_adj_epa_per_play_allowed", "games", "season",
                 "through_week"], rows)


def write(data: Path, out: Path) -> dict[str, int]:
    """Write every file there is data for; returns the rows written per sport."""
    made = {}
    for sport, make in (("cbb", cbb), ("cfb", cfb), ("nfl", nfl)):
        text = make(data)
        if text is None:
            continue
        (out / DIR).mkdir(parents=True, exist_ok=True)
        (out / DIR / FILES[sport]).write_text(text, encoding="utf-8", newline="\n")
        made[sport] = text.count("\n") - 1
    return made


def main() -> int:
    made = write(SITE / "data", OUT)
    print("writers: " + ", ".join(f"{s} {n} teams" for s, n in made.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
