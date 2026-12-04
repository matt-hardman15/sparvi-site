"""The portal board's player records (CFB-PLAYER-PAGES): site/data/cfb/portal/players_<window>.json, one record for
every player on the board, read by site/build/cfb_players.py to write a static page a player.

A record is the board's row for the player (export.player_rows) plus what a page needs beyond it:

    seasons   his last HISTORY seasons, oldest first: team, level, box-score lines (passing, rushing, receiving), his
              share of the team's work at his position, plays, opponent-adjusted EPA per play with its percentile at
              his position, and value over replacement
    profile   last season's components at his position: opportunities, value and percentile (higher is better)

Aggregates a player and season only, as on the board (CFBD's terms: no bulk redistribution of raw data). No recruiting
ratings. A season before he changed player id at a new school is not followed: the history is the seasons recorded
under the id he has now.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.profile import engine as G

HISTORY = 5
BOX = {"passing": ("pass", {"ATT": "att", "COMPLETIONS": "cmp", "YDS": "yds", "TD": "td", "INT": "int"}),
       "rushing": ("rush", {"CAR": "car", "YDS": "yds", "TD": "td"}),
       "receiving": ("rec", {"REC": "rec", "YDS": "yds", "TD": "td"})}


def _r(v, d):
    return None if v is None or pd.isna(v) else (int(round(float(v))) if d == 0 else round(float(v), d))


def box(L, s: int, as_of, ids: set[str]) -> dict[str, dict]:
    """player -> {"pass": {...}, "rush": {...}, "rec": {...}} for season s: the source's season totals, summed over his
    teams where he has lines for two. A line of all zeros is left out."""
    name = f"players_stats_{s}"
    if name not in L.tables:
        return {}
    st = L.load(name, as_of, columns=["playerId", "category", "statType", "stat"])
    st = st[st["playerId"].astype(str).isin(ids) & st["category"].isin(BOX)]
    out: dict[str, dict] = {}
    tot = st.groupby([st["playerId"].astype(str), "category", "statType"])["stat"].sum()
    for (pid, cat, kind), v in tot.items():
        key, keep = BOX[cat]
        if kind in keep:
            out.setdefault(pid, {}).setdefault(key, {})[keep[kind]] = int(round(float(v)))
    return {pid: {k: line for k, line in cats.items() if any(line.values())} for pid, cats in out.items()}


def seasons(L, t: int, as_of, ids: set[str]) -> dict[str, list[dict]]:
    """player -> his season lines, oldest first, for the HISTORY seasons before window t. A season still being played is
    read as of the board's date, like the board's own numbers."""
    as_of = pd.Timestamp(as_of)
    out: dict[str, list[dict]] = {i: [] for i in ids}
    for s in range(max(M.FIRST_SEASON, t - HISTORY), t):
        cut = as_of if M.done(s) > as_of else M.done(s)
        d = M.season(L, s, as_of)
        o = d["outcomes"].sort_values("volume", ascending=False).drop_duplicates("player_id").set_index("player_id")
        prof = d["prof"]
        pct = prof[prof["feature"].isin(set(LB.EPA.values()))].drop_duplicates("player_id").set_index("player_id")["pct"]
        ros = d["roster"].assign(pid=d["roster"]["id"].astype(str)).drop_duplicates("pid").set_index("pid")["team"]
        lines = box(L, s, cut, ids)
        for pid in ids:
            team = d["played"].get(pid) or (ros.get(pid) if pid in ros.index else None)
            row = o.loc[pid] if pid in o.index else None
            if team is None and row is None and pid not in lines:
                continue
            rec = {"season": s, "team": team, "lvl": None if team is None else LB.tier(team, s, d["conf"])}
            rec.update(lines.get(pid, {}))
            if row is not None:
                rec.update({"pos": row["group"], "share": _r(row["share"], 3), "plays": _r(row["volume"], 0), "epa": _r(row["epa_adj"], 3),
                            "epa_pct": _r(pct.get(pid, np.nan), 0), "vor": _r(row["vor"], 1), "yds": _r(d["yards"].get(pid, np.nan), 0)})
            out[pid].append(rec)
    return out


def _unit(f: dict) -> str:
    """How a component's value reads: expected points, yards, or a rate (a share of plays, shown as a percentage)."""
    return {"epa": "epa", "yards": "yards"}.get(f.get("value"), "rate")


def profile(L, t: int, as_of, ids: set[str]) -> dict[str, list[dict]]:
    """player -> last season's components, in the order features.yml lists them: [{id, label, n, value, pct, unit}]. The value
    is the opponent-adjusted one where the component is adjusted, else the raw one; pct is None under the component's
    minimum."""
    prof = M.season(L, t - 1, as_of)["prof"]
    prof = prof[prof["player_id"].isin(ids)]
    feats = {f["id"]: (i, f) for i, f in enumerate(G.load_features())}
    out: dict[str, list[dict]] = {i: [] for i in ids}
    for r in prof.itertuples():
        if r.feature not in feats:
            continue
        i, f = feats[r.feature]
        v = r.adj if not pd.isna(r.adj) else r.raw
        if pd.isna(v):
            continue
        out[r.player_id].append({"_o": i, "id": r.feature, "label": f["label"], "n": _r(r.n, 0), "value": _r(v, 4), "pct": _r(r.pct, 0),
                                 "unit": _unit(f)})
    return {pid: [{k: v for k, v in c.items() if k != "_o"} for c in sorted(comps, key=lambda c: c["_o"])] for pid, comps in out.items()}


def with_forecast(prof: dict[str, list[dict]], sc: pd.DataFrame | None, t: int, as_of) -> dict[str, list[dict]]:
    """Each component with the served profile's forecast for next season where there is one (cfb_player_profile 2.0.0,
    CFBM-PUBLISH 3): `proj`, `proj_lo`, `proj_hi`, percentiles among next season's qualified players, higher always
    better like `pct` (a component where lower is better is flipped, and its range with it). `sc` is the scored table
    of cfb/portal/served.py for this window and day; a missing one, or one for another window or day, stops the build
    (board.NotScored), as for the fit list. A component with no forecast (he lacked its minimum, or the research matrix
    does not hold him) keeps last season's fields alone."""
    from cfb.portal import served as SV
    from cfb.portal.board import NotScored
    day = str(pd.Timestamp(as_of).date())
    if sc is None:
        raise NotScored(f"the {t} window has no forecast profile for {day}: run cfb/portal/served.py first")
    if len(sc) and (set(sc["as_of"].unique()) != {day} or set(sc["window"].unique()) != {t}):
        raise NotScored(f"the forecast profile is for {sorted(sc['as_of'].unique())}, not the {t} window as of {day}")
    lower = {f["id"] for f in G.load_features() if f.get("better") == "lower"}
    style = {f["id"] for f in G.load_features() if f.get("better") == "style"}
    z = {(r.player_id, r.component): (r.z, r.lo80, r.hi80) for r in sc.itertuples()} if len(sc) else {}
    out = {}
    for pid, comps in prof.items():
        rows = []
        for c in comps:
            f = z.get((pid, c["id"]))
            if f is None or c["id"] in style or c.get("pct") is None:
                rows.append(c)
                continue
            mid, lo, hi = (float(x) for x in SV.percentile(f))
            if c["id"] in lower:
                mid, lo, hi = 100 - mid, 100 - hi, 100 - lo
            rows.append({**c, "proj": _r(mid, 0), "proj_lo": _r(lo, 0), "proj_hi": _r(hi, 0)})
        out[pid] = rows
    return out


def records(L, t: int, as_of, board_rows: list[dict], forecast: bool = False) -> list[dict]:
    """The board's rows with each player's seasons and profile added. Order is the board's. With `forecast` (a window
    ranked by the served models), each component also carries the profile's forecast for next season."""
    ids = {r["id"] for r in board_rows}
    hist, prof = seasons(L, t, as_of, ids), profile(L, t, as_of, ids)
    if forecast:
        from cfb.portal import served as SV
        prof = with_forecast(prof, SV.read_profile(t), t, as_of)
    return [{**r, "seasons": hist.get(r["id"], []), "profile": prof.get(r["id"], [])} for r in board_rows]


def slug(name: str) -> str:
    """The same rule as site/build/cfb_players.py `slug` (tests/test_cfb_player_pages.py holds them equal)."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "player"


def register_urls(path: Path, recs: list[dict]) -> dict[str, list[str]]:
    """site/data/cfb/player_urls.json: player id -> every path his page has had, the current one last. It only grows: a
    player keeps his entry when he leaves the board, and a changed name adds a path (the old one redirects)."""
    reg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for r in recs:
        new = f"{slug(r['name'])}-{r['id']}"
        have = reg.setdefault(r["id"], [])
        if not have or have[-1] != new:
            if new in have:
                have.remove(new)
            have.append(new)
    path.write_text(json.dumps(dict(sorted(reg.items())), separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return reg

