"""Rows for fitting and checking the value index (BOARD-VALUE 2): one row per portal entrant who reached the backup
minimum and landed at an FBS program, for each completed window, with what was known on May 1 of the window and what
he went on to do. Private: the file is written under the raw data folder (never the repository), and only
aggregates leave the scripts that read it.

Per row (window t, his position's category of yards):
  y1, lvl1     his yards in season t-1 and the level he played at (0 FCS, 1 Group of Five, 2 Power)
  y2, has2     his yards in season t-2 (0 and False when he has no such season)
  dest_lvl     the level of the program he landed at; d1 = dest_lvl - lvl1
  proj         the projection's yards for him at that program (pit.whatif, trained on seasons before t), with lo, hi
  vor          last season's value over replacement (a baseline)
  actual       his yards in season t (a new id at his new school is followed through the rosters)
  stayed       for windows through LAST_STAY: whether he was on the same program's roster the season after (t+1)
  exp          seasons of college football through t-1 (the board's `exp`): who still had a season to stay for

Season 2026 outcomes are never read here: this script's windows stop at 2025, and `stayed` is filled only where the
next roster is 2025 or earlier. The index's clean test (BOARD-VALUE-TEST) builds the 2026 window's rows with `window`
from `cfb/research/vault.py`, the only code that may read a 2026 outcome, through a loader held to the opening's
date; `outcome=False` builds a window's rows with no outcome (the rehearsal of that test).

    python -m cfb.portal.value_rows
    python -m cfb.portal.value_rows --exp-only     # add `exp` to a file built before it had the column
"""
from __future__ import annotations

import sys

import pandas as pd

from backtest.asof import Loader
from cfb.fit import data as D
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.portal import board as B
from cfb.portal import value as V
from cfb.proj import pit
from sparvi.config import RAW

OUT = RAW / "cfb" / "research" / "value_rows.parquet"
WINDOWS = (2022, 2023, 2024, 2025)
LAST_STAY = 2024                       # the last window whose next-season roster (t+1) is not a 2026 roster


def _season_yards(L, s: int) -> pd.DataFrame:
    """player_id x pool -> yards and the level of the team he gained most of them for, in season s."""
    p = pit.season(L, s)["p"]
    top = p.sort_values("n", ascending=False).drop_duplicates(["player_id", "group"]).set_index(["player_id", "group"])["level"]
    return pd.DataFrame({"yards": p.groupby(["player_id", "group"])["yards"].sum(), "level": top})


def window(L, t: int, outcome: bool = True) -> pd.DataFrame:
    """The rows of window t. outcome=False: what was known on May 1 only (`actual` is missing and season t is not
    read), for rehearsing a test before its one reading."""
    as_of = pd.Timestamp(f"{t}-05-01")
    pl = B.entrant_frame(L, t, as_of, M.entrants(L, t, as_of))
    teams_t = L.load(f"teams_{t}", as_of, columns=["school", "conference"])
    conf_t = dict(zip(teams_t["school"], teams_t["conference"], strict=True))
    proven = pl[pl["floor"].astype(bool) & pl["destination"].isin(conf_t)]
    proven = proven[proven["destination"] != proven["team_from"]].drop_duplicates("player_id")
    wf = pit.whatif(L, t, as_of, proven[["player_id", "group", "team_from"]], sorted(conf_t))
    wf = wf[wf["category"] == wf["pos"].map(V.CATEGORY)].set_index(["key", "team"])
    y1, y2 = _season_yards(L, t - 1), _season_yards(L, t - 2)
    new_id, actual = {}, None
    if outcome:
        cur, prev = pit.season(L, t), pit.season(L, t - 1)
        moved = LB.transfers({t - 1: prev["roster"], t: cur["roster"]}, t, M.portal(L, t, M.done(t)).assign(season=t),
                             {t - 1: prev["played"], t: cur["played"]})
        new_id = dict(zip(moved["prev_id"].dropna().astype(str), moved.loc[moved["prev_id"].notna(), "player_id"].astype(str), strict=True))
        actual = cur["p"].groupby(["player_id", "group"])["yards"].sum()
    nxt = None
    if outcome and t <= LAST_STAY:
        r = L.load(f"players_roster_{t + 1}", M.done(t + 1), columns=["id", "team"])
        nxt = set(zip(r["id"].astype(str), r["team"], strict=True))
    rows = []
    for r in proven.itertuples():
        k, pool = (r.player_id, r.destination), V.POOL[r.group]
        if k not in wf.index:
            continue
        w = wf.loc[k]
        a, b = (r.player_id, pool) in y1.index, (r.player_id, pool) in y2.index
        now = new_id.get(r.player_id, r.player_id)
        rows.append({"window": t, "player_id": r.player_id, "pos": r.group,
                     "y1": float(y1.loc[(r.player_id, pool), "yards"]) if a else 0.0,
                     "lvl1": int(y1.loc[(r.player_id, pool), "level"]) if a else pit.LEVEL[r.level],
                     "y2": float(y2.loc[(r.player_id, pool), "yards"]) if b else 0.0, "has2": bool(b),
                     "dest_lvl": pit.LEVEL[LB.tier(r.destination, t, conf_t)],
                     "proj": float(w["proj"]), "lo": float(w["lo80"]), "hi": float(w["hi80"]), "vor": float(r.vor), "exp": int(r.exp),
                     "actual": float(actual.get((now, pool), 0.0)) if actual is not None else float("nan"),
                     "stayed": None if nxt is None else bool((now, r.destination) in nxt)})
    d = pd.DataFrame(rows)
    d["d1"] = d["dest_lvl"] - d["lvl1"]
    print(f"  {t}: {len(d)} rows " + str(d["pos"].value_counts().to_dict()), flush=True)
    return d


def exp_only(L) -> None:
    """Add `exp` to an existing file: the same count the board uses (cfb.fit.data.experience), from the rosters and
    recruiting classes alone, so the windows' projections are not run again."""
    d = pd.read_parquet(OUT)
    out = []
    for t, x in d.groupby("window"):
        as_of = pd.Timestamp(f"{t}-05-01")
        rosters = {s: L.load(f"players_roster_{s}", as_of) for s in range(M.FIRST_SEASON, t)}
        e = D.experience(t - 1, rosters, M.recruits(L, t - 1, as_of))
        out.append(x.assign(exp=x["player_id"].map(e).fillna(1).astype(int)))
    d = pd.concat(out).sort_index()
    d.to_parquet(OUT, index=False)
    print("exp:", d["exp"].value_counts().sort_index().to_dict())


def main() -> None:
    L = Loader()
    if "--exp-only" in sys.argv:
        return exp_only(L)
    d = pd.concat([window(L, t) for t in WINDOWS], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT, index=False)
    print(f"wrote {len(d)} rows to {OUT}")


if __name__ == "__main__":
    main()
