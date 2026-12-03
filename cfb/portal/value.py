"""Value index for the portal board (BOARD-VALUE): one number a player that says how much production a program with
an opening should expect from him next season, on a scale where 100 is an average FBS starter at his position.

What it is. The projection model (cfb_player_projection) already projects every entrant's yards at every FBS program
(pit.whatif: passing yards for a quarterback, rushing for a running back, receiving for a receiver or tight end, with
an 80% range). The index is the median of those projections over the programs that have an opening at his position
(at least the median open share, never the program he is leaving), divided by what an average FBS starter at the
position produced, times 100. It is the projection restated, not a new model: it has no parameters of its own.

The scale. The reference is the mean season yards of FBS starters at the position (STARTERS: each team's leading
passer, its leading rusher among running backs, its top three wide receivers, its leading tight end) over the two
seasons that ended before last season (t-3 and t-2 for window t). Those seasons are complete on every date in the
window, so the scale does not move while the window is open; last season is still being played when a window's board
first appears. Yards are counted the way the projection's target is (non-garbage-time plays; receiving on completions).

What it is not. Not dollars and not a price: nobody's pay is public. It is next season only (seasons left is its own
column), only within a position (a quarterback at 100 and a tight end at 100 are not worth the same), and it knows
nothing the projection does not: no health, makeup, academics, blocking or film. A player under last season's backup
minimum has no projection and so no index.

Not in a model card's code list on purpose: board.py and pit.py are, and are not changed here. validate with
cfb/portal/value_check.py (past windows; aggregates in cfb/portal/output/value_check.json).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.profile import engine as G
from cfb.proj import pit

STARTERS = {"QB": 1, "RB": 1, "WR": 3, "TE": 1}        # starters a team counted at each position for the reference
REF_BACK = (3, 2)                                      # reference seasons: t-3 and t-2
POOL = {"QB": "QB", "RB": "RB", "WR": "REC", "TE": "REC"}                 # pit.season's pools
CATEGORY = {"QB": "QB", "RB": "RB", "WR": "WR_rec", "TE": "TE_rec"}       # the projection's category for the position
POSITIONS = tuple(STARTERS)


def ref_seasons(t: int) -> list[int]:
    return [t - k for k in REF_BACK]


def starter_yards(p: pd.DataFrame, position: pd.Series, fbs: set[str]) -> dict[str, float]:
    """Mean season yards of FBS starters at each position in one season. p: pit.season's player rows (player_id, group
    = pool, team, yards); position: player_id -> QB/RB/WR/TE."""
    out = {}
    pos = p["player_id"].map(position)
    for g, k in STARTERS.items():
        d = p[(p["group"] == POOL[g]) & (pos == g) & p["team"].isin(fbs)]
        top = d.sort_values(["team", "yards", "player_id"], ascending=[True, False, True], kind="stable").groupby("team").head(k)
        out[g] = float(top["yards"].mean()) if len(top) else float("nan")
    return out


def reference(L, t: int) -> dict[str, float]:
    """position -> the mean yards of an FBS starter over the reference seasons (each season weighted equally)."""
    per = []
    for s in ref_seasons(t):
        d = pit.season(L, s)
        ros = d["roster"].assign(pid=d["roster"]["id"].astype(str)).drop_duplicates("pid").set_index("pid")["position"]
        per.append(starter_yards(d["p"], ros.map(G.POSITION_GROUP), set(d["conf"])))
    return {g: float(np.mean([x[g] for x in per])) for g in POSITIONS}


def typical(wf: pd.DataFrame, open_share: dict[tuple[str, str], float], leaving: dict[str, str]) -> pd.DataFrame:
    """Per entrant: the median of his projected yards (and of the ends of the 80% range) over the programs with an
    opening at his position. wf: pit.whatif's rows (team, key, pos, category, proj, lo80, hi80); open_share: (program,
    position) -> open share; leaving: player -> the program he is leaving, which never counts. A position's opening
    line is the median open share over the programs in wf. Index: key; columns pos, yards, lo, hi, programs."""
    w = wf[wf["category"] == wf["pos"].map(CATEGORY)].copy()
    if w.empty:
        return pd.DataFrame(columns=["pos", "yards", "lo", "hi", "programs"]).rename_axis("key")
    w["open"] = [open_share.get((tm, g)) or 0.0 for tm, g in zip(w["team"], w["pos"], strict=True)]
    line = w.drop_duplicates(["team", "pos"]).groupby("pos")["open"].median()
    w = w[(w["open"] >= w["pos"].map(line)) & (w["key"].map(leaving) != w["team"])]
    g = w.groupby("key")
    return pd.DataFrame({"pos": g["pos"].first(), "yards": g["proj"].median(), "lo": g["lo80"].median(), "hi": g["hi80"].median(),
                         "programs": g.size()})


def index(v: pd.DataFrame, ref: dict[str, float]) -> pd.DataFrame:
    """typical()'s yards as an index: 100 x yards / the average starter's at his position, never below zero."""
    r = v["pos"].map(ref).astype(float)
    out = pd.DataFrame({c: (100 * v[y].clip(lower=0) / r).round().astype("Int64") for c, y in (("val", "yards"), ("val_lo", "lo"), ("val_hi", "hi"))},
                       index=v.index)
    return out[r.notna() & (r > 0)]


def for_board(L, t: int, as_of, players: pd.DataFrame, programs: list[dict], last_train: int | None) -> tuple[pd.DataFrame, dict]:
    """The board's index: (frame indexed by player_id with val, val_lo, val_hi; the header that states the scale).
    players: the board's entrant frame (player_id, group, team_from, floor); programs: the board's program records
    (team, open by position). An entrant under the backup minimum gets no row."""
    ref = reference(L, t)
    head = {"ref": {g: round(ref[g]) for g in POSITIONS}, "seasons": ref_seasons(t), "starters": dict(STARTERS)}
    proven = players[players["floor"].astype(bool)]
    if proven.empty:
        return pd.DataFrame(columns=["val", "val_lo", "val_hi"]), head
    wf = pit.whatif(L, t, as_of, proven[["player_id", "group", "team_from"]], sorted(p["team"] for p in programs), last_train=last_train)
    open_share = {(p["team"], g): p["open"].get(g) for p in programs for g in POSITIONS}
    v = typical(wf, open_share, dict(zip(proven["player_id"], proven["team_from"], strict=True)))
    return index(v, ref), head
