"""Value index for the portal board (BOARD-VALUE): how much production a program with an opening should expect from
an entrant next season, on a scale where 100 is an average FBS starter at his position.

Version 1 (Dec 2 2026) was the projection alone (cfb_player_projection at programs with an opening). Checked on the
2022-2025 windows it ordered entrants by next-season yards worse than last season's raw yards at every position
(rank correlation QB 0.17 vs 0.38, RB 0.09 vs 0.25, WR 0.09 vs 0.24, TE 0.21 vs 0.43; each edge's 90% interval below
zero), so it was not shipped. Version 2 (Matt, Dec 2) is built on his history, adjusted for level. Two forms were
registered: A with the projection as a fourth term, B without it. B is the one shipped (the projection added nothing):

    yards = b0 + b1 * y1 + b2 * y2 + b3 * y1 * d1  [+ b4 * proj in A]  (one set of weights a position, floor at zero)

  y1, y2   his yards in the category in his last season and the one before (0 when he has none)
  d1       the level he would move to minus the level he played at last season (FCS 0, Group of Five 1, Power 2):
           the y1 * d1 term is the adjustment for level of competition
  proj     the projection's yards for him at that program (model A only)

The weights, the range and the registration of how they were chosen are cfb/portal/value_fit.py and its output
(cfb/portal/output/value_fit.json). Until that file holds weights there is no index.

The index. For each entrant the model's yards at every FBS program with an opening at his position (at least the
median open share; never the program he is leaving), the average of those, divided by what an average FBS starter at
the position produced (STARTERS, over seasons t-3 and t-2, which are complete on every date of window t, so the
scale holds still while the window is open), times 100. `val_all` is the index times his estimated seasons left,
each later season counted at DISCOUNT of the one before: the share of past transfers still at their program a
season later. That discount is a stated assumption, not a tested forecast.

What it is not. Not dollars: nobody's pay is public. Production only: nothing here measures leadership, makeup,
health, academics, blocking or film, which is why the comparison page lets a staff apply its own adjustment. Within
a position only. A player under last season's backup minimum has no index: the weights were fitted on players over it.

Not in a model card's code list that already exists: board.py and pit.py are not changed here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cfb.fit import labels as LB
from cfb.profile import engine as G
from cfb.proj import pit
from sparvi.config import ROOT

STARTERS = {"QB": 1, "RB": 1, "WR": 3, "TE": 1}        # starters a team counted at each position for the reference
REF_BACK = (3, 2)                                      # reference seasons: t-3 and t-2
POOL = {"QB": "QB", "RB": "RB", "WR": "REC", "TE": "REC"}                 # pit.season's pools
CATEGORY = {"QB": "QB", "RB": "RB", "WR": "WR_rec", "TE": "TE_rec"}       # the projection's category for the position
POSITIONS = tuple(STARTERS)
COLS = {"A": ["y1", "y2", "y1_d1", "proj"], "B": ["y1", "y2", "y1_d1"]}    # A: history and projection; B: history alone
FIT = ROOT / "cfb" / "portal" / "output" / "value_fit.json"


# ---- the model ---------------------------------------------------------------------------------------------------------
def design(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = d.assign(y1_d1=d["y1"] * d["d1"])
    return np.c_[np.ones(len(x)), x[cols].to_numpy(float)]


def predict(d: pd.DataFrame, weights: dict[str, dict[str, float]], cols: list[str]) -> np.ndarray:
    """Model yards for rows with pos, y1, y2, d1 (and proj for model A): never below zero."""
    out = np.full(len(d), np.nan)
    for g, w in weights.items():
        m = (d["pos"] == g).to_numpy()
        if m.any():
            out[m] = design(d[m], cols) @ np.array([w["intercept"], *[w[c] for c in cols]])
    return np.clip(out, 0, None)


def band(pred: np.ndarray, pos: pd.Series, resid: dict[str, dict]) -> tuple[np.ndarray, np.ndarray]:
    """The 80% range around model yards: the 10th and 90th percentile of past errors for his position and for the
    third of predictions his falls in (resid[pos] = {"cuts": [a, b], "lo": [..3], "hi": [..3]})."""
    lo, hi = np.full(len(pred), np.nan), np.full(len(pred), np.nan)
    for g, r in resid.items():
        m = (pos == g).to_numpy()
        k = np.searchsorted(np.array(r["cuts"], float), pred[m], side="right")
        lo[m], hi[m] = pred[m] + np.array(r["lo"], float)[k], pred[m] + np.array(r["hi"], float)[k]
    return np.clip(lo, 0, None), np.clip(hi, 0, None)


def fitted() -> dict | None:
    """The registered fit's weights, range and discount, or None before a model has been chosen."""
    if not FIT.exists():
        return None
    f = json.loads(FIT.read_text(encoding="utf-8"))
    return f if f.get("chosen") in COLS and f.get("weights") else None


# ---- his history ---------------------------------------------------------------------------------------------------------
def season_yards(L, s: int) -> pd.DataFrame:
    """(player_id, pool) -> yards in season s and the level of the team he gained most of them for."""
    p = pit.season(L, s)["p"]
    top = p.sort_values(["n", "team"], ascending=[False, True], kind="stable").drop_duplicates(["player_id", "group"]).set_index(["player_id", "group"])["level"]
    return pd.DataFrame({"yards": p.groupby(["player_id", "group"])["yards"].sum(), "level": top})


def history(L, t: int, ids: pd.Series, pos: pd.Series, level: pd.Series) -> pd.DataFrame:
    """y1, lvl1, y2, has2 for players (ids, their positions, and the level to use when last season has no line)."""
    a, b = season_yards(L, t - 1), season_yards(L, t - 2)
    key = list(zip(ids, pos.map(POOL), strict=True))
    in_a, in_b = [k in a.index for k in key], [k in b.index for k in key]
    return pd.DataFrame({"y1": [float(a.loc[k, "yards"]) if h else 0.0 for k, h in zip(key, in_a, strict=True)],
                         "lvl1": [int(a.loc[k, "level"]) if h else int(pit.LEVEL[lv]) for k, h, lv in zip(key, in_a, level, strict=True)],
                         "y2": [float(b.loc[k, "yards"]) if h else 0.0 for k, h in zip(key, in_b, strict=True)], "has2": in_b}, index=ids.to_numpy())


# ---- the scale -----------------------------------------------------------------------------------------------------------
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


# ---- the index -----------------------------------------------------------------------------------------------------------
def typical(w: pd.DataFrame, open_share: dict[tuple[str, str], float], leaving: dict[str, str]) -> pd.DataFrame:
    """Per entrant: the average of his model yards (and of the ends of the range) over the programs with an opening at
    his position (an average, not a median: the history model gives one value a level, and a median would sit on
    whichever level most of the open programs happen to be). w: one row an entrant x program (team, key, pos, yards, lo, hi); open_share: (program, position) ->
    open share; leaving: player -> the program he is leaving, which never counts. A position's opening line is the
    median open share over the programs in w. Index: key; columns pos, yards, lo, hi, programs."""
    if w.empty:
        return pd.DataFrame(columns=["pos", "yards", "lo", "hi", "programs"]).rename_axis("key")
    w = w.assign(open=[open_share.get((tm, g)) or 0.0 for tm, g in zip(w["team"], w["pos"], strict=True)])
    line = w.drop_duplicates(["team", "pos"]).groupby("pos")["open"].median()
    w = w[(w["open"] >= w["pos"].map(line)) & (w["key"].map(leaving) != w["team"])]
    g = w.groupby("key")
    return pd.DataFrame({"pos": g["pos"].first(), "yards": g["yards"].mean(), "lo": g["lo"].mean(), "hi": g["hi"].mean(), "programs": g.size()})


def index(v: pd.DataFrame, ref: dict[str, float]) -> pd.DataFrame:
    """typical()'s yards as an index: 100 x yards / the average starter's at his position, never below zero."""
    r = v["pos"].map(ref).astype(float)
    out = pd.DataFrame({c: (100 * v[y].clip(lower=0) / r).round().astype("Int64") for c, y in (("val", "yards"), ("val_lo", "lo"), ("val_hi", "hi"))},
                       index=v.index)
    return out[(r.notna() & (r > 0)).to_numpy()]


def seasons_factor(left: int, discount: float) -> float:
    """1 + d + d^2 ... over his seasons left: what multiplies one season's index to give `val_all`."""
    return float(sum(discount ** k for k in range(max(0, int(left)))))


def for_board(L, t: int, as_of, players: pd.DataFrame, programs: list[dict], last_train: int | None) -> tuple[pd.DataFrame, dict | None]:
    """The board's index: (frame indexed by player_id with val, val_lo, val_hi; the header that states the scale and
    the model). players: the board's entrant frame (player_id, group, team_from, level, floor); programs: the board's
    program records (team, open by position). An entrant under the backup minimum gets no row; with no registered fit
    there is no index and no header."""
    f = fitted()
    empty = pd.DataFrame(columns=["val", "val_lo", "val_hi"])
    if f is None:
        return empty, None
    ref = reference(L, t)
    head = {"ref": {g: round(ref[g]) for g in POSITIONS}, "seasons": ref_seasons(t), "starters": dict(STARTERS), "model": f["chosen"],
            "version": f["version"], "discount": f["discount"]}
    proven = players[players["floor"].astype(bool)].drop_duplicates("player_id")
    if proven.empty:
        return empty, head
    teams = sorted(p["team"] for p in programs)
    if "proj" in COLS[f["chosen"]]:
        wf = pit.whatif(L, t, as_of, proven[["player_id", "group", "team_from"]], teams, last_train=last_train)
        w = wf[wf["category"] == wf["pos"].map(CATEGORY)][["team", "key", "pos", "proj"]].reset_index(drop=True)
    else:                                              # history alone: every entrant at every program, no projection needed
        w = pd.DataFrame({"team": np.tile(teams, len(proven)), "key": np.repeat(proven["player_id"].to_numpy(), len(teams)),
                          "pos": np.repeat(proven["group"].to_numpy(), len(teams))})
    h = history(L, t, proven["player_id"], proven["group"], proven["level"])
    conf_t = dict(zip(*[L.load(f"teams_{t}", as_of, columns=["school", "conference"])[c] for c in ("school", "conference")], strict=True))
    lvl = {tm: pit.LEVEL[LB.tier(tm, t, conf_t)] for tm in teams}
    w = w.join(h[["y1", "y2", "lvl1"]], on="key")
    w["d1"] = w["team"].map(lvl) - w["lvl1"]
    w["yards"] = predict(w, f["weights"], COLS[f["chosen"]])
    w["lo"], w["hi"] = band(w["yards"].to_numpy(), w["pos"], f["resid"])
    open_share = {(p["team"], g): p["open"].get(g) for p in programs for g in POSITIONS}
    v = typical(w[w["yards"].notna()], open_share, dict(zip(proven["player_id"], proven["team_from"], strict=True)))
    return index(v, ref), head
