"""Level translation (CFBM-1f): what a change of level does to a player's share of the work and to his efficiency,
estimated from the seasons before the target and applied to a player and the program he is moving to.

The naive form (`dst_move_*`: the average change among earlier movers between the same two levels) confounds the level
with who moves, with development and with regression to the mean (review/cfb-models/literature.md, list 2). This one
follows the published designs instead:

  one fit over every player with two consecutive seasons, stayers and movers together, per position group:
      after = a + b * before + experience + moved + (strength[to] - strength[from])
  - `b` below one is the regression to the mean, learned mostly from stayers; `experience` is development;
  - `moved` is what a move costs or gains at the same level;
  - one strength per level (FCS the reference), identified by movers in BOTH directions on one network of levels, so
    FCS to Power borrows from FCS to Group of Five and Group of Five to Power;
  - the strengths are ridge-shrunk toward zero (a level pair few players have crossed says little), and each
    translated number carries a standard error;
  - a rolling window of recent seasons beside all seasons held, because the gap between levels drifts;
  - and a second form with a continuous distance (the source's SRS, one scale for FBS and FCS) in place of the classes.

Two components: share of the team's work of his kind, and efficiency (the position's expected-points component,
opponent-adjusted and shrunk). Everything is fitted on moves into seasons before the target only.

Then his standing in the destination's room: his translated share against what each returning player would be
expected to hold if nothing changed and what each other arrival is expected to bring, by the same fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.research.groups import context as C
from cfb.research.store import Ctx, first_season, season_block

LEVELS = ("fcs", "g5", "power")          # the classes with enough movers to place; FCS is the reference
WINDOWS = {"w5": 5, "all": None}         # seasons of moves behind a fit: the last five, or every one held
COMPONENTS = ("share", "eff")
RIDGE = 10.0                             # each level's strength is pulled toward zero with the weight of ten rows
MIN_ROWS, MIN_MOVERS = 60, 5             # below these a position group has no fit and its columns are missing
EXP_TOP = 4                              # seasons on a roster: 1, 2, 3, and 4 or more
BASE = ["const", "before", "exp2", "exp3", "exp4", "moved"]


def season_pairs(ctx: Ctx, s: int) -> pd.DataFrame:
    """Every player on a team in season s-1 and in season s: the two teams and their classes, whether he moved, his
    position group, seasons on a roster through s-1, his share and efficiency in both seasons, and the two programs'
    SRS in s-1. A player on a roster with no work has a share of zero. Season s is finished: an outcome, and so read
    only for targets after s."""
    from cfb.research.groups import destination as D

    def make():
        cols = ["player_id", "pg", "from", "to", "from_class", "to_class", "moved", "exp", "share_before", "share_after",
                "eff_before", "eff_after", "srs_from", "srs_to"]
        if s - 1 < first_season():
            return pd.DataFrame(columns=cols)
        a, b = C.team_in(ctx, s - 1), C.team_in(ctx, s)
        both = a.index.intersection(b.index)
        if not len(both):
            return pd.DataFrame(columns=cols)
        m = pd.DataFrame({"player_id": both, "from": a.reindex(both).to_numpy(), "to": b.reindex(both).to_numpy()})
        r = ctx.roster(s)
        pos = r.set_index("id")["position"] if len(r) else pd.Series(dtype=object)
        m["pg"] = D._pg(m["player_id"].map(pos))
        m = m[m["pg"].isin(D.OPP_OF)].reset_index(drop=True)
        m["from_class"] = m["from"].map(D._class(C.levels(ctx, s - 1)))
        m["to_class"] = m["to"].map(D._class(C.levels(ctx, s)))
        m["moved"] = (m["from"] != m["to"]).astype(float)
        m["exp"] = m["player_id"].map(C.roster_seasons(ctx, s - 1)).fillna(1.0).clip(1.0, EXP_TOP)
        opp = m["pg"].map(D.OPP_OF)
        for when, y in (("before", s - 1), ("after", s)):
            role, prof = season_block(ctx, "role", y), season_block(ctx, "prof", y)
            sh = [role[f"role_{o}_season_share"].reindex(m["player_id"]).to_numpy() if f"role_{o}_season_share" in role.columns
                  else np.full(len(m), np.nan) for o in D.OPPS]
            ef = [prof[D.EFF[o]].reindex(m["player_id"]).to_numpy() if D.EFF[o] in prof.columns else np.full(len(m), np.nan) for o in D.OPPS]
            m[f"share_{when}"] = pd.Series(np.select([opp == o for o in D.OPPS], sh, default=np.nan), index=m.index).fillna(0.0)
            m[f"eff_{when}"] = np.select([opp == o for o in D.OPPS], ef, default=np.nan)
        srs = C.ratings(ctx, s - 1)["srs"] if "srs" in C.ratings(ctx, s - 1).columns else pd.Series(dtype=float)
        m["srs_from"], m["srs_to"] = m["from"].map(srs), m["to"].map(srs)
        return m[cols]
    return ctx.memo(("season_pairs", s), make)


def _design(d: pd.DataFrame, comp: str, form: str) -> tuple[np.ndarray, list[str]]:
    x = {"const": np.ones(len(d)), "before": d[f"{comp}_before"].to_numpy(float),
         **{f"exp{k}": (d["exp"].to_numpy() == k).astype(float) for k in range(2, EXP_TOP + 1)},
         "moved": d["moved"].to_numpy(float)}
    if form == "class":
        for lv in LEVELS[1:]:
            x[f"lv_{lv}"] = (d["to_class"].to_numpy() == lv).astype(float) - (d["from_class"].to_numpy() == lv).astype(float)
    else:
        x["srs"] = (d["srs_to"] - d["srs_from"]).fillna(0.0).to_numpy(float) * d["moved"].to_numpy(float)
    names = list(x)
    return np.column_stack([x[n] for n in names]), names


def fit_rows(d: pd.DataFrame, comp: str, form: str) -> dict | None:
    """The fit for one position group and component on rows of season_pairs. None when there is too little to fit."""
    d = d[d[f"{comp}_before"].notna() & d[f"{comp}_after"].notna()]
    if form == "class":
        d = d[d["from_class"].isin(LEVELS) & d["to_class"].isin(LEVELS)]
    else:
        d = d[(d["moved"] == 0) | (d["srs_from"].notna() & d["srs_to"].notna())]
    if len(d) < MIN_ROWS or d["moved"].sum() < MIN_MOVERS:
        return None
    X, names = _design(d, comp, form)
    y = d[f"{comp}_after"].to_numpy(float)
    pen = np.array([RIDGE if n.startswith("lv_") else 1e-8 for n in names])
    G = X.T @ X
    A = np.linalg.inv(G + np.diag(pen))
    beta = A @ X.T @ y
    resid = y - X @ beta
    sigma2 = float(resid @ resid) / max(len(d) - len(names), 1)
    cov = sigma2 * A @ G @ A
    mv = d[d["moved"] == 1]
    pairs = mv.groupby(["from_class", "to_class"]).size() if form == "class" else pd.Series(dtype=float)
    return {"beta": pd.Series(beta, index=names), "cov": pd.DataFrame(cov, index=names, columns=names), "rows": int(len(d)),
            "movers": int(len(mv)), "pairs": {k: int(v) for k, v in pairs.items()}}


def fits(ctx: Ctx, t: int) -> dict:
    """(component, window or "srs", position group) -> the fit, from moves into seasons before t."""
    def make():
        out = {}
        seasons = list(range(first_season() + 1, t))
        frames = {s: season_pairs(ctx, s) for s in seasons}
        for w, n in WINDOWS.items():
            use = [frames[s] for s in (seasons[-n:] if n else seasons) if len(frames[s])]
            if not use:
                continue
            d = pd.concat(use, ignore_index=True)
            for pg, g in d.groupby("pg"):
                for comp in COMPONENTS:
                    out[(comp, w, pg)] = fit_rows(g, comp, "class")
                    if w == "w5":
                        out[(comp, "srs", pg)] = fit_rows(g, comp, "srs")
        return out
    return ctx.memo(("translate_fits", t), make)


def _base(f: dict, before, exp, moved) -> np.ndarray:
    b = f["beta"]
    v = b["const"] + b["before"] * np.asarray(before, float) + b["moved"] * np.asarray(moved, float)
    for k in range(2, EXP_TOP + 1):
        v = v + b[f"exp{k}"] * (np.asarray(exp, float) == k)
    return v


def _level(f: dict, a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The level term for moves from class a to class b: its value, its standard error, and how many movers in the fit
    crossed between those two classes in either direction. Missing where either class is outside LEVELS."""
    names = [f"lv_{lv}" for lv in LEVELS[1:]]
    c = np.column_stack([(b.to_numpy() == lv).astype(float) - (a.to_numpy() == lv).astype(float) for lv in LEVELS[1:]])
    val = c @ f["beta"][names].to_numpy()
    se = np.sqrt(np.einsum("ij,jk,ik->i", c, f["cov"].loc[names, names].to_numpy(), c))
    n = np.array([f["pairs"].get((x, y), 0) + (f["pairs"].get((y, x), 0) if x != y else 0) for x, y in zip(a, b, strict=True)], float)
    ok = a.isin(LEVELS).to_numpy() & b.isin(LEVELS).to_numpy()
    return np.where(ok, val, np.nan), np.where(ok, se, np.nan), np.where(ok, n, np.nan)


def expected(ctx: Ctx, t: int, comp: str, w: str, pg: pd.Series, before: pd.Series, exp: pd.Series, moved, a: pd.Series,
             b: pd.Series) -> pd.DataFrame:
    """Rows aligned with pg: the translated expectation (`expected`), the same had he stayed where he was
    (`if_stayed`), the level term with its standard error, and the movers behind it. Missing where the position group
    has no fit, or (for efficiency) where he has no number to translate."""
    out = pd.DataFrame(np.nan, index=pg.index, columns=["expected", "if_stayed", "level", "level_se", "n"])
    moved = pd.Series(moved, index=pg.index, dtype=float)
    for g in pg.dropna().unique():
        f = fits(ctx, t).get((comp, w, g))
        if f is None:
            continue
        i = (pg == g).to_numpy()
        lv, se, n = _level(f, a[i], b[i])
        out.loc[i, "if_stayed"] = _base(f, before[i], exp[i], 0.0)
        out.loc[i, "expected"] = _base(f, before[i], exp[i], moved[i]) + np.where(moved[i].to_numpy() == 1, lv, 0.0)
        out.loc[i, "level"], out.loc[i, "level_se"], out.loc[i, "n"] = lv, se, n
    return out


def _mine(me: pd.DataFrame, pg: pd.Series, comp: str) -> pd.Series:
    """His number last season for his own kind of opportunity (a share of zero when he had no work)."""
    from cfb.research.groups import destination as D
    opp = pg.map(D.OPP_OF)
    v = pd.Series(np.nan, index=pg.index)
    for o in D.OPPS:
        col = me[f"{comp}_{o}"].to_numpy(float)
        v = v.where((opp != o).to_numpy(), col)
    return v.fillna(0.0).where(opp.notna()) if comp == "share" else v


def room_values(ctx: Ctx, t: int) -> pd.DataFrame:
    """What each player is expected to hold of the work at a program in season t, by the share fit of the last five
    seasons: a player who is back, at his own team, as if nothing changed; an arrival named by a portal entry, at his
    destination, translated. Rows: team, pg, player_id, value (not below zero). The destination is the one the source
    shows now, with the hindsight the destination group already carries."""
    from cfb.research.groups import destination as D
    when = ctx.as_of(t)

    def make():
        st = D.standing(ctx, t)
        cols = ["team", "pg", "player_id", "value"]
        if not len(st):
            return pd.DataFrame(columns=cols)
        st = st[st["pg"].isin(D.OPP_OF)]
        exp = pd.Series(st.index.map(C.roster_seasons(ctx, t - 1)), index=st.index, dtype=float).fillna(1.0).clip(1.0, EXP_TOP)
        cls = st["team"].map(D._class(C.levels(ctx, t - 1)))
        share = _mine(st, st["pg"], "share")
        back = st["back"] == 1
        stay = expected(ctx, t, "share", "w5", st["pg"], share, exp, 0.0, cls, cls)["if_stayed"]
        rows = [pd.DataFrame({"team": st.loc[back, "team"], "pg": st.loc[back, "pg"], "player_id": st.index[back], "value": stay[back]})]
        e = D.entries(ctx, t)
        e = e[e["player_id"].notna() & e["destination"].notna() & e["player_id"].isin(st.index)]
        if len(e):
            i = e["player_id"].to_numpy()
            to = pd.Series(e["destination"].to_numpy(), index=i)
            arr = expected(ctx, t, "share", "w5", st.loc[i, "pg"], share.loc[i], exp.loc[i], (st.loc[i, "team"] != to).astype(float),
                           cls.loc[i], to.map(D._class(C.levels(ctx, t - 1))))["expected"]
            rows.append(pd.DataFrame({"team": to.to_numpy(), "pg": st.loc[i, "pg"].to_numpy(), "player_id": i, "value": arr.to_numpy()}))
        out = pd.concat(rows, ignore_index=True).dropna(subset=["value"])
        out["value"] = out["value"].clip(lower=0.0)
        # A player back at his team who also has an entry elsewhere is counted where the entry sends him (standing's rule).
        return out.drop_duplicates(["team", "pg", "player_id"], keep="last")[cols]
    return ctx.memo(("room_values", t, when), make)


def features(ctx: Ctx, t: int, player: pd.Series, me: pd.DataFrame, pg: pd.Series, a: pd.Series, b: pd.Series, team: pd.Series,
             home: pd.Series) -> pd.DataFrame:
    """The translation columns for (player, program) rows: `player`, `pg`, the classes `a` (his team last season) and
    `b` (the program), the program `team` and his own `home`, all on one index; `me` his row of last season's standing
    in the same order."""
    idx = pg.index
    me = me.set_axis(idx)
    exp = pd.Series(player.map(C.roster_seasons(ctx, t - 1)).to_numpy(), index=idx, dtype=float).fillna(1.0).clip(1.0, EXP_TOP)
    moved = (home != team).astype(float).where(home.notna(), 1.0)
    known = pg.where(pg.isin(["QB", "RB", "WR", "TE"]))
    out = {}
    for comp in COMPONENTS:
        mine = _mine(me, pg, comp)
        for w in WINDOWS:
            e = expected(ctx, t, comp, w, known, mine, exp, moved, a, b)
            out[f"trn_{comp}_{w}_expected"], out[f"trn_{comp}_{w}_if_stayed"] = e["expected"], e["if_stayed"]
            out[f"trn_{comp}_{w}_change"] = e["expected"] - e["if_stayed"]
            out[f"trn_{comp}_{w}_level"], out[f"trn_{comp}_{w}_level_se"], out[f"trn_{comp}_{w}_n"] = e["level"], e["level_se"], e["n"]
        # The continuous form: the two programs' SRS last season in place of the classes.
        srs = C.ratings(ctx, t - 1)["srs"] if "srs" in C.ratings(ctx, t - 1).columns else pd.Series(dtype=float)
        gap = (team.map(srs) - home.map(srs)).astype(float)
        val = np.full(len(idx), np.nan)
        for g in known.dropna().unique():
            f = fits(ctx, t).get((comp, "srs", g))
            if f is None:
                continue
            i = (known == g).to_numpy()
            mv, gp = moved[i].to_numpy(float), gap[i].to_numpy(float)
            got = _base(f, mine[i], exp[i], mv) + f["beta"]["srs"] * np.nan_to_num(gp) * mv
            val[i] = np.where(np.isnan(gp) & (mv == 1), np.nan, got)             # a move with no rating on one side: unknown
        out[f"trn_{comp}_srs_expected"] = pd.Series(val, index=idx).where(mine.notna())
    x = pd.DataFrame(out, index=idx)

    # His standing in the program's room: his translated share against everyone else expected there.
    rv = room_values(ctx, t)
    v = x["trn_share_w5_expected"].clip(lower=0.0)
    rows = pd.DataFrame({"row": idx, "team": team.to_numpy(), "pg": pg.to_numpy(), "player_id": player.to_numpy(), "v": v.to_numpy()})
    j = rows.merge(rv.rename(columns={"player_id": "other"}), on=["team", "pg"], how="left")
    j = j[j["other"].notna() & (j["other"] != j["player_id"])]
    g = j.groupby("row")
    room = pd.DataFrame({"n": g.size().astype(float), "sum": g["value"].sum(), "top": g["value"].max(),
                         "ahead": (j["value"] > j["v"]).astype(float).groupby(j["row"]).sum(),
                         "ahead_sum": j["value"].where(j["value"] > j["v"], 0.0).groupby(j["row"]).sum()}).reindex(idx)
    room[["n", "sum", "ahead", "ahead_sum"]] = room[["n", "sum", "ahead", "ahead_sum"]].fillna(0.0)
    has = v.notna()
    x["room_trn_n"] = room["n"].where(has)
    x["room_trn_rank"] = (room["ahead"] + 1.0).where(has)
    x["room_trn_ahead_sum"] = room["ahead_sum"].where(has)
    x["room_trn_gap_to_top"] = (room["top"] - v).where(has)
    total = v + room["sum"]
    x["room_trn_norm_share"] = (v / total.where(total > 0)).where(has)
    return x
