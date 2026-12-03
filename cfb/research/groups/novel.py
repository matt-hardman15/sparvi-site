"""Group "nov" (CFBM-N): the register of our own new signals, built as features.

Every column here is promised by an entry of cfb/research/novel_signals.yml, which states its football reason and its
exact definition and was written before any of this was looked at in the data. The code follows the definitions; a test
holds the two to the same list of columns. A changed definition is a new entry and a new function, never an edit.

Everything is as known on the decision date for the target season t: last season's records, the portal entries filed
by the date (with the destination the source shows now, as in the destination group), the coming head coach if hired.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.research.groups import context as C
from cfb.research.groups import destination as D
from cfb.research.groups import who as W
from cfb.research.store import Ctx, first_season, group, history, season_block

LEVEL = {c: float(i) for i, c in enumerate(D.CLASSES)}                 # lower 0, FCS 1, Group of Five 2, Power 3
EXPLOSIVE = {"dropback": "prof_qb_explosive_shrunk", "carry": "prof_rb_run10_shrunk", "target": "prof_rec_explosive_shrunk"}
EFF_N = {"dropback": "prof_qb_epa_n", "carry": "prof_rb_epa_n", "target": "prof_rec_epa_n"}
HALF_LIVES = {"0_5": 0.5, "1": 1.0, "2": 2.0, "4": 4.0}
HABIT_SEASONS = 3


def _kind(frame: pd.DataFrame, opp: pd.Series, stem: str) -> pd.Series:
    """Each player's column for his own kind of opportunity (`stem`_dropback, _carry or _target)."""
    v = pd.Series(np.nan, index=frame.index)
    for o in D.OPPS:
        if f"{stem}_{o}" in frame.columns:
            v = v.where((opp != o).to_numpy(), frame[f"{stem}_{o}"].to_numpy(float))
    return v


def base(ctx: Ctx, t: int) -> pd.DataFrame:
    """One row per skill-position player on a team last season: his team, position group and kind, his opportunities,
    share and efficiency of his kind, his recruiting rating (junior-college when he has one, else high-school), his
    team's level, and the program his portal entry names with its level."""
    when = ctx.as_of(t)

    def make():
        st = D.standing(ctx, t)
        st = st[st["pg"].isin(D.OPP_OF)].copy()
        if not len(st):
            return st
        opp = st["pg"].map(D.OPP_OF)
        b = pd.DataFrame({"team": st["team"], "pg": st["pg"], "opp": opp, "n": _kind(st, opp, "n").fillna(0.0),
                          "share": _kind(st, opp, "share").fillna(0.0), "eff": _kind(st, opp, "eff"), "seasons_left": st["seasons_left"]})
        r = W._rosters(ctx, t)
        rec = W._recruiting(ctx, r, t)
        hs = rec["rec_rating"] if "rec_rating" in rec.columns else pd.Series(dtype=float)
        jc = rec["rec_juco_rating"] if "rec_juco_rating" in rec.columns else pd.Series(dtype=float)
        b["rating"] = jc.reindex(b.index).fillna(hs.reindex(b.index)).astype(float)
        b["weight_z"] = W._size(r)["weight_z"].reindex(b.index)
        b["first_season"] = r.groupby("player_id")["season"].min().reindex(b.index)
        cls = D._class(C.levels(ctx, t - 1))
        b["cls"] = b["team"].map(cls)
        e = D.entries(ctx, t)
        e = e[e["player_id"].notna()].drop_duplicates("player_id", keep="last").set_index("player_id")
        b["entered"] = b.index.isin(e.index)
        b["filed"] = pd.to_datetime(e["filed"].reindex(b.index), errors="coerce")      # no entries at all: still dates
        b["dest"] = e["destination"].reindex(b.index)
        b["dest_cls"] = b["dest"].map(cls)
        b["level_change"] = b["dest_cls"].map(LEVEL) - b["cls"].map(LEVEL)
        return b
    return ctx.memo(("novel_base", t, when), make)


# ---- blocked_behind ---------------------------------------------------------------------------------------------------
def blocked_behind(b: pd.DataFrame) -> pd.DataFrame:
    d = b.reset_index().sort_values(["team", "pg", "n", "player_id"], ascending=[True, True, False, True], kind="stable")
    g = d.groupby(["team", "pg"], sort=False)
    d["rank"] = g.cumcount()
    first = d[d["rank"] == 0].set_index(["team", "pg"])["eff"]
    second = d[d["rank"] == 1].set_index(["team", "pg"])["eff"]
    key = pd.MultiIndex.from_frame(d[["team", "pg"]])
    other = np.where(d["rank"].to_numpy() == 0, second.reindex(key).to_numpy(), first.reindex(key).to_numpy())
    out = pd.DataFrame({"blocked_behind_eff": other}, index=d["player_id"].to_numpy())
    out["blocked_behind_eff_x_unused"] = out["blocked_behind_eff"] * (1.0 - d["share"].to_numpy())
    return out.reindex(b.index)


# ---- outranked_those_ahead --------------------------------------------------------------------------------------------
def outranked(b: pd.DataFrame) -> pd.DataFrame:
    d = b.reset_index()[["player_id", "team", "pg", "n", "rating"]]
    j = d.merge(d, on=["team", "pg"], suffixes=("", "_o"))
    j = j[(j["player_id"] != j["player_id_o"]) & (j["n_o"] > j["n"]) & j["rating_o"].notna()]
    lower = (j["rating_o"] < j["rating"]).astype(float).groupby(j["player_id"]).sum()
    higher = (j["rating_o"] > j["rating"]).astype(float).groupby(j["player_id"]).sum()
    has = b["rating"].notna()
    return pd.DataFrame({"ahead_rated_lower": lower.reindex(b.index).fillna(0.0).where(has),
                         "ahead_rated_higher": higher.reindex(b.index).fillna(0.0).where(has)})


# ---- rating_vs_production ---------------------------------------------------------------------------------------------
def rating_vs_production(b: pd.DataFrame) -> pd.DataFrame:
    pool = b[b["rating"].notna() & b["cls"].isin(["fcs", "g5", "power"])]
    g = pool.groupby("pg")
    gap = g["rating"].rank(pct=True, method="average") - g["share"].rank(pct=True, method="average")
    return pd.DataFrame({"rating_minus_share_pct": gap.reindex(b.index)})


# ---- big_fish, traits_that_travel -------------------------------------------------------------------------------------
def level_products(ctx: Ctx, t: int, b: pd.DataFrame) -> pd.DataFrame:
    prof = season_block(ctx, "prof", t - 1)
    expl = pd.Series(np.nan, index=b.index)
    for o, col in EXPLOSIVE.items():
        if col in prof.columns:
            expl = expl.where((b["opp"] != o).to_numpy(), prof[col].reindex(b.index).to_numpy(float))
    rush = prof["prof_qb_rush_share_shrunk"].reindex(b.index) if "prof_qb_rush_share_shrunk" in prof.columns else pd.Series(np.nan, index=b.index)
    lc = b["level_change"]
    return pd.DataFrame({"share_x_level_change": b["share"] * lc, "level_x_explosive": lc * expl, "level_x_weight_z": lc * b["weight_z"],
                         "level_x_qb_rush": (lc * rush).where(b["pg"] == "QB")})


# ---- crowded_destination ----------------------------------------------------------------------------------------------
def crowded(ctx: Ctx, t: int, b: pd.DataFrame) -> pd.DataFrame:
    e = D.entries(ctx, t)
    e = e[e["destination"].notna() & e["pg"].isin(D.OPP_OF)].reset_index(drop=True)
    out = pd.DataFrame({"dst_rivals_n": np.nan, "dst_rivals_share": np.nan}, index=b.index)
    mine = b[b["dest"].notna()]
    if not len(e) or not len(mine):
        return out
    e["share"] = e["player_id"].map(b["share"]).fillna(0.0)                 # an entry with no linked record adds no share
    m = mine.reset_index()[["player_id", "dest", "pg"]].merge(e.rename(columns={"player_id": "other", "destination": "dest"})[["other", "dest", "pg", "share"]],
                                                              on=["dest", "pg"], how="left")
    m = m[m["other"].isna() | (m["other"] != m["player_id"])]
    # His own entry is dropped by id; an unlinked entry (no id) is someone else.
    g = m.groupby("player_id")
    out.loc[mine.index, "dst_rivals_n"] = g.size().reindex(mine.index).fillna(0.0).to_numpy()
    out.loc[mine.index, "dst_rivals_share"] = g["share"].sum().reindex(mine.index).fillna(0.0).to_numpy()
    return out


# ---- program_transfer_habit -------------------------------------------------------------------------------------------
def transfer_habit(ctx: Ctx, t: int) -> pd.DataFrame:
    """(team, kind) -> the share of the program's opportunities of that kind, over the three seasons before t, taken by
    players in their first season there who were on another roster the season before, minus the same share over all
    FBS programs in those seasons."""
    def make():
        rows = []
        for y in range(max(t - HABIT_SEASONS, first_season() + 1), t):
            now, before = C.team_in(ctx, y), C.team_in(ctx, y - 1)
            role = season_block(ctx, "role", y)
            fbs = D._class(C.levels(ctx, y)).isin(["g5", "power"])
            arrived = before.reindex(now.index)
            new = arrived.notna().to_numpy() & (arrived.to_numpy() != now.to_numpy())
            for o in D.OPPS:
                if f"role_{o}_n" not in role.columns:
                    continue
                n = role[f"role_{o}_n"].reindex(now.index).fillna(0.0)
                rows.append(pd.DataFrame({"team": now.to_numpy(), "opp": o, "n": n.to_numpy(), "new_n": (n * new).to_numpy(),
                                          "fbs": now.map(fbs).fillna(False).to_numpy()}))
        if not rows:
            return pd.DataFrame(columns=["habit"])
        d = pd.concat(rows, ignore_index=True)
        g = d.groupby(["team", "opp"])[["n", "new_n"]].sum()
        f = d[d["fbs"]].groupby("opp")[["n", "new_n"]].sum()
        league = (f["new_n"] / f["n"].where(f["n"] > 0))
        own = g["new_n"] / g["n"].where(g["n"] > 0)
        return pd.DataFrame({"habit": own - own.index.get_level_values("opp").map(league).to_numpy()})
    return ctx.memo(("novel_habit", t), make)


# ---- record_decay ------------------------------------------------------------------------------------------------------
def record_decay(ctx: Ctx, t: int) -> pd.DataFrame:
    """For every skill-position player the store has a row for (on a team last season or not): his record has no
    cut-off but its own weights."""
    u = D._units(ctx, t)
    b = pd.DataFrame({"opp": u["group"].map(D.OPP_OF)}).dropna()
    hp = history(ctx, "prof", t)
    num = {k: np.zeros(len(b)) for k in HALF_LIVES}
    den = {k: np.zeros(len(b)) for k in HALF_LIVES}
    for y, prof in hp.items():
        eff, n = pd.Series(np.nan, index=b.index), pd.Series(np.nan, index=b.index)
        for o in D.OPPS:
            if D.EFF[o] in prof.columns and EFF_N[o] in prof.columns:
                pick = (b["opp"] != o).to_numpy()
                eff = eff.where(pick, prof[D.EFF[o]].reindex(b.index).to_numpy(float))
                n = n.where(pick, prof[EFF_N[o]].reindex(b.index).to_numpy(float))
        ok = (eff.notna() & n.notna()).to_numpy()
        for k, h in HALF_LIVES.items():
            w = np.where(ok, n.fillna(0.0).to_numpy() * 0.5 ** ((t - y - 1) / h), 0.0)
            num[k] += w * eff.fillna(0.0).to_numpy()
            den[k] += w
    return pd.DataFrame({f"eff_halflife_{k}": np.where(den[k] > 0, num[k] / np.where(den[k] > 0, den[k], 1.0), np.nan) for k in HALF_LIVES},
                        index=b.index)


# ---- entered_after_coach_change, draft_eligible_starter ---------------------------------------------------------------
def coach_timing(ctx: Ctx, t: int, b: pd.DataFrame) -> pd.DataFrame:
    nc = D.next_coach(ctx, t)
    out = pd.DataFrame({"days_entry_after_new_coach": np.nan}, index=b.index)
    if not len(nc.columns) or "days_since_hire" not in nc.columns:
        return out
    new = b["team"].map(nc["new"]) == 1.0
    since_hire = b["team"].map(nc["days_since_hire"])                         # days from his hiring to the decision date
    since_entry = (ctx.as_of(t) - b["filed"]).dt.days.astype(float)
    out["days_entry_after_new_coach"] = (since_hire - since_entry).where(new & b["entered"] & b["filed"].notna())
    return out


def draft_way_out(t: int, b: pd.DataFrame) -> pd.DataFrame:
    flag = ((float(t) - b["first_season"] >= 3) & (b["share"] >= 0.5) & b["cls"].isin(["g5", "power"])).astype(float)
    return pd.DataFrame({"draft_eligible_starter": flag, "draft_eligible_starter_x_elig_left": flag * b["seasons_left"]})


# The columns that read the program a player is going to. `pair` gives them for any (player, program).
OF_THE_DESTINATION = ("share_x_level_change", "level_x_explosive", "level_x_weight_z", "level_x_qb_rush", "dst_rivals_n", "dst_rivals_share",
                      "dst_first_year_transfer_share")


def pair(ctx: Ctx, t: int, pairs: pd.DataFrame) -> pd.DataFrame:
    """The group's destination columns for (player_id, team) pairs, in the pairs' order (index: the pairs' own): what
    `novel` gives a player whose portal entry names that program. Every other column of the group is about the player
    alone and is the same wherever he goes. The level products and the program's habit are the group's own functions,
    run with the program put in the place of the entry's.

    The rivals (crowded_destination) are counted here from the definition: the entries naming that program at his
    position group, other than his own. `crowded` cannot be asked about a pair nobody filed: its join gives a player
    with no entry at the program a row with no rival in it, and counts that row (one rival, for a player who has
    none). For a player whose own entry does name the program it never arises unless the entry lists him at another
    position group; there this function gives what `crowded` gives, so a signee's pair is his row in the matrix."""
    pairs = pairs.reset_index(drop=True)
    cols = [f"nov_{c}" for c in OF_THE_DESTINATION]
    b = base(ctx, t)
    if not len(b) or not len(pairs):
        return pd.DataFrame(np.nan, index=pairs.index, columns=cols)
    habit = transfer_habit(ctx, t)
    cls = D._class(C.levels(ctx, t - 1))
    e = D.entries(ctx, t)
    named = set(zip(e["player_id"], e["destination"], strict=True))
    e = e[e["destination"].notna() & e["pg"].isin(D.OPP_OF)].reset_index(drop=True)
    e["share"] = e["player_id"].map(b["share"]).fillna(0.0)
    by = e.groupby(["destination", "pg"])["share"].agg(["size", "sum"])
    own = e[e["player_id"].notna()].groupby(["player_id", "destination", "pg"])["share"].agg(["size", "sum"])
    parts = []
    for team, g in pairs.groupby("team", sort=False):
        at = b.copy()
        at["dest"] = team
        at["dest_cls"] = cls.get(team)
        at["level_change"] = at["dest_cls"].map(LEVEL) - at["cls"].map(LEVEL)
        key = pd.MultiIndex.from_arrays([at["dest"].to_numpy(), at["opp"].to_numpy()])
        there = pd.MultiIndex.from_arrays([at["dest"].to_numpy(), at["pg"].to_numpy()])
        mine = pd.MultiIndex.from_arrays([at.index.to_numpy(), at["dest"].to_numpy(), at["pg"].to_numpy()])
        n_all, n_own = by["size"].reindex(there).fillna(0.0).to_numpy(), own["size"].reindex(mine).fillna(0.0).to_numpy()
        phantom = (n_all == 0) & np.array([(pid, team) in named for pid in at.index])
        x = level_products(ctx, t, at)
        x["dst_rivals_n"] = np.where(phantom, 1.0, n_all - n_own)
        x["dst_rivals_share"] = by["sum"].reindex(there).fillna(0.0).to_numpy() - own["sum"].reindex(mine).fillna(0.0).to_numpy()
        x["dst_first_year_transfer_share"] = habit["habit"].reindex(key).to_numpy() if len(habit) else np.nan
        parts.append(x[list(OF_THE_DESTINATION)].reindex(g["player_id"].to_numpy()).set_axis(g.index))
    return pd.concat(parts).reindex(pairs.index).astype("float64").add_prefix("nov_")


@group("nov", dated=True)
def novel(ctx: Ctx, t: int) -> pd.DataFrame:
    """Our own new signals, each written into the register with its reason and definition before it was tested."""
    b = base(ctx, t)
    if not len(b):
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    habit = transfer_habit(ctx, t)
    key = pd.MultiIndex.from_arrays([b["dest"].to_numpy(), b["opp"].to_numpy()])
    parts = [blocked_behind(b), outranked(b), rating_vs_production(b), level_products(ctx, t, b), crowded(ctx, t, b),
             pd.DataFrame({"dst_first_year_transfer_share": habit["habit"].reindex(key).to_numpy() if len(habit) else np.nan}, index=b.index),
             coach_timing(ctx, t, b), draft_way_out(t, b)]
    x = pd.concat(parts, axis=1).join(record_decay(ctx, t), how="outer")
    x.index.name = "player_id"
    return x.astype("float64").add_prefix("nov_")
