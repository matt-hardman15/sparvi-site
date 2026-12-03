"""Feature groups "home" and "dst" (CFBM-1d): what the coming season looks like, at the team he is on and at the team
he is going to. Takes in FIT-OPPORTUNITY and FIT-TRANSLATE.

Everything here is read on the decision date for target season t. Nothing of season t is used but what was filed or
signed before the date: portal entries, signing classes, a head coach's hiring.

  home_    his own team. For dropbacks, carries and targets: how much of last season's work is coming back without
           him, who among the players ahead of him is leaving (portal entries filed by the date, players drafted,
           players out of eligibility), the best returning player; the room at his position; who is arriving at his
           position (transfers, the signing class, the two classes before it); how much of the roster has entered
           the portal; the coming season's head coach, when he is known by then
  dst_     the program he is going to, for a player whose portal entry names one: the same outlook there (the opening,
           the returning players he would have to pass, the other arrivals), where he would stand among them on last
           season's work; that program's last season (every team block of the context group) and its difference from
           the program he is leaving; the change of level in every form; the program's record, and its coming head
           coach's record, with transfers at his position; what moves between the same two levels have done to
           players at his position before

`pair(ctx, t, pairs)` returns the dst_ columns for any (player, program) pairs: the fit model scores every program
for an entrant, not only the one he chose.

Hindsight, stated plainly. The portal table keeps one destination per entry and the source overwrites it, with no
date: an entry filed by the decision date is read with the destination it has now, even if he committed after the
date. Phase 0 measured what that is worth. It affects dst_ and the transfers counted as arriving in home_; it cannot
be repaired for past windows (from the 2027 window the snapshot history dates each destination). A head coach's row
for a season exists only if he coached in it, so a coach in place on the date who left before the first game is
missing on the date. Leaving by eligibility is the who group's estimate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.research.groups import context as C
from cfb.research.groups import own
from cfb.research.groups import who as W
from cfb.research.store import POS_GROUP, Ctx, block_date, first_season, group, history, season_block, units

OPPS = ("dropback", "carry", "target")
OPP_OF = {"QB": "dropback", "RB": "carry", "WR": "target", "TE": "target"}
EFF = {"dropback": "prof_qb_epa_shrunk", "carry": "prof_rb_epa_shrunk", "target": "prof_rec_epa_shrunk"}
MORE_POSITIONS = {"IOL": "OL", "OG": "OL", "OC": "OL", "SDE": "DL", "WDE": "DL", "ILB": "LB", "OLB": "LB", "APB": "RB", "PRO": "QB",
                  "DUAL": "QB", "K": "ST"}
CLASSES = ("lower", "fcs", "g5", "power")
RECENT = 3                       # "lately": the three seasons before the target


def _pg(pos: pd.Series) -> pd.Series:
    return pos.map(lambda p: POS_GROUP.get(p) or MORE_POSITIONS.get(p) or "other")


def _class(lv: pd.DataFrame) -> pd.Series:
    """team -> lower, fcs, g5 or power, from its level and tier."""
    c = pd.Series("lower", index=lv.index, dtype=object)
    c[lv["level"] == 2.0] = "fcs"
    c[(lv["level"] == 3.0) & (lv["tier"] < 2.0)] = "g5"
    c[(lv["level"] == 3.0) & (lv["tier"] == 2.0)] = "power"
    return c.where(lv["level"].notna())


def _units(ctx: Ctx, t: int) -> pd.DataFrame:
    return ctx.memo(("units", t), lambda: units(ctx, t))


# ---- what is known on the day ----------------------------------------------------------------------------------------
def entries(ctx: Ctx, t: int) -> pd.DataFrame:
    """Portal entries for the window into season t filed by the decision date, linked to a player where the name
    allows: player_id (missing when not linked), origin, destination (as the source has it now), position group (his
    roster's when he is linked and it lists one, the entry's otherwise), stars and rating."""
    D = ctx.as_of(t)

    def make():
        from cfb.fit.portal import link
        cols = ["player_id", "origin", "destination", "pg", "rating", "stars", "filed"]
        p = ctx.load_at(f"players_portal_{t}", D)
        if not len(p):
            return pd.DataFrame(columns=cols)
        rosters = {s: ctx.roster(s) for s in range(first_season(), t) if len(ctx.roster(s))}
        p = link(p.assign(season=t), rosters)
        p["filed"] = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
        listed = p["player_id"].map(_units(ctx, t)["group"])
        p["pg"] = listed.where(listed.notna() & (listed != "other"), _pg(p["position"]))
        p = p.sort_values(["filed", "lastName", "firstName"], kind="stable")
        linked = p[p["player_id"].notna()].drop_duplicates("player_id", keep="last")          # his latest entry
        return pd.concat([linked, p[p["player_id"].isna()]], ignore_index=True)[cols]
    return ctx.memo(("entries", t, D), make)


def signing(ctx: Ctx, t: int) -> pd.DataFrame:
    """Signing classes t, t-1 and t-2 as public on the decision date: team, position group, rating, class, junior college."""
    D = ctx.as_of(t)

    def make():
        parts = []
        for y in (t, t - 1, t - 2):
            for name, juco in ((f"players_recruits_{y}", 0.0), (f"extra_recruits_juco_{y}", 1.0)):
                d = ctx.load_at(name, D, ["committedTo", "position", "rating", "stars"])
                if len(d):
                    parts.append(pd.DataFrame({"team": d["committedTo"].to_numpy(), "pg": _pg(d["position"]).to_numpy(),
                                               "rating": d["rating"].astype(float).to_numpy(), "cls": y, "juco": juco}))
        if not parts:
            return pd.DataFrame(columns=["team", "pg", "rating", "cls", "juco"])
        s = pd.concat(parts, ignore_index=True)
        return s[s["team"].notna()]
    return ctx.memo(("signing", t, D), make)


def next_coach(ctx: Ctx, t: int) -> pd.DataFrame:
    """By team, on the decision date for season t: whether the coming season's head coach is known, whether he is new,
    how long ago he was hired, his record as a head coach before, and his id (`coach`, not a feature). The row's count
    of games coached in season t is an outcome and is never read."""
    D = ctx.as_of(t)

    def make():
        c = C.coach_rows(ctx, D, t, games=False)
        now, last = c[c["season"] == t], c[c["season"] == t - 1]
        if not len(now) and not len(last):
            return pd.DataFrame()
        now = now.sort_values(["school", "hired", "coach_id"], kind="stable").drop_duplicates("school", keep="last").set_index("school")
        was, had = set(zip(last["school"], last["coach_id"], strict=True)), set(last["school"])
        idx = pd.Index(sorted(set(now.index) | had), dtype=object)
        # A program with no coach row the season before: new or not cannot be told.
        new = pd.Series([float((sch, cid) not in was) if sch in had else np.nan for sch, cid in zip(now.index, now["coach_id"], strict=True)],
                        index=now.index, dtype=float)
        o = pd.DataFrame({"known": pd.Series(1.0, index=now.index).reindex(idx).fillna(0.0), "new": new.reindex(idx)}, index=idx)
        o["days_since_hire"] = (D - now["hired"]).dt.days.astype(float).where(new == 1.0).reindex(idx)
        rec = C.coach_records(ctx, t, D)
        for k in rec.columns:
            o[k] = now["coach_id"].map(rec[k]).reindex(idx)
        o["coach"] = now["coach_id"].reindex(idx)
        return o
    return ctx.memo(("next_coach", t, D), make)


def team_state(ctx: Ctx, s: int) -> pd.Series:
    """team -> the state its stadium is in."""
    a = ctx.load("extra_all_teams", s)
    if not len(a) or "location_state" not in a.columns:
        return pd.Series(dtype=object)
    return a.dropna(subset=["location_state"]).drop_duplicates("school").set_index("school")["location_state"].astype(object)


def standing(ctx: Ctx, t: int) -> pd.DataFrame:
    """One row per player on a team last season: his team and position group, his share of its dropbacks, carries and
    targets with his efficiency, and where he stands on the decision date: entered the portal, drafted, out of
    eligibility, or back."""
    D = ctx.as_of(t)

    def make():
        s = t - 1
        team = C.team_in(ctx, s)
        st = pd.DataFrame({"team": team.to_numpy()}, index=pd.Index(team.index, name="player_id"))
        st["pg"] = _units(ctx, t)["group"].reindex(st.index).fillna("other").to_numpy()
        r = ctx.roster(s)
        st["state"] = r.set_index("id")["homeState"].reindex(st.index).to_numpy() if len(r) and "homeState" in r.columns else None
        role, prof = season_block(ctx, "role", s), season_block(ctx, "prof", s)
        for opp in OPPS:
            n = role[f"role_{opp}_n"].reindex(st.index).fillna(0.0) if f"role_{opp}_n" in role.columns else pd.Series(0.0, index=st.index)
            total = n.groupby(st["team"]).transform("sum")
            st[f"n_{opp}"], st[f"share_{opp}"] = n, n / total.where(total > 0)
            st[f"eff_{opp}"] = prof[EFF[opp]].reindex(st.index) if EFF[opp] in prof.columns else np.nan
        e = entries(ctx, t)
        st["portal"] = st.index.isin(set(e["player_id"].dropna())).astype(float)
        dr = W._draft(ctx, t)
        st["drafted"] = st.index.isin(set(dr.index)).astype(float)
        el = ctx.memo(("eligibility", t), lambda: W._eligibility(W._rosters(ctx, t), history(ctx, "games", t), t))
        st["seasons_left"] = el["seasons_left"].reindex(st.index)
        st["exhausted"] = (st["seasons_left"] <= 0).astype(float)
        st["back"] = ((st["portal"] == 0) & (st["drafted"] == 0) & (st["exhausted"] == 0)).astype(float)
        return st
    return ctx.memo(("standing", t, D), make)


# ---- the outlook at a program ----------------------------------------------------------------------------------------
def _first(d: pd.DataFrame, by: str, order: str) -> pd.DataFrame:
    """The row with the largest `order` in each group."""
    return d.sort_values([by, order, "pid"], ascending=[True, False, True], kind="stable").drop_duplicates(by).set_index(by)


def outlook(ctx: Ctx, t: int) -> pd.DataFrame:
    """By team: for each kind of opportunity, how last season's work is split between the players who are back and
    the ones who entered the portal, were drafted or are out of eligibility, and who the best returning player is."""
    D = ctx.as_of(t)

    def make():
        st = standing(ctx, t).rename_axis("pid").reset_index()
        parts = []
        for opp in OPPS:
            d = st[st[f"n_{opp}"] > 0].assign(sh=lambda x, opp=opp: x[f"share_{opp}"], eff=lambda x, opp=opp: x[f"eff_{opp}"])
            if not len(d):
                continue
            g, back = d["team"], d["back"] == 1
            top, top_back = _first(d, "team", "sh"), _first(d[back], "team", "sh")
            o = pd.DataFrame({
                "players": d.groupby("team").size().astype(float), "back_players": back.groupby(g).sum().astype(float),
                "back_share": d["sh"].where(back, 0.0).groupby(g).sum(), "portal_share": (d["sh"] * d["portal"]).groupby(g).sum(),
                "drafted_share": (d["sh"] * d["drafted"]).groupby(g).sum(),
                "exhausted_share": (d["sh"] * d["exhausted"] * (1 - d["portal"]) * (1 - d["drafted"])).groupby(g).sum(),
                "back_in_rotation": (back & (d["sh"] >= C.ROTATION[opp])).groupby(g).sum().astype(float),
                "back_final_year_share": d["sh"].where(back & (d["seasons_left"] <= 1), 0.0).groupby(g).sum(),
                "back_eff": C._wmean(d[back], "eff", "sh", "team"), "lost_eff": C._wmean(d[~back], "eff", "sh", "team"),
                "top_share": top["sh"], "top_is_back": top["back"], "back_top_share": top_back["sh"], "back_top_eff": top_back["eff"],
                "back_top_seasons_left": top_back["seasons_left"],
            })
            o["open_share"] = 1.0 - o["back_share"]
            o["back_top_share"] = o["back_top_share"].fillna(0.0)           # nobody is back
            parts.append(o.add_prefix(f"{opp}_"))
        out = pd.concat(parts, axis=1) if parts else pd.DataFrame()
        g = st["team"]
        whole = pd.DataFrame({"team_players": st.groupby("team").size().astype(float), "team_portal": st["portal"].groupby(g).sum(),
                              "team_portal_rate": st["portal"].groupby(g).mean(), "team_drafted": st["drafted"].groupby(g).sum(),
                              "team_exhausted_rate": st["exhausted"].groupby(g).mean()})
        return pd.concat([out, whole], axis=1)
    return ctx.memo(("outlook", t, D), make)


def rooms(ctx: Ctx, t: int) -> pd.DataFrame:
    """By team and position group: last season's room and how much of it is back; transfers arriving (how many, the
    work they did last season where they were, the best of them), the signing class and the two before it."""
    D = ctx.as_of(t)

    def make():
        st = standing(ctx, t)
        key = [st["team"], st["pg"]]
        room = pd.DataFrame({"n": st.groupby(["team", "pg"]).size().astype(float), "back": st["back"].groupby(key).sum(),
                             "portal": st["portal"].groupby(key).sum()})
        room.index.names = ["team", "pg"]
        e = entries(ctx, t)
        e = e[e["destination"].notna()]
        parts = [room]
        if len(e):
            a = e.join(st.drop(columns=["pg"]), on="player_id")
            opp = a["pg"].map(OPP_OF)
            for k in ("n", "share", "eff"):
                a[f"prev_{k}"] = np.select([opp == o for o in OPPS], [a[f"{k}_{o}"] for o in OPPS], default=np.nan)
            g = a.groupby(["destination", "pg"])
            arr = pd.DataFrame({"in": g.size().astype(float), "in_linked": g["player_id"].count().astype(float),
                                "in_prev_n": g["prev_n"].sum(min_count=1), "in_prev_share_max": g["prev_share"].max(),
                                "in_prev_eff_max": g["prev_eff"].max(), "in_rating_max": g["rating"].max(), "in_rating_mean": g["rating"].mean(),
                                "in_stars_max": g["stars"].max()})
            arr.index.names = ["team", "pg"]
            parts.append(arr)
        sg = signing(ctx, t)
        for name, rows in (("class", sg[sg["cls"] == t]), ("young", sg[sg["cls"] < t])):
            if len(rows):
                g = rows.groupby(["team", "pg"])
                parts.append(pd.DataFrame({f"{name}": g.size().astype(float), f"{name}_rating_max": g["rating"].max(),
                                           f"{name}_rating_mean": g["rating"].mean(), f"{name}_juco": g["juco"].sum()}))
        out = pd.concat(parts, axis=1)
        for c in ("in", "in_linked", "class", "young", "class_juco", "young_juco"):
            if c in out.columns:
                out[c] = out[c].fillna(0.0)                # nobody arriving is a fact, not a gap
        return out
    return ctx.memo(("rooms", t, D), make)


# ---- what moves have done before -------------------------------------------------------------------------------------
def movers(ctx: Ctx, s: int) -> pd.DataFrame:
    """Players who were on a different team in season s than in s-1: the two teams and their classes, his position
    group, and his share and efficiency in the two seasons. Season s is finished: an outcome only for targets up to s."""
    def make():
        cols = ["player_id", "from", "to", "pg", "from_class", "to_class", "share_before", "share_after", "eff_before", "eff_after", "hit"]
        if s - 1 < first_season():
            return pd.DataFrame(columns=cols)
        a, b = C.team_in(ctx, s - 1), C.team_in(ctx, s)
        both = a.index.intersection(b.index)
        m = pd.DataFrame({"player_id": both, "from": a.reindex(both).to_numpy(), "to": b.reindex(both).to_numpy()})
        m = m[m["from"] != m["to"]]
        if not len(m):
            return pd.DataFrame(columns=cols)
        r = ctx.roster(s)
        pos = r.set_index("id")["position"] if len(r) else pd.Series(dtype=object)
        m["pg"] = _pg(m["player_id"].map(pos))
        m["from_class"], m["to_class"] = m["from"].map(_class(C.levels(ctx, s - 1))), m["to"].map(_class(C.levels(ctx, s)))
        opp = m["pg"].map(OPP_OF)
        for when, y in (("before", s - 1), ("after", s)):
            role, prof = season_block(ctx, "role", y), season_block(ctx, "prof", y)
            sh = [role[f"role_{o}_season_share"].reindex(m["player_id"]).to_numpy() if f"role_{o}_season_share" in role.columns
                  else np.full(len(m), np.nan) for o in OPPS]
            ef = [prof[EFF[o]].reindex(m["player_id"]).to_numpy() if EFF[o] in prof.columns else np.full(len(m), np.nan) for o in OPPS]
            m[f"share_{when}"] = np.select([opp == o for o in OPPS], sh, default=np.nan)
            m[f"eff_{when}"] = np.select([opp == o for o in OPPS], ef, default=np.nan)
        m = m[opp.notna()]                               # the positions with a measured share
        m["share_after"] = m["share_after"].fillna(0.0)  # on the roster and no work: a share of zero
        floor = m["pg"].map(OPP_OF).map(lambda o: own.STARTER[o][1])
        m["hit"] = (m["share_after"] >= floor).astype(float)
        return m[cols].reset_index(drop=True)
    return ctx.memo(("movers", s), make)


def _record(m: pd.DataFrame, by: list[str], prefix: str) -> pd.DataFrame:
    if not len(m):
        return pd.DataFrame()
    g = m.groupby(by)
    both = m[m["eff_before"].notna() & m["eff_after"].notna()]
    o = pd.DataFrame({"n": g.size().astype(float), "share": g["share_after"].mean(), "hit_rate": g["hit"].mean(),
                      "share_change": (m["share_after"] - m["share_before"].fillna(0.0)).groupby([m[c] for c in by]).mean(),
                      "eff_change": (both["eff_after"] - both["eff_before"]).groupby([both[c] for c in by]).mean(),
                      "eff_n": both.groupby(by).size().astype(float)})
    return o.add_prefix(prefix)


def records(ctx: Ctx, t: int) -> dict[str, pd.DataFrame]:
    """What earlier moves came to, from the seasons before t: by receiving program and position group (all seasons
    held, and lately), by head coach and position group, and by the pair of levels and position group."""
    def make():
        ms = [movers(ctx, s).assign(season=s) for s in range(first_season() + 1, t)]
        ms = [m for m in ms if len(m)]
        if not ms:
            return {}
        m = pd.concat(ms, ignore_index=True)
        # Read on the date last season's blocks are: February 1 of t, or the day a season still being played is read
        # (a refit in December; found on the first refit, Dec 3 2026, which the loader refused: the date was past its seal).
        coach = C.coach_rows(ctx, block_date(t - 1), t - 1, games=True)
        if len(coach):
            coach = coach.assign(games=coach["games"].astype(float).fillna(0.0)).sort_values(["season", "school", "games"], ascending=[True, True, False],
                                                                                           kind="stable").drop_duplicates(["season", "school"])
            m = m.merge(coach[["season", "school", "coach_id"]].rename(columns={"school": "to", "coach_id": "coach"}), on=["season", "to"], how="left")
        else:
            m["coach"] = None
        late = m[m["season"] >= t - RECENT]
        return {"program": pd.concat([_record(m, ["to", "pg"], "rec_"), _record(late, ["to", "pg"], "rec_recent_")], axis=1),
                "program_all": pd.DataFrame({"rec_team_recent_n": late.groupby("to").size().astype(float)}),
                "coach": _record(m[m["coach"].notna()], ["coach", "pg"], "rec_coach_"),
                "levels": _record(m[m["from_class"].notna() & m["to_class"].notna()], ["from_class", "to_class", "pg"], "move_")}
    return ctx.memo(("records", t), make)


# ---- the coach he would play for -------------------------------------------------------------------------------------
PROGRAM_SEASONS = 5              # "the program's level over time": its SRS over the five seasons before the target


def coach_links(ctx: Ctx, t: int, player: pd.Series, team: pd.Series, home: pd.Series) -> pd.DataFrame:
    """For (player, program) rows on one index, from what is public on the decision date:
    coach_followed   the program's coming head coach was the head coach of his team last season
    coach_known_before      ... or of a team he was on in any earlier season
    next_coach_was_oc    the coming head coach is named as an offensive coordinator, at any program, last season
    prog_srs_mean        the program's SRS averaged over the PROGRAM_SEASONS seasons before the target
    prog_srs_last_vs_mean   last season's SRS minus that average
    A head coach is known for season t only once he is hired; the coordinators' table holds finished seasons."""
    when, idx = ctx.as_of(t), player.index
    out = pd.DataFrame(index=idx)
    c = ctx.load_at("coaches", when, ["season", "coach_id", "coach", "school"])
    nc = next_coach(ctx, t)
    if len(c) and len(nc.columns):
        c = c[c["season"] <= t].assign(coach_id=C._coach_id(c["coach_id"]))
        coming = team.map(nc["coach"])
        at = {}                                                     # (season, school) -> the head coaches it had
        for y, sch, cid in zip(c["season"], c["school"], c["coach_id"], strict=True):
            at.setdefault((int(y), sch), set()).add(cid)
        last = [cid in at.get((t - 1, h), ()) if isinstance(cid, str) and isinstance(h, str) else False for cid, h in zip(coming, home, strict=True)]
        ever = np.array(last)
        for y in range(first_season(), t - 1):
            was = player.map(C.team_in(ctx, y))
            ever = ever | np.array([cid in at.get((y, h), ()) if isinstance(cid, str) and isinstance(h, str) else False
                                    for cid, h in zip(coming, was, strict=True)])
        known = coming.notna().to_numpy()
        out["coach_followed"] = np.where(known, np.array(last, float), np.nan)
        out["coach_known_before"] = np.where(known, ever.astype(float), np.nan)
        k = ctx.load_at("coordinators", when, ["season", "school", "oc_all"])
        k = k[k["season"] == t - 1] if len(k) else k
        if len(k):
            ocs = set().union(*[C._people(v) for v in k["oc_all"]])
            name = c[c["season"] == t].drop_duplicates("coach_id").set_index("coach_id")["coach"]
            nm = coming.map(name)
            out["next_coach_was_oc"] = np.where(nm.notna().to_numpy(), nm.astype(str).str.strip().str.lower().isin(ocs).astype(float), np.nan)
    srs = [C.ratings(ctx, y)["srs"] for y in range(max(t - PROGRAM_SEASONS, first_season()), t) if "srs" in C.ratings(ctx, y).columns]
    srs = [x for x in srs if x.notna().any()]
    if srs:
        mean = pd.concat(srs, axis=1).mean(axis=1)
        out["prog_srs_mean"] = team.map(mean).astype(float)
        last_srs = C.ratings(ctx, t - 1)["srs"] if "srs" in C.ratings(ctx, t - 1).columns else pd.Series(dtype=float)
        out["prog_srs_last_vs_mean"] = team.map(last_srs).astype(float) - out["prog_srs_mean"]
    return out


# ---- a player and a program ------------------------------------------------------------------------------------------
def _lookup(table: pd.DataFrame, keys: list[pd.Series], index) -> pd.DataFrame:
    """Rows of a table for each key (a tuple of the key columns), in the order of `index`."""
    if not len(table.columns) or not len(index):
        return pd.DataFrame(index=index)
    k = pd.MultiIndex.from_arrays([np.asarray(x, dtype=object) for x in keys]) if len(keys) > 1 else pd.Index(np.asarray(keys[0], dtype=object))
    got = table.reindex(k)
    got.index = index
    return got


def _place(st: pd.DataFrame, ctx: Ctx, t: int, who: pd.DataFrame) -> pd.DataFrame:
    """Where a player would stand at a program on last season's work: the returning players and the other arrivals
    with more of it than he had. `who`: player_id, team, and his n by opportunity."""
    e = entries(ctx, t)
    e = e[e["destination"].notna() & e["player_id"].notna()]
    stay = st[st["back"] == 1].reset_index()[["player_id", "team", *[f"n_{o}" for o in OPPS]]]
    come = e[["player_id", "destination"]].rename(columns={"destination": "team"}).merge(
        st.reset_index()[["player_id", *[f"n_{o}" for o in OPPS]]], on="player_id")
    out = pd.DataFrame(index=who.index)
    for name, pool in (("back", stay), ("in", come)):
        pool = pool[pool[[f"n_{o}" for o in OPPS]].sum(axis=1) > 0]            # only a player with work can be ahead
        x = who.reset_index().merge(pool, on="team", suffixes=("", "_other"))
        x = x[x["player_id"] != x["player_id_other"]]
        for o in OPPS:
            ahead = (x[f"n_{o}_other"] > x[f"n_{o}"]) & (x[f"n_{o}_other"] > 0)
            out[f"{o}_ahead_{name}"] = ahead.groupby(x["row"]).sum().reindex(who.index).fillna(0.0).astype(float)
    return out


def pair(ctx: Ctx, t: int, pairs: pd.DataFrame) -> pd.DataFrame:
    """The dst_ columns for (player_id, team) pairs, in the pairs' order (index: the pairs' own). The player's side is
    last season at the team he was on; the program's side is its outlook on the decision date and its last season."""
    pairs = pairs.reset_index(drop=True)
    idx = pairs.index
    st, s = standing(ctx, t), t - 1
    me = st.reindex(pairs["player_id"]).reset_index(drop=True)
    pg = pd.Series(_units(ctx, t)["group"].reindex(pairs["player_id"]).fillna("other").to_numpy(), index=idx)
    team, home = pairs["team"], me["team"]
    out = [_lookup(outlook(ctx, t), [team], idx), _lookup(rooms(ctx, t), [team, pg], idx).add_prefix("room_")]
    # He is one of the arrivals counted at the program he is going to: the others are what he competes with.
    mine = pd.Series(list(zip(pairs["player_id"], team, strict=True)), index=idx).isin(
        set(zip(entries(ctx, t)["player_id"], entries(ctx, t)["destination"], strict=True)))
    if "room_in" in out[1].columns:
        out[1]["room_in_others"] = (out[1]["room_in"] - mine.astype(float)).clip(lower=0.0)
    rel = {}
    for o in OPPS:
        if f"{o}_back_top_share" in out[0].columns:
            rel[f"{o}_share_vs_back_top"] = me[f"share_{o}"].where(me[f"n_{o}"] > 0) - out[0][f"{o}_back_top_share"]
            rel[f"{o}_eff_vs_back_top"] = me[f"eff_{o}"] - out[0][f"{o}_back_top_eff"]
            rel[f"{o}_eff_vs_back"] = me[f"eff_{o}"] - out[0][f"{o}_back_eff"]
    out.append(pd.DataFrame(rel, index=idx))
    who = pd.DataFrame({"player_id": pairs["player_id"], "team": team, **{f"n_{o}": me[f"n_{o}"].fillna(0.0) for o in OPPS}}).rename_axis("row")
    out.append(_place(st, ctx, t, who))
    # The program's last season, and its difference from the one he is leaving.
    tf = C.team_frame(ctx, s)
    if len(tf.columns):
        there, here = _lookup(tf, [team], idx), _lookup(tf, [home], idx)
        out += [there, (there - here).add_suffix("_diff")]
    nc = next_coach(ctx, t)
    if len(nc.columns):
        got = _lookup(nc, [team], idx)
        out.append(got.drop(columns="coach").add_prefix("next_coach_"))
    # The change of level.
    cls = _class(C.levels(ctx, s))
    a, b = home.map(cls), team.map(cls)
    rank = {c: float(i) for i, c in enumerate(CLASSES)}
    lv = pd.DataFrame({"class_from": a.map(rank), "class_to": b.map(rank)}, index=idx)
    lv["class_change"] = lv["class_to"] - lv["class_from"]
    for name, (x, y) in {"fcs_to_fbs": ("fcs", ("g5", "power")), "g5_to_power": ("g5", ("power",)), "power_to_g5": ("power", ("g5",)),
                         "fbs_to_fcs": (("g5", "power"), ("fcs",))}.items():
        lv[name] = (a.isin([x] if isinstance(x, str) else x) & b.isin(y)).astype(float).where(a.notna() & b.notna())
    lv["same_team"] = (home == team).astype(float).where(home.notna())
    there = team.map(team_state(ctx, s))
    lv["in_home_state"] = (there == me["state"]).astype(float).where(there.notna() & me["state"].notna())
    out.append(lv)
    # What the change of level is expected to do to his share and his efficiency, and where that leaves him in the
    # program's room (CFBM-1f; cfb/research/groups/translate.py).
    from cfb.research.groups import translate as T
    out.append(T.features(ctx, t, pairs["player_id"], me, pg, a, b, team, home))
    out.append(coach_links(ctx, t, pairs["player_id"], team, home))
    rec = records(ctx, t)
    if rec:
        out += [_lookup(rec["program"], [team, pg], idx), _lookup(rec["program_all"], [team], idx), _lookup(rec["levels"], [a, b, pg], idx)]
        if len(nc.columns) and len(rec["coach"].columns):
            out.append(_lookup(rec["coach"], [team.map(nc["coach"]), pg], idx))
    x = pd.concat([o for o in out if len(o.columns)], axis=1)
    return x.astype("float64").add_prefix("dst_")


def _home(ctx: Ctx, t: int) -> pd.DataFrame:
    """The coming season at his own team, with him left out of what he competes with."""
    st = standing(ctx, t)
    if not len(st):
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    ol, parts = outlook(ctx, t), []
    for o in OPPS:
        d = st[st[f"n_{o}"] > 0].reset_index().sort_values(["team", f"n_{o}", "player_id"], ascending=[True, False, True], kind="stable")
        if not len(d):
            continue
        sh, back, g = d[f"share_{o}"], d["back"], d["team"]
        ahead_back = back.groupby(g).cumsum() - back
        ahead = d.groupby("team").cumcount().astype(float)
        left_share = (sh * (1 - back)).groupby(g).cumsum() - sh * (1 - back)
        mine = sh * back
        team_back = g.map(ol[f"{o}_back_share"])
        # The best returning player other than him: the team's best, or the second best when he is the best.
        b = d[back == 1]
        second = b.groupby("team")[f"share_{o}"].nth(1)
        second = pd.Series(second.to_numpy(), index=b.loc[second.index, "team"].to_numpy()) if len(second) else pd.Series(dtype=float)
        best = g.map(ol[f"{o}_back_top_share"])
        is_best = (back == 1) & (ahead_back == 0)
        other_top = best.where(~is_best, g.map(second).fillna(0.0))
        h = pd.DataFrame({"share": sh.to_numpy(), "rank": (ahead + 1.0).to_numpy(), "ahead_back": ahead_back.to_numpy(),
                          "ahead_left": (ahead - ahead_back).to_numpy(), "ahead_left_share": left_share.to_numpy(),
                          "others_back_share": (team_back - mine).to_numpy(),
                          "others_back_of_rest": ((team_back - mine) / (1.0 - sh).where(sh < 1)).to_numpy(),
                          "other_top_back_share": other_top.to_numpy(),
                          "share_vs_other_top_back": (sh - other_top).to_numpy()}, index=d["player_id"].to_numpy())
        for c in ("portal_share", "drafted_share", "exhausted_share", "back_in_rotation", "back_eff", "lost_eff", "top_is_back"):
            h[f"team_{c}"] = g.map(ol[f"{o}_{c}"]).to_numpy()
        parts.append(h.add_prefix(f"{o}_"))
    x = pd.concat(parts, axis=1).reindex(st.index) if parts else pd.DataFrame(index=st.index)
    extra = [_lookup(rooms(ctx, t), [st["team"], st["pg"]], st.index).add_prefix("room_"),
             _lookup(ol[[c for c in ol.columns if c.startswith("team_")]], [st["team"]], st.index)]
    nc = next_coach(ctx, t)
    if len(nc.columns):
        extra.append(_lookup(nc.drop(columns="coach"), [st["team"]], st.index).add_prefix("next_coach_"))
    x = pd.concat([x, *[e for e in extra if len(e.columns)]], axis=1)
    here = st["team"].map(team_state(ctx, t - 1))
    x["in_home_state"] = (here == st["state"]).astype(float).where(here.notna() & st["state"].notna())
    return x.astype("float64").add_prefix("home_")


@group("home", dated=True)
def home(ctx: Ctx, t: int) -> pd.DataFrame:
    """The coming season at his own team as known on the decision date: who is back, who is leaving, who is arriving."""
    x = _home(ctx, t)
    x.index.name = "player_id"
    return x


@group("dst", dated=True)
def destination(ctx: Ctx, t: int) -> pd.DataFrame:
    """The program his portal entry names, as known on the decision date: the opening, its last season, the move."""
    e = entries(ctx, t)
    e = e[e["player_id"].notna()]
    known = e[e["destination"].notna()]
    if not len(e):
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    idx = pd.Index(e["player_id"].to_numpy(), name="player_id")
    parts = [pd.DataFrame({"dst_known": idx.isin(set(known["player_id"])).astype(float)}, index=idx)]     # an entrant with no program named: 0
    if len(known):
        d = pair(ctx, t, known[["player_id", "destination"]].rename(columns={"destination": "team"}))
        d.index = known["player_id"].to_numpy()
        parts.append(d.reindex(idx))
    return pd.concat(parts, axis=1).astype("float64")
