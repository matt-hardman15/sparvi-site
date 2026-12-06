"""Feature group "ctx" (CFBM-1c): the context a player produced in. Takes in PROFILE-CONTEXT and FIT-CONTEXT.

Team blocks (one row a program and finished season; a player gets the row of the team he was on that season):

  tm       the offense and the defense from the plays (every team with plays, FCS included from 2022): volume, pace,
           pass rate, efficiency by play type and situation, each side adjusted for its opponents; how the ball was
           shared (the passer, the backs, the targets), the quality of the first quarterback and of the rooms; the
           style measures the fit model's systems are made of; drives; points; the schedule each unit faced
  tsrc     the source's own team tables: advanced statistics, predicted points, season statistics per game, ratings
           (SRS on one FBS and FCS scale, SP+, FPI, its efficiency rating), talent, record, recruiting class, returning
           production
  tline    the line: line yards, stuff rate, power success and second-level yards by game, raw and adjusted for the
           fronts faced; havoc allowed; sacks, tackles for loss and hurries allowed, from the opponents' box scores;
           the linemen on the roster (size, seasons in college, recruiting ratings, how many were there the year before)
  tcoach   the head coach: seasons at the program, a first season, a change during the season, his record before
  tcoord   the offensive coordinator (Wikipedia's team-season pages, from 2016): seasons at the program, a new one,
           where he coordinated before

Player blocks:

  cqb      for a receiver, the passers who threw to him, each measured on his throws to everyone else; for a passer,
           the receivers he threw to, each measured on targets from other passers, and how his throws were spread
  cline    for a back, the line he ran behind in the games he carried in (weighted by his carries) and the other backs'
           results behind the same line; for a passer, the pressure in his games and the sack rate of the team's other
           passers
  cmates   competition: his rank and share among teammates for dropbacks, carries and targets, the player ahead of him
           and behind him, the same within his position; teammates' efficiency without him and his against theirs; the
           room on the roster (how many, how many older, his recruiting rating against theirs)
  csched   the defenses he faced, weighted by his own opportunities, against the defenses his team faced

The group joins the three seasons before the target season, each through the team he was on that season. It reads
finished seasons only: what the coming season looks like at his team on the decision date (the next head coach, who
is leaving, who is arriving) belongs to the destination group.

What this group cannot hold. No defensive coordinators and no position coaches. No participation: the line is the
team's, not the five who were on the field, and "the room" is the roster.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from cfb.research.groups import own
from cfb.research.store import LAGS, POS_GROUP, Ctx, block, block_date, first_season, group, lagged, season_block

MODULE_UPSTREAM = ("cfb/fit/systems.py",)
PLAY_COLS = ["id", "gameId", "seasonType", "offense", "defense", "offenseScore", "defenseScore", "period", "down", "distance",
             "yardsToGoal", "yardsGained", "playType", "ppa"]
PLAY_RIDGE = 30.0                # a team's effect is shrunk as if it had this many average plays (the profile's own setting)
GAME_RIDGE = 2.0                 # for numbers that come one a game: as if it had two average games
STYLE_MIN_PLAYS = 300            # the fit model's rule for a team-season's style
SHARE_FLOOR = 0.1                # a passer, back or target "in the rotation" for the team counts
ROTATION = {"dropback": 0.25, "carry": 0.2, "target": 0.12}
OPP_KIND = {"dropback": "pass", "target": "pass", "carry": "run"}
LEVEL = {"iii": 0.0, "ii/iii": 0.0, "ii": 1.0, "fcs": 2.0, "fbs": 3.0}
QB1 = ("qb_epa", "qb_success", "qb_comp", "qb_ypa", "qb_sack", "qb_int", "qb_rush_share", "qb_rush_epa", "qb_dropback_share")
QB1_PCT = ("qb_epa", "qb_success")
ADV = {"line_yards": "lineYards", "second_level": "secondLevelYards", "open_field": "openFieldYards", "stuff_rate": "stuffRate",
       "power_success": "powerSuccess", "rush_ppa": "rushingPlays_ppa", "rush_success": "rushingPlays_successRate",
       "pass_ppa": "passingPlays_ppa", "passing_downs_success": "passingDowns_successRate",
       "standard_downs_success": "standardDowns_successRate"}
HAVOC = {"havoc": "havocRate", "havoc_front7": "frontSevenHavocRate", "havoc_db": "dbHavocRate"}
DRIVE_SCORE, DRIVE_TURNOVER = ("TD", "FG"), ("INT", "FUMBLE", "INT TD", "FUMBLE TD", "FUMBLE RETURN TD")
TRENDS = ("tm_off_epa", "tm_off_pass_epa", "tm_off_run_epa", "tm_off_adj_pass_epa", "tm_off_adj_run_epa", "tm_off_pass_rate",
          "tm_off_plays_pg", "tm_def_adj_epa", "tm_win_pct", "tline_line_yards_adj", "tline_sack_allowed_rate")


def _col(*parts) -> str:
    return "_".join(str(p).lower().replace(" ", "").replace("/", "").replace(".", "_") for p in parts)


def _mode(x: pd.Series):
    return x.mode().iloc[0]


def _wmean(d: pd.DataFrame, value: str, weight: str, by: str) -> pd.Series:
    """Weighted mean of `value` by `by`, over the rows that have a value and a positive weight."""
    d = d[d[value].notna() & (d[weight] > 0)]
    return (d[value] * d[weight]).groupby(d[by]).sum() / d[weight].groupby(d[by]).sum()


# ---- shared season inputs --------------------------------------------------------------------------------------------
def team_in(ctx: Ctx, s: int) -> pd.Series:
    """player_id -> the team he was on in season s: the team he has most box-score lines with, else his roster's."""
    def make():
        parts = []
        b = ctx.box(s)
        if len(b):
            b = b[b["athleteId"].notna() & ~b["athleteId"].astype(str).str.startswith("-")]
            parts.append(b.groupby(b["athleteId"].astype(str))["team"].agg(_mode))
        r = ctx.roster(s)
        if len(r):
            parts.append(r.set_index("id")["team"])
        if not parts:
            return pd.Series(dtype=object)
        t = pd.concat(parts)
        return t[~t.index.duplicated()].astype(object)
    return ctx.memo(("team_in", s), make)


def scrimmage(ctx: Ctx, s: int) -> pd.DataFrame:
    """Every pass and run play outside garbage time, with the profile's definitions of success and the play's kind.
    The profile's events hold only the plays whose passer, target or rusher was parsed; a team's numbers use them all."""
    def make():
        from cfb.profile import events as E
        from football.common.filters import cfb_garbage_time
        p = ctx.load("plays", s, PLAY_COLS)
        if not len(p):
            return pd.DataFrame(columns=["play_id", "game_id", "offense", "defense", "is_pass", "epa", "yards"])
        p = p[p["playType"].isin(E.PASS_TYPES | E.RUN_TYPES)]
        margin = (p["offenseScore"] - p["defenseScore"]).abs()
        p = p[~cfb_garbage_time(p["period"].to_numpy(), margin.to_numpy())]
        d, dist, g = p["down"].astype(float).to_numpy(), p["distance"].astype(float).to_numpy(), p["yardsGained"].astype(float).to_numpy()
        is_pass = p["playType"].isin(E.PASS_TYPES).to_numpy()
        sack = (p["playType"] == "Sack").to_numpy()
        comp = p["playType"].isin(E.COMPLETE).to_numpy()
        o = pd.DataFrame({
            "play_id": p["id"].astype(str).to_numpy(), "game_id": p["gameId"].to_numpy(), "regular": (p["seasonType"] == "regular").to_numpy(),
            "offense": p["offense"].to_numpy(), "defense": p["defense"].to_numpy(), "is_pass": is_pass,
            "epa": p["ppa"].astype(float).to_numpy(), "yards": g, "down": d, "distance": dist,
            "to_goal": p["yardsToGoal"].astype(float).to_numpy(), "success": E._success(d, dist, g),
            "first_down": (g >= dist).astype(float), "sack": sack.astype(float),
            "td": p["playType"].isin({"Passing Touchdown", "Rushing Touchdown"}).astype(float).to_numpy(),
        })
        o["complete"] = np.where(is_pass & ~sack, comp.astype(float), np.nan)
        o["intercept"] = np.where(is_pass & ~sack, p["playType"].isin(E.INTERCEPT).to_numpy().astype(float), np.nan)
        o["pass20"] = np.where(is_pass, (comp & (g >= 20)).astype(float), np.nan)
        o["stuffed"] = np.where(~is_pass, (g <= 0).astype(float), np.nan)
        o["run10"] = np.where(~is_pass, (g >= 10).astype(float), np.nan)
        o["run20"] = np.where(~is_pass, (g >= 20).astype(float), np.nan)
        return o.reset_index(drop=True)
    return ctx.memo(("scrimmage", s), make)


def two_way(team, opp, value, weight=None, ridge: float = PLAY_RIDGE) -> tuple[pd.Series, pd.Series]:
    """value ~ mean + offense(team) + defense(opp), by ridge on team-opponent cells. Returns the offense effects and the
    defense effects (a positive defense effect: it allows more of the value), each centered so the average unit of
    weight carries none."""
    d = pd.DataFrame({"o": np.asarray(team, dtype=object), "d": np.asarray(opp, dtype=object), "v": np.asarray(value, dtype=float)})
    d["w"] = 1.0 if weight is None else np.asarray(weight, dtype=float)
    d = d[np.isfinite(d["v"]) & (d["w"] > 0) & d["o"].notna() & d["d"].notna()]
    if not len(d):
        return pd.Series(dtype=float), pd.Series(dtype=float)
    d["s"] = d["v"] * d["w"]
    cells = d.groupby(["o", "d"], sort=True).agg(n=("w", "sum"), s=("s", "sum")).reset_index()
    mean = cells["s"].sum() / cells["n"].sum()
    offs, defs = np.sort(cells["o"].unique()), np.sort(cells["d"].unique())
    oi = pd.Categorical(cells["o"], categories=offs).codes
    di = pd.Categorical(cells["d"], categories=defs).codes + len(offs)
    k = len(offs) + len(defs)
    X = sp.csr_matrix((np.ones(2 * len(cells)), (np.repeat(np.arange(len(cells)), 2), np.ravel(np.column_stack([oi, di])))),
                      shape=(len(cells), k))
    w = cells["n"].to_numpy(float)
    y = cells["s"].to_numpy(float) / w - mean
    b = np.atleast_1d(spsolve((X.T @ sp.diags(w) @ X + ridge * sp.identity(k)).tocsc(), X.T @ (w * y)))
    wo = cells.groupby("o")["n"].sum().reindex(offs).to_numpy(float)
    wd = cells.groupby("d")["n"].sum().reindex(defs).to_numpy(float)
    off, de = b[:len(offs)], b[len(offs):]
    return (pd.Series(off - (wo * off).sum() / wo.sum(), index=offs), pd.Series(de - (wd * de).sum() / wd.sum(), index=defs))


def effects(ctx: Ctx, s: int) -> dict[str, pd.Series]:
    """Opponent-adjusted effects by team from the season's plays: `off_<kind>_<value>` and `def_<kind>_<value>` for
    kind in all, pass, run and value in epa, success."""
    def make():
        p = scrimmage(ctx, s)
        out = {}
        for kind, rows in (("all", p), ("pass", p[p["is_pass"]]), ("run", p[~p["is_pass"]])) if len(p) else ():
            for v in ("epa", "success"):
                out[f"off_{kind}_{v}"], out[f"def_{kind}_{v}"] = two_way(rows["offense"], rows["defense"], rows[v])
        return out
    return ctx.memo(("effects", s), make)


def levels(ctx: Ctx, s: int) -> pd.DataFrame:
    """team -> level that season (0 lower divisions, 1 Division II, 2 FCS, 3 FBS) and tier within FBS (1 G5, 2 Power)."""
    def make():
        from cfb.fit import labels as LB
        a = ctx.load("extra_all_teams", s, ["school", "classification"])
        teams = ctx.load("teams", s, ["school", "conference"])
        conf = dict(zip(teams["school"], teams["conference"], strict=True))
        lvl = dict(zip(a["school"], a["classification"].map(LEVEL), strict=True)) if len(a) else {}
        idx = sorted(set(lvl) | set(conf))
        return pd.DataFrame({"level": [3.0 if t in conf else lvl.get(t, np.nan) for t in idx],
                             "tier": [{"Power": 2.0, "G5": 1.0}.get(LB.tier(t, s, conf), 0.0) if t in conf else 0.0 for t in idx]},
                            index=pd.Index(idx, dtype=object))
    return ctx.memo(("levels", s), make)


def ratings(ctx: Ctx, s: int) -> pd.DataFrame:
    """team -> the source's SRS (FBS and FCS on one scale) and talent composite for season s; empty where it has none.
    A talent of zero is the source's way of saying it has no number for the program."""
    def make():
        srs, tal = ctx.load("extra_srs", s, ["team", "rating"]), ctx.load("extra_talent", s, ["team", "talent"])
        a = srs.drop_duplicates("team").set_index("team")["rating"].rename("srs") if len(srs) else pd.Series(dtype=float, name="srs")
        b = tal.drop_duplicates("team").set_index("team")["talent"].rename("talent") if len(tal) else pd.Series(dtype=float, name="talent")
        return pd.concat([a.astype(float), b.astype(float).where(lambda x: x > 0)], axis=1)
    return ctx.memo(("ratings", s), make)


def player_events(ctx: Ctx, s: int) -> pd.DataFrame:
    """The profile's events for players, each on his main team's plays only, with his position group."""
    def make():
        ev, pos = ctx.events(s)
        ev = ev[ev["player_id"].notna()]
        if not len(ev):
            return ev.assign(pg=None)
        main = ev.groupby("player_id")["offense"].agg(_mode)
        ev = ev[ev["offense"].to_numpy() == ev["player_id"].map(main).to_numpy()]
        return ev.assign(pg=ev["player_id"].map(pos).map(POS_GROUP).fillna("other").to_numpy())
    return ctx.memo(("player_events", s), make)


def roster_seasons(ctx: Ctx, s: int) -> pd.Series:
    """player_id -> seasons on a roster through season s (rosters start in the first season held)."""
    def make():
        ids = [ctx.roster(y)["id"] for y in range(first_season(), s + 1) if len(ctx.roster(y))]
        return pd.concat(ids).value_counts().astype(float) if ids else pd.Series(dtype=float)
    return ctx.memo(("roster_seasons", s), make)


def hs_rating(ctx: Ctx, s: int) -> pd.Series:
    """player_id -> his high-school recruiting rating, from the classes signed by season s (as public on the block
    date), linked by the recruiting row's athlete id or by his roster row's recruit ids."""
    def make():
        when, cls = block_date(s), []
        for y in range(first_season() - 5, s + 1):
            d = ctx.load_at(f"players_recruits_{y}", when, ["id", "athleteId", "rating"])
            if len(d):
                cls.append(d.assign(id=d["id"].astype(str), cls=y))
        if not cls:
            return pd.Series(dtype=float)
        rec = pd.concat(cls, ignore_index=True)
        a = rec[rec["athleteId"].notna()].assign(player_id=lambda d: d["athleteId"].astype(str))[["player_id", "cls", "rating"]]
        r = ctx.roster(s)
        if len(r) and "recruitIds" in r.columns and r["recruitIds"].notna().any():
            ids = r[r["recruitIds"].notna()][["id", "recruitIds"]].rename(columns={"id": "player_id"})
            ids = ids.assign(id=ids["recruitIds"].astype(str).str.split(",")).explode("id")
            a = pd.concat([a, ids[["player_id", "id"]].merge(rec, on="id")[["player_id", "cls", "rating"]]], ignore_index=True)
        a = a[a["rating"].notna()].sort_values(["player_id", "cls"], kind="stable").drop_duplicates("player_id")
        return a.set_index("player_id")["rating"].astype(float)
    return ctx.memo(("hs_rating", s), make)


# ---- tm: the team from its plays -------------------------------------------------------------------------------------
def _unit(p: pd.DataFrame, by: str) -> pd.DataFrame:
    """A unit's numbers from scrimmage plays grouped by `by` (the offense, or the defense for what it allowed)."""
    pa, ru = p[p["is_pass"]], p[~p["is_pass"]]
    g, gp, gr = p.groupby(by), pa.groupby(by), ru.groupby(by)
    o = pd.DataFrame({
        "plays": g.size().astype(float), "games": g["game_id"].nunique().astype(float), "pass_rate": g["is_pass"].mean(),
        "epa": g["epa"].mean(), "success": g["success"].mean(), "td_rate": g["td"].mean(),
        "pass_epa": gp["epa"].mean(), "pass_success": gp["success"].mean(), "pass_yards": gp["yards"].mean(),
        "sack_rate": gp["sack"].mean(), "int_rate": gp["intercept"].mean(), "comp_rate": gp["complete"].mean(), "pass20": gp["pass20"].mean(),
        "run_epa": gr["epa"].mean(), "run_success": gr["success"].mean(), "run_yards": gr["yards"].mean(),
        "run_stuffed": gr["stuffed"].mean(), "run10": gr["run10"].mean(), "run20": gr["run20"].mean(),
        "third_conv": p[p["down"] == 3].groupby(by)["first_down"].mean(),
        "early_epa": p[p["down"] <= 2].groupby(by)["epa"].mean(),
        "early_pass_rate": p[p["down"] <= 2].groupby(by)["is_pass"].mean(),
        "long_conv": p[(p["down"] >= 3) & (p["distance"] >= 7)].groupby(by)["first_down"].mean(),
        "short_conv": p[(p["down"] >= 3) & (p["distance"] <= 2)].groupby(by)["first_down"].mean(),
        "red_zone_td": p[p["to_goal"] <= 20].groupby(by)["td"].mean(),
        "red_zone_success": p[p["to_goal"] <= 20].groupby(by)["success"].mean(),
    })
    o["plays_pg"] = o["plays"] / o["games"]
    return o


def _shares(ev: pd.DataFrame, opp: str) -> pd.DataFrame:
    """How one kind of opportunity was spread among a team's players."""
    n = ev[ev["opp"] == opp].groupby(["offense", "player_id"]).size().rename("n").reset_index()
    n["share"] = n["n"] / n.groupby("offense")["n"].transform("sum")
    g = n.groupby("offense")
    return pd.DataFrame({"top_share": g["share"].max(), "players": g.size().astype(float),
                         "in_rotation": (n["share"] >= SHARE_FLOOR).groupby(n["offense"]).sum().astype(float),
                         "hhi": (n["share"] ** 2).groupby(n["offense"]).sum()})


def _rooms(ctx: Ctx, s: int, ev: pd.DataFrame) -> pd.DataFrame:
    """The first quarterback's profile, and the opportunity-weighted profile of the backs and of the targets."""
    prof = own.profile_long(ctx, s)
    if not len(prof) or not len(ev):
        return pd.DataFrame()
    wide = prof.pivot_table(index="player_id", columns="feature", values=["shrunk", "pct"], aggfunc="first")
    n = ev.groupby(["offense", "opp", "player_id"]).size().rename("n").reset_index()
    out = {}
    db = n[n["opp"] == "dropback"].sort_values(["offense", "n", "player_id"], ascending=[True, False, True], kind="stable")
    qb1 = db.drop_duplicates("offense").set_index("offense")["player_id"]
    for f in QB1:                                     # a percentile exists only for a qualified passer: kept for the two headline numbers
        for st in ("shrunk", "pct") if f in QB1_PCT else ("shrunk",):
            if (st, f) in wide.columns:
                out[f"qb1_{f}_{st}"] = qb1.map(wide[(st, f)])
    for opp, feats, name in (("carry", ("rb_epa", "rb_success"), "backs"), ("target", ("rec_epa", "rec_success", "rec_catch"), "targets")):
        d = n[n["opp"] == opp]
        for f in feats:
            if ("shrunk", f) in wide.columns:
                out[f"{name}_{f}"] = _wmean(d.assign(v=d["player_id"].map(wide[("shrunk", f)]).to_numpy()), "v", "n", "offense")
    return pd.DataFrame(out)


def _drives(ctx: Ctx, s: int) -> pd.DataFrame:
    d = ctx.load("extra_drives", s, ["gameId", "offense", "defense", "plays", "yards", "driveResult", "startYardsToGoal",
                                    "elapsed_minutes", "elapsed_seconds"])
    if not len(d):
        return pd.DataFrame()
    sec = (d["elapsed_minutes"].astype(float) * 60 + d["elapsed_seconds"].astype(float)).where(lambda x: x.between(1, 900))
    d = d.assign(sec=sec, plays=d["plays"].astype(float), scored=d["driveResult"].isin(DRIVE_SCORE).astype(float),
                 td=(d["driveResult"] == "TD").astype(float), gave=d["driveResult"].isin(DRIVE_TURNOVER).astype(float),
                 punt=(d["driveResult"] == "PUNT").astype(float), three_out=((d["plays"] <= 3) & (d["driveResult"] == "PUNT")).astype(float))
    parts = []
    for by, name in (("offense", "off"), ("defense", "def")):
        g = d.groupby(by)
        timed = d[d["sec"].notna() & (d["plays"] > 0)].groupby(by)
        o = pd.DataFrame({"drives_pg": g.size() / g["gameId"].nunique(), "plays_per_drive": g["plays"].mean(), "yards_per_drive": g["yards"].mean(),
                          "start_to_goal": g["startYardsToGoal"].mean(), "score_rate": g["scored"].mean(), "td_drive_rate": g["td"].mean(),
                          "turnover_drive_rate": g["gave"].mean(), "punt_rate": g["punt"].mean(), "three_out_rate": g["three_out"].mean(),
                          "sec_per_play": timed["sec"].sum() / timed["plays"].sum()})
        parts.append(o.add_prefix(f"{name}_drv_"))
    return pd.concat(parts, axis=1)


def _schedule(ctx: Ctx, s: int, p: pd.DataFrame) -> pd.DataFrame:
    """What each unit faced: the opposing unit's adjusted effect weighted by plays, the level of the opponents by game."""
    eff, lv, rt = effects(ctx, s), levels(ctx, s), ratings(ctx, s)
    out = {}
    for kind, rows in (("pass", p[p["is_pass"]]), ("run", p[~p["is_pass"]])):
        out[f"sos_def_{kind}"] = rows["defense"].map(eff[f"def_{kind}_epa"]).groupby(rows["offense"]).mean()
        out[f"sos_off_{kind}"] = rows["offense"].map(eff[f"off_{kind}_epa"]).groupby(rows["defense"]).mean()
    tg = ctx.team_games(s)
    opp_level, opp_tier = tg["opponent"].map(lv["level"]), tg["opponent"].map(lv["tier"])
    g = tg["team"]
    out["sched_games"] = tg.groupby("team").size().astype(float)
    out["sched_fbs"] = (opp_level == 3.0).astype(float).groupby(g).mean()
    out["sched_power"] = (opp_tier == 2.0).astype(float).groupby(g).mean()
    out["sched_lower"] = (opp_level < 3.0).astype(float).groupby(g).mean()
    out["sched_home"] = (tg["home"] == 1.0).astype(float).groupby(g).mean()
    if "srs" in rt.columns and rt["srs"].notna().any():
        out["sched_srs"] = tg["opponent"].map(rt["srs"]).groupby(g).mean()
    if "talent" in rt.columns and rt["talent"].notna().any():
        out["sched_talent"] = tg["opponent"].map(rt["talent"]).groupby(g).mean()
    return pd.DataFrame(out)


def _results(ctx: Ctx, s: int) -> pd.DataFrame:
    g = ctx.games(s)
    a = pd.DataFrame({"team": g["homeTeam"], "pf": g["homePoints"].astype(float), "pa": g["awayPoints"].astype(float)})
    b = pd.DataFrame({"team": g["awayTeam"], "pf": g["awayPoints"].astype(float), "pa": g["homePoints"].astype(float)})
    r = pd.concat([a, b], ignore_index=True).dropna(subset=["pf", "pa"])
    r["win"] = (r["pf"] > r["pa"]).astype(float)
    r["close"] = ((r["pf"] - r["pa"]).abs() <= 8).astype(float)
    k = r.groupby("team")
    return pd.DataFrame({"games": k.size().astype(float), "win_pct": k["win"].mean(), "pts_for_pg": k["pf"].mean(), "pts_against_pg": k["pa"].mean(),
                         "margin_pg": (r["pf"] - r["pa"]).groupby(r["team"]).mean(), "close_games": k["close"].mean()})


@block("tm", index="team")
def tm(ctx: Ctx, s: int) -> pd.DataFrame:
    """The offense and the defense from the plays, raw and opponent-adjusted; shares, rooms, style, drives, schedule."""
    from cfb.fit import systems as SY
    p = scrimmage(ctx, s)
    if not len(p):
        return pd.DataFrame()
    eff, ev = effects(ctx, s), player_events(ctx, s)
    parts = [_unit(p, "offense").add_prefix("off_"), _unit(p, "defense").add_prefix("def_")]
    adj = {}
    for side in ("off", "def"):
        for kind in ("all", "pass", "run"):
            for v in ("epa", "success"):
                adj[f"{side}_adj_{'' if kind == 'all' else kind + '_'}{v}"] = eff[f"{side}_{kind}_{v}"]
    parts.append(pd.DataFrame(adj))
    for opp in ("dropback", "carry", "target"):
        parts.append(_shares(ev, opp).add_prefix(f"{opp}_"))
    parts += [_rooms(ctx, s, ev), _drives(ctx, s), _schedule(ctx, s, p), _results(ctx, s), levels(ctx, s)]
    full, pos = ctx.memo(("plays_raw", s), lambda: ctx.load("plays", s, PLAY_COLS)), ctx.events(s)[1]
    parts.append(SY.style(full, ctx.events(s)[0], pos, min_plays=STYLE_MIN_PLAYS).add_prefix("style_"))
    out = pd.concat([x for x in parts if len(x.columns)], axis=1)
    out = out[out.index.isin(parts[0].index) | out.index.isin(parts[1].index)]           # teams with plays of their own
    return out.add_prefix("tm_").reindex(columns=sorted("tm_" + c for c in out.columns))


# ---- tsrc: the source's team tables ----------------------------------------------------------------------------------
NOT_A_NUMBER = ("season", "teamId", "id", "throughWeek", "resumeRanks_remainingStrengthOfSchedule")


def _by_team(d: pd.DataFrame, key: str = "team") -> pd.DataFrame:
    d = d[d[key].notna()].drop_duplicates(key).set_index(key)
    return d.select_dtypes("number").drop(columns=[c for c in NOT_A_NUMBER if c in d.columns], errors="ignore").astype(float)


@block("tsrc", index="team")
def tsrc(ctx: Ctx, s: int) -> pd.DataFrame:
    """The source's team tables: advanced statistics, predicted points, statistics per game, ratings, record, class."""
    parts = []
    for table, prefix in (("extra_team_advanced", "adv"), ("extra_team_ppa", "ppa"), ("extra_fpi", "fpi"), ("extra_core", "core"),
                          ("extra_returning", "ret"), ("extra_recruit_teams", "class"), ("extra_talent", "talent"), ("extra_srs", "srs")):
        d = ctx.load(table, s)
        if len(d):
            d = _by_team(d)
            if "talent" in d.columns:
                d = d.assign(talent=d["talent"].where(d["talent"] > 0))
            parts.append(d.rename(columns=lambda c, prefix=prefix: _col(prefix, c)))
    rec = ctx.load("extra_records", s)
    if len(rec):
        r = _by_team(rec)
        o = pd.DataFrame({"rec_games": r["total_games"], "rec_wins": r["total_wins"],
                          "rec_expected_wins": r["expectedWins"].where(r["expectedWins"] > 0),      # zero: the source has none
                          "rec_win_pct": r["total_wins"] / r["total_games"].where(r["total_games"] > 0),
                          "rec_conf_win_pct": r["conferenceGames_wins"] / r["conferenceGames_games"].where(r["conferenceGames_games"] > 0),
                          "rec_home_win_pct": r["homeGames_wins"] / r["homeGames_games"].where(r["homeGames_games"] > 0),
                          "rec_away_win_pct": r["awayGames_wins"] / r["awayGames_games"].where(r["awayGames_games"] > 0),
                          "rec_postseason_games": r["postseason_games"]})
        o["rec_wins_over_expected"] = o["rec_wins"] - o["rec_expected_wins"]
        parts.append(o)
    co = ctx.load("extra_coach_seasons", s)
    if len(co):                                     # the team's season as the coach table rates it (the coach with most games)
        c = co.sort_values("games", ascending=False, kind="stable").drop_duplicates("team").set_index("team")
        keep = {"spOverall": "sp_overall", "spOffense": "sp_offense", "spDefense": "sp_defense", "teamMetrics_spSpecialTeams": "sp_special",
                "teamMetrics_strengthOfSchedule": "sp_sos", "teamMetrics_secondOrderWins": "sp_second_order_wins",
                "preseasonRank": "rank_pre", "postseasonRank": "rank_post", "pollResume_weeksRanked": "weeks_ranked",
                "pollResume_weeksTopTen": "weeks_top10", "cfp_appeared": "cfp"}
        parts.append(c[[k for k in keep if k in c.columns]].rename(columns=keep).apply(lambda x: pd.to_numeric(x, errors="coerce")).astype(float))
    st = ctx.load("extra_team_stats", s, ["team", "statName", "statValue"])
    if len(st):
        w = st.drop_duplicates(["team", "statName"]).pivot(index="team", columns="statName", values="statValue").astype(float)
        if "games" in w.columns:
            games = w["games"].where(w["games"] > 0)
            pg = w.drop(columns="games").div(games, axis=0)
            parts.append(pd.concat([pg.rename(columns=lambda c: _col("stat", c, "pg")), games.rename("stat_games")], axis=1))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.add_prefix("tsrc_").reindex(columns=sorted("tsrc_" + c for c in out.columns))


# ---- tline: the line -------------------------------------------------------------------------------------------------
def line_games(ctx: Ctx, s: int) -> pd.DataFrame:
    """One row per team and game: the source's line and rushing numbers for the offense, the havoc it allowed, and each
    with the opposing front's season effect taken out (`<name>_adj`). Also `<name>_off` and `<name>_def`: the team's
    season effects, the same on every row of the team."""
    def make():
        ga = ctx.load("extra_game_advanced", s)
        hv = ctx.load("extra_game_havoc", s)
        if not len(ga):
            return pd.DataFrame(columns=["team", "game_id", "opponent"])
        g = pd.DataFrame({"team": ga["team"].to_numpy(), "game_id": ga["gameId"].astype("int64").to_numpy(), "opponent": ga["opponent"].to_numpy()})
        for name, c in ADV.items():
            g[name] = ga[f"offense_{c}"].astype(float).to_numpy()
        if len(hv):
            h = pd.DataFrame({"team": hv["team"].to_numpy(), "game_id": hv["gameId"].astype("int64").to_numpy()})
            for name, c in HAVOC.items():
                h[name] = hv[f"offense_{c}"].astype(float).to_numpy()
            g = g.merge(h.drop_duplicates(["team", "game_id"]), on=["team", "game_id"], how="left")
        g = g.drop_duplicates(["team", "game_id"]).reset_index(drop=True)
        for name in [c for c in (*ADV, *HAVOC) if c in g.columns]:
            off, de = two_way(g["team"], g["opponent"], g[name], ridge=GAME_RIDGE)
            g[name + "_adj"] = g[name] - g["opponent"].map(de)
            g[name + "_off"], g[name + "_def"] = g["team"].map(off), g["team"].map(de)
        return g
    return ctx.memo(("line_games", s), make)


def _box_pressure(ctx: Ctx, s: int) -> pd.DataFrame:
    """Sacks, tackles for loss and hurries a team's offense allowed, from its opponents' box-score lines."""
    b = ctx.load("extra_box_teams", s, ["gameId", "team", "category", "stat", "value"])
    if not len(b):
        return pd.DataFrame()
    num = b[b["category"].isin(["sacks", "tacklesForLoss", "qbHurries", "rushingAttempts"])]
    w = num.drop_duplicates(["gameId", "team", "category"]).pivot(index=["gameId", "team"], columns="category", values="value").astype(float)
    ca = b[b["category"] == "completionAttempts"].drop_duplicates(["gameId", "team"]).set_index(["gameId", "team"])
    w["att"] = ca["stat"].astype(str).str.extract(r"^\d+-(\d+)$")[0].astype(float)
    w = w.reset_index()
    for c in ("sacks", "tacklesForLoss", "qbHurries", "rushingAttempts", "att"):
        if c not in w.columns:
            w[c] = np.nan
    x = w.merge(w[["gameId", "team", "sacks", "tacklesForLoss", "qbHurries"]].rename(
        columns={"team": "opp", "sacks": "sk", "tacklesForLoss": "tfl", "qbHurries": "hur"}), on="gameId")
    x = x[x["team"] != x["opp"]]
    x = x[x["sk"].notna() & x["att"].notna()]
    g = x.groupby("team")
    drop = g["att"].sum() + g["sk"].sum()
    return pd.DataFrame({"sack_allowed_rate": g["sk"].sum() / drop.where(drop > 0), "hurry_allowed_rate": g["hur"].sum(min_count=1) / drop.where(drop > 0),
                         "tfl_allowed_rate": g["tfl"].sum(min_count=1) / (drop + g["rushingAttempts"].sum()).where(drop > 0),
                         "pressure_games": g.size().astype(float)})


def _linemen(ctx: Ctx, s: int) -> pd.DataFrame:
    r = ctx.roster(s)
    if not len(r):
        return pd.DataFrame()
    ol = r[r["position"].map(POS_GROUP) == "OL"]
    if not len(ol):
        return pd.DataFrame()
    prev = ctx.roster(s - 1) if s - 1 >= first_season() else pd.DataFrame()
    before = set(zip(prev["id"], prev["team"], strict=True)) if len(prev) else set()
    ol = ol.assign(exp=ol["id"].map(roster_seasons(ctx, s)), rating=ol["id"].map(hs_rating(ctx, s)),
                   back=[float((i, t) in before) for i, t in zip(ol["id"], ol["team"], strict=True)])
    g = ol.groupby("team")
    o = pd.DataFrame({"ol_n": g.size().astype(float), "ol_weight": g["weight"].mean(), "ol_height": g["height"].mean(),
                      "ol_exp": g["exp"].mean(), "ol_veterans": (ol["exp"] >= 3).astype(float).groupby(ol["team"]).sum(),
                      "ol_rating": g["rating"].mean(), "ol_rating_top5": g["rating"].agg(lambda x: x.nlargest(5).mean()),
                      "ol_rated": g["rating"].agg(lambda x: float(x.notna().mean()))})
    if before:
        o["ol_back"] = g["back"].mean()
    return o


@block("tline", index="team")
def tline(ctx: Ctx, s: int) -> pd.DataFrame:
    """The line: the source's line numbers by game, raw and adjusted for the fronts faced; pressure allowed; the linemen."""
    lg = line_games(ctx, s)
    parts = []
    if len(lg):
        names = [c for c in (*ADV, *HAVOC) if c in lg.columns]
        g = lg.groupby("team")
        parts.append(pd.concat([g[names].mean(), g[[n + "_off" for n in names]].first().rename(columns=lambda c: c[:-4] + "_adj"),
                                g[[n + "_def" for n in names]].first().rename(columns=lambda c: "front_" + c[:-4] + "_adj"),
                                g.size().astype(float).rename("line_games")], axis=1))
    parts += [_box_pressure(ctx, s), _linemen(ctx, s)]
    parts = [x for x in parts if len(x.columns)]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    return out.add_prefix("tline_").reindex(columns=sorted("tline_" + c for c in out.columns))


# ---- tcoach: the head coach ------------------------------------------------------------------------------------------
def _coach_id(x: pd.Series) -> pd.Series:
    """One spelling of a coach id (a whole number in one table, text in the other)."""
    return pd.to_numeric(x, errors="coerce").astype("Int64").astype(str)


def coach_rows(ctx: Ctx, as_of, upto: int, games: bool) -> pd.DataFrame:
    """Head-coach rows for seasons through `upto`, as public on a date. `games` (how many he coached that season) is an
    outcome of its season: it is read only for seasons that had finished by the date."""
    cols = ["season", "coach_id", "school", "hire_date"] + (["games"] if games else [])
    c = ctx.load_at("coaches", as_of, cols)
    if not len(c):
        return pd.DataFrame(columns=cols)
    c = c[c["season"] <= upto]
    return c.assign(coach_id=_coach_id(c["coach_id"]), hired=pd.to_datetime(c["hire_date"], utc=True, errors="coerce").dt.tz_localize(None))


def coach_records(ctx: Ctx, before: int, as_of) -> pd.DataFrame:
    """coach_id -> seasons as a head coach before a season, schools, games and wins (from the first season held)."""
    rows = []
    for y in range(first_season(), before):
        d = ctx.load_at(f"extra_coach_seasons_{y}", as_of, ["coach_id", "team", "games", "wins"])
        if len(d):
            rows.append(d.assign(coach_id=_coach_id(d["coach_id"]), season=y))
    if not rows:
        return pd.DataFrame(columns=["hc_seasons", "hc_schools", "hc_games", "hc_win_pct"])
    d = pd.concat(rows, ignore_index=True)
    g = d.groupby("coach_id")
    games = g["games"].sum().astype(float)
    return pd.DataFrame({"hc_seasons": g["season"].nunique().astype(float), "hc_schools": g["team"].nunique().astype(float),
                         "hc_games": games, "hc_win_pct": g["wins"].sum().astype(float) / games.where(games > 0)})


@block("tcoach", index="team")
def tcoach(ctx: Ctx, s: int) -> pd.DataFrame:
    """The head coach that season: seasons at the program, a first season, a change during it, his record before."""
    when = block_date(s)
    c = coach_rows(ctx, when, s, games=True)
    c = c[c["season"] == s]
    if not len(c):
        return pd.DataFrame()
    c = c.assign(games=c["games"].astype(float).fillna(0.0)).sort_values(["school", "games", "coach_id"], ascending=[True, False, True], kind="stable")
    main = c.drop_duplicates("school").set_index("school")
    g = c.groupby("school")
    rec = coach_records(ctx, s, when)
    # His first season at the school: the first season he has a row for, or the one his hire date points to when the
    # rows start with the table (a coach hired from September on is hired for the next season unless he coached that one).
    allrows = coach_rows(ctx, when, s, games=False)
    first_row = allrows.groupby(["school", "coach_id"])["season"].min()
    by_hire = main["hired"].dt.year + (main["hired"].dt.month >= 9).astype(float)
    seen = pd.Series(first_row.reindex(pd.MultiIndex.from_arrays([main.index, main["coach_id"]])).to_numpy(float), index=main.index)
    tenure = (float(s) - np.fmin(seen, by_hire.where(by_hire.notna(), seen))).clip(lower=0.0)
    o = pd.DataFrame({"coaches": g.size().astype(float), "changed_in_season": (g.size() > 1).astype(float),
                      "main_games_share": main["games"] / g["games"].sum().where(g["games"].sum() > 0),
                      "tenure": tenure, "first_year": (tenure == 0).astype(float).where(tenure.notna())})
    for k in rec.columns:
        o[k] = main["coach_id"].map(rec[k])
    o["hc_no_record_before"] = o["hc_seasons"].isna().astype(float)            # the record starts in the first season held
    return o.add_prefix("tcoach_").reindex(columns=sorted("tcoach_" + c for c in o.columns))


# ---- tcoord: the offensive coordinator --------------------------------------------------------------------------------
def _people(v) -> frozenset:
    return frozenset(n.strip().lower() for n in str(v).split(";") if n.strip()) if isinstance(v, str) else frozenset()


# ---- tuse: how the program uses each position ------------------------------------------------------------------------
# Which position groups a kind of opportunity can sensibly go to. A share for a pair outside this map (a quarterback's
# targets) is noise from trick plays, and is left out.
USE = {"dropback": ("QB",), "carry": ("QB", "RB", "WR"), "target": ("RB", "WR", "TE")}


@block("tuse", index="team")
def tuse(ctx: Ctx, s: int) -> pd.DataFrame:
    """How the program spreads each kind of opportunity over position groups, and over the players inside a group."""
    if not ctx.loader.has(f"plays_{s}"):             # a season before the plays begin: nothing to say, like the other team blocks
        return pd.DataFrame()
    ev = player_events(ctx, s)
    parts = []
    for opp, groups in USE.items() if len(ev) else ():
        d = ev[ev["opp"] == opp]
        if not len(d):
            continue
        n = d.groupby(["offense", "pg", "player_id"]).size().rename("n").reset_index()
        team = n.groupby("offense")["n"].sum()
        for pg in groups:
            g = n[n["pg"] == pg]
            tot = g.groupby("offense")["n"].sum()
            within = g["n"].astype(float) / g["offense"].map(tot).astype(float)      # (an empty group maps to text)
            o = pd.DataFrame({"share": tot / team.reindex(tot.index),
                              "top": within.groupby(g["offense"]).max(),
                              "hhi": (within ** 2).groupby(g["offense"]).sum(),
                              "players": (within >= ROTATION[opp]).astype(float).groupby(g["offense"]).sum()})
            # A program whose plays of this kind went to no one in the group used it for none of them.
            o = o.reindex(team.index)
            o["share"] = o["share"].fillna(0.0)
            o["players"] = o["players"].fillna(0.0)
            parts.append(o.add_prefix(f"tuse_{opp}_{pg.lower()}_"))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    return out.reindex(columns=sorted(out.columns)).rename_axis("team")


@block("tcoord", index="team")
def tcoord(ctx: Ctx, s: int) -> pd.DataFrame:
    """The offensive coordinator that season: seasons at the program, a new one, where he coordinated before."""
    c = ctx.load_at("coordinators", block_date(s), ["season", "school", "oc_all"])
    if not len(c):
        return pd.DataFrame()
    c = c[c["season"] <= s]
    who = {(int(y), sch): _people(v) for y, sch, v in zip(c["season"], c["school"], c["oc_all"], strict=True)}
    first = int(c["season"].min())
    rows = {}
    for sch in sorted(c.loc[c["season"] == s, "school"]):
        now = who.get((s, sch), frozenset())
        if not now:
            rows[sch] = {"known": 0.0}
            continue
        run, y = 0, s - 1                                   # seasons in a row, before this one, with one of them in the job here
        while who.get((y, sch), frozenset()) & now:
            run, y = run + 1, y - 1
        before = who.get((s - 1, sch))
        past = [(y2, sch2) for (y2, sch2), names in who.items() if y2 < s and names & now]
        rows[sch] = {"known": 1.0, "n": float(len(now)), "tenure": float(run),
                     "new": float(run == 0) if before else np.nan,           # no page for the season before: cannot be told
                     "seasons_before": float(len({y2 for y2, _ in past})), "schools_before": float(len({sch2 for _, sch2 in past if sch2 != sch})),
                     "history_from": float(s - first)}
    o = pd.DataFrame.from_dict(rows, orient="index")
    return o.add_prefix("tcoord_").reindex(columns=sorted("tcoord_" + k for k in o.columns))


# ---- cqb: the passers behind a receiver, the receivers in front of a passer -----------------------------------------
def _sums(d: pd.DataFrame, by: list[str], values: tuple[str, ...]) -> pd.DataFrame:
    """Sum and count of each value (missing values not counted) by `by`, and the row count `n`."""
    agg = {"n": (values[0], "size")}
    for v in values:
        agg[f"{v}_s"], agg[f"{v}_n"] = (v, "sum"), (v, "count")
    return d.groupby(by).agg(**agg).reset_index()


def _without(tot: pd.DataFrame, part: pd.DataFrame, values: tuple[str, ...]) -> pd.DataFrame:
    """Means of the totals with a part taken out (`<value>_loo`), and what is left (`n_loo`)."""
    out = pd.DataFrame({"n_loo": (tot["n"] - part["n"]).astype(float)})
    for v in values:
        left = tot[f"{v}_n"] - part[f"{v}_n"]
        out[f"{v}_loo"] = (tot[f"{v}_s"] - part[f"{v}_s"]) / left.where(left > 0)
    return out


@block("cqb")
def cqb(ctx: Ctx, s: int) -> pd.DataFrame:
    """A receiver's passers on their other throws; a passer's receivers on their other targets."""
    ev = player_events(ctx, s)
    vals = ("epa", "success", "complete")
    db = ev[ev["opp"] == "dropback"]
    db = db.assign(complete=db["complete"].where(db["attempt"] == 1.0))[["play_id", "player_id", *vals]].rename(columns={"player_id": "passer"})
    tg = ev[ev["opp"] == "target"][["play_id", "player_id", "pg", *vals]].rename(columns={"player_id": "receiver"})
    pair = tg.merge(db[["play_id", "passer"]], on="play_id")
    if not len(pair):
        return pd.DataFrame()
    pp = _sums(pair, ["receiver", "passer"], vals)
    P = _sums(db, ["passer"], vals).set_index("passer")                 # every dropback, sacks and throwaways included
    R = _sums(tg, ["receiver"], vals).set_index("receiver")
    prof = own.profile_long(ctx, s)
    shrunk = prof.pivot_table(index="player_id", columns="feature", values="shrunk", aggfunc="first") if len(prof) else pd.DataFrame()
    # The receiver's side.
    a = pd.concat([pp[["receiver", "passer", "n"]], _without(P.reindex(pp["passer"]).reset_index(drop=True), pp, vals).add_prefix("p_")], axis=1)
    if "qb_epa" in shrunk.columns:
        a["p_shrunk"] = a["passer"].map(shrunk["qb_epa"]).to_numpy()
    g = a.groupby("receiver")
    rec = pd.DataFrame({"cqb_passers": g.size().astype(float), "cqb_top_passer_share": g["n"].max() / g["n"].sum(),
                        "cqb_passer_epa_loo": _wmean(a, "p_epa_loo", "n", "receiver"), "cqb_passer_success_loo": _wmean(a, "p_success_loo", "n", "receiver"),
                        "cqb_passer_comp_loo": _wmean(a, "p_complete_loo", "n", "receiver"), "cqb_passer_n_loo": _wmean(a, "p_n_loo", "n", "receiver")})
    if "p_shrunk" in a.columns:
        rec["cqb_passer_shrunk_epa"] = _wmean(a, "p_shrunk", "n", "receiver")
    # The passer's side.
    b = pd.concat([pp[["receiver", "passer", "n"]], _without(R.reindex(pp["receiver"]).reset_index(drop=True), pp, vals).add_prefix("r_")], axis=1)
    b["share"] = b["n"] / b.groupby("passer")["n"].transform("sum")
    for f in ("rec_epa", "rb_rec_epa"):
        if f in shrunk.columns:
            v = b["receiver"].map(shrunk[f]).to_numpy()
            b["r_shrunk"] = v if "r_shrunk" not in b.columns else b["r_shrunk"].where(b["r_shrunk"].notna(), v)
    g = b.groupby("passer")
    qb = pd.DataFrame({"cqb_receivers": g.size().astype(float), "cqb_receivers_in_rotation": (b["share"] >= SHARE_FLOOR).groupby(b["passer"]).sum().astype(float),
                       "cqb_top_receiver_share": g["share"].max(), "cqb_receiver_hhi": (b["share"] ** 2).groupby(b["passer"]).sum(),
                       "cqb_receiver_epa_loo": _wmean(b, "r_epa_loo", "n", "passer"), "cqb_receiver_success_loo": _wmean(b, "r_success_loo", "n", "passer"),
                       "cqb_receiver_catch_loo": _wmean(b, "r_complete_loo", "n", "passer"), "cqb_receiver_n_loo": _wmean(b, "r_n_loo", "n", "passer")})
    if "r_shrunk" in b.columns:
        qb["cqb_receiver_shrunk_epa"] = _wmean(b, "r_shrunk", "n", "passer")
    to = pair.groupby(["passer", "pg"]).size().unstack(fill_value=0)
    to = to.div(to.sum(axis=1), axis=0)
    for k in ("WR", "TE", "RB"):
        qb[f"cqb_to_{k.lower()}"] = to[k] if k in to.columns else 0.0
    out = rec.join(qb, how="outer")
    return out.reindex(columns=sorted(out.columns))


# ---- cline: the line a back ran behind, the pressure a passer saw ----------------------------------------------------
@block("cline")
def cline(ctx: Ctx, s: int) -> pd.DataFrame:
    """The line in the games he played, weighted by his carries or dropbacks; the other backs behind the same line."""
    ev = player_events(ctx, s)
    if not len(ev):
        return pd.DataFrame()
    parts = []
    # The other running backs on his team (quarterback runs and receivers' carries left out of the comparison).
    ca = ev[(ev["opp"] == "carry") & (ev["pg"] == "RB")]
    vals = ("epa", "success", "yards", "stuffed", "run10")
    if len(ca):
        mine = _sums(ca, ["player_id", "offense"], vals)
        team = _sums(ca, ["offense"], vals).set_index("offense")
        loo = _without(team.reindex(mine["offense"]).reset_index(drop=True), mine, vals)
        o = pd.DataFrame({"cline_backs_n": loo["n_loo"].to_numpy()}, index=mine["player_id"])
        for v in vals:
            o[f"cline_backs_{v}"] = loo[f"{v}_loo"].to_numpy()
            o[f"cline_{v}_vs_backs"] = (mine[f"{v}_s"] / mine[f"{v}_n"].where(mine[f"{v}_n"] > 0)).to_numpy() - loo[f"{v}_loo"].to_numpy()
        parts.append(o)
    # The team's other passers: sacks taken behind the same line.
    db = ev[ev["opp"] == "dropback"]
    if len(db):
        mine = _sums(db, ["player_id", "offense"], ("sack",))
        team = _sums(db, ["offense"], ("sack",)).set_index("offense")
        loo = _without(team.reindex(mine["offense"]).reset_index(drop=True), mine, ("sack",))
        parts.append(pd.DataFrame({"cline_passers_n": loo["n_loo"].to_numpy(), "cline_passers_sack_rate": loo["sack_loo"].to_numpy(),
                                   "cline_sack_rate_vs_passers": (mine["sack_s"] / mine["sack_n"]).to_numpy() - loo["sack_loo"].to_numpy()},
                                  index=mine["player_id"]))
    # The line by game, weighted by what he did in each game.
    lg = line_games(ctx, s)
    if len(lg):
        for opp, names in (("carry", [n for n in ADV if n not in ("pass_ppa", "passing_downs_success")]),
                           ("dropback", [n for n in (*HAVOC, "pass_ppa", "passing_downs_success") if n in lg.columns])):
            n = ev[ev["opp"] == opp].groupby(["player_id", "offense", "game_id"]).size().rename("w").reset_index()
            x = n.merge(lg, left_on=["offense", "game_id"], right_on=["team", "game_id"])
            if not len(x):
                continue
            o = {f"cline_{opp}_games_rated": x.groupby("player_id").size().astype(float)}
            for name in names:
                o[f"cline_{opp}_{name}"] = _wmean(x, name, "w", "player_id")
                o[f"cline_{opp}_{name}_adj"] = _wmean(x, name + "_adj", "w", "player_id")
            parts.append(pd.DataFrame(o))
    parts = [x for x in parts if len(x.columns)]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    return out.reindex(columns=sorted(out.columns))


# ---- cmates: competition for the ball and the room -------------------------------------------------------------------
def _ladder(n: pd.DataFrame, by: list[str], prefix: str, floor: float) -> pd.DataFrame:
    """Where each player stands among the players who share `by`: rank (1 is first), his share, the player ahead of
    him and behind him. `n` holds player_id, n and the `by` columns."""
    n = n.sort_values([*by, "n", "player_id"], ascending=[*[True] * len(by), False, True], kind="stable")
    g = n.groupby(by, sort=False)
    total, top = g["n"].transform("sum"), g["n"].transform("max")
    share = n["n"] / total
    o = pd.DataFrame({"rank": g.cumcount() + 1.0, "players": g["n"].transform("size").astype(float), "share": share,
                      "share_of_first": n["n"] / top, "ahead_share": share.groupby([n[c] for c in by], sort=False).shift(1),
                      "behind_share": share.groupby([n[c] for c in by], sort=False).shift(-1),
                      "hhi": (share ** 2).groupby([n[c] for c in by], sort=False).transform("sum")})
    o["gap_to_first"] = top / total - share
    o["in_rotation"] = (share >= floor).astype(float).groupby([n[c] for c in by], sort=False).transform("sum")
    o.index = n["player_id"].to_numpy()
    return o.add_prefix(prefix)


def _room(ctx: Ctx, s: int) -> pd.DataFrame:
    """The players listed at his position group on his team's roster: how many, how many have been in college longer,
    and his recruiting rating against theirs."""
    r = ctx.roster(s)
    if not len(r):
        return pd.DataFrame()
    r = pd.DataFrame({"player_id": r["id"].to_numpy(), "team": r["team"].to_numpy(), "pg": r["position"].map(POS_GROUP).fillna("other").to_numpy()})
    r["exp"] = r["player_id"].map(roster_seasons(ctx, s)).to_numpy()
    r["rating"] = r["player_id"].map(hs_rating(ctx, s)).to_numpy()
    g = r.groupby(["team", "pg"])
    o = pd.DataFrame({"cmates_room_n": g["player_id"].transform("size").astype(float),
                      "cmates_room_exp_rank": g["exp"].rank(ascending=False, method="min"),
                      "cmates_room_exp_mean": g["exp"].transform("mean"),
                      "cmates_room_rating_rank": g["rating"].rank(ascending=False, method="min"),
                      "cmates_room_rating_mean": g["rating"].transform("mean"), "cmates_room_rating_max": g["rating"].transform("max"),
                      "cmates_room_rated": g["rating"].transform(lambda x: float(x.notna().mean()))})
    o["cmates_room_older"] = o["cmates_room_exp_rank"] - 1.0
    o["cmates_room_rating_vs_mean"] = r["rating"] - o["cmates_room_rating_mean"]
    o["cmates_room_rating_vs_max"] = r["rating"] - o["cmates_room_rating_max"]
    o.index = r["player_id"].to_numpy()
    return o


@block("cmates")
def cmates(ctx: Ctx, s: int) -> pd.DataFrame:
    """His place among teammates for each kind of opportunity, their efficiency without him, and the room."""
    ev = player_events(ctx, s)
    parts = []
    vals = ("epa", "success", "yards")
    for opp in ("dropback", "carry", "target") if len(ev) else ():
        d = ev[ev["opp"] == opp]
        if not len(d):
            continue
        mine = _sums(d, ["player_id", "offense", "pg"], vals)
        team = _sums(d, ["offense"], vals).set_index("offense")
        loo = _without(team.reindex(mine["offense"]).reset_index(drop=True), mine, vals)
        o = pd.DataFrame({"mates_n": loo["n_loo"].to_numpy()}, index=mine["player_id"])
        for v in vals:
            o[f"mates_{v}"] = loo[f"{v}_loo"].to_numpy()
            o[f"{v}_vs_mates"] = (mine[f"{v}_s"] / mine[f"{v}_n"].where(mine[f"{v}_n"] > 0)).to_numpy() - loo[f"{v}_loo"].to_numpy()
        lad = _ladder(mine[["player_id", "offense", "n"]], ["offense"], "", ROTATION[opp])
        pos = _ladder(mine[["player_id", "offense", "pg", "n"]], ["offense", "pg"], "pos_", ROTATION[opp])
        parts.append(pd.concat([o, lad, pos.reindex(o.index)], axis=1).add_prefix(f"cmates_{opp}_"))
    room = _room(ctx, s)
    if len(room.columns):
        parts.append(room[~room.index.duplicated()])
    parts = [x for x in parts if len(x.columns)]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    return out.reindex(columns=sorted(out.columns))


# ---- csched: the defenses he faced -----------------------------------------------------------------------------------
@block("csched")
def csched(ctx: Ctx, s: int) -> pd.DataFrame:
    """The defenses he faced, weighted by his own opportunities, and against what his team's plays of that kind faced."""
    ev = player_events(ctx, s)
    if not len(ev):
        return pd.DataFrame()
    eff, lv, rt, p = effects(ctx, s), levels(ctx, s), ratings(ctx, s), scrimmage(ctx, s)
    parts = []
    for opp, kind in OPP_KIND.items():
        d = ev[ev["opp"] == opp]
        if not len(d):
            continue
        rows = p[p["is_pass"]] if kind == "pass" else p[~p["is_pass"]]
        team = rows["defense"].map(eff[f"def_{kind}_epa"]).groupby(rows["offense"]).mean()
        g = d["player_id"]
        faced = d["defense"].map(eff[f"def_{kind}_epa"])
        main = d.groupby("player_id")["offense"].first()
        o = pd.DataFrame({"def": faced.groupby(g).mean(), "def_success": d["defense"].map(eff[f"def_{kind}_success"]).groupby(g).mean(),
                          "fbs": (d["defense"].map(lv["level"]) == 3.0).astype(float).groupby(g).mean(),
                          "power": (d["defense"].map(lv["tier"]) == 2.0).astype(float).groupby(g).mean(),
                          "opponents": d.groupby("player_id")["defense"].nunique().astype(float)})
        o["def_vs_team"] = o["def"] - main.map(team)
        for c in ("srs", "talent"):
            if c in rt.columns and rt[c].notna().any():
                o[c] = d["defense"].map(rt[c]).groupby(g).mean()
        parts.append(o.add_prefix(f"csched_{opp}_"))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1)
    return out.reindex(columns=sorted(out.columns))


# ---- the group -------------------------------------------------------------------------------------------------------
TEAM_BLOCKS = ("tm", "tsrc", "tline", "tcoach", "tcoord", "tuse")
PLAYER_BLOCKS = ("cqb", "cline", "cmates", "csched")


def team_frame(ctx: Ctx, s: int) -> pd.DataFrame:
    """Every team block of a season side by side, by team (the destination group reads the same rows)."""
    parts = [b for b in (season_block(ctx, name, s) for name in TEAM_BLOCKS) if len(b.columns)]
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


@group("ctx")
def context(ctx: Ctx, t: int) -> pd.DataFrame:
    """The context he produced in for the three seasons before t: his team, line, coach, quarterback and competition."""
    parts, teams = [], {}
    for k in LAGS:
        s = t - k
        if s < first_season():
            continue
        team = team_in(ctx, s)
        teams[k] = team
        tf = team_frame(ctx, s)
        if len(tf.columns) and len(team):
            x = tf.reindex(team.to_numpy())
            x.index = team.index
            parts.append(x.add_suffix(f"_l{k}"))
    parts += [p for p in (lagged(ctx, b, t) for b in PLAYER_BLOCKS) if len(p.columns)]
    if not parts:
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    x = pd.concat(parts, axis=1)
    extra = {}
    for base in TRENDS:
        if f"{base}_l1" in x.columns and f"{base}_l2" in x.columns:
            extra[f"{base}_trend"] = x[f"{base}_l1"] - x[f"{base}_l2"]
    for k in (2, 3):                                 # a change of context between seasons may be a change of team
        if 1 in teams and k in teams:
            both = teams[1].index.intersection(teams[k].index)
            extra[f"same_team_{k}_back"] = (teams[1].reindex(both) == teams[k].reindex(both)).astype(float)
    x = pd.concat([x, pd.DataFrame(extra)], axis=1)
    x.index.name = "player_id"
    return x.astype("float64").add_prefix("ctx_")
