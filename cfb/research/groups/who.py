"""Feature group "who" (CFBM-1b): who the player is on the decision date, apart from what he produced.

  size         height, weight and build from his latest roster, against players listed at his position that season.
               The source keeps one height and weight a player (no one's changes between rosters), so this is his size
               as the source has it now, on every date; weight gained since signing uses the recruiting row instead
  career path  seasons on a roster, seasons at his current team, teams, levels he has played at, moves up and down
  eligibility  seasons of competition used and left, by the rules of each season: a season counts from the fifth game
               (from 2018; any game before), the 2020 season counted for nobody; and the five-year clock
  recruiting   rating, stars, national rank, rank at his position and in his state, class year, size at signing,
               junior college, whether he signed with the program he first appears at
  portal       entries in earlier windows; for this window, whether he has filed by the decision date, when, and the
               source's stars and rating for the entry
  draft        whether he was drafted after last season (public from May 1; missing for an earlier decision date)

Three things are left out on purpose. The portal's destination: the source overwrites it later, and it belongs to the
destination group with that caveat. The portal's eligibility field: its "Withdrawn" value records what happened after
the entry. Announced transfers: the table exists for one window only, so nothing could be trained on it.

Eligibility here is an estimate with a known direction of error. A game counts when the player has a box-score line
in it, and a player who took the field without recording a statistic has none (there is no participation data), so
seasons used are undercounted for backups and special-teams players. Waivers and medical redshirts are not public.

Eligibility is the first thing Phase 0 asked for: the projection's worst season was the one in which a class ran out
of eligibility that its stay rate, knowing only experience, expected back.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.research.store import POS_GROUP, Ctx, first_season, group, history

LEVEL = {"iii": 0.0, "ii/iii": 0.0, "ii": 1.0, "fcs": 2.0, "fbs": 3.0}
REDSHIRT_RULE_FROM = 2018          # from this season a player may appear in four games and keep the season
FREE_SEASON = 2020                 # counted against nobody's eligibility
MIN_COVERAGE = 0.8                 # box scores for at least this share of the team's schedule, to count his games
WINDOW_OPENS = (12, 1)             # portal timing is measured from December 1 before the season


def _rosters(ctx: Ctx, t: int) -> pd.DataFrame:
    """Every roster row before season t: player, season, team, position, size."""
    parts = []
    for s in range(first_season(), t):
        r = ctx.roster(s)
        if len(r):
            parts.append(r[["id", "team", "position", "height", "weight", "recruitIds"]].assign(season=s))
    r = pd.concat(parts, ignore_index=True).rename(columns={"id": "player_id"})
    return r.sort_values(["player_id", "season"], kind="stable").reset_index(drop=True)


def _levels(ctx: Ctx, t: int) -> pd.DataFrame:
    """(season, team) -> level (0 lower divisions, 2 FCS, 3 FBS) and tier within FBS (1 Group of Five, 2 Power)."""
    from cfb.fit import labels as LB
    rows = []
    for s in range(first_season(), t):
        a = ctx.load("extra_all_teams", s, ["school", "classification"])
        teams = ctx.load("teams", s, ["school", "conference"])
        conf = dict(zip(teams["school"], teams["conference"], strict=True))
        lvl = dict(zip(a["school"], a["classification"].map(LEVEL), strict=True)) if len(a) else {}
        for team in set(lvl) | set(conf):
            tier = {"Power": 2.0, "G5": 1.0}.get(LB.tier(team, s, conf), 0.0) if team in conf else 0.0
            rows.append((s, team, 3.0 if team in conf else lvl.get(team, np.nan), tier))
    return pd.DataFrame(rows, columns=["season", "team", "level", "tier"])


def _size(r: pd.DataFrame) -> pd.DataFrame:
    r = r.assign(pg=r["position"].map(POS_GROUP).fillna("other"))
    for c in ("height", "weight"):
        g = r.groupby(["season", "pg"])[c]
        r[c + "_z"] = (r[c] - g.transform("mean")) / g.transform("std").where(g.transform("std") > 0)
    last = r.drop_duplicates("player_id", keep="last").set_index("player_id")
    out = pd.DataFrame({"height": last["height"], "weight": last["weight"], "height_z": last["height_z"], "weight_z": last["weight_z"]})
    out["bmi"] = 703.0 * out["weight"] / (out["height"] ** 2).where(out["height"] > 0)
    out["size_missing"] = (out["height"].isna() | out["weight"].isna()).astype(float)
    return out


def _path(r: pd.DataFrame, lv: pd.DataFrame, t: int) -> pd.DataFrame:
    r = r.merge(lv, on=["season", "team"], how="left")
    g = r.groupby("player_id")
    last = g.tail(1).set_index("player_id")
    prev = r.assign(prev_team=g["team"].shift(1), prev_level=g["level"].shift(1), prev_season=g["season"].shift(1))
    moved = prev["prev_team"].notna() & (prev["team"] != prev["prev_team"])
    # Seasons in a row at his latest team, counting back from his latest season.
    same = r["team"].eq(r["player_id"].map(last["team"]))
    run = same.astype(int).iloc[::-1].groupby(r["player_id"].iloc[::-1]).cumprod().iloc[::-1]
    out = pd.DataFrame({
        "roster_seasons": g.size().astype(float), "first_season_ago": float(t) - g["season"].min(), "last_season_ago": float(t) - g["season"].max(),
        "missing_seasons": (g["season"].max() - g["season"].min() + 1 - g.size()).astype(float),
        "teams": g["team"].nunique().astype(float), "moves": moved.groupby(r["player_id"]).sum().astype(float),
        "seasons_at_team": run.groupby(r["player_id"]).sum().astype(float),
        "moved_last": (moved & (r["season"] == r["player_id"].map(last["season"]))).groupby(r["player_id"]).max().astype(float),
        "level": last["level"], "tier": last["tier"], "level_first": g["level"].first(), "level_max": g["level"].max(),
        "seasons_fbs": (r["level"] == 3.0).groupby(r["player_id"]).sum().astype(float),
        "seasons_fcs": (r["level"] == 2.0).groupby(r["player_id"]).sum().astype(float),
        "seasons_power": (r["tier"] == 2.0).groupby(r["player_id"]).sum().astype(float),
        "moved_up": (moved & (prev["level"] > prev["prev_level"])).groupby(r["player_id"]).sum().astype(float),
        "moved_down": (moved & (prev["level"] < prev["prev_level"])).groupby(r["player_id"]).sum().astype(float),
    })
    return out


def _eligibility(r: pd.DataFrame, games: dict[int, pd.DataFrame], t: int) -> pd.DataFrame:
    """Seasons of competition used, from games played each season he was on a roster. Where the box scores cover
    less than MIN_COVERAGE of his team's schedule (FCS teams before 2021), games played cannot be counted: a season he
    appears in at all is taken as used, and the season is counted in `elig_uncertain`."""
    gp = pd.concat([df[["games_played", "games_box_coverage"]].rename(columns={"games_played": "gp", "games_box_coverage": "cov"})
                    .reset_index().assign(season=s) for s, df in games.items() if "games_played" in df.columns], ignore_index=True)
    x = r[["player_id", "season"]].merge(gp, on=["player_id", "season"], how="left")
    x["gp"] = x["gp"].fillna(0.0)
    thin = x["cov"].notna() & (x["cov"] < MIN_COVERAGE)
    need = np.where((x["season"] >= REDSHIRT_RULE_FROM) & ~thin, 5.0, 1.0)
    x["used"] = ((x["gp"] >= need) & (x["season"] != FREE_SEASON)).astype(float)
    x["redshirt"] = ((x["gp"] < need) & (x["season"] != FREE_SEASON)).astype(float)
    x["free"] = (x["season"] == FREE_SEASON).astype(float)
    x["played"] = (x["gp"] > 0).astype(float)
    g = x.groupby("player_id")
    out = pd.DataFrame({"elig_used": g["used"].sum(), "redshirt_seasons": g["redshirt"].sum(), "free_season": g["free"].max(),
                        "seasons_played": g["played"].sum(), "elig_uncertain": thin.astype(float).groupby(x["player_id"]).sum()})
    out["elig_left"] = (4.0 - out["elig_used"]).clip(lower=0.0)
    clock = float(t) - g["season"].min()                       # seasons since he first appears on a roster
    out["clock_left"] = (5.0 + out["free_season"] - clock).clip(lower=0.0)
    out["seasons_left"] = np.minimum(out["elig_left"], out["clock_left"])
    out["exhausted"] = (out["seasons_left"] <= 0).astype(float)
    # Rosters start in the first season held: a player on that first roster may have been there earlier.
    out["history_truncated"] = (g["season"].min() == first_season()).astype(float)
    return out


def _recruiting(ctx: Ctx, r: pd.DataFrame, t: int) -> pd.DataFrame:
    D = ctx.as_of(t)
    cls = []
    for y in range(first_season() - 5, t + 1):
        for name, juco in ((f"players_recruits_{y}", 0.0), (f"extra_recruits_juco_{y}", 1.0)):
            d = ctx.load_at(name, D)
            if len(d):
                d = d.assign(juco=juco, cls=float(y), id=d["id"].astype(str))
                for by, col in ((["position"], "pos_rank"), (["stateProvince"], "state_rank")):
                    d[col] = d.groupby(by)["rating"].rank(ascending=False, method="min")
                cls.append(d[["id", "athleteId", "cls", "juco", "rating", "stars", "ranking", "pos_rank", "state_rank", "height", "weight", "committedTo"]])
    if not cls:
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    rec = pd.concat(cls, ignore_index=True)
    by_ath = rec[rec["athleteId"].notna()].assign(player_id=lambda d: d["athleteId"].astype(str))
    # The roster's own link to a recruiting row, for players whose recruiting row carries no athlete id.
    ids = r[r["recruitIds"].notna()].drop_duplicates("player_id", keep="last")[["player_id", "recruitIds"]]
    ids = ids.assign(id=ids["recruitIds"].astype(str).str.split(",")).explode("id")
    by_ros = ids[["player_id", "id"]].merge(rec, on="id")
    both = pd.concat([by_ath, by_ros], ignore_index=True).drop_duplicates(["player_id", "id"])
    hs = both[both["juco"] == 0].sort_values(["player_id", "cls"], kind="stable").drop_duplicates("player_id").set_index("player_id")
    jc = both[both["juco"] == 1].sort_values(["player_id", "cls"], kind="stable").drop_duplicates("player_id", keep="last").set_index("player_id")
    first_team = r.drop_duplicates("player_id").set_index("player_id")["team"]
    last_w = r[r["weight"].notna()].drop_duplicates("player_id", keep="last").set_index("player_id")["weight"]
    out = pd.DataFrame({"rec_rating": hs["rating"], "rec_stars": hs["stars"], "rec_ranking": hs["ranking"], "rec_pos_rank": hs["pos_rank"],
                        "rec_state_rank": hs["state_rank"], "rec_class_ago": float(t) - hs["cls"], "rec_height": hs["height"],
                        "rec_weight": hs["weight"]})
    out["rec_weight_gain"] = last_w.reindex(out.index) - out["rec_weight"]
    out["rec_signed_elsewhere"] = (hs["committedTo"].notna() & (hs["committedTo"] != first_team.reindex(hs.index))).astype(float)
    out = out.join(pd.DataFrame({"rec_juco": 1.0, "rec_juco_rating": jc["rating"], "rec_juco_stars": jc["stars"],
                                 "rec_juco_class_ago": float(t) - jc["cls"]}), how="outer")
    out["rec_juco"] = out["rec_juco"].fillna(0.0)
    return out


def _portal(ctx: Ctx, t: int) -> pd.DataFrame:
    from cfb.fit.portal import link
    D = ctx.as_of(t)
    rosters = {s: ctx.roster(s) for s in range(first_season(), t) if len(ctx.roster(s))}
    parts = []
    for y in range(first_season() + 1, t + 1):
        when = D if y == t else pd.Timestamp(y, 8, 1)          # an earlier window: read after it closed, once for every target

        def linked(y=y, when=when):
            p = ctx.load_at(f"players_portal_{y}", when)
            if not len(p):
                return pd.DataFrame(columns=["player_id", "transferDate", "stars", "rating", "window"])
            p = link(p.assign(season=y), rosters)
            return p[p["player_id"].notna()][["player_id", "transferDate", "stars", "rating"]].assign(window=y)
        parts.append(ctx.memo(("portal_linked", y, when), linked))
    p = pd.concat(parts, ignore_index=True)
    if not len(p):
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
    p = p.assign(filed=filed)
    now = p[p["window"] == t].sort_values("filed", kind="stable")
    first = now.drop_duplicates("player_id").set_index("player_id")
    opens = pd.Timestamp(t - 1, *WINDOW_OPENS)
    out = pd.DataFrame({"portal_prior_entries": p[p["window"] < t].groupby("player_id").size().astype(float)})
    out = out.join(pd.DataFrame({"portal_in": 1.0, "portal_day": (first["filed"] - opens).dt.days.astype(float),
                                 "portal_spring": (first["filed"] >= pd.Timestamp(t, 4, 1)).astype(float),
                                 "portal_stars": first["stars"], "portal_rating": first["rating"],
                                 "portal_entries": now.groupby("player_id").size().astype(float)}), how="outer")
    return out


def _draft(ctx: Ctx, t: int) -> pd.DataFrame:
    d = ctx.load_at(f"extra_draft_{t - 1}", ctx.as_of(t))
    if not len(d):
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    d = d[d["collegeAthleteId"].notna()].assign(player_id=lambda x: x["collegeAthleteId"].astype(str)).drop_duplicates("player_id").set_index("player_id")
    return pd.DataFrame({"drafted": 1.0, "draft_overall": d["overall"], "draft_round": d["round"]})


@group("who", dated=True)
def who(ctx: Ctx, t: int) -> pd.DataFrame:
    """Size, career path, eligibility, recruiting, portal entry and the draft, as known on the decision date."""
    r = _rosters(ctx, t)
    parts = [_size(r), _path(r, _levels(ctx, t), t), _eligibility(r, history(ctx, "games", t), t), _recruiting(ctx, r, t), _portal(ctx, t)]
    x = pd.concat(parts, axis=1)
    for c in ("portal_prior_entries", "portal_in", "portal_spring", "portal_entries"):
        if c in x.columns:
            x[c] = x[c].fillna(0.0)                      # no linked entry is a fact, not a gap
    if "rec_rating" in x.columns:
        x["rec_none"] = x["rec_rating"].isna().astype(float)
    dr = _draft(ctx, t)
    if len(dr):                                          # public from May 1: absent for an earlier decision date
        x = x.join(dr, how="left")
        x["drafted"] = x["drafted"].fillna(0.0)
    x.index.name = "player_id"
    return x.astype("float64").add_prefix("who_")
