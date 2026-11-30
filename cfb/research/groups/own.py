"""Feature group "own record" (CFBM-1a): what the player himself did, season by season.

Blocks (one wide frame a finished season; cfb/research/store.py):

  prof     every profile component (cfb/profile/features.yml) six ways: opportunities, raw, opponent-adjusted, shrunk,
           reliability, percentile
  box      box-score season totals for every category the source keeps (passing, rushing, receiving, defensive,
           interceptions, fumbles, returns, kicking, punting), the longest play, and each total per game played
  games    games played and missed against his team's schedule, when in the season he played, the longest absence
  role     his share of the team's dropbacks, carries and targets game by game: level, spread, early and late season,
           games above a starter's share, games leading the team
  vol      game-to-game spread of his efficiency and yards; how often a game was far above or below his own average
  split    efficiency by situation: site, conference play, opponent level and defensive strength, game state, down,
           field position, half of the season

The group joins the three seasons before the target season and adds trend, best season and career for the columns
where those mean something. Every column is a number; a player without the season, or without the opportunity type,
has it missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.research.store import Ctx, block, group, history, lagged, season_block

OPPS = ("dropback", "carry", "target")
KIND = {"dropback": "pass", "target": "pass", "carry": "run"}
STARTER = {"dropback": (0.5, 0.25), "carry": (0.35, 0.2), "target": (0.2, 0.12)}      # a starter's share; a rotation share
MIN_GAME_OPPS = 5                      # a game counts toward per-game efficiency from this many opportunities
PROF_STATS = ("n", "raw", "adj", "shrunk", "reliability", "pct")
SUM_STATS = {"passing": ("YDS", "TD", "INT"), "rushing": ("CAR", "YDS", "TD"), "receiving": ("REC", "YDS", "TD"),
             "defensive": ("TOT", "SOLO", "SACKS", "TFL", "PD", "QB HUR", "TD"), "interceptions": ("INT", "YDS", "TD"),
             "fumbles": ("FUM", "LOST", "REC"), "kickReturns": ("NO", "YDS", "TD"), "puntReturns": ("NO", "YDS", "TD"),
             "kicking": ("PTS",), "punting": ("NO", "YDS", "TB", "In 20")}
MAX_STATS = {"rushing": ("LONG",), "receiving": ("LONG",), "kickReturns": ("LONG",), "puntReturns": ("LONG",),
             "kicking": ("LONG",), "punting": ("LONG",)}
PAIR_STATS = {("passing", "C/ATT"): ("CMP", "ATT"), ("kicking", "FG"): ("FGM", "FGA"), ("kicking", "XP"): ("XPM", "XPA")}


def _col(*parts: str) -> str:
    return "_".join(p.lower().replace(" ", "").replace("/", "") for p in parts)


# ---- prof ------------------------------------------------------------------------------------------------------------
def profile_long(ctx: Ctx, s: int) -> pd.DataFrame:
    from cfb.profile import engine as G

    def make():
        ev, pos = ctx.events(s)
        return G.season_profile(ev, pos, s)
    return ctx.memo(("profile", s), make)


@block("prof")
def prof(ctx: Ctx, s: int) -> pd.DataFrame:
    """Every profile component six ways."""
    p = profile_long(ctx, s)
    wide = p.pivot_table(index="player_id", columns="feature", values=list(PROF_STATS), aggfunc="first")
    wide.columns = [f"prof_{f}_{'rel' if st == 'reliability' else st}" for st, f in wide.columns]
    return wide.reindex(columns=sorted(wide.columns))


# ---- box -------------------------------------------------------------------------------------------------------------
def box_lines(ctx: Ctx, s: int) -> pd.DataFrame:
    """Box scores as numbers: one row per player, game and statistic. `made/attempted` text becomes two statistics; a
    team's own line (no player id, or a negative one) is dropped."""
    def make():
        b = ctx.box(s)
        if not len(b):
            return pd.DataFrame(columns=["player_id", "game_id", "team", "category", "stat", "value"])
        b = b[b["athleteId"].notna() & ~b["athleteId"].astype(str).str.startswith("-")]
        base = pd.DataFrame({"player_id": b["athleteId"].astype(str).to_numpy(), "game_id": b["gameId"].astype("int64").to_numpy(),
                             "team": b["team"].to_numpy(), "category": b["category"].to_numpy(), "stat": b["statType"].to_numpy(),
                             "value": b["value"].to_numpy(), "text": b["stat"].to_numpy()})
        parts = [base.drop(columns="text")]
        for (cat, st), (made, att) in PAIR_STATS.items():
            x = base[(base["category"] == cat) & (base["stat"] == st)]
            pair = x["text"].astype(str).str.extract(r"^(-?\d+)[/-](-?\d+)$").astype(float)
            for name, col in ((made, 0), (att, 1)):
                parts.append(x.drop(columns="text").assign(stat=name, value=pair[col].to_numpy()))
        return pd.concat(parts, ignore_index=True).dropna(subset=["value"])
    return ctx.memo(("box_lines", s), make)


@block("box")
def box(ctx: Ctx, s: int) -> pd.DataFrame:
    """Season totals, longest plays, and totals per game played."""
    bl = box_lines(ctx, s)
    if not len(bl):
        return pd.DataFrame()
    gp = bl.groupby("player_id")["game_id"].nunique()
    sums = {(c, st) for c, sts in SUM_STATS.items() for st in sts} | {(c, st) for (c, _), pair in PAIR_STATS.items() for st in pair}
    maxs = {(c, st) for c, sts in MAX_STATS.items() for st in sts}
    key = list(zip(bl["category"], bl["stat"], strict=True))
    tot = bl[[k in sums for k in key]].groupby(["player_id", "category", "stat"])["value"].sum().unstack(["category", "stat"])
    tot.columns = ["box_" + _col(c, st) for c, st in tot.columns]
    lng = bl[[k in maxs for k in key]].groupby(["player_id", "category", "stat"])["value"].max().unstack(["category", "stat"])
    lng.columns = ["box_" + _col(c, st) for c, st in lng.columns]
    # A category a player has no line in is a true zero for a player who appeared in a game, not a missing value.
    tot = tot.reindex(gp.index).fillna(0.0)
    per_game = tot.div(gp, axis=0).add_suffix("_pg")
    out = pd.concat([tot, per_game, lng.reindex(gp.index)], axis=1)
    return out.reindex(columns=sorted(out.columns))


# ---- games -----------------------------------------------------------------------------------------------------------
def appearances(ctx: Ctx, s: int) -> pd.DataFrame:
    """One row per player and game he has a box-score line in, with his team, the game's number among the team's games
    that have a box score (`k` of `n_games`), and the team's scheduled games (`n_sched`).

    The schedule and the box scores do not always cover the same games: before 2021 the source has box scores for an
    FCS team's games against FBS opponents only. Games played and missed are therefore counted against the games that
    have a box score, and `n_games / n_sched` says how much of the schedule that is."""
    def make():
        bl = box_lines(ctx, s)
        a = bl.drop_duplicates(["player_id", "game_id"])[["player_id", "game_id", "team"]]
        tg = ctx.team_games(s)[["team", "game_id", "k", "n_games", "seasonType"]].rename(columns={"k": "k_sched", "n_games": "n_sched"})
        cov = bl.drop_duplicates(["team", "game_id"])[["team", "game_id"]].merge(tg, on=["team", "game_id"], how="left")
        cov = cov.sort_values(["team", "k_sched", "game_id"], kind="stable")
        cov["k"] = cov.groupby("team").cumcount() + 1.0
        cov["n_games"] = cov.groupby("team")["game_id"].transform("size").astype(float)
        cov["n_sched"] = cov.groupby("team")["n_sched"].transform("max").fillna(cov["n_games"]).clip(lower=cov["n_games"])
        return a.merge(cov[["team", "game_id", "k", "n_games", "n_sched", "seasonType"]], on=["team", "game_id"], how="left")
    return ctx.memo(("appearances", s), make)


def _longest_gap(k: np.ndarray) -> float:
    """Most consecutive team games missed between a player's first and last appearance."""
    k = np.sort(np.unique(k))
    return float((np.diff(k) - 1).max()) if len(k) > 1 else 0.0


@block("games")
def games(ctx: Ctx, s: int) -> pd.DataFrame:
    """Games played and missed, against the team's games that have a box score; how much of its schedule that is."""
    a = appearances(ctx, s)
    if not len(a):
        return pd.DataFrame()
    main = a.groupby("player_id")["team"].agg(lambda x: x.mode().iloc[0]).rename("main")
    a = a.join(main, on="player_id")
    m = a[a["team"] == a["main"]]
    g = m.groupby("player_id")
    n = g["n_games"].max()
    out = pd.DataFrame({
        "games_played": a.groupby("player_id")["game_id"].nunique(),
        "games_teams": a.groupby("player_id")["team"].nunique(),
        "games_team_games": n,
        "games_team_schedule": g["n_sched"].max(),
        "games_box_coverage": (n / g["n_sched"].max()).clip(upper=1.0),
        "games_first": g["k"].min() / n,
        "games_last": g["k"].max() / n,
        "games_longest_gap": g["k"].agg(lambda x: _longest_gap(x.to_numpy())),
        "games_first_half": g.apply(lambda d: float((d["k"] <= d["n_games"] / 2).sum()), include_groups=False),
        "games_second_half": g.apply(lambda d: float((d["k"] > d["n_games"] / 2).sum()), include_groups=False),
        "games_postseason": g["seasonType"].agg(lambda x: float((x == "postseason").sum())),
    })
    out["games_share"] = (g["game_id"].nunique() / n).clip(upper=1.0)
    out["games_missed"] = (n - g["game_id"].nunique()).clip(lower=0.0)
    out["games_missed_after_first"] = (g["k"].max() - g["k"].min() + 1 - g["game_id"].nunique()).clip(lower=0.0)
    out["games_missed_at_end"] = (n - g["k"].max()).clip(lower=0.0)
    return out.reindex(columns=sorted(out.columns))


# ---- role, volatility ------------------------------------------------------------------------------------------------
def by_game(ctx: Ctx, s: int) -> pd.DataFrame:
    """One row per player, opportunity type and game of his team (games he did not touch the ball in included, as
    zeros): his opportunities, the team's plays of that kind, yards and EPA, and the game's number in the team's season."""
    def make():
        ev, _ = ctx.events(s)
        ev = ev[ev["player_id"].notna()]
        team_of = ev.groupby("player_id")["offense"].agg(lambda x: x.mode().iloc[0])
        own = ev[ev["offense"].to_numpy() == ev["player_id"].map(team_of).to_numpy()]
        mine = own.groupby(["player_id", "opp", "game_id"]).agg(n=("play_id", "size"), yards=("yards", "sum"), epa=("epa", "sum"),
                                                              success=("success", "sum")).reset_index()
        uniq = ev.drop_duplicates("play_id")
        team_kind = uniq.groupby(["offense", "kind", "game_id"]).size().rename("team_n").reset_index()
        order = uniq.drop_duplicates(["offense", "game_id"]).merge(
            ctx.team_games(s)[["team", "game_id", "k"]], left_on=["offense", "game_id"], right_on=["team", "game_id"], how="left")
        order = order.sort_values(["offense", "k", "week", "game_id"])
        order["k"] = order.groupby("offense").cumcount() + 1                 # the team's games that have plays, in order
        order["n_games"] = order.groupby("offense")["game_id"].transform("size")
        order = order[["offense", "game_id", "k", "n_games"]]
        who = mine[["player_id", "opp"]].drop_duplicates()
        who["offense"] = who["player_id"].map(team_of)
        who["kind"] = who["opp"].map(KIND)
        grid = who.merge(team_kind, on=["offense", "kind"]).merge(order, on=["offense", "game_id"])
        grid = grid.merge(mine, on=["player_id", "opp", "game_id"], how="left")
        for c in ("n", "yards", "epa", "success"):
            grid[c] = grid[c].fillna(0.0)
        grid["share"] = (grid["n"] / grid["team_n"]).clip(upper=1.0)
        return grid
    return ctx.memo(("by_game", s), make)


@block("role")
def role(ctx: Ctx, s: int) -> pd.DataFrame:
    """Share of the team's dropbacks, carries and targets, game by game."""
    bg = by_game(ctx, s)
    lead = bg["n"] == bg.groupby(["offense", "opp", "game_id"])["n"].transform("max")
    bg = bg.assign(lead=(lead & (bg["n"] > 0)).astype(float), early=bg["k"] <= 4, late=bg["k"] > bg["n_games"] - 4,
                   half2=bg["k"] > bg["n_games"] / 2)
    parts = []
    for opp in OPPS:
        d = bg[bg["opp"] == opp]
        if not len(d):
            continue
        hi, lo = STARTER[opp]
        g = d.groupby("player_id")
        played = d[d["n"] > 0].groupby("player_id")
        o = pd.DataFrame({
            "n": g["n"].sum(), "season_share": g["n"].sum() / g["team_n"].sum(),
            "mean": g["share"].mean(), "mean_played": played["share"].mean(), "max": g["share"].max(), "sd": g["share"].std(ddof=0),
            "games_with": played["game_id"].nunique(), "games_with_share": played["game_id"].nunique() / g["game_id"].nunique(),
            "first4": d[d["early"]].groupby("player_id")["share"].mean(), "last4": d[d["late"]].groupby("player_id")["share"].mean(),
            "half1": d[~d["half2"]].groupby("player_id")["share"].mean(), "half2": d[d["half2"]].groupby("player_id")["share"].mean(),
            "starter_games": g["share"].agg(lambda x, hi=hi: float((x >= hi).sum())),
            "starter_share": g["share"].agg(lambda x, hi=hi: float((x >= hi).mean())),
            "rotation_share": g["share"].agg(lambda x, lo=lo: float((x >= lo).mean())),
            "led_games": g["lead"].sum(), "led_share": g["lead"].mean(),
        })
        o["late_minus_early"] = o["last4"] - o["first4"]
        o["half2_minus_half1"] = o["half2"] - o["half1"]
        parts.append(o.add_prefix(f"role_{opp}_"))
    out = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    return out.reindex(columns=sorted(out.columns))


@block("vol")
def vol(ctx: Ctx, s: int) -> pd.DataFrame:
    """Game-to-game spread of efficiency and yards."""
    bg = by_game(ctx, s)
    parts = []
    for opp in OPPS:
        d = bg[(bg["opp"] == opp) & (bg["n"] > 0)]
        if not len(d):
            continue
        q = d[d["n"] >= MIN_GAME_OPPS].assign(epa_pp=lambda x: x["epa"] / x["n"], succ=lambda x: x["success"] / x["n"],
                                               ypp=lambda x: x["yards"] / x["n"])
        g, gq = d.groupby("player_id"), q.groupby("player_id")
        mean_y = g["yards"].transform("mean")
        o = pd.DataFrame({
            "yards_game_mean": g["yards"].mean(), "yards_game_sd": g["yards"].std(ddof=0), "yards_game_max": g["yards"].max(),
            "yards_game_min": g["yards"].min(),
            "boom_share": (d["yards"] >= 1.5 * mean_y).groupby(d["player_id"]).mean(),
            "bust_share": (d["yards"] <= 0.5 * mean_y).groupby(d["player_id"]).mean(),
            "games_qualified": gq["game_id"].nunique(),
            "epa_game_mean": gq["epa_pp"].mean(), "epa_game_sd": gq["epa_pp"].std(ddof=0), "epa_game_min": gq["epa_pp"].min(),
            "epa_game_max": gq["epa_pp"].max(), "success_game_sd": gq["succ"].std(ddof=0), "ypp_game_sd": gq["ypp"].std(ddof=0),
            "positive_epa_games": (q["epa_pp"] > 0).groupby(q["player_id"]).mean(),
        })
        o["yards_game_cv"] = o["yards_game_sd"] / o["yards_game_mean"].where(o["yards_game_mean"].abs() > 1e-9)
        parts.append(o.add_prefix(f"vol_{opp}_"))
    out = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    return out.reindex(columns=sorted(out.columns))


# ---- splits ----------------------------------------------------------------------------------------------------------
def split_events(ctx: Ctx, s: int) -> pd.DataFrame:
    """The season's events with a 0/1 column per situation (missing where the situation cannot be told)."""
    def make():
        from cfb.fit import labels as LB
        from cfb.profile import engine as G
        ev, _ = ctx.events(s)
        ev = ev[ev["player_id"].notna()].copy()
        tg = ctx.team_games(s)[["team", "game_id", "home", "conferenceGame", "opp_class", "k", "n_games"]]
        ev = ev.merge(tg, left_on=["offense", "game_id"], right_on=["team", "game_id"], how="left")
        teams = ctx.load("teams", s, ["school", "conference"])
        conf = dict(zip(teams["school"], teams["conference"], strict=True))
        uniq = ev.drop_duplicates("play_id")
        eff = pd.Series(G.opponent_effects(uniq[uniq["epa"].notna()], uniq.loc[uniq["epa"].notna(), "epa"].to_numpy(float)))
        fbs_eff = eff[eff.index.isin(conf)]
        lo, hi = (fbs_eff.quantile(1 / 3), fbs_eff.quantile(2 / 3)) if len(fbs_eff) else (np.nan, np.nan)
        d_eff = ev["defense"].map(eff)
        tier = ev["defense"].map(lambda t: LB.tier(t, s, conf))
        f = pd.DataFrame(index=ev.index)
        f["home"] = (ev["home"] == 1.0).astype(float).where(ev["home"].notna())
        f["away"] = (ev["home"] == 0.0).astype(float).where(ev["home"].notna())
        f["conf"] = ev["conferenceGame"].astype("boolean").astype(float)
        f["nonconf"] = 1.0 - f["conf"]
        f["vs_fbs"] = ev["defense"].isin(conf).astype(float)
        f["vs_lower"] = 1.0 - f["vs_fbs"]
        f["vs_power"] = (tier == "Power").astype(float)
        f["vs_g5"] = (tier == "Group of Five").astype(float)
        f["vs_strong_def"] = (d_eff <= lo).astype(float).where(d_eff.notna())      # a defense that allows less EPA than most
        f["vs_weak_def"] = (d_eff >= hi).astype(float).where(d_eff.notna())
        f["close"] = ev["close_game"]
        f["not_close"] = 1.0 - ev["close_game"]
        f["trailing"] = (ev["margin"] < 0).astype(float)
        f["leading"] = (ev["margin"] > 0).astype(float)
        f["q4"] = (ev["period"] >= 4).astype(float)
        f["half1_game"] = (ev["period"] <= 2).astype(float)
        f["early_down"] = ev["early_down"]
        f["third_down"] = ev["third_down"]
        f["long_yardage"] = ev["long_yardage"]
        f["short_yardage"] = ev["short_yardage"]
        f["red_zone"] = ev["red_zone"]
        f["own_half"] = (ev["to_goal"] > 50).astype(float)
        f["season_half1"] = (ev["k"] <= ev["n_games"] / 2).astype(float).where(ev["k"].notna())
        f["season_half2"] = 1.0 - f["season_half1"]
        return pd.concat([ev[["player_id", "opp", "epa", "success", "yards"]], f.add_prefix("is_")], axis=1)
    return ctx.memo(("split_events", s), make)


@block("split")
def split(ctx: Ctx, s: int) -> pd.DataFrame:
    """Opportunities, EPA, success rate and yards per opportunity in each situation."""
    ev = split_events(ctx, s)
    flags = [c for c in ev.columns if c.startswith("is_")]
    parts = []
    for opp in OPPS:
        d = ev[ev["opp"] == opp]
        for fl in flags:
            x = d[d[fl] == 1.0]
            if not len(x):
                continue
            g = x.groupby("player_id")
            parts.append(pd.DataFrame({"n": g.size().astype(float), "epa": g["epa"].mean(), "success": g["success"].mean(),
                                       "yards": g["yards"].mean()}).add_prefix(f"split_{opp}_{fl[3:]}_"))
    out = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    return out.reindex(columns=sorted(out.columns))


# ---- the group -------------------------------------------------------------------------------------------------------
OWN_BLOCKS = ("prof", "box", "games", "role", "vol", "split")


def _weighted_career(hist: dict[int, pd.DataFrame], value: str, weight: str) -> pd.Series:
    num, den = None, None
    for df in hist.values():
        if value not in df.columns or weight not in df.columns:
            continue
        w = df[weight].where(df[value].notna())
        num = (df[value] * w) if num is None else num.add(df[value] * w, fill_value=0.0)
        den = w if den is None else den.add(w, fill_value=0.0)
    return (num / den.where(den > 0)) if num is not None else pd.Series(dtype=float)


def _across(hist: dict[int, pd.DataFrame], col: str, how: str) -> pd.Series:
    cols = [df[col] for df in hist.values() if col in df.columns]
    if not cols:
        return pd.Series(dtype=float)
    m = pd.concat(cols, axis=1)
    return {"max": m.max(axis=1), "sum": m.sum(axis=1, min_count=1), "count": m.notna().sum(axis=1).astype(float)}[how]


@group("own")
def own(ctx: Ctx, t: int) -> pd.DataFrame:
    """The player's own record: the three seasons before t, with trend, best season and career."""
    parts = [lagged(ctx, b, t) for b in OWN_BLOCKS]
    x = pd.concat([p for p in parts if len(p.columns)], axis=1)
    extra = {}
    # Trend: last season minus the one before, for the numbers that are levels of play or of role.
    for c in [c for c in x.columns if c.endswith("_l1")]:
        base = c[:-3]
        if base + "_l2" in x.columns and base.endswith(("_shrunk", "_pct", "_season_share", "_mean", "_games_share", "_games_played", "_pg")):
            extra[base + "_trend"] = x[c] - x[base + "_l2"]
    # Career and best season, from every season held before t.
    hp, hb, hg, hr = (history(ctx, b, t) for b in ("prof", "box", "games", "role"))
    feats = sorted({c[len("prof_"):-len("_shrunk")] for df in hp.values() for c in df.columns if c.endswith("_shrunk")})
    for f in feats:
        extra[f"prof_{f}_adj_career"] = _weighted_career(hp, f"prof_{f}_adj", f"prof_{f}_n")
        extra[f"prof_{f}_n_career"] = _across(hp, f"prof_{f}_n", "sum")
        extra[f"prof_{f}_shrunk_best"] = _across(hp, f"prof_{f}_shrunk", "max")
    for c in sorted({c for df in hb.values() for c in df.columns if not c.endswith("_pg")}):
        long_ = c.endswith("_long")
        extra[c + ("_best" if long_ else "_career")] = _across(hb, c, "max" if long_ else "sum")
        if not long_:
            extra[c + "_best"] = _across(hb, c, "max")
    extra["games_played_career"] = _across(hg, "games_played", "sum")
    extra["games_played_seasons"] = _across(hg, "games_played", "count")
    extra["games_missed_career"] = _across(hg, "games_missed", "sum")
    for opp in OPPS:
        extra[f"role_{opp}_n_career"] = _across(hr, f"role_{opp}_n", "sum")
        extra[f"role_{opp}_season_share_best"] = _across(hr, f"role_{opp}_season_share", "max")
        extra[f"role_{opp}_starter_games_career"] = _across(hr, f"role_{opp}_starter_games", "sum")
    x = pd.concat([x, pd.DataFrame(extra)], axis=1)
    return x.add_prefix("own_")


__all__ = ["own", "season_block"]
