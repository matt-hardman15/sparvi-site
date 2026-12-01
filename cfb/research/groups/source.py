"""Feature group "src" (CFBM-1b): the source's own season numbers for the player, which no champion reads.

Blocks (one wide frame a finished season):

  stats    the season statistics table, every category and statistic
  usage    the source's usage rates: overall, by play type, by down, on standard and passing downs
  ppa      its predicted points added, average and total, on the same splits
  wepa     its opponent-adjusted value for passers, rushers and kickers, with the plays behind it
  succ     its success rates, passing and rushing, with the plays behind them
  gppa     its predicted points added game by game: level, spread, best and worst game, games with a value

They are second opinions on what the "own record" group computes from plays and box scores, made by different code
from the same games. The group joins the three seasons before the target season and adds a trend for the headline
numbers.
"""
from __future__ import annotations

import pandas as pd

from cfb.research.store import Ctx, block, group, lagged

SRC_BLOCKS = ("stats", "usage", "ppa", "wepa", "succ", "gppa")


def _col(*parts: str) -> str:
    return "_".join(str(p).lower().replace(" ", "").replace("/", "") for p in parts)


@block("stats")
def stats(ctx: Ctx, s: int) -> pd.DataFrame:
    """The season statistics table, every category and statistic."""
    d = ctx.load("players_stats", s)
    if not len(d):
        return pd.DataFrame()
    d = d.assign(playerId=d["playerId"].astype(str))
    # A player who changed teams inside a season has a row a team: counts add up; rates and longs take the larger sample's.
    rate = d["statType"].isin(["AVG", "PCT", "YPA", "YPC", "YPR", "YPP", "LONG"])
    tot = d[~rate].groupby(["playerId", "category", "statType"])["stat"].sum()
    top = d[rate].groupby(["playerId", "category", "statType"])["stat"].max()
    w = pd.concat([tot, top]).unstack(["category", "statType"])
    w.columns = ["stats_" + _col(c, st) for c, st in w.columns]
    return w.reindex(columns=sorted(w.columns))


def _first_team(d: pd.DataFrame, key: str, weight: str | None = None) -> pd.DataFrame:
    """One row a player: the team he did the most with (the source keeps a row a team)."""
    d = d.assign(**{key: d[key].astype(str)})
    if weight is not None and weight in d.columns:
        d = d.sort_values(weight, ascending=False, kind="stable")
    return d.drop_duplicates(key).set_index(key)


@block("usage")
def usage(ctx: Ctx, s: int) -> pd.DataFrame:
    """The source's usage rates."""
    d = ctx.load("players_usage", s)
    return _first_team(d, "id", "usage_all").filter(like="usage_") if len(d) else pd.DataFrame()


@block("ppa")
def ppa(ctx: Ctx, s: int) -> pd.DataFrame:
    """The source's predicted points added, average and total."""
    d = ctx.load("players_ppa", s)
    return _first_team(d, "id", "ppa_total_all").filter(like="ppa_") if len(d) else pd.DataFrame()


@block("wepa")
def wepa(ctx: Ctx, s: int) -> pd.DataFrame:
    """The source's opponent-adjusted value by kind, with its plays."""
    d = ctx.load("players_wepa", s)
    if not len(d):
        return pd.DataFrame()
    d = d.assign(athleteId=d["athleteId"].astype(str)).sort_values("n", ascending=False, kind="stable").drop_duplicates(["athleteId", "kind"])
    w = d.pivot(index="athleteId", columns="kind", values=["value", "n"])
    w.columns = [f"wepa_{k}_{v}" for v, k in w.columns]
    return w.reindex(columns=sorted(w.columns))


@block("succ")
def succ(ctx: Ctx, s: int) -> pd.DataFrame:
    """The source's success rates with their plays."""
    d = ctx.load("extra_player_success", s)
    if not len(d):
        return pd.DataFrame()
    d = d.assign(plays=d["passing_plays"].fillna(0) + d["rushing_plays"].fillna(0))
    w = _first_team(d, "id", "plays")[["passing_plays", "passing_successes", "passing_successRate", "rushing_plays",
                                       "rushing_successes", "rushing_successRate"]]
    return w.add_prefix("succ_").rename(columns=str.lower)


@block("gppa")
def gppa(ctx: Ctx, s: int) -> pd.DataFrame:
    """The source's predicted points added game by game."""
    d = ctx.load("extra_game_player_ppa", s)
    if not len(d):
        return pd.DataFrame()
    d = d.assign(id=d["id"].astype(str))
    parts = [pd.DataFrame({"gppa_games": d.groupby("id").size().astype(float)})]
    for k in ("all", "pass", "rush"):
        g = d[d[f"averagePPA_{k}"].notna()].groupby("id")[f"averagePPA_{k}"]
        parts.append(pd.DataFrame({f"gppa_{k}_games": g.size().astype(float), f"gppa_{k}_mean": g.mean(), f"gppa_{k}_sd": g.std(ddof=0),
                                   f"gppa_{k}_min": g.min(), f"gppa_{k}_max": g.max(), f"gppa_{k}_median": g.median(),
                                   f"gppa_{k}_positive": g.agg(lambda x: float((x > 0).mean()))}))
    return pd.concat(parts, axis=1)


@group("src")
def src(ctx: Ctx, t: int) -> pd.DataFrame:
    """The source's own season numbers for the three seasons before t, with a trend for the headline ones."""
    parts = [p for p in (lagged(ctx, b, t) for b in SRC_BLOCKS) if len(p.columns)]
    if not parts:                                    # a machine that holds none of the source's tables
        return pd.DataFrame(index=pd.Index([], name="player_id"))
    x = pd.concat(parts, axis=1)
    extra = {}
    for base in ("usage_all", "usage_pass", "usage_rush", "ppa_avg_all", "ppa_total_all", "gppa_all_mean", "gppa_games"):
        if f"{base}_l1" in x.columns and f"{base}_l2" in x.columns:
            extra[f"{base}_trend"] = x[f"{base}_l1"] - x[f"{base}_l2"]
    return pd.concat([x, pd.DataFrame(extra)], axis=1).add_prefix("src_")
