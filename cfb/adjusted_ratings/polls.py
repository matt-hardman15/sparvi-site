"""Ranked vs. actually good (F2 article): how well the AP poll and the power rating, each as of the
end of the previous week, pick the winners of games between FBS teams, and who is right when they
disagree. Unranked teams count as rank 26 (below every ranked team), so a game counts for the poll
only if at least one team is ranked. Seasons 2014 to last season; weeks 5 on, bowls included.

Since REV-22 (Dec 23 2026) the result also says where the comparison holds (`breakdown`): season by season, games between
two ranked teams against games with one, disagreements where the two teams' power ratings are within CLOSE points against
the rest, and the first half of the window (through week EARLY_THROUGH) against the second. The cuts were set before the
splits were read and are not tuned; every split is the same games, counted another way.

Reads power_team_week.csv (adjusted.py) and data/raw/cfb games and rankings; writes
    output/polls.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparvi.config import RAW, cfb

CFG = cfb()
OUT = Path(__file__).parent / "output"
MIN_WEEK = 5
UNRANKED = 26
CLOSE = 3.0            # points between two teams' power ratings: a field goal
EARLY_THROUGH = 9      # weeks MIN_WEEK to this one are the first half of the window; later weeks and bowls the second


def wilson(p: float, n: int, z: float = 1.645) -> list[float]:
    """90% Wilson interval for a proportion."""
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def share(ok: pd.Series) -> dict:
    """A count, the share right, and its 90% interval (None when there are no games)."""
    n = int(len(ok))
    p = float(ok.mean()) if n else None
    return {"n": n, "right": p, "ci90": wilson(p, n) if n else None}


def breakdown(d: pd.DataFrame) -> dict:
    """Where the comparison holds. `d`: one row a game with a poll pick: season, week, post (a bowl), both (both teams
    ranked), ap_ok and pw_ok (each pick right), gap (points between the two power ratings)."""
    dis = d[d["ap_ok"] != d["pw_ok"]]
    by = []
    for s, x in d.groupby("season"):
        xd = x[x["ap_ok"] != x["pw_ok"]]
        by.append({"season": int(s), "n": int(len(x)), "ap_right": float(x["ap_ok"].mean()), "power_right": float(x["pw_ok"].mean()),
                   "n_disagree": int(len(xd)), "power_right_when_disagree": float(xd["pw_ok"].mean()) if len(xd) else None})
    # A season is decided by counts of games, so "level" is exact: the same number of right picks.
    ahead = sum(1 for r in by if round(r["power_right"] * r["n"]) > round(r["ap_right"] * r["n"]))
    behind = sum(1 for r in by if round(r["power_right"] * r["n"]) < round(r["ap_right"] * r["n"]))

    def pair(x):
        return {"n": int(len(x)), "ap_right": float(x["ap_ok"].mean()), "power_right": float(x["pw_ok"].mean())}

    early = (dis["week"] <= EARLY_THROUGH) & ~dis["post"]
    return {
        "by_season": by,
        "season_count": {"n": len(by), "power_ahead": ahead, "ap_ahead": behind, "level": len(by) - ahead - behind},
        "both_ranked": pair(d[d["both"]]), "one_ranked": pair(d[~d["both"]]),
        "close_points": CLOSE, "disagree_close": share(dis.loc[dis["gap"] < CLOSE, "pw_ok"]),
        "disagree_clear": share(dis.loc[dis["gap"] >= CLOSE, "pw_ok"]),
        "early_through": EARLY_THROUGH, "disagree_early": share(dis.loc[early, "pw_ok"]), "disagree_late": share(dis.loc[~early, "pw_ok"]),
    }


def main() -> None:
    power = pd.read_csv(OUT / "power_team_week.csv")
    g = pd.concat([pd.read_parquet(p) for p in sorted((RAW / "cfb").glob("games_*.parquet"))], ignore_index=True)
    last = g[g["seasonType"] == "regular"].groupby("season")["week"].max()
    g["post"] = g["seasonType"] == "postseason"
    g["week"] = np.where(g["post"], g["season"].map(last) + 1, g["week"])
    g = g[g["completed"].fillna(False) & (g["homeClassification"] == "fbs") & (g["awayClassification"] == "fbs")
          & g["season"].isin(CFG.past_seasons) & (g["week"] >= MIN_WEEK) & (g["homePoints"] != g["awayPoints"])]
    r = pd.concat([pd.read_parquet(p) for p in sorted((RAW / "cfb").glob("rankings_*.parquet"))], ignore_index=True)
    ap = r[(r["poll"] == "AP Top 25") & (r["seasonType"] == "regular")][["season", "week", "school", "rank"]]

    def asof(df, key, week_shift):
        # rating as of the end of week w-1 for a week-w game
        return df.assign(week=df["week"] + week_shift).rename(columns={key: "v"})

    pw = asof(power[["season", "week", "team", "power"]], "power", 1).rename(columns={"team": "school"})
    # AP polls are labeled by the week they apply to, which is already "as of the end of the week before".
    rows = []
    for side in ("home", "away"):
        t = g[["id", "season", "week", f"{side}Team"]].rename(columns={f"{side}Team": "school"})
        t = t.merge(pw, on=["season", "week", "school"], how="left").rename(columns={"v": f"{side}_power"})
        t = t.merge(ap.rename(columns={"rank": f"{side}_ap"}), on=["season", "week", "school"], how="left")
        rows.append(t.drop(columns="school").set_index(["id", "season", "week"]))
    d = g[["id", "season", "week", "post", "homePoints", "awayPoints"]].set_index(["id", "season", "week"]).join(rows[0]).join(rows[1]).reset_index()
    d = d.dropna(subset=["home_power", "away_power"])
    d = d[d["home_ap"].notna() | d["away_ap"].notna()]
    d["home_ap"] = d["home_ap"].fillna(UNRANKED)
    d["away_ap"] = d["away_ap"].fillna(UNRANKED)
    home_won = d["homePoints"] > d["awayPoints"]
    ap_pick = np.where(d["home_ap"] == d["away_ap"], np.nan, (d["home_ap"] < d["away_ap"]).astype(float))
    pw_pick = (d["home_power"] > d["away_power"]).astype(float)
    ok = ~np.isnan(ap_pick)
    ap_right = (ap_pick[ok] == home_won[ok]).mean()
    pw_right = (pw_pick[ok] == home_won[ok]).mean()
    disagree = ok & (ap_pick != pw_pick)
    res = {
        "seasons": [int(d["season"].min()), int(d["season"].max())], "min_week": MIN_WEEK,
        "n_games": int(ok.sum()), "ap_right": float(ap_right), "power_right": float(pw_right),
        "n_disagree": int(disagree.sum()),
        "power_right_when_disagree": float((pw_pick[disagree] == home_won[disagree]).mean()),
        "n_both_ranked": int((ok & (d["home_ap"] < UNRANKED) & (d["away_ap"] < UNRANKED)).sum()),
    }
    res["power_right_when_disagree_ci90"] = wilson(res["power_right_when_disagree"], res["n_disagree"])
    picked = d[ok].assign(ap_ok=ap_pick[ok] == home_won[ok], pw_ok=pw_pick[ok] == home_won[ok],
                          both=(d.loc[ok, "home_ap"] < UNRANKED) & (d.loc[ok, "away_ap"] < UNRANKED),
                          gap=(d.loc[ok, "home_power"] - d.loc[ok, "away_power"]).abs())
    res.update(breakdown(picked))
    if sum(r["n"] for r in res["by_season"]) != res["n_games"] or res["disagree_close"]["n"] + res["disagree_clear"]["n"] != res["n_disagree"] \
            or res["both_ranked"]["n"] != res["n_both_ranked"]:
        raise SystemExit("polls: the breakdown does not add up to the headline counts")
    # Note: the power rating's two weights (efficiency vs. Elo) were fit on these seasons' games
    # (adjusted.py); its leave-one-season-out backtest is in metrics.json.
    (OUT / "polls.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
