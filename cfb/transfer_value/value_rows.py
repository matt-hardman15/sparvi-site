"""The private table behind the value study (TV-2): one row per offensive skill transfer who landed at an FBS program,
classes 2021 to 2025, with what was known about him (portal rating, last season's play, the level he left) and what he
did at the new school in his first and second seasons.

    python -m cfb.transfer_value.value_rows [--out FILE]      # about 15 minutes; player-level, never committed

Labels are the ones the portal models use (cfb/fit/labels.py): winning a role, playing above the average starter at his
level, and value over replacement (opponent-adjusted expected points above a backup, for the season). The 2026 season is
not read: its player outcomes belong to the sealed test of the player models (PLAN-cfb-models), so the 2025 class has no
second season here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.asof import Loader
from cfb.fit import labels as LB
from cfb.fit import model as M
from sparvi.config import RAW

ROWS = RAW / "cfb" / "transfer_value" / "value_rows.parquet"
CLASSES = [2021, 2022, 2023, 2024, 2025]
LAST = 2025
KEEP = ["player_id", "prev_id", "player", "group", "transfer_season", "team_from", "team_to", "dest_tier", "won_role",
        "above_average", "success", "played", "share", "volume", "vor"]


def cohort(L, t: int) -> pd.DataFrame:
    seasons = {s: M.season(L, s, M.done(LAST)) for s in range(t - 1, min(t + 1, LAST) + 1)}
    rosters, played = {s: d["roster"] for s, d in seasons.items()}, {s: d["played"] for s, d in seasons.items()}
    lab = LB.label(LB.transfers(rosters, t, M.portal(L, t, M.done(t)), played), seasons[t]["outcomes"])
    y = LB.follow(lab, rosters, {s: d["outcomes"] for s, d in seasons.items()}, min(t + 1, LAST), played)
    one = y[(y["year"] == 1) & y["prev_id"].notna()].copy()
    conf = seasons[t]["conf"]
    one = one[one["team_to"].isin(set(conf))]
    one["dest_tier"] = [LB.tier(x, t, conf) for x in one["team_to"]]
    one["player"] = one["firstName"].fillna("") + " " + one["lastName"].fillna("")
    one["prev_id"] = one["prev_id"].astype(str)
    one = one[KEEP]
    two = y[y["year"] == 2].set_index("player_id")
    one["year2_seen"] = t + 1 <= LAST
    one["stayed"] = one["player_id"].isin(two.index)
    for c in ("vor", "won_role"):
        one[f"{c}_2"] = one["player_id"].map(two[c])
    e = M.entrants(L, t, pd.Timestamp(f"{t}-08-15")).drop_duplicates("player_id").set_index("player_id")
    one["rating"], one["stars"], one["in_portal"] = one["prev_id"].map(e["rating"]), one["prev_id"].map(e["stars"]), one["prev_id"].isin(e.index)
    prior, c0 = seasons[t - 1]["outcomes"].drop_duplicates(["player_id", "group"]).set_index(["player_id", "group"]), seasons[t - 1]["conf"]
    key = pd.MultiIndex.from_arrays([one["prev_id"], one["group"]])
    for c in ("vor", "share", "won_role", "volume"):
        one[f"prior_{c}"] = prior[c].reindex(key).to_numpy()
    one["from_tier"] = [LB.tier(x, t - 1, c0) if x in c0 else "FCS or lower" for x in one["team_from"]]
    return one


def build() -> pd.DataFrame:
    L, out, moved = Loader(), [], {}
    for t in CLASSES:
        c = cohort(L, t)
        c["earlier_transfer"] = np.where([t - 2 >= CLASSES[0]] * len(c), c["prev_id"].isin(set().union(*[moved.get(s, set()) for s in (t - 1, t - 2)])), None)
        moved[t] = set(c["player_id"].astype(str)) | set(c["prev_id"])
        out.append(c)
        print(t, len(c), f"rated {c['rating'].notna().mean():.0%}, won a role {c['won_role'].mean():.0%}", flush=True)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROWS)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    build().to_parquet(a.out, index=False)
