"""DEF-PROJ, Phase 0 (PLAN-defense.md): what the record holds for a defenders' projection, counted before the
projection is registered or fitted. Writes cfb/defense/output/proj_phase0.json (aggregates only).

Counts and nothing else: no rate of one season is set beside a rate of another here, so nothing in this file is a
fit or a look at how well one season predicts the next. Seasons 2016 to 2025 (outcome seasons 2018 to 2025, the first
with two seasons before it on file). The 2026 season is the projection's clean test and is refused.

    rows       each outcome season t: players who are regulars in t-1 and t with a position (the rows a projection is
               scored on), how many of them also have a regular season t-2, how many changed teams, how many changed
               position, and the movers by the change in level (FCS 0, Group of Five 1, Power 2). By level too: the
               regulars a season has at each level, and where movers came from and went, because most portal entrants
               with a profile played below FBS and a projection can only learn from moves the record holds
    positions  movers by position, over the outcome seasons together
    one_prior  the share of rows with no regular season t-2: what the two-season form has to handle

    python -m cfb.defense.proj_phase0
"""
from __future__ import annotations

import json

import pandas as pd

from backtest.asof import Loader
from cfb.defense import engine as G
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "defense" / "output"
SEASONS = tuple(range(2016, 2026))
OUTCOMES = SEASONS[2:]
REFUSED = (2026,)
LEVEL = {"FCS": 0, "G5": 1, "Power": 2}


def as_of(s: int) -> pd.Timestamp:
    if s in REFUSED or s not in SEASONS:
        raise ValueError(f"season {s} is not read here")
    return pd.Timestamp(s + 1, 3, 1)


def regulars(L, s: int, settings: G.Settings) -> pd.DataFrame:
    """One row a regular with a position in season s: pid, pos, team, level. No rate leaves this function."""
    p = G.season_profile(L, s, as_of(s), settings)
    return p[p["regular"]].drop_duplicates("pid").set_index("pid")[["pos", "team", "level"]]


def main() -> None:
    L, settings = Loader(), G.load_settings()
    reg = {s: regulars(L, s, settings) for s in SEASONS}
    rows, by_pos = {}, pd.Series(dtype="int64")
    for t in OUTCOMES:
        cur, prev, before = reg[t], reg[t - 1], reg[t - 2]
        d = prev.join(cur, how="inner", lsuffix="_p")
        mover = d["team"] != d["team_p"]
        two = d.index.isin(before.index)
        step = (d["level"].map(LEVEL) - d["level_p"].map(LEVEL))[mover]
        rows[t] = {"regulars": int(len(cur)), "regular_in_both": int(len(d)), "with_a_second_season_before": int(two.sum()),
                   "changed_position": int((d["pos"] != d["pos_p"]).sum()),
                   "movers": int(mover.sum()), "movers_with_a_second_season_before": int((mover & two).sum()),
                   "regulars_by_level": {k: int(v) for k, v in cur["level"].value_counts().sort_index().items()},
                   "regular_in_both_by_level_before": {k: int(v) for k, v in d["level_p"].value_counts().sort_index().items()},
                   "movers_by_level_before_and_after": {f"{a} to {b}": int(v) for (a, b), v in
                                                        d[mover].groupby(["level_p", "level"]).size().items()},
                   "movers_by_level_change": {f"{int(k):+d}": int(v) for k, v in step.value_counts().sort_index().items()},
                   "movers_with_no_level": int(step.isna().sum())}
        by_pos = by_pos.add(d.loc[mover, "pos_p"].value_counts(), fill_value=0)
    both = sum(r["regular_in_both"] for r in rows.values())
    mv = sum(r["movers"] for r in rows.values())
    out = {"seasons": [SEASONS[0], SEASONS[-1]], "outcome_seasons": [OUTCOMES[0], OUTCOMES[-1]], "not_read": list(REFUSED),
           "rows": rows,
           "totals": {"regular_in_both": int(both), "movers": int(mv),
                      "one_prior_share": round(1 - sum(r["with_a_second_season_before"] for r in rows.values()) / both, 4),
                      "one_prior_share_movers": round(1 - sum(r["movers_with_a_second_season_before"] for r in rows.values()) / mv, 4)},
           "movers_by_position": {p: int(by_pos.get(p, 0)) for p in G.POSITIONS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "proj_phase0.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
