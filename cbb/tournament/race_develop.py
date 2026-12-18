"""Development numbers for the conference title races (CBB-CONF-RACE, card models/cbb/conf_race), computed before its
test was registered and the way the backtest scores it (cbb/tournament/race.py).

    python -m cbb.tournament.race_develop    # writes cbb/tournament/output/race_development.json (aggregates only)

Seasons 2022 to 2025 through the development loader (refuses 2026 and later); 2021 only seeds 2022's prior. The spread
for season s is the ratings' margin misses on the development seasons before s (2022: its own games before January 1).

Also the chances' calibration (how often teams given each range won). Measures: the Brier score per team row (the harness's, gated), with the paired difference against each baseline and a
90% interval from resampling conference-seasons (2,000 draws, seed 7); and the Brier score summed over a conference's
teams, per race (one conference on one Monday), which reads more naturally.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from backtest import metrics
from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.ratings.develop import AS_OF, DevLoader
from cbb.tournament import race as R
from cbb.tournament.history import SEASONS, SEED_SEASON
from sparvi.config import ROOT

OUT = ROOT / "cbb" / "tournament" / "output" / "race_development.json"
BASELINES = ["coin", "leader"]


def build(loader) -> pd.DataFrame:
    g = M.load_games(loader, [SEED_SEASON, *SEASONS], pd.Timestamp(AS_OF))
    walk = M.walk(g, SEASONS, M.PUBLISHED)
    out = []
    for s in SEASONS:
        before = walk[walk["season"] < s] if s > SEASONS[0] else walk[(walk["season"] == s) & (walk["date"] < pd.Timestamp(f"{s}-01-01"))]
        out.append(R.rows(g[g["season"] <= s], R.conference_games(loader, s, AS_OF), s, S.fixed_from(before)["margin_sd"]))
    return pd.concat(out, ignore_index=True)


CAL_BINS = [0, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0]


def calibration(d: pd.DataFrame) -> list[dict]:
    """How often teams given each range of chances won the title (their mean final share), as the pages state it."""
    b = pd.cut(d["point"], CAL_BINS, include_lowest=True)
    return [{"lo": float(k.left) if i else 0.0, "hi": float(k.right), "rows": int(len(x)), "conferences": int(x["block"].nunique()),
             "predicted": round(float(x["point"].mean()), 4), "won": round(float(x["y"].mean()), 4)}
            for i, (k, x) in enumerate(d.groupby(b, observed=True))]


def summarize(d: pd.DataFrame) -> dict:
    def part(x):
        per_race = x.assign(**{c: (x[c] - x["y"]) ** 2 for c in ["point", *BASELINES]}).groupby(["block", "on"])[["point", *BASELINES]].sum()
        return {"rows": int(len(x)), "races": int(len(per_race)),
                "brier_per_team": {k: round(metrics.brier(x[c], x["y"]), 5) for k, c in [("model", "point"), *[(b, b) for b in BASELINES]]},
                "brier_per_race": {k: round(float(per_race[c].mean()), 4) for k, c in [("model", "point"), *[(b, b) for b in BASELINES]]}}
    d = d.reset_index(drop=True)
    paired = {b: metrics.paired_bootstrap(d, "brier", "point", b, "y", "block") for b in BASELINES}
    return {"seasons": SEASONS, "sims": R.SIMS, "conference_seasons": int(d["block"].nunique()), **part(d),
            "model_minus": {b: {"est": round(p["est"], 5), "ci90": [round(v, 5) for v in p["ci90"]]} for b, p in paired.items()},
            "calibration": calibration(d),
            "by_season": {str(k): part(x) for k, x in d.groupby("season")},
            "by_month": {k: part(x) for k, x in d.groupby("month", sort=False)}}


def main() -> None:
    doc = summarize(build(DevLoader()))
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    sys.exit(main())
