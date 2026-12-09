"""A share model for players who are back: development folds only (SHARE-LEVEL, Dec 9 2026).

    python -m cfb.research.share_back --trials 40        -> cfb/research/output/share_back.json (aggregates)

`cfb_player_share` 1.0.0 projects a player's share of his team's work next season with 0 for anyone who is on no team
or has no work, so the number for a returning starter averages over leaving. SHARE-EARLY measured what that does on
2025: quarterbacks who had held half their team's dropbacks were projected 36.7% and had 39.5%, but those who were
back were projected 43.3% and had 64.9%. Matt's rule (Dec 9 2026): a player with eligibility left who is not in the
portal is taken to be back. The number a room should show is then his share given that he is back.

This runs the registered search (same space, seed and number of trials as the share candidate's) on that question:
the rows are the share problem's rows for players who were on the same team the next season and had not filed a
portal entry by the decision date, the outcome is the same share, the baselines are the same three. It is a
development run: seasons 2022 to 2025, each predicted from the seasons before it. Nothing here is registered, no card
or gate changes, and nothing of the 2026 season is read (the ordinary sealed context).

Beside the search's own summary it tables, on the predicted test rows:

  level       by position and last season's share: projected against actual, the mean miss against carrying last
              season's share forward (players resampled), and how the outcomes split (under a tenth; the rest's median)
  rooms       what a program's projected shares add up to at a position, against what those players then had
  ranges      the 80% range made as the served one is (serve.py `_range_table`), each season against the others
  assumption  how the rule holds at the decision date: of players the store's estimate gives a season left and who
              had not filed, how many were back

The eligibility estimate undercounts seasons used (who.py), and the decision date of these rows is May 1, after both
windows; the board is read in December. Row-level tables stay in memory; the file holds counts and statistics.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os

import numpy as np
import pandas as pd

from cfb.research import search as S
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output" / "share_back.json"
EDGES = (0.10, 0.30, 0.50, 0.70)                        # last season's share
NAMES = ("under 10%", "10% to 30%", "30% to 50%", "50% to 70%", "70% and over")
MIN_CELL = 20
LOW = 0.10                                              # an outcome under this is "little or no work"
BOOT, SEED = 1000, 7
ELIG = ("who_seasons_left", "who_elig_left")            # the first the matrix has


def bucket(share: pd.Series) -> np.ndarray:
    return np.searchsorted(EDGES, share.fillna(0.0).to_numpy(float), side="right")


def back(d: pd.DataFrame) -> pd.Series:
    """The rows of the conditional problem: on a team last season, on that team the next, no entry filed by the date."""
    return (d["on_team_last_season"] == 1) & (d["y_stay"] == 1) & (d["who_portal_in"].astype(float).fillna(0.0) == 0)


def _miss_edge(g: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Mean absolute miss of the projection and of last season's share carried forward; the difference with players
    resampled (above zero: the projection misses by less)."""
    a, b = (g["y"] - g["pred"]).abs().to_numpy(float), (g["y"] - g["continues"]).abs().to_numpy(float)
    codes, n = pd.factorize(g["entity"])[0], g["entity"].nunique()
    da, db, cnt = np.bincount(codes, a, n), np.bincount(codes, b, n), np.bincount(codes, minlength=n).astype(float)
    pick = rng.integers(0, n, (BOOT, n))
    draws = db[pick].sum(1) / cnt[pick].sum(1) - da[pick].sum(1) / cnt[pick].sum(1)
    return {"miss_projected": round(float(a.mean()), 4), "miss_carried_forward": round(float(b.mean()), 4),
            "edge": round(float(b.mean() - a.mean()), 4), "edge_ci90": [round(float(np.quantile(draws, q)), 4) for q in (0.05, 0.95)]}


def level(t: pd.DataFrame, seed: int = SEED) -> list[dict]:
    """`t`: segment, entity, share_l1, continues, pred, y, held. One line a position and band of last season's share."""
    rng, out = np.random.default_rng(seed), []
    t = t.assign(band=bucket(t["share_l1"]))
    for seg, s in t.groupby("segment"):
        for k, name in [*enumerate(NAMES), (-1, "all")]:
            g = s if k < 0 else s[s["band"] == k]
            if len(g) < MIN_CELL:
                continue
            y = g["y"].to_numpy(float)
            rest = y[y >= LOW]
            out.append({"position": str(seg), "last_season": name, "n": int(len(g)), "players": int(g["entity"].nunique()),
                        "share_before": round(float(g["share_l1"].mean()), 4), "projected": round(float(g["pred"].mean()), 4),
                        "actual": round(float(y.mean()), 4), "projected_median": round(float(g["pred"].median()), 4),
                        "actual_median": round(float(np.median(y)), 4), "actual_under_a_tenth": round(float((y < LOW).mean()), 4),
                        "actual_median_of_the_rest": round(float(np.median(rest)), 4) if len(rest) else None,
                        "range_held": round(float(g["held"].mean()), 4), "range_width": round(float((g["hi"] - g["lo"]).mean()), 4),
                        **_miss_edge(g, rng)})
    return out


def rooms(t: pd.DataFrame) -> list[dict]:
    """`t` with `team` (last season's, FBS only): what a room's projections add to, and what those players then had."""
    out = []
    r = t.groupby(["season", "team", "segment"]).agg(n=("pred", "size"), projected=("pred", "sum"), actual=("y", "sum"), top=("pred", "max")).reset_index()
    for seg, g in r[r["n"] >= 3].groupby("segment"):
        q = lambda c, g=g: [round(float(x), 4) for x in np.quantile(g[c], [0.05, 0.25, 0.5, 0.75, 0.95])]      # noqa: E731
        out.append({"position": str(seg), "rooms": int(len(g)), "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95], "projected_sum": q("projected"),
                    "actual_sum": q("actual"), "largest_projection": q("top"), "projected_sum_over_one": round(float((g["projected"] > 1).mean()), 4)})
    return out


def assumption(a: pd.DataFrame) -> list[dict]:
    """`a`: every share row of the test seasons with segment, share_l1, y_stay, y_share, left (seasons the estimate
    gives him), filed. Of those the rule takes to be back, how many were."""
    out = []
    a = a.assign(band=bucket(a["share_l1"]), rule=(a["left"] > 0) & (a["filed"] == 0))
    for seg, s in a.groupby("segment"):
        for k, name in [*enumerate(NAMES), (-1, "all")]:
            g = s if k < 0 else s[s["band"] == k]
            r = g[g["rule"]]
            if len(r) < MIN_CELL:
                continue
            gone = g[(g["left"] <= 0) & (g["filed"] == 0)]
            out.append({"position": str(seg), "last_season": name, "n": int(len(g)), "taken_to_be_back": int(len(r)),
                        "were_back": round(float(r["y_stay"].mean()), 4), "actual_all_taken": round(float(r["y_share"].mean()), 4),
                        "actual_who_were_back": round(float(r.loc[r["y_stay"] == 1, "y_share"].mean()), 4),
                        "estimate_says_none_left": int(len(gone)),
                        "of_those_were_back": round(float(gone["y_stay"].mean()), 4) if len(gone) >= MIN_CELL else None})
    return out


def run(n_trials: int, seed: int = 1, log=print) -> dict:
    from cfb.research import matrix_problems as MP
    from cfb.research import serve, store, targets
    from cfb.research.groups import context as C
    from cfb.research.groups import destination as D
    store.load_groups()
    ctx = store.Ctx()
    d = MP.frames(targets.VAULT - 1, ctx=ctx)
    elig = next((c for c in ELIG if c in d.columns), None)
    if elig is None or "who_portal_in" not in d.columns:
        raise SystemExit(f"the matrix has no eligibility or portal column ({ELIG}, who_portal_in)")
    a = d.loc[(d["on_team_last_season"] == 1) & d["y_stay"].notna() & d["y_share"].notna() & d["season"].isin(MP.TEST),
              ["season", "segment", "share_l1", "y_stay", "y_share"]].assign(
        left=d[elig].astype(float), filed=d["who_portal_in"].astype(float).fillna(0.0))
    a = a[a["left"].notna()]
    keep = back(d)
    log(f"share rows {int((d['on_team_last_season'] == 1).sum()):,}; back with no entry filed {int(keep.sum()):,}")
    p = dataclasses.replace(MP.share(d[keep]), name="share_back")
    del d
    r = S.run(p, n_trials, seed, log=log)
    pred = r["_predictions"]
    t = p.rows.loc[pred.index, ["season", "segment", "entity", "share_l1", "continues", "y"]].assign(pred=pred.to_numpy(float))
    t["err"] = t["y"] - t["pred"]
    t["lo"], t["hi"] = np.nan, np.nan
    for s in sorted(t["season"].unique()):                      # each season against a table from the others, as serve.ranges
        i = (t["season"] == s).to_numpy()
        t.loc[i, "lo"], t.loc[i, "hi"] = serve.range_of(serve._range_table(t[~i]), t.loc[i, "segment"], t.loc[i, "pred"])
    t["held"] = (t["y"] >= t["lo"]) & (t["y"] <= t["hi"])
    parts = []
    for s in sorted(int(x) for x in t["season"].unique()):
        x = t[t["season"] == s]
        team = pd.Series(x["entity"].map(C.team_in(ctx, s - 1)).to_numpy(), index=x.index, dtype=object)
        cls = D._class(C.levels(ctx, s - 1))
        parts.append(x.assign(team=team)[team.map(cls).isin(["g5", "power"]).to_numpy()])
    return {"problem": "share_back", "development_only": True, "seasons": [int(s) for s in sorted(t["season"].unique())],
            "eligibility_column": elig, "search": r["summary"], "level": level(t), "rooms": rooms(pd.concat(parts)),
            "range_table": serve._range_table(t), "range_held": round(float(t["held"].mean()), 4), "assumption": assumption(a),
            "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    a = ap.parse_args()
    from cfb.research import vault as V
    res = run(a.trials, log=lambda s: print(s, flush=True))
    OUT.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
