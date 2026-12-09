"""The share procedure read in December, scored on a finished season (SHARE-EARLY).

    python -m cfb.research.share_early --table                                   # step 1: the ranges a December reading would have had
    python -m cfb.research.share_early --dates 2024-12-03,2024-12-08,2024-12-20,2025-01-15      # step 2: the readings, scored
    python -m cfb.research.share_early --report                                  # review/cfb-models/share_early.md, from the two files

The share candidate's one clean test scored predictions made as of May 1, after the spring transfer window. The board
reads the model in December: `cfb_player_share` was refitted as of December 3, 2026 and scores rows built each day
after. That reading had never been scored. This does it one season back, where the outcomes are finished and nothing
sealed is involved: season 2025 is predicted by the registered procedure (same space, seed and number of trials) run
as of the first date given, in December 2024, and the fitted trials then score that season's rows as built on each
later date, the way the board's daily job does (cfb/portal/room.py). Each reading is set against what happened in 2025
and against the three registered baselines as they would have been computed that day, and beside the May 1 reading of
the same season (the freeze rehearsal's trials, on record).

A portal entry's destination has no date in the source and is overwritten, so rows built "as of" an early date hold
commitments made later. Each date is therefore read twice, as the fit's early serving was (serve.py `early`): with the
destinations the source shows now, and with none known. The truth on the day lay between the two.

Three further questions, all on the same predictions:

  level    The board's projected shares read low for a returning starter. By position and by last season's role
           (cfb/research/groups/own.py `STARTER`): what was projected, what happened, and what happened to those who
           stayed with their team.
  rooms    The page lists a program's room in order of projected share. The registered measure compares players across
           every team; this is the order inside one team's room at a position, for the players the page would have
           listed (at an FBS program, not in the portal by that date).
  ranges   How often the 80% range held, with a table made from the seasons before 2025 only (step 1), and with the
           published table (which learned from the May 1 reading of 2025 itself, so it is not a clean check here).

What this is not: a clean test. Season 2025 was a development season of the search (the space of trials was written
with it in view), so the level of every score here is flattering in the way a development score is. The comparison it
supports is December against May on the same season, and the model against the baselines on the same rows.

Nothing of the 2026 season is read: every date must fall between the end of the 2024 regular season and the 2025
decision date, and the contexts are the ordinary sealed ones. Row-level tables stay in data/raw/cfb/research/; the
two JSON files hold counts and statistics.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys

import numpy as np
import pandas as pd

from cfb.research import search as S
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output"
RECORD = OUT / "share_early.json"
TABLE = OUT / "share_early_table.json"
PUBLISHED_TABLE = OUT / "serve_ranges_share.json"
MAY_RECORD = OUT / "rehearsal_share.json"
DOC = ROOT / "review" / "cfb-models" / "share_early.md"
NAME = "share"
VIEWS = ("as_the_source_shows", "no_destination_known")
SAME_AS_RECORD = 0.005             # the May 1 reading rebuilt here against the rehearsal on record (rank correlation within position)
MIN_ROOM = 3                       # players in a room for its order to be scored
SHOWN = 8                          # the page lists this many (cfb/portal/room.py TOP)
ROOM_BOOT, ROOM_SEED = 2000, 7
ROLES = ("starter", "rotation", "other")


# ---- pieces that work on a scored table (no context; tests/test_cfb_share_early.py) ------------------------------------
def component(rows: pd.DataFrame, baselines: list[str], season: int) -> dict:
    """The registered component test on a reading: `rows` holds entity, segment, prediction, y and each baseline."""
    from cfb.research import vault as V
    y = pd.Series(rows["y"].to_numpy(float), index=rows["entity"].astype(str).to_numpy())
    out = V.component({"baselines": baselines}, rows.drop(columns=["y"]).assign(entity=rows["entity"].astype(str)), y[~y.index.duplicated()], season)
    out.pop("passed", None)                      # nothing is registered here: the scores are set side by side, no gate is applied
    return out


def roles(rows: pd.DataFrame, floors: dict[str, tuple[float, float]]) -> np.ndarray:
    """Each row's role last season from his share then: starter, rotation or other (`floors`: position -> the two cuts)."""
    hi = rows["segment"].map({k: v[0] for k, v in floors.items()}).to_numpy(float)
    lo = rows["segment"].map({k: v[1] for k, v in floors.items()}).to_numpy(float)
    s = rows["share_l1"].to_numpy(float)
    return np.where(s >= hi, "starter", np.where(s >= lo, "rotation", "other"))


def _cell(g: pd.DataFrame) -> dict:
    p = g["prediction"].clip(0, 1)
    out = {"n": int(len(g)), "projected": round(float(p.mean()), 4), "actual": round(float(g["y"].mean()), 4),
           "last_season": round(float(g["share_l1"].mean()), 4), "projected_median": round(float(p.median()), 4),
           "actual_median": round(float(g["y"].median()), 4)}
    known = g[g["stay"].notna()]
    if len(known):
        out["stayed"] = round(float(known["stay"].mean()), 4)
    for label, d in (("who_stayed", g[g["stay"] == 1]), ("who_did_not", g[g["stay"] == 0])):
        if len(d) >= 10:
            out[label] = {"n": int(len(d)), "projected": round(float(d["prediction"].clip(0, 1).mean()), 4), "actual": round(float(d["y"].mean()), 4),
                          "actual_median": round(float(d["y"].median()), 4), "last_season": round(float(d["share_l1"].mean()), 4)}
    return out


def level(rows: pd.DataFrame, floors: dict[str, tuple[float, float]]) -> dict:
    """Projected against actual, by position and last season's role. `rows`: segment, prediction, y, share_l1, stay
    (1 he was on the same team, 0 he was not, missing when unknown). A cell under 10 players is left out."""
    d = rows.assign(role=roles(rows, floors))
    out = {}
    for seg, g in d.groupby("segment"):
        out[str(seg)] = {"all": _cell(g), **{r: _cell(x) for r in ROLES for x in [g[g["role"] == r]] if len(x) >= 10}}
    return out


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    return S.spearman(a, b)


def rooms(rows: pd.DataFrame, shown: int = SHOWN, boot: int = ROOM_BOOT, seed: int = ROOM_SEED) -> dict:
    """The order inside a room. `rows`: team, segment, prediction, share_l1, y, for the players a room's list is drawn
    from. A room is a team and position with MIN_ROOM players or more; the page shows its first `shown` by projected
    share, and those are the players ordered here. Per position: the mean rank correlation of the projected share with
    what happened inside a room (rooms weighted by their players), the same for last season's share, the edge with
    rooms resampled, and how the player listed first fared."""
    out = {}
    for seg, d in rows.groupby("segment"):
        per = []
        for _, g in d.groupby("team"):
            if len(g) < MIN_ROOM:
                continue
            g = g.sort_values(["prediction", "entity"], ascending=[False, True], kind="stable").head(shown)
            y, p, s = g["y"].to_numpy(float), g["prediction"].to_numpy(float), g["share_l1"].to_numpy(float)
            first, was = 0, int(np.argmax(s))                     # listed first by the model; last season's leader
            per.append({"n": len(g), "model": _rho(p, y), "last": _rho(s, y),
                        "first_led": float(y[first] >= y.max() and y.max() > 0), "last_leader_led": float(y[was] >= y.max() and y.max() > 0),
                        "first_projected": float(np.clip(p[first], 0, 1)), "first_actual": float(y[first]), "first_last_season": float(s[first]),
                        "first_stayed": float(g["stay"].iloc[first]) if "stay" in g and pd.notna(g["stay"].iloc[first]) else np.nan})
        if len(per) < 10:
            continue
        r = pd.DataFrame(per)
        w = r["n"].to_numpy(float)

        def mean(col: str, idx: np.ndarray, r=r, w=w) -> float:
            v = r[col].to_numpy(float)[idx]
            ok = ~np.isnan(v)
            return float(np.average(v[ok], weights=w[idx][ok])) if ok.any() else float("nan")
        everything = np.arange(len(r))
        rng = np.random.default_rng(seed)
        draws = np.empty(boot)
        for i in range(boot):
            pick = rng.integers(0, len(r), len(r))
            draws[i] = mean("model", pick) - mean("last", pick)
        stayed = r[r["first_stayed"] == 1]
        out[str(seg)] = {
            "rooms": int(len(r)), "players": int(r["n"].sum()),
            "order_model": round(mean("model", everything), 4), "order_last_season": round(mean("last", everything), 4),
            "edge": {"est": round(mean("model", everything) - mean("last", everything), 4),
                     "ci90": [round(float(np.nanquantile(draws, 0.05)), 4), round(float(np.nanquantile(draws, 0.95)), 4)]},
            "listed_first_led_the_room": round(float(r["first_led"].mean()), 4),
            "last_seasons_leader_led_the_room": round(float(r["last_leader_led"].mean()), 4),
            "listed_first": {"projected": round(float(r["first_projected"].mean()), 4), "projected_median": round(float(r["first_projected"].median()), 4),
                             "actual": round(float(r["first_actual"].mean()), 4), "actual_median": round(float(r["first_actual"].median()), 4),
                             "last_season": round(float(r["first_last_season"].mean()), 4),
                             "stayed": round(float(r["first_stayed"].mean()), 4) if r["first_stayed"].notna().any() else None},
            "listed_first_who_stayed": None if len(stayed) < 10 else {
                "rooms": int(len(stayed)), "projected": round(float(stayed["first_projected"].mean()), 4),
                "projected_median": round(float(stayed["first_projected"].median()), 4),
                "actual": round(float(stayed["first_actual"].mean()), 4), "actual_median": round(float(stayed["first_actual"].median()), 4)}}
    return out


def held(rows: pd.DataFrame, table: dict, floors: dict[str, tuple[float, float]]) -> dict:
    """How often the range from `table` (serve.py `_range_table`) held the outcome, and how wide it was."""
    from cfb.research import serve as SV
    lo, hi = SV.range_of(table, rows["segment"], rows["prediction"])
    y = rows["y"].to_numpy(float)
    d = pd.DataFrame({"segment": rows["segment"].astype(str).to_numpy(), "role": roles(rows, floors), "in": (y >= lo) & (y <= hi), "width": hi - lo})
    d = d[~np.isnan(lo)]
    return {"rows": int(len(d)), "all": round(float(d["in"].mean()), 4), "mean_width": round(float(d["width"].mean()), 4),
            "by_position": {str(k): round(float(v), 4) for k, v in d.groupby("segment")["in"].mean().items()},
            "by_role": {str(k): {"n": int(len(g)), "held": round(float(g["in"].mean()), 4), "mean_width": round(float(g["width"].mean()), 4)}
                        for k, g in d.groupby("role")}}


def reading(rows: pd.DataFrame, baselines: list[str], season: int, floors: dict, tables: dict[str, dict], listed: pd.Series | None = None) -> dict:
    """Everything said of one reading. `rows`: entity, segment, prediction, the baselines, share_l1, team, y, stay, for
    the players with an outcome. `listed`: which rows a room's list is drawn from (at an FBS program, not in the portal)."""
    rows = rows.reset_index(drop=True)
    out = component(rows[["entity", "segment", "prediction", *baselines, "y"]], baselines, season)
    out["level"] = level(rows, floors)
    if listed is not None:
        out["rooms"] = rooms(rows[np.asarray(listed, dtype=bool)])
    out["ranges"] = {k: held(rows, t, floors) for k, t in tables.items()}
    return out


# ---- step 1: the table of ranges from the seasons before the one scored -------------------------------------------------
def table(n_trials: int, seed: int = 1, log=print) -> dict:
    """serve.py `ranges` one season back: the search's errors on its test seasons before the scored season, tabled by
    position and third of the prediction. What a table made in December of that year could have held."""
    from cfb.research import matrix_problems as MP
    from cfb.research import serve as SV
    from cfb.research import store, targets
    v = targets.VAULT - 1
    store.load_groups()
    p = MP.BUILDERS[NAME](MP.frames(v - 1, ctx=store.Ctx()))
    r = S.run(p, n_trials, seed, log=log)
    pred = r["_predictions"]
    d = p.rows.loc[pred.index, ["season", "segment", "y"]].assign(pred=pred.to_numpy(float))
    d = d[d["y"].notna()]
    d["err"] = d["y"].to_numpy(float) - d["pred"].to_numpy(float)
    d["held"] = False
    for s in sorted(d["season"].unique()):
        i = (d["season"] == s).to_numpy()
        lo, hi = SV.range_of(SV._range_table(d[~i]), d.loc[i, "segment"], d.loc[i, "pred"])
        d.loc[i, "held"] = (d.loc[i, "y"].to_numpy(float) >= lo) & (d.loc[i, "y"].to_numpy(float) <= hi)
    return {"problem": NAME, "space": p.space["name"], "seed": seed, "trials": n_trials, "scored_season": v,
            "level": round(SV.RANGE_LEVEL[1] - SV.RANGE_LEVEL[0], 2), "seasons": [int(s) for s in sorted(d["season"].unique())], "rows": int(len(d)),
            "selected": r["summary"]["selected"], "selected_within": r["summary"]["selected_within"], "table": SV._range_table(d),
            "held_out": {"all": round(float(d["held"].mean()), 4),
                         "by_position": {str(k): round(float(x), 4) for k, x in d.groupby("segment")["held"].mean().items()},
                         "by_season": {str(int(k)): round(float(x), 4) for k, x in d.groupby("season")["held"].mean().items()}},
            "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}


# ---- step 2: the readings ------------------------------------------------------------------------------------------------
def _said(log):
    def said(m: str) -> None:                       # flushed: a lost runner takes a buffered log with it
        log(m)
        sys.stdout.flush()
    return said


def _problem(last: int, as_of: pd.Timestamp, folder) -> tuple[S.Problem, pd.DataFrame, int]:
    """refit.py `prepared` without the feature build (the folder is already made): the problem through `last` read as
    of `as_of`, and the next season's rows."""
    from cfb.research import freeze as F
    from cfb.research import refit as R
    with R.rolled(last, as_of) as ctx:
        p, rows = R.problem_and_rows(NAME, ctx, last, folder)
        ctx._memo.clear()
    del ctx
    gc.collect()
    if int(p.rows["season"].max()) != last:
        raise RuntimeError(f"the problem's newest outcome season is {int(p.rows['season'].max())}, not {last}")
    rows, added = F.aligned(p, rows)
    return p, rows, added


def run(dates: list[pd.Timestamp], n_trials: int, seed: int = 1, log=print) -> dict:
    from cfb.research import matrix_problems as MP
    from cfb.research import refit as R
    from cfb.research import serve as SV
    from cfb.research import store, targets
    from cfb.research import vault as V
    from cfb.research.groups import context as C
    from cfb.research.groups import destination as D
    from cfb.research.groups import own
    said = _said(log)
    v = targets.VAULT - 1
    last = v - 1
    dates = sorted(pd.Timestamp(d) for d in dates)
    first_day, decision = pd.Timestamp(f"{last}-12-01"), pd.Timestamp(f"{v}-05-01")
    for d in dates:
        if not first_day <= d < decision:
            raise SystemExit(f"{d.date()} is not a date between {first_day.date()} and the {v} decision date: this scores the {v} season read early, nothing else")
    floors = {pg: own.STARTER[o] for pg, o in D.OPP_OF.items()}
    tables = {}
    if TABLE.exists():
        t = json.loads(TABLE.read_text(encoding="utf-8"))
        if t["scored_season"] != v or max(t["seasons"]) >= v:
            raise RuntimeError(f"{TABLE.name} is not a table from the seasons before {v}")
        tables["from_earlier_seasons"] = t["table"]
    tables["published"] = json.loads(PUBLISHED_TABLE.read_text(encoding="utf-8"))["table"]

    # What happened in the scored season, and the May 1 reading (the freeze rehearsal's trials, fitted as it fits them).
    store.load_groups()
    ctx = store.Ctx()
    p = MP.BUILDERS[NAME](MP.frames(v, ctx=ctx))
    base = list(p.baselines)
    o = targets.outcomes(ctx, v)
    o.index = o.index.astype(str)
    o = o[~o.index.duplicated()]
    team_final = C.team_in(ctx, last).copy()
    team_final.index = team_final.index.astype(str)
    filed_may = set(D.entries(ctx, v)["player_id"].dropna().astype(str))          # in the portal by the decision date
    fbs = set(D._class(C.levels(ctx, last)).loc[lambda c: c.isin(["g5", "power"])].index)
    rec = json.loads(MAY_RECORD.read_text(encoding="utf-8"))["rehearsal"]
    if rec["season"] != v:
        raise RuntimeError(f"the freeze rehearsal on record is season {rec['season']}, not {v}")
    may_selected = [int(n) for n in rec["selected"]]
    may_rows = p.rows[p.rows["season"] == v].reset_index(drop=True)
    may_model = SV.fitted(dataclasses.replace(p, rows=p.rows[p.rows["season"] < v]), may_selected, seed, v)
    may_pred = SV.apply(may_model, may_rows)
    del p, may_model, ctx
    gc.collect()

    def dressed(rows: pd.DataFrame, pred: np.ndarray, team: pd.Series) -> pd.DataFrame:
        e = rows["entity"].astype(str)
        d = pd.DataFrame({"entity": e.to_numpy(), "segment": rows["segment"].astype(str).to_numpy(), "season": v, "prediction": pred,
                          **{b: rows[b].to_numpy(float) for b in base}, "share_l1": rows["share_l1"].to_numpy(float),
                          "team": e.map(team[~team.index.duplicated()]).to_numpy(), "y": e.map(o["y_share"]).to_numpy(float),
                          "stay": e.map(o["y_stay"]).to_numpy(float)})
        return d
    may = dressed(may_rows, may_pred, team_final)
    del may_rows
    may_scored = may[may["y"].notna()]
    out = {"season": v, "trials": n_trials, "seed": seed, "starter_floors": {k: list(x) for k, x in floors.items()}, "shown": SHOWN,
           "tables": {k: ("cfb/research/output/" + (TABLE if k == "from_earlier_seasons" else PUBLISHED_TABLE).name) for k in tables},
           "fbs_programs": len(fbs),
           "may": {"selected": may_selected, "rows": int(len(may)), "rehearsal_on_record_within": rec["within"],
                   "entered_by_the_date": len(filed_may & set(may["entity"])),
                   **reading(may_scored, base, v, floors, tables, may_scored["team"].isin(fbs) & ~may_scored["entity"].isin(filed_may))},
           "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}
    said(f"season {v}: May 1 reading within {out['may']['within']} (on record {rec['within']}), {out['may']['rows_scored']:,} rows")
    if abs(out["may"]["within"] - rec["within"]) > SAME_AS_RECORD:
        raise RuntimeError(f"the May 1 reading rebuilt here scores {out['may']['within']}, the rehearsal on record {rec['within']}: not the same reading; nothing is written")

    # The December refit: the registered procedure as of the first date, then its trials kept as fitted models.
    d0 = dates[0]
    folder0 = R.PRIVATE / f"share_early_{v}_{d0.date()}_{VIEWS[0]}"
    R.features_apart(last, d0, folder0)
    p0, rows0, added = _problem(last, d0, folder0)
    learned = int((p0.rows["season"] == last).sum())
    said(f"refit as of {d0.date()}: {len(p0.rows):,} rows to learn from, {len(rows0):,} of season {v}{S._peak()}")
    fz = S.freeze(p0, rows0, n_trials, seed, log=said, season=v, consume=True)
    selected = [int(n) for n in fz["summary"]["selected"]]
    refit_pred = fz["_predictions"]
    del p0, rows0, fz
    gc.collect()
    p0, rows0, _ = _problem(last, d0, folder0)
    model = SV.fitted(p0, selected, seed, v)
    again = pd.Series(SV.apply(model, rows0), index=rows0["entity"].astype(str).to_numpy())
    was = pd.Series(refit_pred["prediction"].to_numpy(float), index=refit_pred["entity"].astype(str).to_numpy())
    gap = float(np.max(np.abs(again.reindex(was.index).to_numpy() - was.to_numpy())))
    out["refit"] = {"as_of": str(d0.date()), "selected": selected, "same_trials_as_may": sorted(selected) == sorted(may_selected),
                    "trained_on": model["trained_on"], "rows": model["rows"], "learned_rows_of_newest_season": learned, "inputs": len(model["inputs"]),
                    "inputs_absent": added, "games": V.games_on_file(last, d0),
                    "fitted_trials_against_the_refit_largest_difference": gap}
    said(f"refit as of {d0.date()}: trials {selected} (May 1: {may_selected}); fitted trials against the refit, largest difference {gap:.2e}")
    if not gap <= SV.MAX_DIFFERENCE:
        raise RuntimeError(f"the fitted trials do not give the refit's predictions (largest difference {gap}); nothing is written")
    del p0, rows0, refit_pred
    gc.collect()

    may_by = may.set_index("entity")
    out["dates"] = {}
    for day in dates:
        res = {}
        for view in VIEWS:
            loader = None
            if view == "no_destination_known":
                loader = SV.NoDestinations()
                loader.window = v
            folder = R.PRIVATE / f"share_early_{v}_{day.date()}_{view}"
            if not (folder / f"features_{v}.parquet").exists():
                R.features_apart(last, day, folder, loader)              # in its own process: the memory comes back
            with R.rolled(last, day, loader) as cx:
                rows = MP.vault_rows(NAME, v, cx, features=folder)
                team = C.team_in(cx, last).copy()
                team.index = team.index.astype(str)
                e = D.entries(cx, v)
                filed = set(e["player_id"].dropna().astype(str))
                named = int((e["player_id"].notna() & e["destination"].notna()).sum())
                cx._memo.clear()
            del cx
            gc.collect()
            absent = [c for c in model["inputs"] if c not in rows.columns]
            if absent:                                                   # an input the season does not have is missing for every row, as in a freeze
                rows = pd.concat([rows, pd.DataFrame(np.nan, index=rows.index, columns=absent)], axis=1)
            d = dressed(rows, SV.apply(model, rows), team)
            del rows
            scored = d[d["y"].notna()].reset_index(drop=True)
            listed = scored["team"].isin(fbs) & ~scored["entity"].isin(filed)
            both = scored[scored["entity"].isin(may_by.index)]
            mp = may_by.loc[both["entity"]]
            by_seg = [S.spearman(g["prediction"].to_numpy(float), may_by.loc[g["entity"], "prediction"].to_numpy(float))
                      for _, g in both.groupby("segment") if len(g) >= 20]
            same = mp.reset_index()[["entity", "segment", "prediction", *base, "y"]]
            r = reading(scored, base, v, floors, tables, listed)
            r.update({"rows": int(len(d)), "inputs_absent": len(absent), "entered_by_the_date": len(filed & set(d["entity"])),
                      "entries_naming_a_program": named, "listed_in_a_room": int(listed.sum()),
                      "in_the_may_reading": int(len(both)), "not_in_the_may_reading": int(len(scored) - len(both)),
                      "may_rows_not_here": int((~may_scored["entity"].isin(scored["entity"])).sum()),
                      "rank_correlation_with_may": round(S.spearman(both["prediction"].to_numpy(float), mp["prediction"].to_numpy(float)), 4),
                      "rank_correlation_with_may_within_position": round(float(np.mean(by_seg)), 4) if by_seg else None,
                      "mean_absolute_difference_from_may": round(float(np.mean(np.abs(both["prediction"].to_numpy(float) - mp["prediction"].to_numpy(float)))), 4),
                      "on_the_same_rows": {"here": component(both[["entity", "segment", "prediction", *base, "y"]], base, v),
                                           "may": component(same, base, v)}})
            res[view] = r
            said(f"{day.date()} {view}: {r['rows_scored']:,} rows, within {r['within']} (May 1 on the same rows {r['on_the_same_rows']['may']['within']}), "
                 f"{r['entered_by_the_date']:,} in the portal{S._peak()}")
            del d, scored, both, mp
            gc.collect()
        out["dates"][str(day.date())] = res
    return out


# ---- the report ----------------------------------------------------------------------------------------------------------
POSITION = {"QB": "Quarterbacks", "RB": "Running backs", "WR": "Wide receivers", "TE": "Tight ends"}
VIEW = {"as_the_source_shows": "destinations as the source shows them now", "no_destination_known": "no destination known"}
BASELINE = {"continues": "last season's share", "three_season": "three seasons' share", "translated": "share adjusted for a move"}


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def report(o: dict, t: dict | None) -> str:
    v, base = o["season"], list(next(iter(next(iter(o["dates"].values())).values()))["baselines"])
    first = min(o["dates"])
    L = [f"# The share model read in December, scored on {v} (SHARE-EARLY)", "",
         "*Written by `python -m cfb.research.share_early --report` from `cfb/research/output/share_early.json` and "
         f"`share_early_table.json`. Season {v} only; no outcome of the sealed season is involved.*", "",
         f"The share candidate's clean test scored predictions made as of May 1. The board reads the model in December. Here the registered "
         f"procedure ({o['trials']} trials, seed {o['seed']}) is run as of {o['refit']['as_of']} (finished games on file through "
         f"{o['refit']['games']['last']}), its three selected trials are kept as fitted models, and they score the {v} season's rows as built on "
         f"each date below, the way the board's daily job does. Season {v} was a development season of the search, so the level of these scores "
         "is a development score's; what they support is December against May on the same season, and the model against the baselines on the same rows.", "",
         f"Trials selected as of {o['refit']['as_of']}: {o['refit']['selected']}; on May 1: {o['may']['selected']} "
         f"({'the same three' if o['refit']['same_trials_as_may'] else 'not the same three'}). The May 1 reading rebuilt here scores "
         f"{o['may']['within']:.4f} on {o['may']['rows_scored']:,} players (the rehearsal on record: {o['may']['rehearsal_on_record_within']:.4f}).", "",
         "## Rank correlation within position group", "",
         "Each date is read twice: a portal entry's destination has no date in the source, so rows built for an early date hold commitments made "
         "later. The truth on the day lay between the two readings.", "",
         "| Read as of | Destinations | Players | Model | " + " | ".join(BASELINE[b].capitalize() for b in base) + " | Smallest edge (90% interval) | May 1, same players | Rank correlation with May 1 |",
         "|---|---|---:|---:|" + "---:|" * len(base) + "---|---:|---:|"]
    for day, views in o["dates"].items():
        for view, r in views.items():
            b = min(r["baselines"], key=lambda k: r["baselines"][k]["edge"]["est"])
            e = r["baselines"][b]["edge"]
            L.append(f"| {day} | {VIEW[view]} | {r['rows_scored']:,} | {r['within']:.4f} | " + " | ".join(f"{r['baselines'][k]['within']:.4f}" for k in base)
                     + f" | {e['est']:+.4f} ({e['ci90'][0]:+.4f} to {e['ci90'][1]:+.4f}), {BASELINE[b]} | {r['on_the_same_rows']['may']['within']:.4f} | "
                     f"{r['rank_correlation_with_may_within_position']:.4f} |")
    m = o["may"]
    b = min(m["baselines"], key=lambda k: m["baselines"][k]["edge"]["est"])
    L.append(f"| May 1, {v} | as filed by then | {m['rows_scored']:,} | {m['within']:.4f} | " + " | ".join(f"{m['baselines'][k]['within']:.4f}" for k in base)
             + f" | {m['baselines'][b]['edge']['est']:+.4f} ({m['baselines'][b]['edge']['ci90'][0]:+.4f} to {m['baselines'][b]['edge']['ci90'][1]:+.4f}), {BASELINE[b]} | | |")
    L += ["", "Of the players scored here, those in the portal by each date; and the entries filed by the date, at any position, that name a program in the source today:", "",
          "| Read as of | Scored players in the portal | Entries at any position naming a program | Players not in the May 1 reading | May 1 players not in this one |", "|---|---:|---:|---:|---:|"]
    for day, views in o["dates"].items():
        r = views[VIEWS[0]]
        L.append(f"| {day} | {r['entered_by_the_date']:,} | {r['entries_naming_a_program']:,} | {r['not_in_the_may_reading']:,} | {r['may_rows_not_here']:,} |")

    L += ["", "## The level: projected against what happened", "",
          f"Read as of {first} ({VIEW[VIEWS[1]]}). A starter held at least the starter's share of his team's work last season "
          f"({', '.join(f'{k} {_pct(x[0])}' for k, x in o['starter_floors'].items())}); the rotation cut is "
          f"{', '.join(f'{k} {_pct(x[1])}' for k, x in o['starter_floors'].items())}. Shares are means over players; a projected share averages over leaving, "
          "injury and losing the job, so it is compared both with everyone and with those who were on the same team the next season.", "",
          "| Position | Role last season | Players | Last season | Projected | Actual | Stayed | Projected, who stayed | Actual, who stayed | Actual, who did not |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lv = o["dates"][first][VIEWS[1]]["level"]
    for seg in POSITION:
        for role in ("starter", "rotation", "other", "all"):
            c = lv.get(seg, {}).get(role)
            if not c:
                continue
            s, n = c.get("who_stayed"), c.get("who_did_not")
            L.append(f"| {POSITION[seg]} | {role} | {c['n']:,} | {_pct(c['last_season'])} | {_pct(c['projected'])} | {_pct(c['actual'])} | {_pct(c.get('stayed'))} | "
                     f"{_pct(s['projected']) if s else 'n/a'} | {_pct(s['actual']) if s else 'n/a'} | {_pct(n['actual']) if n else 'n/a'} |")

    L += ["", "## The order inside a room", "",
          f"What the page shows: a program's room at a position, its first {o['shown']} players by projected share. Rooms are FBS programs' "
          f"({o['fbs_programs']} programs), drawn from players not in the portal by the date, with {MIN_ROOM} players or more. The rank correlation is taken inside "
          "each room and averaged with a room's players as its weight; the interval resamples rooms.", "",
          "| Read as of | Destinations | Position | Rooms | Model | Last season's share | Edge (90% interval) | Listed first led the room | Last season's leader led it | "
          "Listed first: projected | Listed first: actual | Listed first who stayed: projected | actual |",
          "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for day, views in o["dates"].items():
        for view, r in views.items():
            for seg in POSITION:
                c = r.get("rooms", {}).get(seg)
                if not c:
                    continue
                f, s = c["listed_first"], c["listed_first_who_stayed"]
                L.append(f"| {day} | {VIEW[view]} | {POSITION[seg]} | {c['rooms']:,} | {c['order_model']:.3f} | {c['order_last_season']:.3f} | "
                         f"{c['edge']['est']:+.3f} ({c['edge']['ci90'][0]:+.3f} to {c['edge']['ci90'][1]:+.3f}) | {_pct(c['listed_first_led_the_room'])} | "
                         f"{_pct(c['last_seasons_leader_led_the_room'])} | {_pct(f['projected'])} | {_pct(f['actual'])} | "
                         f"{_pct(s['projected']) if s else 'n/a'} | {_pct(s['actual']) if s else 'n/a'} |")

    L += ["", "## The 80% range", ""]
    if t is not None:
        L += [f"The table from earlier seasons is the search's errors on {t['seasons'][0]} to {t['seasons'][-1]} ({t['rows']:,} players; inside those seasons, each "
              f"against a table from the others, the range held {_pct(t['held_out']['all'])}). The published table also learned from the May 1 reading of {v}, "
              "so its column is not a clean check on this season.", ""]
    names = [k for k in ("from_earlier_seasons", "published") if k in o["tables"]]
    title = {"from_earlier_seasons": "Table from earlier seasons", "published": "Published table"}
    L += ["| Read as of | Destinations | " + " | ".join(f"{title[k]}: held | starters | mean width" for k in names) + " |", "|---|---|" + "---:|---:|---:|" * len(names)]
    for day, views in o["dates"].items():
        for view, r in views.items():
            cells = []
            for k in names:
                h = r["ranges"][k]
                st = h["by_role"].get("starter")
                cells.append(f"{_pct(h['all'])} | {_pct(st['held']) if st else 'n/a'} | {_pct(h['mean_width'])}")
            L.append(f"| {day} | {VIEW[view]} | " + " | ".join(cells) + " |")
    cells = []
    for k in names:
        h = m["ranges"][k]
        st = h["by_role"].get("starter")
        cells.append(f"{_pct(h['all'])} | {_pct(st['held']) if st else 'n/a'} | {_pct(h['mean_width'])}")
    L.append(f"| May 1, {v} | as filed by then | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true", help="step 1: the table of ranges from the seasons before the scored one")
    ap.add_argument("--dates", help="step 2: dates (YYYY-MM-DD, comma-separated); the procedure is refitted as of the first and read on each")
    ap.add_argument("--report", action="store_true", help="write the report from the files on record")
    ap.add_argument("--trials", type=int, default=40)
    a = ap.parse_args()
    from cfb.research import vault as V
    if a.report:
        o = json.loads(RECORD.read_text(encoding="utf-8"))
        t = json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else None
        DOC.write_text(report(o, t), encoding="utf-8", newline="\n")
        print(f"wrote {DOC.relative_to(ROOT)}")
        return 0
    if a.table:
        res, out = table(a.trials), TABLE
    elif a.dates:
        res, out = run([pd.Timestamp(d) for d in a.dates.split(",")], a.trials), RECORD
    else:
        ap.error("one of --table, --dates, --report")
    out.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
