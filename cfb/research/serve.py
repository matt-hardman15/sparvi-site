"""A refitted procedure kept as fitted models, so it can score rows that did not exist on the day it was refitted
(CFBM-PUBLISH).

A refit (cfb/research/refit.py) gives one prediction for each row known on its date. The board changes every day, and
the fit is asked of pairs nobody has filed: every entrant at every program. So the trials the refit selected are
fitted once more, on the same seasons, and kept: what each one learned (its columns, the medians it fills with, its
coefficients or its trees). Applying them to a row gives what the refit would have predicted for that row.

    fit_trial(p, trial, v)        one trial fitted on every season of the problem before v
    apply_trial(fitted, rows)     its prediction for rows that hold its columns
    fitted(p, selected, seed, v)  the selected trials, as one model
    apply(model, rows)            the mean of its trials: the procedure's prediction
    dumps / loads                 the model as bytes (JSON: every number written so that it reads back the same)
    pair_rows / score_pairs       the fit's rows for any (player, program), and the model's prediction for each

    python -m cfb.research.serve fit                       # the model of a refit on record: an Actions run on main
    python -m cfb.research.serve --early 2024-12-20,2025-01-15     # the fit served early in a finished window, scored

The arithmetic is search.py's own (`_design`, `_fit_predict`), in the same order: tests/test_cfb_serve.py holds the two
to the same predictions on the search's rows. Nothing here chooses anything: the trials are the refit's.

A model holds no player and no row: column names, medians, coefficients, trees. It is still kept out of the
repository (the private bucket), because the tables it was learned from are.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from cfb.research import search as S
from cfb.research.loader import ResearchLoader
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output"
PREFIX = "vault/cfbm/served"
MIN_AGREEMENT = 0.99               # a model whose predictions rank the refit's rows less like the refit than this is not stored
# With few rows a rank correlation says little, and with one it does not exist: the fit's December refit predicts one
# row (one portal entry names a program), and the first serving of it stopped on "rank correlation None" (run
# 47349079251). Below MIN_RANKED rows the predictions themselves must agree, each within MAX_DIFFERENCE (a share; the
# same trials on another processor have differed by a thousandth).
MIN_RANKED = 20
MAX_DIFFERENCE = 0.01
PAIR_CHUNK = 20000

MIN_SEGMENT = 30                   # search.walk_forward: a position group with fewer training rows gets the mean
FORMAT = 1


# ---- one model: a trial on one table of training rows ------------------------------------------------------------------
def _learn_design(train: pd.DataFrame, cols: list[str], dummies: bool) -> dict:
    """What search._design takes from the training rows: the columns with a value, whether each has a gap, its median,
    and (with `dummies`) the position groups after the first."""
    kept = []
    for c in cols:
        tr = train[c].to_numpy(float)
        miss = np.isnan(tr)
        if not miss.all():
            kept.append([c, bool(miss.any()), float(np.nanmedian(tr))])
    return {"kept": kept, "segs": [str(s) for s in sorted(train["segment"].unique())[1:]] if dummies else []}


def _matrix(d: pd.DataFrame, design: dict) -> np.ndarray:
    """Rows as search._design lays them out: each kept column filled with the training median, its gap flag after it
    when the training rows had a gap, then the position-group indicators."""
    kept, segs = design["kept"], design["segs"]
    M, j = np.empty((len(d), sum(1 + flag for _, flag, _ in kept) + len(segs))), 0
    for c, flag, med in kept:
        v = d[c].to_numpy(float)
        miss = np.isnan(v)
        M[:, j] = np.where(miss, med, v)
        j += 1
        if flag:
            M[:, j] = miss
            j += 1
    seg = d["segment"].astype(str).to_numpy()
    for s in segs:
        M[:, j] = seg == s
        j += 1
    return M


def _fit(trial: dict, train: pd.DataFrame, cols: list[str], v: int, dummies: bool) -> dict:
    """search._fit_predict's fit, kept. `train`: season, segment, y and the trial's columns, for the seasons before v."""
    design = _learn_design(train, cols, dummies)
    A = _matrix(train, design)
    y = train["y"].to_numpy(float)
    w = np.ones(len(train))
    if trial["half_life"]:
        w = 0.5 ** ((v - train["season"].to_numpy(float)) / trial["half_life"])
    if A.shape[1] == 0:
        return {"kind": "constant", "value": float(np.average(y, weights=w)), "design": design}
    if trial["family"] == "ridge":
        mu, sd = A.mean(axis=0), A.std(axis=0)
        ok = sd > 0
        A = A[:, ok]
        A -= mu[ok]
        A /= sd[ok]
        ym = np.average(y, weights=w)
        held = [A]
        del A
        beta = S.ridge_beta(held, w, y - ym, trial["params"]["alpha"])        # the search's own, for its memory
        return {"kind": "ridge", "design": design, "ok": [bool(x) for x in ok], "mu": [float(x) for x in mu[ok]],
                "sd": [float(x) for x in sd[ok]], "ym": float(ym), "beta": [float(x) for x in beta]}
    m = lgb.LGBMRegressor(**S.GBM_FIXED, **trial["params"], subsample_freq=1, random_state=trial["seed"] * 100003 + trial["number"])
    m.fit(A, y, sample_weight=w)
    return {"kind": "gbm", "design": design, "booster": m.booster_.model_to_string(num_iteration=-1)}


_BOOSTERS: dict[str, lgb.Booster] = {}          # by the trees' own text: a model read twice is parsed once


def _predict(part: dict, rows: pd.DataFrame) -> np.ndarray:
    if part["kind"] == "constant":
        return np.full(len(rows), part["value"])
    B = _matrix(rows, part["design"])
    if part["kind"] == "ridge":
        B = B[:, np.array(part["ok"], dtype=bool)]
        B -= np.array(part["mu"])
        B /= np.array(part["sd"])
        return part["ym"] + B @ np.array(part["beta"])
    if part["booster"] not in _BOOSTERS:
        _BOOSTERS[part["booster"]] = lgb.Booster(model_str=part["booster"])
    return _BOOSTERS[part["booster"]].predict(B, num_threads=S.GBM_FIXED["num_threads"])


# ---- a trial, and the selected trials together -------------------------------------------------------------------------
def columns(p: S.Problem, trial: dict) -> list[str]:
    return [c for g in trial["groups"] for c in p.groups[g]]


def fit_trial(p: S.Problem, trial: dict, v: int, rows: pd.DataFrame | None = None) -> dict:
    """The trial fitted for season v on the problem's seasons before it: what search.walk_forward fits for its last
    season. Segmented, one model a position group with MIN_SEGMENT training rows; any other group gets the training
    rows' mean outcome, as there."""
    rows = p.rows if rows is None else rows
    cols = columns(p, trial)
    used = rows[["season", "segment", "y", *cols]]
    train = used[(used["season"] < v) & (used["season"] >= p.first_train)]
    if not len(train):
        raise ValueError(f"{p.name}: no season before {v} to fit trial {trial['number']} on")
    out = {"trial": {k: trial[k] for k in ("number", "seed", "space", "family", "segmented", "half_life", "groups", "params")},
           "columns": cols, "rows": int(len(train))}
    if trial["segmented"]:
        out["fallback"] = float(train["y"].mean())
        out["models"] = {str(seg): _fit(trial, tr, cols, v, False) for seg, tr in train.groupby("segment") if len(tr) >= MIN_SEGMENT}
    else:
        out["models"] = {"": _fit(trial, train, cols, v, True)}
    return out


def apply_trial(f: dict, rows: pd.DataFrame) -> np.ndarray:
    """The fitted trial's prediction for each row. `rows` holds `segment` and the trial's columns (a column the trial
    uses and the rows lack is an error: an input is never guessed)."""
    missing = [c for c in f["columns"] if c not in rows.columns]
    if missing:
        raise KeyError(f"rows lack {len(missing)} columns trial {f['trial']['number']} uses: {missing[:6]}")
    if not f["trial"]["segmented"]:
        return _predict(f["models"][""], rows)
    out = np.full(len(rows), f["fallback"])
    seg = rows["segment"].astype(str).to_numpy()
    for s, part in f["models"].items():
        i = np.flatnonzero(seg == s)
        if len(i):
            out[i] = _predict(part, rows.iloc[i])
    return out


def fitted(p: S.Problem, selected: list[int], seed: int, v: int, extra: dict | None = None) -> dict:
    """The procedure's selected trials fitted for season v. The trials are drawn again from their numbers, as the
    search and the freeze draw them."""
    known = p.rows[(p.rows["season"] < v) & (p.rows["season"] >= p.first_train)]
    trials = [fit_trial(p, S.draw(p, seed, n), v) for n in selected]
    return {"format": FORMAT, "problem": p.name, "space": p.space["name"], "seed": seed, "season": v, "rank_by": p.rank_by,
            "selected": [int(n) for n in selected], "trained_on": [int(known["season"].min()), int(known["season"].max())],
            "rows": int(len(known)), "inputs": sorted({c for t in trials for c in t["columns"]}), "trials": trials, **(extra or {})}


def apply(model: dict, rows: pd.DataFrame) -> np.ndarray:
    """The procedure's prediction: the mean of its selected trials."""
    return np.mean(np.column_stack([apply_trial(t, rows) for t in model["trials"]]), axis=1)


def dumps(model: dict) -> bytes:
    """The model's bytes of record. Python writes a float as the shortest text that reads back to the same number, and
    LightGBM writes its trees the same way, so a model read back predicts what it predicted."""
    return (json.dumps(model, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def loads(data: bytes) -> dict:
    m = json.loads(data)
    if m.get("format") != FORMAT:
        raise ValueError(f"a served model of format {m.get('format')}, not {FORMAT}")
    return m


# ---- the fit: any player at any program --------------------------------------------------------------------------------
def pair_rows(ctx, t: int, frame: pd.DataFrame, pairs: pd.DataFrame, inputs: list[str] | None = None) -> pd.DataFrame:
    """The fit problem's rows for (player_id, team) pairs, as its matrix holds a player whose portal entry names that
    program: his own columns from `frame` (matrix_problems.season_frame for season t, without outcomes), and every
    column that reads the destination built for the pair (groups/destination.py `pair`, groups/novel.py `pair`), in the
    matrix's number type. A pair whose player has no row in the frame is left out. `inputs` keeps only those of his
    own columns (a model's): the frame is several thousand columns wide. Index: the pairs' own."""
    from cfb.research import matrix_problems as MP
    from cfb.research.groups import destination as D
    from cfb.research.groups import novel as N
    pairs = pairs[pairs["player_id"].isin(frame.index)]
    there = [f"nov_{c}" for c in N.OF_THE_DESTINATION]
    own = [c for c in frame.columns if not c.startswith("dst_") and c not in there]
    if inputs is not None:
        wanted = set(inputs) | {"season", "entity", "segment", "share_l1", "share_l2", "share_l3", "share_three"}
        own = [c for c in own if c in wanted]
    if not len(pairs):
        return pd.DataFrame(columns=[*own, "team"])
    q = pairs.reset_index(drop=True)
    d = pd.concat([D.pair(ctx, t, q), N.pair(ctx, t, q)], axis=1).astype("float32")
    d["dst_known"] = np.float32(1.0)
    x = pd.concat([frame.loc[q["player_id"].to_numpy(), own].reset_index(drop=True), d], axis=1)
    x["team"] = q["team"].to_numpy()
    x.index = pairs.index
    return MP.COLS["fit"](x)


def score_pairs(model: dict, ctx, t: int, frame: pd.DataFrame, pairs: pd.DataFrame, keep: tuple[str, ...] = (), chunk: int = PAIR_CHUNK) -> pd.DataFrame:
    """The model's prediction for each pair: player_id, team, segment, prediction, and any of the rows' columns named in
    `keep` (a baseline to set beside it). An input the season does not have is missing for every row, as in a freeze."""
    out = []
    for i in range(0, len(pairs), chunk):
        x = pair_rows(ctx, t, frame, pairs.iloc[i:i + chunk], model["inputs"])
        if not len(x):
            continue
        absent = [c for c in model["inputs"] if c not in x.columns]
        if absent:
            x = pd.concat([x, pd.DataFrame(np.nan, index=x.index, columns=absent)], axis=1)
        out.append(pd.DataFrame({"player_id": x["entity"].to_numpy(), "team": x["team"].to_numpy(), "segment": x["segment"].to_numpy(),
                                 "prediction": apply(model, x), **{k: x[k].to_numpy(float) for k in keep}}, index=x.index))
    if not out:
        return pd.DataFrame(columns=["player_id", "team", "segment", "prediction", *keep])
    return pd.concat(out)


# ---- the model of a refit on record ------------------------------------------------------------------------------------
def agrees(agree: dict, rows: int) -> bool:
    """Do the fitted trials give the refit's stored predictions? Every row must be in both. With MIN_RANKED rows or
    more, they must rank the rows as the refit did (MIN_AGREEMENT); with fewer, each prediction must be within
    MAX_DIFFERENCE of the refit's. A refit with no row has nothing to compare."""
    if not rows:
        return True
    if agree["rows_in_both"] != rows:
        return False
    if rows >= MIN_RANKED:
        return agree["rank_correlation"] is not None and agree["rank_correlation"] >= MIN_AGREEMENT
    return agree.get("largest_difference") is not None and agree["largest_difference"] <= MAX_DIFFERENCE


def from_refit(name: str, bucket, log=print) -> dict:
    """The served model of a refit: the trials the refit selected, fitted on the same seasons read on the same date,
    checked against the refit's stored predictions, and stored in the private bucket under its hash. Refused without
    the refit's record, and by the refit's own gate (the opening's stored result says the candidate passed)."""
    from cfb.research import refit as R
    from cfb.research import targets
    from cfb.research import vault as V
    path = OUT / f"refit_{name}.json"
    if not path.exists():
        raise R.Refused(f"{name} has no refit on record ({path.relative_to(ROOT)}): a model is made from a refit")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("rehearsal") or rec.get("problem") != name:
        raise R.Refused(f"{path.name} is not the record of a refit of {name}")
    as_of, v = pd.Timestamp(rec["refit"]["as_of"]), targets.VAULT + 1
    if rec["refit"]["season"] != v:
        raise R.Refused(f"the refit on record predicts season {rec['refit']['season']}, not {v}")
    gate = R.cleared(bucket, name, targets.VAULT, as_of)
    p, rows, _ = R.prepared(name, targets.VAULT, as_of)
    selected = [int(n) for n in rec["refit"]["selected"]]
    model = fitted(p, selected, int(rec["refit"]["seed"]), v, extra={"as_of": str(as_of.date()), "refit_sha256": rec["sha256"]})
    pred = rows[["entity", "segment", *p.baselines]].assign(prediction=apply(model, rows) if len(rows) else []).reset_index(drop=True)
    stored = bucket.get(rec["object"])
    if stored is None or S.sha256(stored) != rec["sha256"]:
        raise R.Refused(f"{rec['object']} is not in the bucket as the refit's record describes it")
    was = V.parsed(stored, name) if rec["refit"]["rows"] else pred.iloc[:0]
    agree = R.compared(pred, was, rec["sha256"], selected, selected)
    if not agrees(agree, len(was)):
        raise RuntimeError(f"{name}: the fitted trials do not give the refit's predictions (rows in both {agree['rows_in_both']:,} of {len(was):,}, "
                           f"rank correlation {agree['rank_correlation']}, largest difference {agree.get('largest_difference')}); nothing is stored")
    data = dumps(model)
    sha = S.sha256(data)
    if len(rows) and not np.array_equal(apply(loads(data), rows), pred["prediction"].to_numpy()):
        raise RuntimeError(f"{name}: the model read back does not predict what it predicted")
    obj = f"{PREFIX}/{name}/{v}_{as_of.date()}_{sha}.json"
    from ingest.common.snapshots import SnapshotExists
    try:
        bucket.put_new(obj, data)
    except SnapshotExists:
        pass
    if S.sha256(bucket.get(obj)) != sha:
        raise RuntimeError(f"{obj} did not read back as written")
    log(f"{name}: trials {selected} fitted on {model['trained_on'][0]}-{model['trained_on'][1]} ({model['rows']:,} rows); "
        f"against the refit: same bytes {agree['same_bytes']}, rank correlation {agree['rank_correlation']}")
    return {"problem": name, "season": v, "as_of": str(as_of.date()), "selected": selected, "trained_on": model["trained_on"], "rows": model["rows"],
            "inputs": len(model["inputs"]), "trials": [{**t["trial"], "columns": len(t["columns"]), "models": sorted(t["models"])} for t in model["trials"]],
            "sha256": sha, "object": obj, "bytes": len(data), "refit_sha256": rec["sha256"], "against_refit": agree, "opening": gate,
            "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}


# ---- the fit served early in a window, on a finished season ------------------------------------------------------------
class NoDestinations(ResearchLoader):
    """A window as it stood before any entrant had named a program: the portal table of `window` is served with every
    destination blank. (The source keeps one destination an entry and overwrites it, with no date, so "as the source
    shows it" on an early date already holds commitments made later; this is the other end.)"""
    window: int = 0

    def load(self, table: str, as_of, columns: list[str] | None = None) -> pd.DataFrame:
        if table != f"players_portal_{self.window}":
            return super().load(table, as_of, columns)
        d = super().load(table, as_of)
        d = d.assign(destination=pd.Series([None] * len(d), index=d.index, dtype=object))
        return d if columns is None else d[columns]


def _scored(rows: pd.DataFrame, pred: np.ndarray, baselines: list[str], seed: int = 7, boot: int = 2000) -> dict:
    """A view's score as the fit is judged: rank correlation with the outcome inside each position group, and the edge
    over each baseline with players resampled."""
    rows = rows.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out = {"rows": int(len(rows)), "within": round(S.within(rows, pred), 4), "pooled": round(S.spearman(pred, rows["y"].to_numpy(float)), 4), "baselines": {}}
    for b in baselines:
        v = rows[b].to_numpy(float)
        out["baselines"][b] = {"within": round(S.within(rows, v), 4), "edge": S.paired(rows, pred, v, rng, boot=boot, by="within")}
    return out


def early(dates: list[pd.Timestamp], log=print) -> dict:
    """VAULT-DRESS's season, served the way the board serves the fit. The procedure's trials for the last finished
    season (the freeze rehearsal's selection, on record) are fitted on the seasons before it. The players who signed
    with a program in that window are then scored at that program three ways: as the problem holds them (May 1, after
    the spring window: what the model was selected and tested on), and on each early date from rows built that day,
    once with the destinations the source shows now and once with none known. Each is set against the outcome and
    against the baselines as they would have been computed that day. Reads nothing of the sealed season."""
    from cfb.research import matrix_problems as MP
    from cfb.research import refit as R
    from cfb.research import store, targets
    from cfb.research.groups import destination as D
    v = targets.VAULT - 1
    rec = json.loads((OUT / "rehearsal_fit.json").read_text(encoding="utf-8"))["rehearsal"]
    if rec["season"] != v:
        raise RuntimeError(f"the freeze rehearsal on record is season {rec['season']}, not {v}")
    selected = [int(n) for n in rec["selected"]]
    store.load_groups()
    ctx = store.Ctx()
    p = MP.fit(MP.frames(v, ctx=ctx))
    held = p.rows[p.rows["season"] == v].reset_index(drop=True)
    model = fitted(dataclasses.replace(p, rows=p.rows[p.rows["season"] < v]), selected, 1, v)
    e = D.entries(ctx, v)
    e = e[e["player_id"].notna() & e["destination"].notna()].drop_duplicates("player_id", keep="last").set_index("player_id")
    pairs = pd.DataFrame({"player_id": held["entity"].to_numpy(), "team": e["destination"].reindex(held["entity"]).to_numpy()})
    if pairs["team"].isna().any():
        raise RuntimeError("a row of the fit problem has no destination in the entries")
    y = pd.Series(held["y"].to_numpy(float), index=held["entity"].to_numpy())
    may = apply(model, held)
    out = {"season": v, "selected": selected, "trained_on": model["trained_on"], "rows": int(len(held)),
           "may": {**_scored(held, may, p.baselines), "rehearsal_on_record_within": rec["within"]}, "dates": {}}
    # The pair builder against the matrix: on the May 1 context, a pair made for a signee and his program must be the
    # row the problem holds for him, input for input.
    frame = MP.season_frame(ctx, v, with_outcomes=False)
    built = pair_rows(ctx, v, frame, pairs)
    if len(built) != len(held):
        raise RuntimeError(f"{len(held) - len(built)} rows of the fit problem have no row in the season's matrix")
    both = [c for c in model["inputs"] if c in built.columns and c in held.columns]
    a, b = built[both].to_numpy(float), held[both].to_numpy(float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    out["pairs_against_the_matrix"] = {"rows": int(len(built)), "inputs_compared": len(both), "inputs_that_differ": int((~same.all(axis=0)).sum()),
                                       "cells_that_differ": int((~same).sum()),
                                       "largest_prediction_difference": float(np.max(np.abs(apply(model, built.assign(**{c: np.nan for c in model["inputs"] if c not in built.columns})) - may)))}
    log(f"season {v}: {len(held):,} rows, trials {selected}; May 1 within {out['may']['within']} (on record {rec['within']}); "
        f"pairs against the matrix: {out['pairs_against_the_matrix']['cells_that_differ']} cells differ")
    del frame, built, ctx
    gc.collect()
    may_pred = pd.Series(may, index=held["entity"].to_numpy())
    for day in dates:
        day = pd.Timestamp(day)
        res = {}
        for view, loader in (("as_the_source_shows", None), ("no_destination_known", NoDestinations())):
            if loader is not None:
                loader.window = v
            folder = R.PRIVATE / f"early_{v}_{day.date()}_{view}"
            R.features_apart(v - 1, day, folder, loader)             # in its own process: the memory comes back
            with R.rolled(v - 1, day, loader) as cx:
                fr = MP.season_frame(cx, v, with_outcomes=False, features=folder)
                filed = set(D.entries(cx, v)["player_id"].dropna())
                on_board = pairs[pairs["player_id"].isin(filed)]
                sc = score_pairs(model, cx, v, fr, on_board, keep=tuple(p.baselines))
            del fr, cx
            gc.collect()
            rows = sc.rename(columns={"player_id": "entity"}).assign(season=v, y=lambda d: d["entity"].map(y).to_numpy())
            rows = rows[rows["y"].notna()].reset_index(drop=True)
            pred = rows["prediction"].to_numpy(float)
            same_rows = held.set_index("entity").loc[rows["entity"]].reset_index()
            res[view] = {**_scored(rows, pred, p.baselines), "entered_by_the_date": int(len(on_board)),
                         "rank_correlation_with_may": round(S.spearman(pred, may_pred.reindex(rows["entity"]).to_numpy()), 4),
                         "may_on_the_same_rows": _scored(same_rows, may_pred.reindex(rows["entity"]).to_numpy(), p.baselines)}
            log(f"{day.date()} {view}: {res[view]['rows']:,} rows, within {res[view]['within']} "
                f"(May 1 on the same rows {res[view]['may_on_the_same_rows']['within']})")
        out["dates"][str(day.date())] = res
    return out


LEVEL_NAMES = {0.0: "lower", 1.0: "fcs", 2.0: "g5", 3.0: "power"}


def levels(log=print) -> dict:
    """Does the served fit make sense across levels? (Matt, Dec 3 2026: the published board projected a Power starter
    moving down to a third of an open Group of Five room and a weak FCS quarterback to more than half.) On the last
    finished season, with the model fitted on the seasons before it:

    1. the players who signed, by the level they left and the level they joined: what the fit predicted, what they
       got, and what last season's share alone would have said;
    2. every entrant put at every Group of Five program (the board's question): among players who held a starter's
       share last season, the fit's prediction by the level they come from, and who tops those boards.
    Aggregates only. Reads nothing of the sealed season."""
    from cfb.research import matrix_problems as MP
    from cfb.research import store, targets
    from cfb.research.groups import context as C
    from cfb.research.groups import destination as D
    from cfb.research.groups import own
    v = targets.VAULT - 1
    selected = [int(n) for n in json.loads((OUT / "rehearsal_fit.json").read_text(encoding="utf-8"))["rehearsal"]["selected"]]
    store.load_groups()
    ctx = store.Ctx()
    p = MP.fit(MP.frames(v, ctx=ctx))
    held = p.rows[p.rows["season"] == v].reset_index(drop=True)
    model = fitted(dataclasses.replace(p, rows=p.rows[p.rows["season"] < v]), selected, 1, v)
    held = held.assign(pred=apply(model, held), frm=held["dst_class_from"].map(LEVEL_NAMES), to=held["dst_class_to"].map(LEVEL_NAMES))
    floor = {pg: own.STARTER[o][0] for pg, o in D.OPP_OF.items()}
    held["starter"] = held["share_l1"] >= held["segment"].map(floor)
    out = {"season": v, "selected": selected, "rows": int(len(held)), "starter_floor": floor, "signees": [], "boards": {}}

    def cell(g: pd.DataFrame) -> dict:
        r = {"n": int(len(g)), "predicted": round(float(g["pred"].mean()), 4), "actual": round(float(g["y"].mean()), 4),
             "share_before": round(float(g["share_l1"].mean()), 4), "translated": round(float(g["translated"].mean()), 4)}
        if len(g) >= 20:
            r["rank_correlation_predicted"] = round(S.spearman(g["pred"].to_numpy(float), g["y"].to_numpy(float)), 4)
            r["rank_correlation_share_before"] = round(S.spearman(g["share_l1"].to_numpy(float), g["y"].to_numpy(float)), 4)
        return r
    for who, d in (("all", held), ("starters", held[held["starter"]])):
        for (frm, to), g in d.groupby(["frm", "to"]):
            if len(g) >= 10:
                out["signees"].append({"who": who, "position": "all", "from": frm, "to": to, **cell(g)})
        for (seg, frm, to), g in d.groupby(["segment", "frm", "to"]):
            if len(g) >= 10:
                out["signees"].append({"who": who, "position": seg, "from": frm, "to": to, **cell(g)})
    # The board's question: every entrant at every Group of Five program.
    cls = D._class(C.levels(ctx, v - 1))
    g5 = sorted(t for t, c in cls.items() if c == "g5")
    frame = MP.season_frame(ctx, v, with_outcomes=False)
    e = D.entries(ctx, v)
    e = e[e["player_id"].notna() & e["player_id"].isin(frame.index)].drop_duplicates("player_id", keep="last")
    ids = e["player_id"].to_numpy()
    pairs = pd.DataFrame({"player_id": np.repeat(ids, len(g5)), "team": np.tile(g5, len(ids))})
    sc = score_pairs(model, ctx, v, frame, pairs, keep=("share_l1", "dst_class_from"))
    sc["frm"] = sc["dst_class_from"].map(LEVEL_NAMES)
    sc["starter"] = sc["share_l1"] >= sc["segment"].map(floor)
    home = D.standing(ctx, v)["team"]
    sc = sc[sc["player_id"].map(home).to_numpy() != sc["team"].to_numpy()]            # never at the program he is leaving
    log(f"season {v}: {len(ids):,} entrants at {len(g5)} Group of Five programs, {len(sc):,} pairs")
    for seg, d in sc.groupby("segment"):
        st = d[d["starter"]]
        by = st.groupby("frm").agg(players=("player_id", "nunique"), predicted=("prediction", "mean"), share_before=("share_l1", "mean"))
        top = d.sort_values(["team", "prediction", "player_id"], ascending=[True, False, True], kind="stable").groupby("team")
        first, five = top.head(1), top.head(5)
        out["boards"][seg] = {
            "entrants": int(d["player_id"].nunique()), "programs": int(d["team"].nunique()),
            "starters_by_origin": {k: {"players": int(r.players), "predicted": round(float(r.predicted), 4), "share_before": round(float(r.share_before), 4)}
                                   for k, r in by.iterrows()},
            "entrants_by_origin": {str(k): int(n) for k, n in d.drop_duplicates("player_id")["frm"].value_counts(dropna=False).items()},
            "top_of_board_by_origin": {str(k): round(float(n), 4) for k, n in first["frm"].value_counts(normalize=True, dropna=False).items()},
            "top_five_by_origin": {str(k): round(float(n), 4) for k, n in five["frm"].value_counts(normalize=True, dropna=False).items()},
            "top_of_board_held_a_starters_share": round(float(first["starter"].mean()), 4)}
    return out


# ---- the range shown beside a served prediction -------------------------------------------------------------------------
RANGE_LEVEL = (0.10, 0.90)         # an 80% range
RANGE_BANDS = 3                    # bands of the prediction inside a position group: the error widens with the share predicted


def _range_table(d: pd.DataFrame) -> dict:
    """Per position group: the cuts between bands of the prediction and, in each band, the 10th and 90th percentile
    of outcome minus prediction with the rows behind them."""
    out = {}
    for seg, g in d.groupby("segment"):
        edges = [float(x) for x in np.quantile(g["pred"], [k / RANGE_BANDS for k in range(1, RANGE_BANDS)])]
        band = np.searchsorted(edges, g["pred"].to_numpy(), side="right")
        out[str(seg)] = {"edges": edges, "bands": [{"n": int((band == k).sum()), "lo": float(np.quantile(g["err"][band == k], RANGE_LEVEL[0])),
                                                    "hi": float(np.quantile(g["err"][band == k], RANGE_LEVEL[1]))} for k in range(RANGE_BANDS)]}
    return out


def range_of(table: dict, segment, pred, clip: tuple[float, float] | None = (0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """The range for each prediction from a table of `_range_table`: prediction plus the band's error percentiles, kept
    inside `clip` (0 and 1 for a share; None for a value with no bounds, the profile's standardised scale). A segment
    the table lacks has no range (missing)."""
    segment, pred = np.asarray(segment).astype(str), np.asarray(pred, dtype=float)
    lo, hi = np.full(len(pred), np.nan), np.full(len(pred), np.nan)
    for seg, t in table.items():
        i = np.flatnonzero(segment == seg)
        band = np.searchsorted(t["edges"], pred[i], side="right")
        lo[i] = pred[i] + np.array([t["bands"][k]["lo"] for k in band])
        hi[i] = pred[i] + np.array([t["bands"][k]["hi"] for k in band])
        if clip is not None:
            lo[i], hi[i] = np.clip(lo[i], *clip), np.clip(hi[i], *clip)
    return lo, hi


def ranges(name: str, n_trials: int, seed: int = 1, log=print) -> dict:
    """The range a served prediction is shown with, from the procedure's own errors on seasons it had not seen: the
    search (same space, seed and trials) predicts each test season from the seasons before it with the trials chosen
    without that season, and the errors are tabled by position group and band of the prediction. How often the range
    holds is measured the same way: each test season's rows against a table made from the other test seasons. Reads
    nothing of the sealed season (the ordinary sealed context). Aggregates only."""
    from cfb.research import matrix_problems as MP
    from cfb.research import store, targets
    store.load_groups()
    clip = None if name == "profile" else (0.0, 1.0)             # the profile's outcome is a standardised value, not a share
    if name == "profile":
        from cfb.research import profile_problem as PP
        p = PP.build(store.Ctx(), last_outcome=targets.VAULT - 1)
    else:
        p = MP.BUILDERS[name](MP.frames(targets.VAULT - 1, ctx=store.Ctx()))
    r = S.run(p, n_trials, seed, log=log)
    pred = r["_predictions"]
    d = p.rows.loc[pred.index, ["season", "segment", "y"]].assign(pred=pred.to_numpy(float))
    d = d[d["y"].notna()]
    d["err"] = d["y"].to_numpy(float) - d["pred"].to_numpy(float)
    d["held"] = False
    for s in sorted(d["season"].unique()):
        i = (d["season"] == s).to_numpy()
        lo, hi = range_of(_range_table(d[~i]), d.loc[i, "segment"], d.loc[i, "pred"], clip)
        d.loc[i, "held"] = (d.loc[i, "y"].to_numpy(float) >= lo) & (d.loc[i, "y"].to_numpy(float) <= hi)
    return {"problem": name, "space": p.space["name"], "seed": seed, "trials": n_trials, "level": round(RANGE_LEVEL[1] - RANGE_LEVEL[0], 2),
            "seasons": [int(s) for s in sorted(d["season"].unique())], "rows": int(len(d)), "selected": r["summary"]["selected"],
            "selected_within": r["summary"]["selected_within"], "table": _range_table(d),
            "clip": None if clip is None else list(clip),
            "held_out": {"all": round(float(d["held"].mean()), 4),
                         "by_position": {str(k): round(float(v), 4) for k, v in d.groupby("segment")["held"].mean().items()},
                         "by_season": {str(int(k)): round(float(v), 4) for k, v in d.groupby("season")["held"].mean().items()}},
            "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", nargs="?")
    ap.add_argument("--levels", action="store_true", help="the served fit across levels on the last finished season (aggregates)")
    ap.add_argument("--ranges", action="store_true", help="the range a served prediction is shown with, from the search's errors on its test seasons")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--early", help="dates (YYYY-MM-DD, comma-separated) in the last finished window: the fit served on each, scored")
    a = ap.parse_args()
    from cfb.research import refit as R
    from cfb.research import vault as V
    if a.ranges:
        res = ranges(a.problem, a.trials)
        out = OUT / f"serve_ranges_{a.problem}.json"
    elif a.levels:
        res = levels()
        out = OUT / "serve_levels_fit.json"
    elif a.early:
        res = early([pd.Timestamp(d) for d in a.early.split(",")])
        out = OUT / "serve_early_fit.json"
    else:
        from ingest.common.snapshots import store_from_env
        try:
            if not os.environ.get("GITHUB_ACTIONS") or os.environ.get("GITHUB_REF") != "refs/heads/main":
                raise R.Refused("a served model is made on Actions, on main")
            res = from_refit(a.problem, store_from_env())
        except R.Refused as e:
            raise SystemExit(f"refused: {e}") from None
        out = OUT / f"serve_{a.problem}.json"
    out.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
