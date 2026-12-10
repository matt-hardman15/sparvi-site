"""A registered procedure rolled forward one season (CFBM-V, after VAULT-1).

    python -m cfb.research.refit share --trials 40 --as-of 2026-12-03                 # the refit: an Actions run, after a pass
    python -m cfb.research.refit share --trials 40 --as-of 2026-05-01 --rehearse      # one season back, the frozen file again
    python -m cfb.research.refit share --trials 40 --as-of 2025-12-03 --rehearse      # one season back, read in December

A candidate that passes the vault is a procedure, not a set of predictions: the search's trials, ranked on the two
seasons before the one predicted, the best three averaged. Before anything is published it is run again one season on:
the sealed season joins the seasons it learns from, and it predicts the season after. This module is that run and
nothing else. The space, the seed and the number of trials are the registered ones; nothing here chooses anything.

1. **The gate.** The refit reads the sealed season as training data, so it runs only when the opening's result is in
   the bucket and says this candidate passed, and only from that opening's date on. Without both it stops before any
   file is read.
2. **Today, not May 1.** A season's rows are normally built as of its decision date. The board is made in December,
   so the context's `today` is the refit's date: the coming season's rows hold what is known now (the portal entries
   filed so far, not the window's). The season just played is read as of the same date, bowls not yet in it.
3. **The rehearsal.** The same code one season back (`--rehearse`): the last finished season is treated as just
   played and the sealed season as the one to predict. No outcome of the sealed season exists in what it reads, and a
   date past the seal is refused. Read as of the freeze's own date (May 1 of the sealed season) it rebuilds the
   registered frozen file, which is the proof that this path is the registered procedure; read as of a December date
   it shows how far a December reading moves the predictions. Either way it is compared with the frozen file.

Predictions are row-level: they go to data/raw/cfb/research/refit/ and (the refit only) the private bucket. Only the
aggregate file cfb/research/output/refit_<problem>.json (or refit_rehearsal_<problem>_<yyyymmdd>.json) leaves the job.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from cfb.research import features_build as FB
from cfb.research import freeze as F
from cfb.research import search as S
from cfb.research import store, targets
from cfb.research import vault as V
from cfb.research.loader import SEAL
from sparvi.config import RAW, ROOT

OUT = ROOT / "cfb" / "research" / "output"
PRIVATE = RAW / "cfb" / "research" / "refit"
PREFIX = "vault/cfbm/refit"


class Refused(RuntimeError):
    pass


# ---- 1: the gate -----------------------------------------------------------------------------------------------------
# A test registered after the opening (a card's `clean_test`) clears its own model by its own stored result.
OWN_READING = {"share_back": "share_back_first"}


def registered(name: str) -> dict:
    """The registered entry the refit runs: a candidate frozen before the opening, or a test registered after it."""
    return V.registered_share_back() if name == "share_back" else V.registered()[name]


def cleared(bucket, name: str, season: int, as_of: pd.Timestamp) -> dict:
    """The stored result of the season's opening, if it lets this candidate be refitted on this date; Refused otherwise.
    A model with a test of its own (OWN_READING) is cleared by that test's stored result, which follows the opening."""
    if bucket is None:
        raise Refused("no bucket: a refit needs the opening's stored result")
    which = OWN_READING.get(name, "first")
    data = bucket.get(V.RESULT.format(season=season, which=which))
    if data is None:
        raise Refused(f"season {season} has no opening result on record for {which}: nothing is refitted on a season that is still sealed")
    res = json.loads(data)
    c = res.get(name) if name in OWN_READING else res["candidates"].get(name)
    if c is None or c.get("run") is False or not c.get("passed"):
        raise Refused(f"{name} did not pass the {season} opening: a candidate that did not pass is not refitted")
    opened = pd.Timestamp(res["opening"]["as_of"])
    if pd.Timestamp(as_of) < opened:
        raise Refused(f"the opening read season {season} as of {opened.date()}; a refit is dated that day or later, not {pd.Timestamp(as_of).date()}")
    return {"as_of": str(opened.date()), "code": res["opening"].get("code", ""), "run": res["opening"].get("run", "")}


# ---- 2: the context --------------------------------------------------------------------------------------------------
def seed_cache(cache: Path | None, last: int, source: Path | None = None) -> int:
    """Copy the finished seasons' blocks (every season before `last`) into the refit's own cache: they are read on
    their own dates whatever today is, so they are the same files. Season `last` is never copied: here it is read early."""
    source = store.CACHE if source is None else source
    if cache is None or source is None or not source.exists():
        return 0
    cache.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in source.glob("*.parquet"):
        parts = f.stem.rsplit("_", 2)                       # <block>_<season>_<version>
        if len(parts) == 3 and parts[1].isdigit() and int(parts[1]) < last and not (cache / f.name).exists():
            shutil.copy2(f, cache / f.name)
            n += 1
    return n


@contextmanager
def rolled(last: int, as_of: pd.Timestamp, loader=None):
    """A context in which season `last` has just been played (read as of `as_of`) and `last + 1` is decided today.
    For the sealed season this is the opening's own context, and the caller has passed the gate."""
    with V.opened(last, pd.Timestamp(as_of), loader) as ctx:
        ctx.vault_open = last >= targets.VAULT
        ctx.today = pd.Timestamp(as_of)
        seed_cache(ctx.cache_dir, last)
        yield ctx


def features(ctx: store.Ctx, v: int, folder: Path) -> Path:
    """Season v's feature matrix as of the context's date, in the refit's own folder (the sealed build's files, made
    for May 1 decisions, are not touched)."""
    folder.mkdir(parents=True, exist_ok=True)
    FB.warm(ctx, v - 1)
    store.build(v, ctx).to_parquet(folder / f"features_{v}.parquet")
    return folder


def _features_job(last: int, as_of: pd.Timestamp, folder: Path, loader) -> None:
    with rolled(last, as_of, loader) as ctx:
        features(ctx, last + 1, folder)


def features_apart(last: int, as_of: pd.Timestamp, folder: Path, loader=None) -> Path:
    """`features` in a process of its own. Read in December, season `last` has no cached blocks: they are made from its
    plays, which takes several gigabytes that a process does not hand back when it is done. Made in the process that
    then runs the trials, they cost the share rehearsal its runner (Dec 3 2026, run 47119524155). The blocks and the
    matrix are files, so the caller reads them back; nothing else crosses over."""
    import multiprocessing as mp
    job = mp.get_context("spawn").Process(target=_features_job, args=(last, pd.Timestamp(as_of), folder, loader))
    job.start()
    job.join()
    if job.exitcode != 0:
        raise RuntimeError(f"the feature build for season {last + 1} as of {pd.Timestamp(as_of).date()} ended with code {job.exitcode}")
    return folder


def problem_and_rows(name: str, ctx: store.Ctx, last: int, folder: Path) -> tuple[S.Problem, pd.DataFrame]:
    """The problem on outcome seasons through `last`, and season last + 1's rows without outcomes."""
    if name == "profile":
        from cfb.research import profile_problem as PP
        return PP.build(ctx, last_outcome=last), PP.vault_rows(last + 1, ctx, features=folder)
    from cfb.research import matrix_problems as MP
    if name not in MP.BUILDERS:
        raise SystemExit(f"no problem named {name}")
    return MP.BUILDERS[name](MP.frames(last, ctx=ctx)), MP.vault_rows(name, last + 1, ctx, features=folder)


# ---- 3: the run ------------------------------------------------------------------------------------------------------
def prepared(name: str, last: int, as_of: pd.Timestamp, loader=None) -> tuple[S.Problem, pd.DataFrame, int]:
    """What a roll works on: the problem on outcome seasons through `last` read as of `as_of`, season last + 1's rows
    without outcomes, and how many of the problem's inputs that season lacked (added, all-missing)."""
    as_of = pd.Timestamp(as_of)
    folder = PRIVATE / f"features_{last + 1}_as_of_{as_of.date()}"
    # Memory: the matrix is built in a process of its own (features_apart). The context here keeps every block it
    # reads; it is let go before the trials run (the share rehearsal lost its 16 GB runner with it held).
    features_apart(last, as_of, folder, loader)
    with rolled(last, as_of, loader) as ctx:
        p, rows = problem_and_rows(name, ctx, last, folder)
        ctx._memo.clear()
    del ctx
    gc.collect()
    newest = int(p.rows["season"].max())
    if newest != last:
        raise RuntimeError(f"{name}: the problem's newest outcome season is {newest}, not {last}")
    rows, added = F.aligned(p, rows)
    return p, rows, added


def roll(name: str, last: int, as_of: pd.Timestamp, n_trials: int, seed: int, log=print, loader=None) -> dict:
    """The registered procedure with `last` as its newest outcome season: {"summary", "_predictions"} as a freeze gives."""
    as_of = pd.Timestamp(as_of)
    p, rows, added = prepared(name, last, as_of, loader)
    gc.collect()
    learned = int((p.rows["season"] == last).sum())
    shape = f"{len(p.rows) + len(rows):,} rows, {p.rows.shape[1]:,} columns"
    def said(m: str) -> None:                       # flushed: a lost runner takes a buffered log with it
        log(m)
        sys.stdout.flush()
    said(f"{name}: the table is {shape}{S._peak()}")
    # Each trial is logged with the most memory held so far (its mean score on the seasons it was ranked on is an
    # aggregate): two runs were lost to memory with nothing in the log to say where.
    fz = S.freeze(p, rows, n_trials, seed, log=said, season=last + 1, consume=True)      # p's table is given up here
    fz["summary"].update({"as_of": str(as_of.date()), "inputs_absent": added, "games": V.games_on_file(last, as_of),
                          "learned_rows_of_newest_season": learned})
    log(f"{name}: season {last + 1} from seasons through {last} as of {as_of.date()}: {fz['summary']['rows']:,} rows, trials {fz['summary']['selected']}")
    return fz


def compared(pred: pd.DataFrame, frozen: pd.DataFrame, registered_sha: str, selected: list[int], frozen_selected: list[int] | None) -> dict:
    """A rolled run's predictions against the frozen file of the same season: aggregates only."""
    def keyed(d):
        return d.assign(entity=d["entity"].astype(str), segment=d["segment"].astype(str))
    m = keyed(pred).merge(keyed(frozen)[["entity", "segment", "prediction"]].rename(columns={"prediction": "frozen"}), on=["entity", "segment"])
    x, y = m["prediction"].to_numpy(float), m["frozen"].to_numpy(float)
    by_seg = [S.spearman(g["prediction"].to_numpy(float), g["frozen"].to_numpy(float)) for _, g in m.groupby("segment") if len(g) >= 20]
    return {"rows": int(len(pred)), "frozen_rows": int(len(frozen)), "rows_in_both": int(len(m)),
            "same_bytes": S.sha256(S.frozen_bytes(pred)) == registered_sha,
            "largest_difference": float(np.max(np.abs(x - y))) if len(m) else None,
            "median_difference": float(np.median(np.abs(x - y))) if len(m) else None,
            "rank_correlation": round(S.spearman(x, y), 6) if len(m) > 2 else None,
            "rank_correlation_within_segment_mean": round(float(np.mean(by_seg)), 6) if by_seg else None,
            "selected": list(selected), "frozen_selected": frozen_selected,
            "same_trials": None if frozen_selected is None else sorted(selected) == sorted(frozen_selected)}


def rehearse(name: str, as_of: pd.Timestamp, n_trials: int, seed: int, bucket, log=print) -> dict:
    """One season back: the last finished season as the newest outcome, the sealed season predicted, and the result
    set beside the registered frozen file. Reads nothing dated after the seal."""
    as_of = pd.Timestamp(as_of)
    if as_of > SEAL:
        raise Refused(f"a rehearsal is dated on or before the seal ({SEAL.date()}), not {as_of.date()}: a later date would serve the sealed season")
    last = targets.VAULT - 1
    # The frozen files were made while the research pull held nothing of the sealed season (it never requests one).
    # Since the pull of December 3, 2026 it does, and two of its tables for that season are dated before May 1 (the
    # recruiting-class tables, February 15): a rehearsal that read them no longer rebuilt the fit's or stay's file
    # (same trials, largest difference under a thousandth for the fit). The rehearsal reads the season as the freeze did.
    loader = V.WithoutResearchPull()
    loader.season = targets.VAULT
    fz = roll(name, last, as_of, n_trials, seed, log, loader)
    out = {"problem": name, "rehearsal": True, "without_research_pull_of": targets.VAULT, "refit": fz["summary"], "sha256": S.sha256(S.frozen_bytes(fz["_predictions"])),
           "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}
    entry = registered(name)
    out["registered_sha256"] = entry["frozen"]["sha256"]
    if bucket is not None:
        rec = OUT / f"freeze_{name}.json"
        was = json.loads(rec.read_text(encoding="utf-8"))["freeze"]["selected"] if rec.exists() else None
        out["against_frozen"] = compared(fz["_predictions"], V.frozen_file(entry, bucket), entry["frozen"]["sha256"], fz["summary"]["selected"], was)
        c = out["against_frozen"]
        log(f"{name}: against the frozen file: same bytes {c['same_bytes']}, same trials {c['same_trials']}, rank correlation {c['rank_correlation']}, "
            f"largest difference {c['largest_difference']}")
    return out


def run(name: str, as_of: pd.Timestamp, n_trials: int, seed: int, bucket, private: Path = PRIVATE, log=print) -> dict:
    """The refit: gate, roll, store. The predictions are for the season after the sealed one, as known on `as_of`."""
    as_of = pd.Timestamp(as_of)
    gate = cleared(bucket, name, targets.VAULT, as_of)                    # before anything of the season is read
    entry = registered(name)
    if int(entry.get("trials", n_trials)) != n_trials or int(entry.get("seed", seed)) != seed:
        raise Refused(f"{name}: the registered procedure has {entry.get('trials')} trials under seed {entry.get('seed')}, not {n_trials} under {seed}")
    fz = roll(name, targets.VAULT, as_of, n_trials, seed, log)
    data = S.frozen_bytes(fz["_predictions"])
    sha = S.sha256(data)
    private.mkdir(parents=True, exist_ok=True)
    (private / f"{name}_{targets.VAULT + 1}_{as_of.date()}_{sha[:16]}.csv").write_bytes(data)
    obj = f"{PREFIX}/{name}/{targets.VAULT + 1}_{as_of.date()}_{sha}.csv"
    from ingest.common.snapshots import SnapshotExists
    try:
        bucket.put_new(obj, data)
    except SnapshotExists:                                                # the same run before: the stored object is the record
        pass
    if S.sha256(bucket.get(obj)) != sha:
        raise RuntimeError(f"{obj} did not read back as written")
    return {"problem": name, "rehearsal": False, "refit": fz["summary"], "sha256": sha, "object": obj, "bytes": len(data), "opening": gate,
            "registered_sha256": entry["frozen"]["sha256"], "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--as-of", required=True, help="the date everything is read as of")
    ap.add_argument("--rehearse", action="store_true", help="one season back, compared with the registered frozen file; nothing stored")
    a = ap.parse_args()
    from ingest.common.snapshots import store_from_env
    bucket = store_from_env()
    try:
        if a.rehearse:
            res = rehearse(a.problem, pd.Timestamp(a.as_of), a.trials, a.seed, bucket)
            out = OUT / f"refit_rehearsal_{a.problem}_{pd.Timestamp(a.as_of):%Y%m%d}.json"
        else:
            if not os.environ.get("GITHUB_ACTIONS") or os.environ.get("GITHUB_REF") != "refs/heads/main":
                raise Refused("a refit runs on Actions, on main")
            res = run(a.problem, pd.Timestamp(a.as_of), a.trials, a.seed, bucket)
            out = OUT / f"refit_{a.problem}.json"
    except Refused as e:
        raise SystemExit(f"refused: {e}") from None
    out.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}: season {res['refit']['season']}, {res['refit']['rows']:,} rows, trials {res['refit']['selected']}, sha256 {res['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
