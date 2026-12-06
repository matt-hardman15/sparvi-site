"""Freeze a search's procedure on the sealed season (CFBM-V): its predictions written and hashed before any outcome is read.

    python -m cfb.research.freeze profile --trials 60 --seed 1        # needs the raw tables and the matrices (a runner)
    python -m cfb.research.freeze profile --trials 60 --rehearse      # steps 1 and 2, and the sealed season's rows checked:
                                                                      # nothing predicted for it, nothing stored

What it does, in order:

1. Builds the problem on finished seasons, as the search did.
2. A rehearsal on the last finished season: the problem is cut to the seasons before it, that season's rows are built
   the way the sealed season's will be (nothing of the season read), frozen, and only then scored. The rows must be
   the rows the problem holds for that season, and the score is reported: it is the search's own figure for that
   season when the trials and seed are the search's. A rehearsal that does not hold stops the job.
3. Builds the sealed season's rows without outcomes (`targets.outcomes` refuses that season, and so does the loader)
   and freezes: the search's trials ranked on the two seasons before, the best three fitted on every earlier season.
4. Writes the predictions (one row a player and segment: the prediction and each baseline's value) privately, under
   `data/raw/cfb/research/vault/`, and to the private bucket under `vault/cfbm/<problem>/<sha256>.csv`, where an
   object is never overwritten.
5. Writes `cfb/research/output/freeze_<problem>.json`: counts, the trial numbers, the rehearsal and the sha256. That
   file is the only thing that leaves the job, and the hash in it is what a card's `candidate:` block registers.

The sealed season is scored once, later, by reading the stored file back, checking its hash and joining the outcomes.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from cfb.research import search as S
from cfb.research import targets
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output"
PRIVATE = ROOT / "data" / "raw" / "cfb" / "research" / "vault"
PREFIX = "vault/cfbm"


class RehearsalFailed(RuntimeError):
    pass


def rows_without_outcomes(name: str, season: int) -> pd.DataFrame:
    if name == "profile":
        from cfb.research import profile_problem
        return profile_problem.vault_rows(season)
    from cfb.research import matrix_problems
    return matrix_problems.vault_rows(name, season)


def aligned(p: S.Problem, season_rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """A season built on its own has no column for an input that no player of that season has (the problem's table gets
    such a column from other seasons, all-missing in this one). Those columns are added, all-missing; the rehearsal
    then requires every input of the last finished season to equal what the problem holds, which is the proof that
    all-missing is right. Returns the rows and how many columns were added. A baseline is never added: it must exist."""
    inputs = [c for cols in p.groups.values() for c in cols]
    absent = [c for c in inputs if c not in season_rows.columns]
    if not absent:
        return season_rows, 0
    return pd.concat([season_rows, pd.DataFrame(np.nan, index=season_rows.index, columns=absent)], axis=1), len(absent)


def rehearse(p: S.Problem, blind: pd.DataFrame, n_trials: int, seed: int, exact_rows: bool, log=None, keep_predictions: bool = False) -> dict:
    """Freeze the last finished season as if it were sealed, then score it. `blind` is that season's rows built without
    its outcomes. With `exact_rows`, they must be the problem's rows for the season exactly; otherwise (the profile,
    where a row needs the minimum in the outcome season too) they must contain them."""
    last = int(p.rows["season"].max())
    held = p.rows[p.rows["season"] == last]
    blind, added = aligned(p, blind)
    key = lambda d: set(zip(d["entity"].astype(str), d["segment"].astype(str), strict=True))      # noqa: E731
    have, want = key(blind), key(held)
    if not want <= have or (exact_rows and have != want):
        raise RehearsalFailed(f"{p.name}: season {last} built without outcomes has {len(have):,} rows, the problem holds {len(want):,} "
                              f"({len(want - have):,} missing, {len(have - want):,} extra): the rule for which rows a season holds is not the problem's")
    fz = S.freeze(p, blind.drop(columns=["y"], errors="ignore"), n_trials, seed, log=log, before=last)
    pred = fz["_predictions"].assign(_k=lambda d: d["entity"].astype(str) + "|" + d["segment"].astype(str)).set_index("_k")
    scored = held.assign(_k=held["entity"].astype(str) + "|" + held["segment"].astype(str)).set_index("_k")
    f = pred["prediction"].reindex(scored.index).to_numpy(float)
    # Every input of the season, built without its outcomes, is the value the problem holds for the same player.
    inputs = [c for cols in p.groups.values() for c in cols]
    mine = blind.assign(_k=blind["entity"].astype(str) + "|" + blind["segment"].astype(str)).set_index("_k")[inputs].reindex(scored.index)
    differ = [c for c in inputs if not np.allclose(mine[c].to_numpy(float), scored[c].to_numpy(float), equal_nan=True)]
    if differ:
        raise RehearsalFailed(f"{p.name}: {len(differ):,} inputs of season {last} differ when the season is built without outcomes, e.g. {differ[:5]}")
    y = scored["y"].to_numpy(float)
    rows = scored.reset_index(drop=True)
    out = {"season": last, "rows_frozen": int(len(pred)), "rows_scored": int(len(scored)), "selected": fz["summary"]["selected"],
           "inputs_compared": len(inputs), "inputs_absent_from_the_season": added,
           "pooled": round(S.spearman(f, y), 4), "within": round(S.within(rows, f), 4), "baselines": {}}
    for b in p.baselines:
        v = scored[b].to_numpy(float)
        if not np.allclose(v, pred[b].reindex(scored.index).to_numpy(float), equal_nan=True):
            raise RehearsalFailed(f"{p.name}: baseline {b} for season {last} differs when the season is built without outcomes")
        out["baselines"][b] = {"pooled": round(S.spearman(v, y), 4), "within": round(S.within(rows, v), 4)}
    if keep_predictions:
        out["_predictions"] = fz["_predictions"]            # row-level: the dress rehearsal's input, never written to a record
    return out


def dress(name: str, p: S.Problem, blind_last: pd.DataFrame, n_trials: int, seed: int, as_of: pd.Timestamp, log=print) -> dict:
    """VAULT-DRESS: the last finished season frozen as if sealed, serialized as a freeze serializes it, read back as the
    opening reads a stored file, and scored by the opening's own code (cfb/research/vault.py `dress`). For share and
    stay the opening's score on finished outcomes is compared with the rehearsal's own score of the same predictions:
    the same players and the same number, or the opening's outcomes do not join the file the way the search's did."""
    from cfb.research import vault as V
    reh = rehearse(p, blind_last, n_trials, seed, exact_rows=name != "profile", log=None, keep_predictions=True)
    data = S.frozen_bytes(reh.pop("_predictions"))
    opening = V.dress(name, V.parsed(data, name), reh["season"], as_of, log=log)
    out = {"problem": name, "season": reh["season"], "as_of": str(pd.Timestamp(as_of).date()), "bytes": len(data), "rehearsal": reh,
           "opening": opening, "code": os.environ.get("GITHUB_SHA", "")}
    if opening["path"] == "component":
        fin = opening["finished"]
        out["agrees_with_rehearsal"] = {
            "rows": fin["rows_scored"] == reh["rows_scored"], "within": fin.get("within") == reh["within"],
            "baselines": all(fin["baselines"].get(b, {}).get("within") == v["within"] for b, v in reh["baselines"].items())}
        out["ok"] = bool(opening["ok"]) and all(out["agrees_with_rehearsal"].values())
    else:
        out["ok"] = bool(opening["ok"])
    if name == "fit":
        # The yards test (cfb/research/vault.py `yards`) reads the fit's frozen file: the same bytes go through it.
        out["yards"] = V.dress("yards", V.parsed(data, name), reh["season"], as_of, log=log)
        out["ok"] = out["ok"] and bool(out["yards"]["ok"])
    log(f"{name}: dress rehearsal {'holds' if out['ok'] else 'DOES NOT HOLD'}")
    return out


def keep(name: str, data: bytes, store, private=PRIVATE, log=print) -> dict:
    """Store the file of record privately and in the bucket, never over an existing object."""
    sha = S.sha256(data)
    private.mkdir(parents=True, exist_ok=True)
    (private / f"{name}_{sha[:16]}.csv").write_bytes(data)
    obj = f"{PREFIX}/{name}/{sha}.csv"
    if store is None:
        log(f"{name}: no bucket configured; the frozen file is kept locally only")
        return {"sha256": sha, "object": None}
    from ingest.common.snapshots import SnapshotExists
    try:
        store.put_new(obj, data)
    except SnapshotExists:              # the same predictions were frozen before: the stored object is the record
        if S.sha256(store.get(obj)) != sha:
            raise RuntimeError(f"{obj} exists and is not this file") from None
    if S.sha256(store.get(obj)) != sha:
        raise RuntimeError(f"{obj} did not read back as written")
    return {"sha256": sha, "object": obj}


def rehearsal_only(name: str, p: S.Problem, blind_last: pd.DataFrame, vault: pd.DataFrame, n_trials: int, seed: int, log=print) -> dict:
    """The rehearsal, and the sealed season's rows checked the way a freeze checks them (the season, the columns, no
    outcome, no row twice). Nothing is predicted for the sealed season and nothing is stored."""
    reh = rehearse(p, blind_last, n_trials, seed, exact_rows=name != "profile", log=None)
    log(f"{name}: rehearsal on {reh['season']}: within {reh['within']:.4f} pooled {reh['pooled']:.4f} on {reh['rows_scored']:,} rows")
    vault, added = aligned(p, vault)
    S.check_frozen_rows(p, vault)
    return {"problem": name, "rehearsal": reh, "sealed_rows": int(len(vault)), "sealed_inputs_absent": added, "sealed_season": int(vault["season"].iloc[0]),
            "sealed_by_segment": {str(k): int(v) for k, v in vault["segment"].value_counts().sort_index().items()},
            "code": os.environ.get("GITHUB_SHA", ""), "search_of_record": f"cfb/research/output/search_{name}.json"}


def run(name: str, p: S.Problem, blind_last: pd.DataFrame, vault: pd.DataFrame, n_trials: int, seed: int, store, private=PRIVATE,
        log=print) -> dict:
    reh = rehearse(p, blind_last, n_trials, seed, exact_rows=name != "profile", log=None)
    log(f"{name}: rehearsal on {reh['season']}: within {reh['within']:.4f} pooled {reh['pooled']:.4f} on {reh['rows_scored']:,} rows")
    vault, added = aligned(p, vault)
    fz = S.freeze(p, vault, n_trials, seed, log=None)
    data = S.frozen_bytes(fz["_predictions"])
    rec = keep(name, data, store, private, log)
    return {"problem": name, "freeze": fz["summary"], "rehearsal": reh, **rec, "bytes": len(data), "sealed_inputs_absent": added,
            "code": os.environ.get("GITHUB_SHA", ""), "search_of_record": f"cfb/research/output/search_{name}.json"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rehearse", action="store_true", help="the rehearsal and a check of the sealed season's rows; nothing frozen")
    ap.add_argument("--dress", action="store_true", help="the last finished season frozen as if sealed and put through the opening's scoring; nothing stored")
    ap.add_argument("--as-of", help="--dress: the date the finished season's outcomes are also read as of (the opening's early reading)")
    a = ap.parse_args()
    from cfb.research import search_run
    from ingest.common.snapshots import store_from_env
    p = search_run.problem(a.problem)
    last = int(p.rows["season"].max())
    if last + 1 != targets.VAULT:
        raise SystemExit(f"the problem's last season is {last}; the sealed season is {targets.VAULT}")
    if a.dress:
        if not a.as_of:
            raise SystemExit("--dress needs --as-of")
        res = dress(a.problem, p, rows_without_outcomes(a.problem, last), a.trials, a.seed, pd.Timestamp(a.as_of))
        out = OUT / f"dress_{a.problem}.json"
        from cfb.research.vault import _plain
        out.write_text(json.dumps(_plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {out.relative_to(ROOT)}: nothing stored, nothing opened")
        return 0
    if a.rehearse:
        res = rehearsal_only(a.problem, p, rows_without_outcomes(a.problem, last), rows_without_outcomes(a.problem, targets.VAULT), a.trials, a.seed)
        out = OUT / f"rehearsal_{a.problem}.json"
        out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {out.relative_to(ROOT)}: {res['sealed_rows']:,} rows of season {res['sealed_season']} ready, nothing frozen")
        return 0
    store = store_from_env()
    if store is None and os.environ.get("GITHUB_ACTIONS"):
        raise SystemExit("no bucket: a freeze on a runner must store its file")
    res = run(a.problem, p, rows_without_outcomes(a.problem, last), rows_without_outcomes(a.problem, targets.VAULT), a.trials, a.seed, store)
    out = OUT / f"freeze_{a.problem}.json"
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    f = res["freeze"]
    print(f"wrote {out.relative_to(ROOT)}: season {f['season']}, {f['rows']:,} rows, trials {f['selected']}, sha256 {res['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
