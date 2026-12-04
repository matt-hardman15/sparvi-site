"""The served fit on the portal board (CFBM-PUBLISH): every entrant of the coming window at every FBS program, scored
by the refitted fit model each day.

The model is the refit's (cfb/research/serve.py `from_refit`): the trials the refit selected, fitted on seasons through
the last one played, kept in the private bucket under its hash. Its record (cfb/research/output/serve_fit.json) names
the object and the hash, and nothing else is ever loaded. Each day the coming season's inputs are built as of that day
(the research store, in a process of its own), every (entrant, program) pair is made the way the model's own rows
were (serve.pair_rows) and scored.

Who is scored is the board's question, not the model's: the board's entrants (CFBD's entries and, on the site's board,
the players who have said they will transfer). An announced player enters here only as an id to score. Nothing about
his announcement is an input: the research loader still refuses that table.

The table is row-level and private (data/raw/cfb/research/served/): the board reads it and publishes ranks, a share
and a range. The summary this module prints and writes holds counts and distributions only.

    python -m cfb.portal.served                    # the coming window as of today
    python -m cfb.portal.served --as-of 2026-12-04
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sparvi.config import RAW, ROOT, cfb

MODEL_RECORD = ROOT / "cfb" / "research" / "output" / "serve_fit.json"
RANGES_RECORD = ROOT / "cfb" / "research" / "output" / "serve_ranges_fit.json"
PRIVATE = RAW / "cfb" / "research" / "served"
SUMMARY = ROOT / "cfb" / "research" / "output" / "served_board_fit.json"
GROUPS = ("QB", "RB", "WR", "TE")


class NoModel(RuntimeError):
    pass


def path(t: int) -> Path:
    return PRIVATE / f"fit_pairs_{t}.parquet"


def read(t: int) -> pd.DataFrame | None:
    """The scored table for window t, or None when this machine has none."""
    return pd.read_parquet(path(t)) if path(t).exists() else None


def ranges(record=None) -> dict:
    """The table of ranges on record (cfb/research/output/serve_ranges_fit.json: serve.ranges)."""
    record = RANGES_RECORD if record is None else record
    if not record.exists():
        raise NoModel(f"no table of ranges on record ({record.relative_to(ROOT)})")
    return json.loads(record.read_text(encoding="utf-8"))


def model(bucket, record=MODEL_RECORD) -> dict:
    """The served fit model of record, read from the private bucket and checked against the hash its record names."""
    from cfb.research import search as S
    from cfb.research import serve
    if not record.exists():
        raise NoModel(f"no served model on record ({record.relative_to(ROOT)})")
    rec = json.loads(record.read_text(encoding="utf-8"))
    if bucket is None:
        raise NoModel("no bucket: the served model is kept only there")
    data = bucket.get(rec["object"])
    if data is None or S.sha256(data) != rec["sha256"]:
        raise NoModel(f"{rec['object']} is not in the bucket as its record describes it")
    m = serve.loads(data)
    m["sha256"] = rec["sha256"]
    return m


def score(m: dict, t: int, as_of: pd.Timestamp, ids: list[str], teams: list[str], log=print) -> pd.DataFrame:
    """Each of `ids` at each of `teams` for season t, from inputs built as of `as_of`: player_id, team, segment,
    prediction, share_l1 (his share last season, the simplest thing to set beside it). A player the season's matrix
    has no row for is left out (the caller counts them)."""
    from cfb.research import matrix_problems as MP
    from cfb.research import refit as R
    from cfb.research import serve
    as_of = pd.Timestamp(as_of)
    folder = R.PRIVATE / f"board_{t}_as_of_{as_of.date()}"
    t0 = time.time()
    R.features_apart(t - 1, as_of, folder)                       # in its own process: the memory comes back
    log(f"served fit: season {t} inputs as of {as_of.date()} built ({time.time() - t0:.0f}s)")
    with R.rolled(t - 1, as_of) as ctx:
        frame = MP.season_frame(ctx, t, with_outcomes=False, features=folder)
        pairs = pd.DataFrame({"player_id": np.repeat(np.array(ids, dtype=object), len(teams)), "team": np.tile(np.array(teams, dtype=object), len(ids))})
        t0 = time.time()
        sc = serve.score_pairs(m, ctx, t, frame, pairs, keep=("share_l1",))
        log(f"served fit: {len(sc):,} pairs scored of {len(pairs):,} asked ({time.time() - t0:.0f}s)")
    del frame, ctx
    gc.collect()
    return sc.reset_index(drop=True)


def summary(sc: pd.DataFrame, asked: int, teams: int, t: int, as_of: pd.Timestamp, m: dict) -> dict:
    """Counts and distributions only: what leaves the job."""
    out = {"window": t, "as_of": str(pd.Timestamp(as_of).date()), "model_sha256": m["sha256"], "selected": m["selected"],
           "trained_on": m["trained_on"], "entrants_asked": asked, "entrants_scored": int(sc["player_id"].nunique()),
           "programs": teams, "pairs": int(len(sc)), "positions": {}}
    for g, d in sc.groupby("segment"):
        q = d["prediction"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        per = d.groupby("player_id")["prediction"]
        out["positions"][str(g)] = {
            "entrants": int(d["player_id"].nunique()), "mean": round(float(d["prediction"].mean()), 4),
            "quantiles": {f"{int(k * 100)}": round(float(v), 4) for k, v in q.items()},
            "below_zero": round(float((d["prediction"] < 0).mean()), 4), "above_one": round(float((d["prediction"] > 1).mean()), 4),
            # How much of the spread is the player and how much the program: the board ranks players inside a program.
            "sd_between_players": round(float(per.mean().std()), 4), "sd_within_player": round(float(per.std().mean()), 4),
            "rank_correlation_with_share_before": round(float(per.mean().rank().corr(d.groupby("player_id")["share_l1"].first().rank())), 4)}
    return out


def run(t: int, as_of: pd.Timestamp, bucket, log=print) -> dict:
    from cfb.fit import model as M
    from cfb.portal import board as B
    from cfb.research import refit as R
    from cfb.research import targets
    as_of = pd.Timestamp(as_of)
    R.cleared(bucket, "fit", targets.VAULT, as_of)              # the refit's own gate: the opening's stored result says it passed
    m = model(bucket)
    L = M.live(B.UpcomingLoader(t))
    e = M.entrants(L, t, as_of)
    teams = sorted(L.load(f"teams_{t}", as_of, columns=["school"])["school"].unique())
    ids = sorted(e["player_id"].astype(str).unique())
    log(f"served fit: {len(ids):,} entrants, {len(teams)} programs")
    sc = score(m, t, as_of, ids, teams, log) if ids else pd.DataFrame(columns=["player_id", "team", "segment", "prediction", "share_l1"])
    from cfb.research import serve
    lo, hi = serve.range_of(ranges()["table"], sc["segment"], sc["prediction"])
    # A share: the model's number is kept as it is for the order, and shown inside 0 and 1.
    sc = sc.assign(lo80=lo, hi80=hi, window=t, as_of=str(as_of.date()), model_sha256=m["sha256"])
    PRIVATE.mkdir(parents=True, exist_ok=True)
    sc.to_parquet(path(t), index=False)
    return summary(sc, len(ids), len(teams), t, as_of, m)


def main() -> int:
    from cfb.research import vault as V
    from ingest.common.snapshots import store_from_env
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    ap.add_argument("--as-of")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = a.window or cfb().season + 1
    t0 = time.time()
    res = run(t, day, store_from_env())
    print(f"served fit: {time.time() - t0:.0f}s in all")
    SUMMARY.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {SUMMARY.relative_to(ROOT)}: {res['pairs']:,} pairs, {res['entrants_scored']:,} of {res['entrants_asked']:,} entrants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
