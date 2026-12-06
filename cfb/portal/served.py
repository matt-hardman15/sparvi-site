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
# The profile (cfb_player_profile 2.0.0, CFBM-PUBLISH 3): each board player's forecast for next season in every
# component he had the minimum in last season, from the same day's inputs.
PROFILE_RECORD = ROOT / "cfb" / "research" / "output" / "serve_profile.json"
PROFILE_RANGES = ROOT / "cfb" / "research" / "output" / "serve_ranges_profile.json"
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


def profile_path(t: int) -> Path:
    return PRIVATE / f"profile_{t}.parquet"


def read_profile(t: int) -> pd.DataFrame | None:
    """The forecast profile for window t's board players, or None when this machine has none."""
    return pd.read_parquet(profile_path(t)) if profile_path(t).exists() else None


def percentile(z) -> np.ndarray:
    """A standardised value as a percentile of next season's qualified players. The outcome the model was fitted to is
    standardised among the players with a component's minimum in the season (cfb/research/profile_problem.py), so the
    normal curve's share below z is his place among them, to the accuracy that distribution is normal. In the
    component's own direction: the caller flips a component where lower is better."""
    from math import erf, sqrt
    return np.array([50.0 * (1.0 + erf(float(v) / sqrt(2.0))) if v == v else np.nan for v in np.asarray(z, dtype=float)])


def ranges(record=None) -> dict:
    """A table of ranges on record (serve.ranges): the fit's unless another record is named."""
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


def score_profile(m: dict, t: int, as_of: pd.Timestamp, ids: list[str], log=print) -> pd.DataFrame:
    """Each of `ids` in each profile component he had the minimum in last season: player_id, component, z (the forecast
    on the component's standardised scale), lo80 and hi80 (the range, same scale). From the inputs `score` built for the
    same day (it runs first). An input the season does not have is missing for every row, as in a freeze."""
    from cfb.research import profile_problem as PP
    from cfb.research import refit as R
    from cfb.research import serve
    as_of = pd.Timestamp(as_of)
    folder = R.PRIVATE / f"board_{t}_as_of_{as_of.date()}"
    t0 = time.time()
    with R.rolled(t - 1, as_of) as ctx:
        rows = PP.vault_rows(t, ctx, features=folder)
    del ctx
    gc.collect()
    rows = rows[rows["entity"].astype(str).isin(set(ids))].reset_index(drop=True)
    absent = [c for c in m["inputs"] if c not in rows.columns]
    if absent:
        rows = pd.concat([rows, pd.DataFrame(np.nan, index=rows.index, columns=absent)], axis=1)
    z = serve.apply(m, rows) if len(rows) else np.array([])
    lo, hi = serve.range_of(ranges(PROFILE_RANGES)["table"], rows["segment"], z, clip=None)
    log(f"served profile: {len(rows):,} player-components for {rows['entity'].nunique():,} of {len(ids):,} players ({time.time() - t0:.0f}s)")
    return pd.DataFrame({"player_id": rows["entity"].astype(str).to_numpy(), "component": rows["segment"].astype(str).to_numpy(),
                         "z": z, "lo80": lo, "hi80": hi})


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
    out = summary(sc, len(ids), len(teams), t, as_of, m)
    # The profile's forecast for the same players, from the same day's inputs (it has its own gate and model).
    if PROFILE_RECORD.exists() and PROFILE_RANGES.exists():
        R.cleared(bucket, "profile", targets.VAULT, as_of)
        pm = model(bucket, PROFILE_RECORD)
        pf = score_profile(pm, t, as_of, ids, log) if ids else pd.DataFrame(columns=["player_id", "component", "z", "lo80", "hi80"])
        pf.assign(window=t, as_of=str(as_of.date()), model_sha256=pm["sha256"]).to_parquet(profile_path(t), index=False)
        out["profile"] = {"model_sha256": pm["sha256"], "selected": pm["selected"], "players": int(pf["player_id"].nunique()),
                          "rows": int(len(pf)), "components": int(pf["component"].nunique()),
                          "z_mean": round(float(pf["z"].mean()), 4) if len(pf) else None, "z_sd": round(float(pf["z"].std()), 4) if len(pf) > 1 else None,
                          "range_width_median": round(float((pf["hi80"] - pf["lo80"]).median()), 4) if len(pf) else None}
    return out


def main() -> int:
    from cfb.research import vault as V
    from ingest.common.snapshots import store_from_env
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    ap.add_argument("--as-of")
    # The summary on record (SUMMARY) is a development run's, written only when asked. The daily job must leave it
    # alone: a tracked file changed and not committed stopped the job's push on its first full run (Dec 4 2026).
    ap.add_argument("--record", action="store_true", help="write the run's summary to the record in the repository")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = a.window or cfb().season + 1
    t0 = time.time()
    res = run(t, day, store_from_env())
    print(f"served fit: {time.time() - t0:.0f}s in all")
    print(f"served fit: {res['pairs']:,} pairs, {res['entrants_scored']:,} of {res['entrants_asked']:,} entrants")
    if a.record:
        SUMMARY.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {SUMMARY.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
