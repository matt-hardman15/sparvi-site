"""A program's returning room on the portal board (CFBM-PUBLISH 4, `cfb_player_share`): the players on its roster last
season who are taken to be back, each with his share of the team's work last season and the share the served share
model projects for him next season if he is back, and the high-school recruits committed to it at the position.

Who is listed (Matt, Dec 9 2026): a player with eligibility left who is not in the portal is taken to be back. A player
the store's estimate gives no season left (cfb/research/groups/who.py: `clock_left` from the 2027 window, the five-year
clock alone, BOARD-FIVE-YEAR; `seasons_left` before it) is left out and counted; one it
gives a single season, or no estimate, is listed with a flag, because that estimate is the least reliable (at FBS
programs on 2022 to 2025, 65% of starting quarterbacks it gave one season were back, against 91% with three or more;
cfb/research/output/share_back_rule.json). Nobody on the board is in the room he is leaving.

A player who has declared for the NFL draft is not back either (PORTAL-DECLARED, Matt, Dec 14 2026; version 2.0.1): no
portal entry says so, so the declarations table (ingest/cfb/declared.py: the tracker's rows and hand rows) is read,
each declaration is linked to the one player of that name on that team's scored rows, and he is taken out of the room
before it is scaled and listed under `declared` with last season's share. A declaration that links to nobody (a
lineman, a defender, a name spelled another way) changes nothing and is counted in the summary. Nothing here is
written to the ledger.

The model (2.0.0, SHARE-LEVEL) is the share-back model: the share candidate's procedure fitted on players who were back
with their team (cfb/research/matrix_problems.py `share_back`), scored once on 2026 and passed (the share card's
`clean_test`), refitted with that season and kept in the private bucket (cfb/research/serve.py `from_refit`; its record
is cfb/research/output/serve_share_back.json, and nothing else is ever loaded). Each day the coming season's rows are
built as of that day, the way the refit's rows were (`vault_rows`), from the same day's inputs the served fit builds,
and scored.

What a projected share is: his share of his team's dropbacks, carries or targets next season if he is back. Each is a
forecast on its own, so a room's can add to more than all of its work; where they do, the room's projections and
ranges are scaled down together until they add to one (`SCALE_ABOVE`), and the file says by how much.

Its own module and its own file (rooms_<t>.json), so that the board's export (cfb/portal/export.py, the fit model's
code) does not change with it. The scored table is row-level and private; the site file holds, per program and
position, the names and shares shown. A recruit is listed by name only: never a rating or a star count (Matt, Nov 15).

    python -m cfb.portal.room                      # the coming window as of today: score, then write the site file
    python -m cfb.portal.room --as-of 2026-12-08 --record
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sparvi.config import RAW, ROOT, cfb

MODEL = "cfb_player_share"
PROBLEM = "share_back"
MODEL_RECORD = ROOT / "cfb" / "research" / "output" / "serve_share_back.json"
RANGES_RECORD = ROOT / "cfb" / "research" / "output" / "serve_ranges_share_back.json"
VAULT_RECORD = ROOT / "cfb" / "research" / "output" / "vault_2026_share_back_first.json"
ELIG = "who_seasons_left"
# From the 2027 window a player's seasons left are his five-year clock's (BOARD-FIVE-YEAR, Matt, Jan 1 2027). The estimate
# above is the lesser of the clock and four seasons of competition less those he has used, the rule before June 23
# 2026; under the new rule only the clock counts, and a player already enrolled gets the better of the two, which is
# the clock. On the old estimate a player who had played in four straight seasons was left out of his room with a
# season still to play (Northwestern's and Iowa State's quarterbacks, December 2026). The model's inputs are not
# changed: this decides only who is listed.
ELIG_CLOCK, CLOCK_FROM = "who_clock_left", 2027


def elig_column(t: int, columns) -> str:
    """The rows' column a room reads seasons left from: the clock's from CLOCK_FROM, where the rows carry it."""
    return ELIG_CLOCK if t >= CLOCK_FROM and ELIG_CLOCK in columns else ELIG
FLAG_AT = 1                        # seasons left by the estimate at or under which a listed player is flagged
SCALE_ABOVE = 1.0                  # a room whose projections add to more than this is scaled down to it
PRIVATE = RAW / "cfb" / "research" / "served"
SUMMARY = ROOT / "cfb" / "research" / "output" / "served_board_share.json"
OUT = ROOT / "site" / "data" / "cfb" / "portal"
GROUPS = ("QB", "RB", "WR", "TE")
TOP = 8                            # players shown per program and position, by projected share
# A recruit's listed position to the board's groups. "ATH" names no position and is left out (the page says so).
RECRUIT_GROUP = {"QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE"}
COLS = ["player_id", "segment", "team", "name", "prediction", "lo80", "hi80", "share_l1", "seasons_left"]


class NotScored(RuntimeError):
    pass


def path(t: int) -> Path:
    return PRIVATE / f"share_{t}.parquet"


def read(t: int) -> pd.DataFrame | None:
    """The scored table for season t, or None when this machine has none."""
    return pd.read_parquet(path(t)) if path(t).exists() else None


def ranges() -> dict:
    from cfb.portal import served as SV
    return SV.ranges(RANGES_RECORD)


# ---- scoring (the daily job; a machine with the research tables and the bucket) -----------------------------------------
def score(m: dict, t: int, as_of: pd.Timestamp, log=print) -> pd.DataFrame:
    """Every skill-position player who was on a team in season t - 1, with the model's projected share of his team's
    work in season t: player_id, segment, team (the one he was on), name, prediction, share_l1. From inputs built as of
    `as_of`: the folder the served fit made for the same day when it is there, made here otherwise."""
    from cfb.research import matrix_problems as MP
    from cfb.research import refit as R
    from cfb.research import serve
    from cfb.research.groups import context as C
    as_of = pd.Timestamp(as_of)
    folder = R.PRIVATE / f"board_{t}_as_of_{as_of.date()}"
    t0 = time.time()
    if not (folder / f"features_{t}.parquet").exists():
        R.features_apart(t - 1, as_of, folder)                   # in its own process: the memory comes back
        log(f"served share: season {t} inputs as of {as_of.date()} built ({time.time() - t0:.0f}s)")
    with R.rolled(t - 1, as_of) as ctx:
        rows = MP.vault_rows(PROBLEM, t, ctx, features=folder)
        team = C.team_in(ctx, t - 1)
        r = ctx.roster(t - 1)
        names = (r["firstName"].fillna("").astype(str).str.strip() + " " + r["lastName"].fillna("").astype(str).str.strip()).str.strip()
        names.index = r["id"].astype(str)
    del ctx
    gc.collect()
    absent = [c for c in m["inputs"] if c not in rows.columns]
    if absent:                                                   # an input the season does not have is missing for every row, as in a freeze
        rows = pd.concat([rows, pd.DataFrame(np.nan, index=rows.index, columns=absent)], axis=1)
    pred = serve.apply(m, rows) if len(rows) else np.array([])
    ids = rows["entity"].astype(str)
    elig = elig_column(t, rows.columns)
    out = pd.DataFrame({"player_id": ids.to_numpy(), "segment": rows["segment"].astype(str).to_numpy(),
                        "team": ids.map(team).to_numpy(), "name": ids.map(names[~names.index.duplicated()]).to_numpy(),
                        "prediction": pred, "share_l1": rows["share_l1"].to_numpy(float),
                        "seasons_left": rows[elig].to_numpy(float) if elig in rows.columns else np.nan})
    log(f"served share: {len(out):,} players scored, {int(out['team'].notna().sum()):,} with a team; seasons left from {elig} "
        f"({int((out['seasons_left'] <= 0).sum()):,} with none) ({time.time() - t0:.0f}s)")
    return out


def summary(sc: pd.DataFrame, t: int, as_of: pd.Timestamp, m: dict, fbs: list[str]) -> dict:
    """Counts and distributions only: what leaves the job."""
    d = sc[sc["team"].isin(fbs)]
    room = d.assign(p=d["prediction"].clip(0, 1)).groupby(["team", "segment"])["p"].sum()
    out = {"window": t, "as_of": str(pd.Timestamp(as_of).date()), "model_sha256": m["sha256"], "selected": m["selected"],
           "trained_on": m["trained_on"], "players": int(len(sc)), "players_at_fbs_programs": int(len(d)), "programs": int(d["team"].nunique()),
           "unnamed": int(d["name"].isna().sum() + (d["name"] == "").sum()), "positions": {}}
    for g, x in d.groupby("segment"):
        q = x["prediction"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        rs = room.xs(g, level="segment")
        out["positions"][str(g)] = {
            "players": int(len(x)), "mean": round(float(x["prediction"].mean()), 4),
            "quantiles": {f"{int(k * 100)}": round(float(v), 4) for k, v in q.items()},
            "below_zero": round(float((x["prediction"] < 0).mean()), 4), "above_one": round(float((x["prediction"] > 1).mean()), 4),
            "rank_correlation_with_share_before": round(float(x["prediction"].rank().corr(x["share_l1"].rank())), 4),
            # A room's projected shares added up, entrants still in it: near what a team's returning players keep.
            "room_sum": {f"{int(k * 100)}": round(float(v), 4) for k, v in rs.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()}}
    return out


def run(t: int, as_of: pd.Timestamp, bucket, log=print) -> dict:
    """Score season t's players and keep the table (private). Refused by the refit's own gate unless the opening's
    stored result says the share candidate passed."""
    from cfb.portal import served as SV
    from cfb.research import refit as R
    from cfb.research import serve, targets
    as_of = pd.Timestamp(as_of)
    R.cleared(bucket, PROBLEM, targets.VAULT, as_of)
    m = SV.model(bucket, MODEL_RECORD)
    sc = score(m, t, as_of, log)
    lo, hi = serve.range_of(ranges()["table"], sc["segment"], sc["prediction"])
    sc = sc.assign(lo80=lo, hi80=hi, window=t, as_of=str(as_of.date()), model_sha256=m["sha256"])
    PRIVATE.mkdir(parents=True, exist_ok=True)
    sc.to_parquet(path(t), index=False)
    from cfb.portal import board as B
    fbs = sorted(B.UpcomingLoader(t).load(f"teams_{t}", as_of, columns=["school"])["school"].unique())
    return summary(sc, t, as_of, m, fbs)


# ---- the site file ------------------------------------------------------------------------------------------------------
def _r(v, d=3):
    return None if v is None or pd.isna(v) else round(float(v), d)


def test_of_record() -> dict:
    """The share candidate's one clean test, as its record holds it: what the page and the card's reason state."""
    rec = json.loads(VAULT_RECORD.read_text(encoding="utf-8"))
    c = rec[PROBLEM]
    return {"read_as_of": rec["opening"]["as_of"], "season": rec["opening"]["season"], "rows": c["rows_scored"], "passed": bool(c["passed"]),
            "within": c["within"], "baselines": {k: {"within": v["within"], "edge": v["edge"]["est"], "edge_90": v["edge"]["ci90"]}
                                                 for k, v in c["baselines"].items()}}


def head(t: int, as_of: pd.Timestamp) -> dict:
    from backtest.gate import require_passing
    from sparvi import registry
    st, rg = require_passing(MODEL), ranges()
    return {"window": t, "as_of": str(pd.Timestamp(as_of).date()), "model": registry.stamp(MODEL)["label"], "state": st["state"],
            "reason": st.get("reason"), "top": TOP, "range_level": rg["level"], "range_rows": rg["rows"], "range_seasons": rg["seasons"],
            "range_held": rg["held_out"]["all"], "test": test_of_record(), "given_back": True, "flag_at": FLAG_AT, "scale_above": SCALE_ABOVE}


def signees(recruits: pd.DataFrame, fbs: set[str]) -> dict[tuple[str, str], list[str]]:
    """(program, position group) -> the names of the class's recruits committed there, in name order. Names only."""
    r = recruits[recruits["committedTo"].isin(fbs) & recruits["position"].isin(RECRUIT_GROUP) & recruits["name"].notna()]
    r = r.assign(group=r["position"].map(RECRUIT_GROUP), name=r["name"].astype(str).str.strip())
    r = r[r["name"] != ""].drop_duplicates(["committedTo", "group", "name"])
    return {k: sorted(g["name"]) for k, g in r.groupby(["committedTo", "group"])}


def _name_key(name) -> str:
    from ingest.cfb.declared import name_key
    return name_key(str(name)) if isinstance(name, str) else ""


def link_declared(sc: pd.DataFrame, declared: pd.DataFrame | None) -> tuple[dict[str, str], list[str]]:
    """(player id -> the day he declared, the declarations linked to nobody). A declaration is linked to the one scored
    player on that team whose name is the same once case, punctuation and a Jr. or III are set aside; two such players,
    or none, link nobody: a wrong man out of a room is worse than a declared one left in it."""
    if declared is None or not len(declared):
        return {}, []
    by = sc.assign(key=sc["name"].map(_name_key)).groupby(["team", "key"])["player_id"].agg(lambda s: sorted(set(s.astype(str))))
    linked, loose = {}, []
    for r in declared.sort_values(["school", "name"]).itertuples():
        ids = by.get((r.school, _name_key(r.name)), [])
        if len(ids) == 1:
            linked[ids[0]] = None if pd.isna(r.announced) else str(r.announced)
        else:
            loose.append(f"{r.name} ({r.school})")
    return linked, loose


def rooms(sc: pd.DataFrame, entrants: set[str], fbs: list[str], recruits: pd.DataFrame | None = None, top: int = TOP,
          declared: dict[str, str] | None = None) -> dict:
    """Per FBS program and position: `players` (the `top` by projected share among the players taken to be back: id,
    name, last season's share, projected share, the range's ends, and 1 when his eligibility is flagged), `more` (how
    many others are taken to be back), `out` (players the estimate gives no season left, not listed), `scaled` (the
    factor a room's projections and ranges were multiplied by so that they add to one, or None) and `signees`. A
    player on the board is never in the room of the program he is leaving. A program with nobody at a position has an
    empty list there. `declared` (player id -> day) are the players who have declared for the draft: each is taken out
    before anything else is counted or scaled, and listed in his room's `declared` (id, name, last season's share, the
    day), largest share first; a room nobody declared from has no such key. One who is also on the board is the board's."""
    d = sc[sc["team"].isin(set(fbs)) & ~sc["player_id"].astype(str).isin(entrants) & sc["name"].notna() & (sc["name"] != "")]
    draft = d[d["player_id"].astype(str).isin(set(declared or {}))]
    d = d[~d["player_id"].astype(str).isin(set(declared or {}))]
    draft = draft.sort_values(["share_l1", "name", "player_id"], ascending=[False, True, True])
    went = {key: [[str(r.player_id), r.name, _r(r.share_l1), declared[str(r.player_id)]] for r in g.itertuples()]
            for key, g in draft.groupby(["team", "segment"], sort=False)}
    left = d["seasons_left"].astype(float) if "seasons_left" in d.columns else pd.Series(np.nan, index=d.index)
    gone = d[left <= 0]
    d = d[~(left <= 0)].assign(flag=(left.isna() | (left <= FLAG_AT)).astype(int), p=d["prediction"].clip(0, 1))
    total = d.groupby(["team", "segment"])["p"].transform("sum")
    k = np.where(total > SCALE_ABOVE, SCALE_ABOVE / total.where(total > 0, 1.0), 1.0)
    d = d.assign(k=k, p=d["p"] * k, lo80=d["lo80"].clip(0, 1) * k, hi80=d["hi80"].clip(0, 1) * k)
    d = d.sort_values(["team", "segment", "p", "name", "player_id"], ascending=[True, True, False, True, True])
    sg = signees(recruits, set(fbs)) if recruits is not None else {}
    by = {key: g for key, g in d.groupby(["team", "segment"])}
    n_out = gone.groupby(["team", "segment"]).size().to_dict()
    out = {}
    for team in sorted(fbs):
        out[team] = {}
        for g in GROUPS:
            x = by.get((team, g))
            shown = [] if x is None else [[str(r.player_id), r.name, _r(r.share_l1), _r(r.p), _r(r.lo80), _r(r.hi80), int(r.flag)] for r in x.head(top).itertuples()]
            # A room a hair over one is scaled by a factor that prints as 1.0: the page has nothing to say about it, and
            # the standing test takes a stated scale to be a reduction (the portal run of Dec 14 2026 stopped on one).
            factor = None if x is None or _r(x["k"].iloc[0]) >= 1.0 else _r(x["k"].iloc[0])
            out[team][g] = {"players": shown, "more": 0 if x is None else max(0, len(x) - top), "out": int(n_out.get((team, g), 0)),
                            "scaled": factor, "signees": sg.get((team, g), []),
                            **({"declared": went[(team, g)]} if (team, g) in went else {})}
    return out


def document(t: int, as_of: pd.Timestamp, sc: pd.DataFrame, board: dict, fbs: list[str], recruits: pd.DataFrame | None,
             declared: pd.DataFrame | None = None) -> dict:
    """rooms_<t>.json. `board` is the window's board file as just written: its players are the ones a room leaves out.
    `declared` is the declarations the board acts on (ingest.cfb.declared.leaving), or None on a machine without them."""
    if str(sc["as_of"].iloc[0]) != str(pd.Timestamp(as_of).date()) or int(sc["window"].iloc[0]) != t:
        raise NotScored(f"the scored rooms on this machine are for window {int(sc['window'].iloc[0])} as of {sc['as_of'].iloc[0]}, "
                        f"not window {t} as of {pd.Timestamp(as_of).date()}")
    if board["window"] != t or board["as_of"] != str(pd.Timestamp(as_of).date()):
        raise NotScored(f"the board on file is window {board['window']} as of {board['as_of']}, not window {t} as of {pd.Timestamp(as_of).date()}")
    entrants = {str(p["id"]) for p in board["players"]}
    linked, loose = link_declared(sc[sc["team"].isin(set(fbs))], declared)
    programs = rooms(sc, entrants, fbs, recruits, declared=linked)
    n = sum(len(v.get("declared", [])) for p in programs.values() for v in p.values())
    return {**head(t, as_of), "left_out": len(entrants), "recruit_class": t if recruits is not None else None,
            "declared": n, "declared_unlinked": len(loose), "programs": programs}


def export(t: int, as_of: pd.Timestamp) -> dict:
    """Write rooms_<t>.json and list the window in rooms_index.json. NotScored without the day's scored table."""
    from cfb.portal import board as B
    from sparvi.io import write_json
    sc = read(t)
    if sc is None or not len(sc):
        raise NotScored(f"no scored rooms for window {t} on this machine")
    board = json.loads((OUT / f"board_{t}.json").read_text(encoding="utf-8"))
    L = B.UpcomingLoader(t)
    fbs = sorted(L.load(f"teams_{t}", as_of, columns=["school"])["school"].unique())
    from ingest.cfb.players import seasons
    rec = L.load(f"players_recruits_{t}", as_of) if t in seasons()["recruits"] else None
    from ingest.cfb.declared import leaving
    dec = f"players_declared_{t}"
    declared = leaving(L.load(dec, as_of)) if dec in L.tables and L.tables[dec][1].path.exists() else None
    doc = document(t, as_of, sc, board, fbs, rec, declared)
    write_json(OUT / f"rooms_{t}.json", doc)
    # The index: which windows have rooms, and for each what the page's notes say about the model (the rooms file
    # itself is read only when a program is picked).
    idx = OUT / "rooms_index.json"
    old = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else {}
    about = {**old.get("about", {}), str(t): {k: v for k, v in doc.items()
                                              if k not in ("programs", "left_out", "declared", "declared_unlinked")}}
    write_json(idx, {"windows": sorted(set(old.get("windows", [])) | {t}, reverse=True), "about": about})
    n = sum(len(v["players"]) for p in doc["programs"].values() for v in p.values())
    return {"window": t, "as_of": doc["as_of"], "programs": len(doc["programs"]), "shown": n,
            "declared": doc["declared"], "declared_unlinked": doc["declared_unlinked"],
            "signees": sum(len(v["signees"]) for p in doc["programs"].values() for v in p.values())}


def export_or_keep(t: int, as_of: pd.Timestamp) -> dict | None:
    """export, or None with the published file kept when this machine has no scored table and is not required to
    (SPARVI_REQUIRE_SCORED=1 in the refresh workflows, as for the board)."""
    try:
        return export(t, as_of)
    except NotScored as e:
        if os.environ.get("SPARVI_REQUIRE_SCORED") == "1":
            raise
        print(f"returning rooms, {t} window: kept as published ({e})")
        return None


def main() -> int:
    from cfb.research import vault as V
    from ingest.common.snapshots import store_from_env
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    ap.add_argument("--as-of")
    ap.add_argument("--no-score", action="store_true", help="write the site file from the scored table already on this machine")
    # As for the served fit: the summary on record is a development run's. The daily job leaves it alone.
    ap.add_argument("--record", action="store_true", help="write the scoring run's summary to the record in the repository")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = a.window or cfb().season + 1
    if not a.no_score:
        t0 = time.time()
        res = run(t, day, store_from_env())
        print(f"served share: {res['players']:,} players, {res['players_at_fbs_programs']:,} at {res['programs']} FBS programs ({time.time() - t0:.0f}s in all)")
        if a.record:
            SUMMARY.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
            print(f"wrote {SUMMARY.relative_to(ROOT)}")
    print(export_or_keep(t, day))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
