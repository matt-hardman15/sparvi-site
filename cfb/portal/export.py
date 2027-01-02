"""Write the portal board's site data (SC-3a): site/data/cfb/portal/{index,board_<t>,programs_<t>}.json.

The only writer of these files. Per player: last season's aggregates (share, adjusted EPA per play and its percentile,
value over replacement, yards), size, experience, market tier, top components, similar players, destination. No
247Sports stars or ratings (Matt, Nov 15: used only inside the tier). Per program: its experimental fit top 25 by
position (ranks only, no probabilities), role availability, style in words, whether it kept its head coach.

Windows: the last completed window (as of May 1, after the spring window) and the coming one, shown before it opens
(Matt, Nov 17: programs, rooms, and openings first; entrants as CFBD records them, and before that the players who
have said they will transfer: PORTAL-ANNOUNCED, Matt Nov 30). The ledger freeze still waits for CFBD's entries and
lists only them (freeze.py: windows(require_entries=True), build(announced=False)).

    python cfb/portal/export.py                       # every window the board shows
    python cfb/portal/export.py --window 2027 --as-of 2027-01-05
"""
from __future__ import annotations

import argparse

import pandas as pd

from backtest.gate import require_passing
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.portal import board as B
from cfb.portal import eligibility as EL
from cfb.portal import players as P
from cfb.portal import value as V
from ingest.cfb.players import seasons
from sparvi import registry
from sparvi.config import ROOT, cfb
from sparvi.io import write_json

OUT = ROOT / "site" / "data" / "cfb" / "portal"
# The portal window for season t opens in January of t (one winter window since the 2025-26 cycle; before that,
# December and a spring window). A window with no entrants yet is listed with this month so the board can say when
# it opens instead of showing an empty list with only a build date.
PORTAL_OPENS_MONTH = 1


def opens(t: int) -> str:
    """YYYY-MM of the month the portal window for season t opens."""
    return f"{t}-{PORTAL_OPENS_MONTH:02d}"
MODEL = "cfb_system_fit"
PROJ_MODEL = "cfb_player_projection"
VALUE_MODEL = "cfb_player_value"
PROFILE_MODEL = "cfb_player_profile"
# Seasons left (BOARD-EXPORT, Dec 2 2026). No source field says how much eligibility a player has left: CFBD's roster
# class year is a default for most rows and its portal `eligibility` says only whether he can play right away. Under
# Division I's rule of June 23 2026 a player has five years from first enrolling to play, with no redshirt or
# hardship year added; players already enrolled get the better of that and the old four-seasons-in-five-years rule,
# which ran on the same five-year clock. So the estimate is five minus the seasons since he first enrolled (`exp`).
# It is an estimate: `exp` comes from his recruiting class or roster seasons, so junior-college and prep years can be
# missed, and a mission, military service or pregnancy pauses the clock. Shown from the first window under the rule.
# Here and not in board.py: it is a display field, and board.py is the fit model's code (a change there is a version).
ELIGIBILITY_YEARS = 5
# Windows whose board is never rebuilt (CFBM-PUBLISH, Matt Dec 4 2026). From the 2027 window the fit list is the served
# fit's (cfb_system_fit 2.0.0), which learned from the 2026 season: ranking the 2026 window with it would be grading
# with the answers. That window's files stay as version 1.1.16 wrote them, and say so in their own `model` field.
FROZEN_WINDOWS = (2026,)
ELIGIBILITY_FROM = 2027


def seasons_left(exp, t: int) -> int | None:
    """Estimated seasons a player can still play, from season t on; None for a window before the five-year rule."""
    return None if t < ELIGIBILITY_FROM or exp is None or pd.isna(exp) else max(0, ELIGIBILITY_YEARS - int(exp))


def windows(today: pd.Timestamp, require_entries: bool = False) -> list[tuple[int, pd.Timestamp]]:
    """The completed window (season = cfb().season: its board as of May 1; not a window in FROZEN_WINDOWS, whose
    board is kept as published) and the next one as of today: always for the site, only once it has entries for the
    ledger (require_entries)."""
    cur = cfb().season
    out = [] if cur in FROZEN_WINDOWS else [(cur, pd.Timestamp(f"{cur}-05-01"))]
    nxt = cur + 1
    if nxt in seasons()["portal"]:
        from backtest.asof import Loader
        if not require_entries or len(M.portal(Loader(), nxt, today)):
            out.append((nxt, today.normalize()))
    return out


def _r(v, d):
    return None if v is None or pd.isna(v) else round(float(v), d)


def value_check() -> dict | None:
    """The value model's check on past windows (cfb/portal/value_fit.py), cut to what the page states: per position,
    how many players, the held-out rank correlation with next-season yards for the model and for last season's yards,
    the edge with its 90% interval, and how often the range held."""
    f = V.fitted()
    if f is None:
        return None
    k = f["chosen"]
    return {"windows": f["windows"], "model": k, "version": f["version"], "discount": f["discount"], "discount_n": f["discount_n"],
            "positions": {g: {"n": c["n"], "rho": c[k]["rho"], "rho_last_yards": c["rho_last_yards"], "edge": c[k]["edge"],
                              "edge_90": c[k]["edge_90"], "coverage80": f["coverage80"][g]} for g, c in f["check"].items()}}


def player_rows(pl: pd.DataFrame, t: int, value: pd.DataFrame | None = None) -> list[dict]:
    """One row a player. `left` (estimated seasons left, seasons_left) is written only for a window under the
    five-year rule; an older window's rows have no such key. A count confirmed by hand (cfb/portal/eligibility.py)
    replaces the estimate and the row says so (`left_by: hand`). `val`, `val_lo`, `val_hi` (the value index and its range,
    cfb/portal/value.py) are written for the players `value` has: those over the backup minimum; `val_all` (the index over
    his seasons left, later seasons discounted) where he also has `left`."""
    rows = []
    val = {} if value is None else {k: {c: int(v) for c, v in r.items()} for k, r in value.to_dict("index").items()}
    f = V.fitted()
    known = EL.confirmed(t)                 # seasons left confirmed by hand replace the estimate (BOARD-ELIG)

    def left_of(r) -> dict:
        est = seasons_left(r.exp, t)
        return {} if est is None else EL.apply({"id": r.player_id, "left": est}, known)

    def over_seasons(r) -> dict:
        left = left_of(r).get("left")
        if f is None or left is None or r.player_id not in val:
            return {}
        return {"val_all": int(round(val[r.player_id]["val"] * V.seasons_factor(left, f["discount"])))}
    for r in pl.sort_values(["group", "vor", "player_id"], ascending=[True, False, True]).itertuples():
        rows.append({"id": r.player_id, "name": r.name, "pos": r.group, "from": r.team_from, "lvl": r.level,
                     "ht": _r(r.height, 0), "wt": _r(r.weight, 0), "exp": int(r.exp),
                     **{k: v for k, v in left_of(r).items() if k != "id"}, "share": _r(r.share, 3),
                     "epa": _r(r.epa_adj, 3), "epa_pct": _r(r.epa_pct, 0), "vor": _r(r.vor, 1), "yds": _r(r.yards, 0),
                     **val.get(r.player_id, {}), **over_seasons(r),
                     "tier": int(r.tier), "floor": bool(r.floor), "str": list(r.strengths), "sim": list(r.similar),
                     "dest": None if pd.isna(r.destination) else r.destination, "best": list(r.best),
                     "entered": str(pd.Timestamp(r.transferDate).date()) if pd.notna(r.transferDate) and not r.unfiled else None,
                     "st": r.status, "ann": r.announced})
    return rows


def export_defense(L, t: int, as_of: pd.Timestamp) -> int:
    """defense_<t>.json (BOARD-DEFENSE): the window's defenders and what each did last season (cfb/portal/defense.py). A
    listing with no model behind it, so it carries no version and waits on no scored table. Returns how many."""
    # What the file holds is decided in cfb/portal/defense_open.py (`document`), which is not one of the fit card's
    # code files: a change to the defenders' data is then not a version of the fit model (DEF-PAGES, Dec 5 2026).
    from cfb.portal import defense_open as DO
    doc = DO.document(L, t, as_of, left=lambda exp: seasons_left(exp, t), urls=OUT.parent / "player_urls.json")
    write_json(OUT / f"defense_{t}.json", doc)
    return len(doc["players"])


def export(t: int, as_of: pd.Timestamp) -> dict:
    st = require_passing(MODEL)
    pst = require_passing(PROJ_MODEL)
    L = B.UpcomingLoader(t)                      # kept: the player records read the seasons the build already loaded
    OUT.mkdir(parents=True, exist_ok=True)
    defenders = export_defense(L, t, as_of)      # first: it needs nothing the fit list needs
    res = B.build(t, as_of, loader=L)
    if res.get("served"):
        # The forecast profile for the same day must be here too: checked before any file is written.
        from cfb.portal import served as SV
        P.with_forecast({}, SV.read_profile(t), t, as_of)
    stamp = registry.stamp(MODEL)
    head = {"window": t, "as_of": str(as_of.date()), "model": stamp["label"], "model_state": st["state"],
            "model_reason": st.get("reason"), "proj_model": registry.stamp(PROJ_MODEL)["label"], "proj_state": pst["state"],
            "proj_reason": pst.get("reason"), "entrants": int(len(res["players"])),
            "announced": int((res["players"]["status"] == "announced").sum()), "opens": opens(t),
            "membership_from": res.get("membership_from"), "similar_from": B.SIMILAR_FROM}
    if res.get("served"):
        # Before any file is written: the board file and the programs file both carry it (the page reads the board's).
        # What the page says about the served fit's list: what the number is, how its range was made and how often it
        # held on seasons the procedure had not seen (cfb/research/serve.py `ranges`).
        from cfb.portal import served as SV
        rg = SV.ranges()
        head["fit"] = {"kind": "share", "unscored": int(res.get("unscored", 0)), "range_level": rg["level"], "range_rows": rg["rows"],
                       "range_seasons": rg["seasons"], "range_held": rg["held_out"]["all"]}
        # Projected yards from this window on (cfb_player_projection 2.0.0): rebuilt from that share, with a range
        # from the procedure's own misses on past seasons' transfers (cfb/proj/rebuilt.py).
        from cfb.proj import rebuilt as RB
        yr, y = RB.table_of_record(), res["yards"]
        head["proj"] = {"kind": y["kind"], "unprojected": int(y["shown"] - y["players_shown_yards"]), "range_level": yr["level"],
                        "range_rows": yr["rows"], "range_seasons": yr["seasons"], "range_held": yr["held"],
                        "test": RB.test_of_record()}
        # The same for the profile's forecast on each player's page (cfb_player_profile 2.0.0).
        pr, pst2 = SV.ranges(SV.PROFILE_RANGES), require_passing(PROFILE_MODEL)
        head["profile"] = {"model": registry.stamp(PROFILE_MODEL)["label"], "state": pst2["state"], "reason": pst2.get("reason"),
                           "range_level": pr["level"], "range_rows": pr["rows"], "range_seasons": pr["seasons"], "range_held": pr["held_out"]["all"]}
    OUT.mkdir(parents=True, exist_ok=True)
    # The value index (BOARD-VALUE, cfb_player_value): his history adjusted for level, at programs with an opening, on
    # a scale where 100 is an average FBS starter at the position. The same loader the build used.
    value, vhead = V.for_board(L, t, as_of, res["players"], res["programs"], B.PROJ_LAST_TRAIN)
    if vhead:
        vst = require_passing(VALUE_MODEL)
        head["value"] = {**vhead, "label": registry.stamp(VALUE_MODEL)["label"], "state": vst["state"], "reason": vst.get("reason")}
    rows = player_rows(res["players"], t, value)
    # His page's path (CFB-PLAYER-PAGES): given once and never changed (the registry only grows). The board links to it.
    reg = P.register_urls(OUT.parent / "player_urls.json", rows)
    rows = [{**r, "url": reg[r["id"]][-1]} for r in rows]
    write_json(OUT / f"board_{t}.json", {**head, "tier_rules": {str(k): v for k, v in B.TIER_RULES.items()}, "players": rows})
    # One record a player for his page: the board's row with his seasons and last season's profile.
    write_json(OUT / f"players_{t}.json", {"window": t, "as_of": str(as_of.date()), "players": P.records(L, t, as_of, rows, forecast=bool(res.get("served")))})
    numbers = {"horizon_years": B.HORIZON_YEARS, "strengths_n": B.N_STRENGTHS, "similar_seasons": B.SIMILAR_SEASONS, "last_cohort": B.LAST_COHORT,
               "backup_min": dict(LB.BACKUP_MIN), "elig_years": ELIGIBILITY_YEARS, "elig_from": ELIGIBILITY_FROM,
               "served_from": B.SERVED_FROM, "proj_last_train": B.PROJ_LAST_TRAIN, "last_season": t - 1,
               "open_clock": M.CLOCK_YEARS if M.clock_applies(t) else None}      # how an opening counts a player not in the portal (BOARD-FIVE-YEAR)
    if value_check():
        numbers["value_check"] = value_check()
    write_json(OUT / f"programs_{t}.json", {**head, "top": B.TOP_FIT, "numbers": numbers, "programs": res["programs"]})
    return {"window": t, "as_of": str(as_of.date()), "players": int(len(res["players"])), "announced": head["announced"],
            "defenders": defenders, "opens": opens(t), "result": res}


def export_or_keep(t: int, as_of: pd.Timestamp) -> dict | None:
    """export, or None with the window's published files kept when its scored table is missing on a machine that is
    not required to have it. The refresh workflows set SPARVI_REQUIRE_SCORED=1 (they make the table first, and a
    missing one is a failure there); a laptop or a pull request's rebuild holds no research tables and no bucket, so
    the board it shows is the last one published. Never another model's list under this one's name."""
    import os
    try:
        return export(t, as_of)
    except B.NotScored as e:
        if os.environ.get("SPARVI_REQUIRE_SCORED") == "1":
            raise
        print(f"portal board, {t} window: kept as published ({e})")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    ap.add_argument("--as-of")
    a = ap.parse_args()
    today = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    wins = [(a.window, today)] if a.window else windows(today)
    done = [{k: v for k, v in r.items() if k != "result"} for r in (export_or_keep(t, d) for t, d in wins) if r is not None]
    write_index(done)
    print(done)


def write_index(done: list[dict]) -> None:
    """index.json: every window on the board, newest first (windows not rebuilt this run keep their entry)."""
    import json
    idx = OUT / "index.json"
    old = json.loads(idx.read_text(encoding="utf-8"))["windows"] if idx.exists() else []
    keep = {w["window"]: w for w in old}
    keep.update({w["window"]: {k: v for k, v in w.items() if k != "result"} for w in done})
    write_json(idx, {"windows": [keep[k] for k in sorted(keep, reverse=True)]})


if __name__ == "__main__":
    main()
