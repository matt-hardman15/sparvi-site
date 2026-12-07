"""PROJ-1X-2026: where the 1.x projection's skill comes from and where it went, on its registered folds (2021 to 2025).

The 1.x projection's clean test was the 2026 season, and the opening of December 3, 2026 scored it: it lost to a
player's own last-season yards at quarterback and tied at tight end. The stored result holds a correlation by
position and nothing about why. This reads no 2026 outcome (it refuses a season after 2025). It rebuilds the
registered walk-forward folds, where every outcome is a season the program has long used, and asks of each:

  by fold       the projection and its two registered baselines, by position, with the edge over each
  by status     the same for returners, transfers and freshmen
  pieces        how well each multiplied piece matched what happened: the player's share of his program's work, the
                program's plays, and his rate
  swaps         the projection again with one piece replaced by what happened (the share he got at that program, the
                plays the program ran, the rate he posted): the piece whose replacement lifts the correlation most
                is the piece costing the most
  the leader    how often the program's leader in the category was on its projected roster at all, and how often
                the projection named him first (against naming last season's leader on the same roster)

A projection is share x plays x rate (quarterbacks: dropback share x pass plays x yards per dropback; running backs:
carry share x run plays x the backs' part of the runs x yards per carry; receivers: share of receiving yards x pass
plays x the program's receiving yards per pass play).

  the cause     found from the above: the share piece broke in the 2025 fold, for players with no recruiting rating.
                The share model fills a missing rating with the lowest rating in the table it is handed
                (cfb/proj/shares.py `design`), and the source's 2023 class holds one rating of 0.07 where every other
                is about 0.70 or more. That player is in the 2024 season's rows only, so from the 2025 fold on the
                training rows are filled at 0.07 and the predicted rows at about 0.72. `check` runs every fold again
                with ratings under RATING_FLOOR treated as missing and nothing else changed.

Since projection 2.0.2 (PROJ-HS-FILL) the projection itself reads such a rating as missing and uses one fill, so a
run of this now writes development_1x_folds_fixed.json and its `check` must equal its main result; the record of the
fault is development_1x_folds.json, made by the code before the fix (its `code` names the commit).

Counts and statistics only (cfb/proj/output/development_1x_folds.json): the repository is public, so no player or
program is named.

    python -m cfb.proj.diagnose
"""
from __future__ import annotations

import gc
import json
import os

import numpy as np
import pandas as pd

from sparvi.config import ROOT

OUT = ROOT / "cfb" / "proj" / "output" / "development_1x_folds.json"            # the record before the fix (2.0.1's code)
OUT_FIXED = ROOT / "cfb" / "proj" / "output" / "development_1x_folds_fixed.json"  # the same folds with PROJ-HS-FILL (2.0.2)
LAST = 2025                         # the last season this may score: 2026 is read only by the vault
POSITIONS = ("QB", "RB", "WR", "TE")
STATUSES = ("returner", "transfer", "freshman")
N_BOOT = 1000
SEED = 7
SWAPS = ("share", "plays", "rate", "all")
RATING_FLOOR = 0.5                  # a recruiting rating under this is not a rating (the scale's low end is about 0.70)


def _r(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _rho(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    return float(a.rank().corr(b.rank())) if len(a) > 2 and a.nunique() > 1 and b.nunique() > 1 else float("nan")


def _f(x, k: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def ratings(L, last: int, as_of) -> dict:
    """What the share model's fill for a missing rating rests on: the recruiting ratings on file, counted."""
    from cfb.proj import pit
    r = pit._recruits(L, last, as_of)
    r = r[r["rating"].notna()]
    low = r[r["rating"] < RATING_FLOOR]
    return {"ratings": int(len(r)), "under_the_floor": int(len(low)), "under_the_floor_with_a_player_id": int(low["athleteId"].notna().sum()),
            "lowest": _f(r["rating"].min()), "lowest_at_or_over_the_floor": _f(r.loc[r["rating"] >= RATING_FLOOR, "rating"].min()),
            "classes_of_those_under": sorted(int(y) for y in low["year"].unique())}


def without_low_ratings():
    """Make the projection read ratings under the floor as missing. Returns the function that undoes it."""
    from cfb.proj import pit
    orig = pit._recruits

    def cleaned(L, last, as_of):
        r = orig(L, last, as_of).copy()
        r.loc[r["rating"] < RATING_FLOOR, "rating"] = np.nan
        return r
    pit._recruits = cleaned

    def undo():
        pit._recruits = orig
    return undo


def rows(seasons: list[int], log=print) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The registered folds for `seasons`: every scored row with the projection's pieces and what happened to each.
    Also one row per program and season (projected and actual plays) and one per program, position and season (the
    program's actual leader and whether the projected roster held him)."""
    from backtest import runner
    from backtest.asof import Loader
    from cfb.fit import labels as LB
    from cfb.fit import model as M
    from cfb.profile import engine as G
    from cfb.proj import pit
    from cfb.research.phase0_rows import _spec
    assert max(seasons) <= LAST, f"this may not score a season after {LAST}"
    mod, _, folds = _spec("cfb_player_projection")
    L = Loader()
    out, teams, leaders = [], [], []
    for f in folds:
        t = f.test_season
        if t not in seasons:
            continue
        assert t <= LAST
        pred, audit = runner.fold_predictions(mod, L, f)
        assert audit["passes"], audit
        df = runner.score_fold(mod, L, f, pred)
        st = L.__dict__["_proj_state"][(t, pd.Timestamp(f.decision_date), None, None)]
        cte = st["cte"].assign(entity_id=[f"{t}|{tm}|{c}|{k}" for tm, c, k in zip(st["cte"]["team"], st["cte"]["category"], st["cte"]["key"], strict=True)])
        df = df.merge(cte[["entity_id", "team", "group", "pos", "key", "share", "rate", "last_share"]].drop_duplicates("entity_id"), on="entity_id", how="left")
        assert df["group"].notna().all(), "a scored row has no row in the projection's state"
        vol, ctx = st["vol"], st["ctx"]
        games = df["team"].map(vol["games"]).to_numpy(float)
        qb, rb = (df["group"] == "QB").to_numpy(), (df["group"] == "RB").to_numpy()
        plays = np.where(rb, df["team"].map(vol["run_pg"]).to_numpy(float), df["team"].map(vol["pass_pg"]).to_numpy(float)) * games
        rb_frac = df["team"].map(ctx["rb_frac_hat"]).to_numpy(float)
        rec_ypd = df["team"].map(ctx["rec_ypd_hat"]).to_numpy(float)
        df["plays"] = plays
        df["mult"] = np.where(rb, rb_frac, 1.0)                              # the backs' part of the runs
        df["rate_used"] = np.where(qb | rb, df["rate"].to_numpy(float), rec_ypd)
        again = df["share"] * df["plays"] * df["mult"] * df["rate_used"]
        assert np.allclose(again, df["point"], rtol=1e-6, atol=1e-6), "the pieces do not multiply back to the projection"
        # What happened in season t.
        cur, prev = pit.season(L, t), pit.season(L, t - 1)
        played = {t - 1: prev["played"], t: cur["played"]}
        moved = LB.transfers({t - 1: prev["roster"], t: cur["roster"]}, t, M.portal(L, t, M.done(t)).assign(season=t), played)
        new_id = dict(zip(moved["prev_id"].dropna().astype(str), moved.loc[moved["prev_id"].notna(), "player_id"].astype(str), strict=True))
        df["oid"] = [new_id.get(str(k), str(k)) for k in df["key"]]
        work = cur["work"].assign(player_id=lambda d: d["player_id"].astype(str))
        here = work.set_index(["team", "player_id", "group"])["share"]
        here = here[~here.index.duplicated()]
        df["share_actual"] = [float(here.get((tm, o, g), 0.0)) for tm, o, g in zip(df["team"], df["oid"], df["group"], strict=True)]
        tm_t = cur["team"].set_index("team")
        df["plays_actual"] = np.where(rb, df["team"].map(tm_t["run"]).to_numpy(float), df["team"].map(tm_t["pass"]).to_numpy(float))
        df["mult_actual"] = np.where(rb, df["team"].map(tm_t["rb_frac"]).to_numpy(float), 1.0)
        p = cur["p"].assign(player_id=lambda d: d["player_id"].astype(str))
        pn = p.set_index(["player_id", "group"])
        pn = pn[~pn.index.duplicated()]
        n_act = np.array([float(pn["n"].get((o, g), 0.0)) for o, g in zip(df["oid"], df["group"], strict=True)])
        r_act = np.array([float(pn["rate"].get((o, g), np.nan)) for o, g in zip(df["oid"], df["group"], strict=True)])
        need = df["group"].map(pit.RATE_MIN_N).to_numpy(float)
        own = np.where(n_act >= need, r_act, np.nan)                         # his own rate, with enough plays to mean something
        df["rate_actual"] = np.where(qb | rb, own, df["team"].map(tm_t["rec_ypd"]).to_numpy(float))
        df["season"] = t
        df["no_rating"] = df["entity_id"].map(cte.drop_duplicates("entity_id").set_index("entity_id")["hs"]).isna().to_numpy()
        df["fill_predicted"] = float(st["hs_fill"])                         # the lowest rating among the predicted rows
        out.append(df)
        # One row per program: its projected and actual plays.
        both = vol.index.intersection(tm_t.index)
        teams.append(pd.DataFrame({"season": t, "pass_hat": (vol["pass_pg"] * vol["games"]).reindex(both).to_numpy(float),
                                   "run_hat": (vol["run_pg"] * vol["games"]).reindex(both).to_numpy(float),
                                   "pass": tm_t["pass"].reindex(both).to_numpy(float), "run": tm_t["run"].reindex(both).to_numpy(float)}))
        # One row per program and position: the program's actual leader in yards, and whether its projected roster held him.
        cat = {"QB": ("QB", None), "RB": ("RB", None), "WR": ("REC", "WR"), "TE": ("REC", "TE")}
        pos_of = cur["roster"].assign(pid=lambda d: d["id"].astype(str)).drop_duplicates("pid").set_index("pid")["position"]
        grp_of = pos_of.map(G.POSITION_GROUP)
        for g, (pool, only) in cat.items():
            a = p[p["group"] == pool]
            if only:
                a = a[a["player_id"].map(grp_of) == only]
            a = a[a["team"].isin(tm_t.index) & (a["yards"] > 0)]
            lead = a.sort_values("yards", ascending=False).drop_duplicates("team")
            d = df[df["position"] == g]
            on = d.groupby("team")["oid"].agg(set).to_dict()
            status = {(tm, o): s for tm, o, s in zip(d["team"], d["oid"], d["status"], strict=True)}
            tot = a.groupby("team")["yards"].sum()
            first_proj = d.sort_values("point", ascending=False).drop_duplicates("team").set_index("team")["oid"]
            first_last = d.sort_values("carry", ascending=False).drop_duplicates("team").set_index("team")["oid"]
            first_share = d.sort_values("share_only", ascending=False).drop_duplicates("team").set_index("team")["oid"]
            for r in lead.itertuples():
                held = r.player_id in on.get(r.team, set())
                leaders.append({"season": t, "position": g, "held": held, "status": status.get((r.team, r.player_id), "not on the roster"),
                                "leader_part": float(r.yards / max(tot[r.team], 1.0)),
                                "named_by_projection": bool(first_proj.get(r.team) == r.player_id),
                                "named_by_last_season": bool(first_last.get(r.team) == r.player_id),
                                "named_by_share_only": bool(first_share.get(r.team) == r.player_id)})
        log(f"fold {t}: {len(df):,} scored rows")
        L.__dict__["_proj_state"].clear()
        gc.collect()
    return pd.concat(out, ignore_index=True), pd.concat(teams, ignore_index=True), pd.DataFrame(leaders)


def swapped(d: pd.DataFrame, which: str) -> np.ndarray:
    """The projection with one piece replaced by what happened; a piece with no actual value keeps its projection."""
    share = d["share_actual"] if which in ("share", "all") else d["share"]
    plays = d["plays_actual"].fillna(d["plays"]) if which in ("plays", "all") else d["plays"]
    mult = d["mult_actual"].fillna(d["mult"]) if which in ("plays", "all") else d["mult"]
    rate = d["rate_actual"].fillna(d["rate_used"]) if which in ("rate", "all") else d["rate_used"]
    return (share * plays * mult * rate).to_numpy(float)


def edge(d: pd.DataFrame, a: str, b: str, rng) -> dict:
    """Pearson r of `a` with the outcome minus that of `b`, with a 90% interval from resampling players."""
    ids = d["player"].to_numpy()
    uniq, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    A, B, Y = d[a].to_numpy(float), d[b].to_numpy(float), d["y"].to_numpy(float)
    draws = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[i]:starts[i + 1]] for i in pick])
        draws.append(_r(A[idx], Y[idx]) - _r(B[idx], Y[idx]))
    return {"point": _f(_r(A, Y) - _r(B, Y)), "interval_90": [_f(np.nanquantile(draws, 0.05)), _f(np.nanquantile(draws, 0.95))]}


def skill(d: pd.DataFrame, rng=None) -> dict:
    out = {"rows": int(len(d)), "outcome_zero": _f((d["y"] == 0).mean()), "mean_outcome": _f(d["y"].mean(), 1),
           "r": {c: _f(_r(d[c], d["y"])) for c in ("point", "carry", "share_only")},
           "rank": {c: _f(_rho(d[c], d["y"])) for c in ("point", "carry", "share_only")},
           "bias": _f((d["point"] - d["y"]).mean(), 1), "mae": {c: _f((d[c] - d["y"]).abs().mean(), 1) for c in ("point", "carry", "share_only")}}
    if rng is not None and len(d) > 30:
        out["edge"] = {b: edge(d, "point", b, rng) for b in ("carry", "share_only")}
    return out


def pieces(d: pd.DataFrame) -> dict:
    has = d["rate_actual"].notna()
    sw = {w: _f(_r(swapped(d, w), d["y"])) for w in SWAPS}
    base = _r(d["point"], d["y"])
    return {"share": {"r": _f(_r(d["share"], d["share_actual"])), "rank": _f(_rho(d["share"], d["share_actual"])),
                      "last_share_r": _f(_r(d["last_share"], d["share_actual"])),
                      "mean_projected": _f(d["share"].mean()), "mean_actual": _f(d["share_actual"].mean()),
                      "mean_abs_miss": _f((d["share"] - d["share_actual"]).abs().mean())},
            "rate": {"rows": int(has.sum()), "r": _f(_r(d.loc[has, "rate_used"], d.loc[has, "rate_actual"])),
                     "mean_projected": _f(d.loc[has, "rate_used"].mean(), 3), "mean_actual": _f(d.loc[has, "rate_actual"].mean(), 3)},
            "r_with_a_piece_replaced_by_what_happened": sw,
            "lift": {w: _f(v - base) if v is not None else None for w, v in sw.items()}}


def by_status(d: pd.DataFrame) -> dict:
    tot = max(float(d["y"].sum()), 1.0)
    out = {}
    for s in STATUSES:
        g = d[d["status"] == s]
        if len(g) < 10:
            continue
        out[s] = {**skill(g), "part_of_the_yards": _f(g["y"].sum() / tot),
                  "share": {"mean_projected": _f(g["share"].mean()), "mean_actual": _f(g["share_actual"].mean()),
                            "r": _f(_r(g["share"], g["share_actual"])), "last_share_r": _f(_r(g["last_share"], g["share_actual"]))}}
    return out


def leader(ld: pd.DataFrame) -> dict:
    if ld.empty:
        return {}
    held = ld[ld["held"]]
    return {"programs": int(len(ld)), "leader_on_the_projected_roster": _f(ld["held"].mean()),
            "leader_was": {str(k): _f(v) for k, v in ld["status"].value_counts(normalize=True).items()},
            "leaders_part_of_the_programs_yards": _f(ld["leader_part"].mean()),
            "named_first": {"projection": _f(ld["named_by_projection"].mean()), "last_season": _f(ld["named_by_last_season"].mean()),
                            "share_only": _f(ld["named_by_share_only"].mean())},
            "named_first_when_on_the_roster": {"projection": _f(held["named_by_projection"].mean()) if len(held) else None,
                                               "last_season": _f(held["named_by_last_season"].mean()) if len(held) else None}}


def plays(tm: pd.DataFrame) -> dict:
    return {"programs": int(len(tm)),
            "pass": {"r": _f(_r(tm["pass_hat"], tm["pass"])), "bias": _f((tm["pass_hat"] - tm["pass"]).mean(), 1),
                     "mae": _f((tm["pass_hat"] - tm["pass"]).abs().mean(), 1), "mean_actual": _f(tm["pass"].mean(), 1)},
            "run": {"r": _f(_r(tm["run_hat"], tm["run"])), "bias": _f((tm["run_hat"] - tm["run"]).mean(), 1),
                    "mae": _f((tm["run_hat"] - tm["run"]).abs().mean(), 1), "mean_actual": _f(tm["run"].mean(), 1)}}


def report(d: pd.DataFrame, tm: pd.DataFrame, ld: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    seasons = sorted(int(s) for s in d["season"].unique())
    early = [s for s in seasons if s < LAST]
    res = {"positions": {}, "plays": {"all": plays(tm), "by_season": {str(s): plays(tm[tm["season"] == s]) for s in seasons}}}
    for g in POSITIONS:
        x, lx = d[d["position"] == g], ld[ld["position"] == g] if len(ld) else ld
        spans = {"all": x, f"{early[0]}_to_{early[-1]}": x[x["season"].isin(early)], str(LAST): x[x["season"] == LAST]} if early else {"all": x}
        res["positions"][g] = {
            "spans": {k: {**skill(v, rng), "pieces": pieces(v), "by_status": by_status(v),
                          "leader": leader(lx if k == "all" else lx[lx["season"].isin(v["season"].unique())])} for k, v in spans.items()},
            "by_season": {str(s): {**skill(x[x["season"] == s], rng), "pieces": pieces(x[x["season"] == s]),
                                   "status_counts": {str(k): int(v) for k, v in x.loc[x["season"] == s, "status"].value_counts().items()},
                                   "leader": leader(lx[lx["season"] == s])} for s in seasons}}
    return res


def rating_rows(d: pd.DataFrame) -> dict:
    """By position and season: the rows with and without a recruiting rating, the fill the predicted rows got, and how
    the projection did on each."""
    out = {}
    for g in POSITIONS:
        x = d[d["position"] == g]
        out[g] = {str(int(s)): {"fill_in_the_predicted_rows": _f(v["fill_predicted"].iloc[0]),
                                **{k: {"rows": int(len(w)), "r": _f(_r(w["point"], w["y"])), "carry_r": _f(_r(w["carry"], w["y"])),
                                       "share_mean_projected": _f(w["share"].mean()), "share_mean_actual": _f(w["share_actual"].mean())}
                                   for k, w in (("with_a_rating", v[~v["no_rating"]]), ("without", v[v["no_rating"]]))}}
                  for s, v in x.groupby("season")}
    return out


def compact(res: dict) -> dict:
    return {g: {s: {"rows": v["rows"], "r": v["r"], "edge": v.get("edge"), "share_r": v["pieces"]["share"]["r"],
                    "named_first": v["leader"].get("named_first")} for s, v in P["by_season"].items()}
            for g, P in res["positions"].items()}


def main() -> int:
    from backtest.asof import Loader
    seasons = list(range(2021, LAST + 1))
    d, tm, ld = rows(seasons)
    res = {"what": "the 1.x projection on its registered folds: its pieces against what happened, by position, season and kind of player",
           "exploratory": True, "reads_no_season_after": LAST, "seasons": seasons, "rows": int(len(d)), "bootstrap": N_BOOT, "seed": SEED,
           **report(d, tm, ld), "by_rating": rating_rows(d),
           "ratings_on_file": ratings(Loader(), LAST, pd.Timestamp(f"{LAST}-05-01"))}
    del d, tm, ld
    gc.collect()
    undo = without_low_ratings()
    try:
        d2, tm2, ld2 = rows(seasons)
    finally:
        undo()
    res["check"] = {"what": f"every fold again with recruiting ratings under {RATING_FLOOR} treated as missing; nothing else changed",
                    "rating_floor": RATING_FLOOR, "rows": int(len(d2)), "positions": compact(report(d2, tm2, ld2)),
                    "by_rating": rating_rows(d2)}
    res["code"], res["run"] = os.environ.get("GITHUB_SHA", ""), os.environ.get("GITHUB_RUN_ID", "")
    OUT_FIXED.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIXED.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    for g in POSITIONS:
        print(g, json.dumps({s: [v["r"]["point"], res["check"]["positions"][g][s]["r"]["point"]] for s, v in res["positions"][g]["by_season"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
