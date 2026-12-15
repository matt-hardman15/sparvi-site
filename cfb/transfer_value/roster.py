"""How teams put a roster together, and what goes with winning (TV-4).

    python -m cfb.transfer_value.roster      # writes cfb/transfer_value/output/roster.json (aggregates only)

Work is what the box score counts, in four units: pass attempts, carries, catches and tackles. A team's share of work from
a group of players is taken in each unit; overall is the mean of offense (the mean of its three units) and defense.
Linemen on offense have no statistics, so they are in the roster counts and the recruiting test only.

Where a player came from, by the rosters of every earlier season since 2014 (FBS and FCS):
  recruited_back  on this team before, never on another      recruited_new  on no roster before (a junior college or
  transfer_back   on another team before, and on this one                   lower-division player looks the same)
  transfer_new    on another team before, new to this one

Tests, written before any relation with winning was computed. Outcome: the published power rating at season's end, last
season's rating held equal. Intervals are 90%, resampling teams.
  1 share     Do teams that get more of their work from transfers do better? SHARE_SEASONS, all FBS and power conferences.
  2 kept      Of last season's work: the part done by players still on the roster (kept), and the work new transfers did
              elsewhere last season, as a share of their old teams' (added). Which goes with a better season?
              Overall, and by position room (QB passes, RB carries, WR and TE catches, DL, LB and DB tackles).
  3 forecast  Relations fitted on FIT, scored on CHECK: does knowing kept and added cut the miss?
  4 rooms     High-school ratings of the best few players in each position room, one room at a time and all together,
              beside the share of revenue-share money each position gets (Opendorse's 2025 report).
Added after the first run, for the plan's question 19 (quarterbacks take the largest share of the money): the quarterback
room's correlation in test 4 against the mean of the other seven rooms'. And a check of the labels: of the players the
portal lists as joining an FBS team, the share found on its roster who are labelled transfer_new.
No 2026 player result is read: 2026 rosters and team ratings only.
"""
from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd

from cfb.transfer_value import teams as T
from sparvi.config import RAW, ROOT

OUT = ROOT / "cfb" / "transfer_value" / "output" / "roster.json"
SHARES = ROOT / "cfb" / "transfer_value" / "prices" / "opendorse_shares.csv"
FIRST_ROSTER = 2014
WORK_SEASONS = list(range(2018, 2026))                     # at least four earlier seasons of rosters behind each
SHARE_SEASONS = [2023, 2024, 2025]
FIT, CHECK = list(range(2018, 2025)), [2025, 2026]
SOURCES = ["recruited_back", "recruited_new", "transfer_back", "transfer_new"]
UNITS = {"passes": ("passing", "ATT"), "carries": ("rushing", "CAR"), "catches": ("receiving", "REC"), "tackles": ("defensive", "TOT")}
GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "OL": "OL", "OT": "OL", "G": "OL", "C": "OL", "DL": "DL", "DE": "DL", "DT": "DL", "NT": "DL", "EDGE": "DL",
         "LB": "LB", "DB": "DB", "CB": "DB", "S": "DB"}
ROOMS = {"QB": ("passes", ["QB"]), "RB": ("carries", ["RB"]), "REC": ("catches", ["WR", "TE"]), "DL": ("tackles", ["DL"]), "LB": ("tackles", ["LB"]), "DB": ("tackles", ["DB"])}
BEST = {"QB": 2, "RB": 2, "WR": 4, "TE": 2, "OL": 7, "DL": 6, "LB": 4, "DB": 6}          # the players a room's recruiting score averages
UNRATED = 0.77                                             # about the lowest rating the source gives
TIERS = [("1 to 12", 1, 12), ("13 to 25", 13, 25), ("26 to 50", 26, 50), ("51 and below", 51, 200)]


def overall(x: pd.DataFrame) -> pd.Series:
    return (x[["passes", "carries", "catches"]].mean(axis=1) + x["tackles"]) / 2


def load_rosters(last: int) -> pd.DataFrame:
    """Every player, team and season, FBS and FCS."""
    parts = []
    for s in range(FIRST_ROSTER, last + 1):
        for f in (f"players/roster_{s}", f"extra/roster_fcs_{s}"):
            p = RAW / "cfb" / f"{f}.parquet"
            if p.exists():
                parts.append(pd.read_parquet(p, columns=["id", "team", "position", "recruitIds"]).assign(season=s))
    d = pd.concat(parts, ignore_index=True)
    d["id"], d["group"] = d["id"].astype(str), d["position"].map(GROUP).fillna("other")
    return d.drop_duplicates(["season", "id", "team"], ignore_index=True)


def load_work(seasons: list[int]) -> pd.DataFrame:
    """A row a player, team and season: his count in each unit."""
    parts = []
    for s in seasons:
        d = pd.read_parquet(RAW / "cfb" / "players" / f"stats_{s}.parquet")
        for u, (cat, kind) in UNITS.items():
            q = d[(d["category"] == cat) & (d["statType"] == kind)]
            parts.append(pd.DataFrame({"season": s, "id": q["playerId"].astype(str), "team": q["team"], "unit": u, "n": pd.to_numeric(q["stat"], errors="coerce").clip(lower=0)}))
    return pd.concat(parts, ignore_index=True).dropna().groupby(["season", "team", "id", "unit"], as_index=False)["n"].sum()


def sources(rosters: pd.DataFrame, season: int) -> pd.DataFrame:
    """Each player on a roster that season, with where he came from."""
    cur, old = rosters[rosters["season"] == season].copy(), rosters[rosters["season"] < season][["id", "team"]].drop_duplicates()
    here = pd.MultiIndex.from_frame(cur[["id", "team"]]).isin(pd.MultiIndex.from_frame(old))
    before = cur["id"].map(old.groupby("id").size()).fillna(0).to_numpy() - here
    cur["source"] = np.select([(before > 0) & here, before > 0, here], ["transfer_back", "transfer_new", "recruited_back"], "recruited_new")
    return cur


def work_by_source(src: pd.DataFrame, work: pd.DataFrame, season: int) -> pd.DataFrame:
    """Team x source: the share of the team's work in each unit, and overall."""
    w = work[work["season"] == season].merge(src[["id", "team", "source"]], on=["id", "team"], how="inner")
    x = w.pivot_table(index=["team", "source"], columns="unit", values="n", aggfunc="sum", fill_value=0)
    x = x.reindex(pd.MultiIndex.from_product([x.index.levels[0], SOURCES], names=["team", "source"]), fill_value=0)
    x = x / x.groupby("team").transform("sum")
    x["overall"] = overall(x)
    return x.reset_index().assign(season=season)


def kept_added(rosters: pd.DataFrame, work: pd.DataFrame, season: int) -> pd.DataFrame:
    """Per team: the share of last season's work still on the roster, and the shares its new players had elsewhere last season."""
    cur = rosters[rosters["season"] == season][["id", "team"]].rename(columns={"team": "now"})
    old = rosters[rosters["season"] == season - 1].drop_duplicates(["id", "team"]).set_index(["id", "team"])["group"]
    w = work[work["season"] == season - 1].copy()
    w["share"] = w["n"] / w.groupby(["team", "unit"])["n"].transform("sum")
    w["group"] = pd.MultiIndex.from_frame(w[["id", "team"]]).map(old)
    for r, (u, groups) in ROOMS.items():                                       # a room's share is of that room's own work
        q = w[(w["unit"] == u) & w["group"].isin(groups)].copy()
        q["share"], q["unit"] = q["n"] / q.groupby("team")["n"].transform("sum"), r
        w = pd.concat([w, q], ignore_index=True)
    was = w.groupby("id")["team"].agg(set)
    m = w.merge(cur, on="id")
    kept = m[m["team"] == m["now"]].pivot_table(index="now", columns="unit", values="share", aggfunc="sum", fill_value=0)
    here = {(i, t) for i, ts in was.items() for t in ts}
    new = m[(m["team"] != m["now"]) & ~pd.MultiIndex.from_frame(m[["id", "now"]]).isin(here)]
    added = new.pivot_table(index="now", columns="unit", values="share", aggfunc="sum", fill_value=0)
    cols = [*UNITS, *ROOMS]
    kept, added = kept.reindex(columns=cols, fill_value=0), added.reindex(index=kept.index, columns=cols, fill_value=0).fillna(0)
    kept["overall"], added["overall"] = overall(kept), overall(added)
    return kept.add_prefix("kept_").join(added.add_prefix("added_")).rename_axis("team").reset_index().assign(season=season)


def hs_ratings(rosters: pd.DataFrame, last: int) -> pd.Series:
    """player id -> his high-school rating, by the recruiting row's athlete id or the roster row's recruit ids."""
    rec = pd.concat([pd.read_parquet(RAW / "cfb" / "players" / f"recruits_{y}.parquet", columns=["id", "athleteId", "rating"]) for y in range(FIRST_ROSTER, last + 1)], ignore_index=True)
    rec = rec[rec["rating"].notna()].assign(id=lambda d: d["id"].astype(str))
    a = rec[rec["athleteId"].notna()].assign(player=lambda d: d["athleteId"].astype(str).str.replace(r"\.0$", "", regex=True))[["player", "rating"]]
    r = rosters[rosters["recruitIds"].notna()][["id", "recruitIds"]].drop_duplicates().rename(columns={"id": "player"})
    r = r.assign(id=r["recruitIds"].astype(str).str.split(",")).explode("id")
    b = r.merge(rec[["id", "rating"]], on="id")[["player", "rating"]]
    return pd.concat([a, b]).groupby("player")["rating"].first()


def rooms(rosters: pd.DataFrame, hs: pd.Series, season: int) -> pd.DataFrame:
    c = rosters[(rosters["season"] == season) & rosters["group"].isin(BEST)].copy()
    c["r"] = c["id"].map(hs).fillna(UNRATED).clip(lower=UNRATED)
    c = c.sort_values("r", ascending=False, kind="stable")
    c["k"] = c.groupby(["team", "group"]).cumcount()
    c = c[c["k"] < c["group"].map(BEST)]
    x = c.groupby(["team", "group"])["r"].sum().unstack().reindex(columns=list(BEST)).fillna(0)
    n = c.groupby(["team", "group"]).size().unstack().reindex(columns=list(BEST)).fillna(0)
    x = (x + (pd.Series(BEST) - n) * UNRATED) / pd.Series(BEST)
    return x.add_prefix("room_").reset_index().assign(season=season)


def standard(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """z-scores within a season, over its FBS teams."""
    g = d.groupby("season")[cols]
    return d.assign(**((d[cols] - g.transform("mean")) / g.transform("std")).add_prefix("z_"))


def _r(x: float, lo: float, hi: float, p: int = 3) -> dict:
    return {"est": round(float(x), p), "ci90": [round(float(lo), p), round(float(hi), p)]}


def given_last(d: pd.DataFrame, cols: list[str]) -> dict:
    """Each column's correlation with the rating, last season's held equal, and the points that go with one standard
    deviation when all the columns and last season's rating are fitted together."""
    z = [f"z_{c}" for c in cols]

    def stats(q: pd.DataFrame) -> list[float]:
        y, p = q["power"].to_numpy(float), q[["prev"]].to_numpy(float)
        ry = T._resid(y, p)
        return [float(np.corrcoef(T._resid(q[c].to_numpy(float), p), ry)[0, 1]) for c in z] + T._fit(q[["prev", *z]].to_numpy(float), y)[2:].tolist()
    est, (lo, hi) = stats(d), T.boot_teams(d, stats)
    k = len(cols)
    return {"team_seasons": int(len(d)), **{c: {"r": _r(est[i], lo[i], hi[i]), "points": _r(est[k + i], lo[k + i], hi[k + i], 2)} for i, c in enumerate(cols)}}


def lead(d: pd.DataFrame, a: str, b: str) -> dict:
    """Points a standard deviation of a goes with, less b's, both fitted with last season's rating."""
    def stat(q: pd.DataFrame) -> list[float]:
        v = T._fit(q[["prev", f"z_{a}", f"z_{b}"]].to_numpy(float), q["power"].to_numpy(float))
        return [float(v[2] - v[3])]
    lo, hi = T.boot_teams(d, stat)
    return _r(stat(d)[0], lo[0], hi[0], 2)


def qb_less_rest(d: pd.DataFrame) -> dict:
    """The quarterback room's correlation (last season's rating held equal) less the mean of the other rooms'."""
    def stat(q: pd.DataFrame) -> list[float]:
        p = q[["prev"]].to_numpy(float)
        ry = T._resid(q["power"].to_numpy(float), p)
        v = {g: float(np.corrcoef(T._resid(q[f"z_room_{g}"].to_numpy(float), p), ry)[0, 1]) for g in BEST}
        return [v.pop("QB") - float(np.mean(list(v.values())))]
    lo, hi = T.boot_teams(d, stat)
    return _r(stat(d)[0], lo[0], hi[0])


def label_check(src: pd.DataFrame, season: int, teams: set) -> dict:
    """Portal arrivals matched to the roster by name and school (names only here; counts leave)."""
    plain = lambda s: s.fillna("").str.lower().str.replace(r"[^a-z ]", "", regex=True).str.replace(r" (jr|sr|ii|iii|iv)$", "", regex=True).str.replace(" ", "")  # noqa: E731
    r = pd.read_parquet(RAW / "cfb" / "players" / f"roster_{season}.parquet")
    r = pd.DataFrame({"id": r["id"].astype(str), "team": r["team"], "name": plain(r["firstName"].fillna("") + " " + r["lastName"].fillna(""))}).drop_duplicates(["id", "team"])
    p = pd.read_parquet(RAW / "cfb" / "players" / f"portal_{season}.parquet")
    p = pd.DataFrame({"name": plain(p["firstName"].fillna("") + " " + p["lastName"].fillna("")), "team": p["destination"]}).dropna().drop_duplicates()
    m = p[p["team"].isin(teams)].merge(r, on=["name", "team"]).merge(src[["id", "team", "source"]], on=["id", "team"])
    return {"season": season, "found": int(len(m)), "labelled_new_transfer": round(float((m["source"] == "transfer_new").mean()), 3)}


def forecast(d: pd.DataFrame) -> dict:
    fit, check = d[d["season"].isin(FIT)], d[d["season"].isin(CHECK)]
    models = {"last": ["prev"], "kept": ["prev", "z_kept_overall"], "added": ["prev", "z_added_overall"], "both": ["prev", "z_kept_overall", "z_added_overall"]}
    y, e = check["power"].to_numpy(float), {}
    for m, cols in models.items():
        b = T._fit(fit[cols].to_numpy(float), fit["power"].to_numpy(float))
        e[m] = np.abs(y - np.c_[np.ones(len(check)), check[cols].to_numpy(float)] @ b)
    e = pd.DataFrame(e).assign(team=check["team"].to_numpy())
    out = {"team_seasons": int(len(check)), "mae": {m: round(float(e[m].mean()), 3) for m in models}}
    for m in ("kept", "added", "both"):
        lo, hi = T.boot_teams(e, lambda q, m=m: [float((q["last"] - q[m]).mean())])
        out[f"{m}_cuts"] = _r((e["last"] - e[m]).mean(), lo[0], hi[0])
    return out


def mean_shares(w: pd.DataFrame) -> dict:
    cols = [*UNITS, "overall"]
    g = w.groupby("source")[cols].mean()
    return {"teams": int(w[["team", "season"]].drop_duplicates().shape[0]), **{c: {s: round(float(g.loc[s, c]), 3) for s in SOURCES} for c in cols}}


def main() -> dict:
    last = max(CHECK)
    rosters, rt = load_rosters(last), T.ratings()
    rt["power4"], rt["rank"] = T.is_power(rt["conf"], rt["season"], rt["team"]), rt.groupby("season")["power"].rank(ascending=False, method="first")
    work = load_work(list(range(FIRST_ROSTER, max(WORK_SEASONS) + 1)))
    src = {s: sources(rosters, s) for s in WORK_SEASONS}
    w = pd.concat([work_by_source(src[s], work, s) for s in WORK_SEASONS]).merge(rt, on=["team", "season"])
    base = rt.merge(rt.assign(season=rt["season"] + 1)[["team", "season", "power"]].rename(columns={"power": "prev"}), on=["team", "season"])

    wide = w[w["season"].isin(SHARE_SEASONS)].pivot_table(index=["team", "season"], columns="source", values="overall").reset_index()
    wide["transfers"] = wide["transfer_new"] + wide["transfer_back"]
    share = standard(base.merge(wide, on=["team", "season"]), ["transfers", "transfer_new"])
    seasons = sorted([*FIT, *CHECK])
    ka = standard(base.merge(pd.concat([kept_added(rosters, work, s) for s in seasons]), on=["team", "season"]), [f"{k}_{c}" for k in ("kept", "added") for c in ["overall", *ROOMS]])
    hs = hs_ratings(rosters, last)
    rm = standard(base.merge(pd.concat([rooms(rosters, hs, s) for s in seasons]), on=["team", "season"]), [f"room_{g}" for g in BEST])
    recent, cur = w[w["season"].isin(SHARE_SEASONS)], max(WORK_SEASONS)
    now = src[cur][src[cur]["team"].isin(rt[rt["season"] == cur]["team"])]
    with open(SHARES, encoding="utf-8", newline="") as f:
        money = {r["label"]: float(r["percent"]) for r in csv.DictReader(f) if r["kind"] == "share of revenue-share pool"}
    by_unit = w[(w["season"] == cur) & w["source"].str.startswith("transfer")].groupby("team")[[*UNITS]].sum()
    late = ka[ka["season"].isin(CHECK)]
    weeks = json.loads((T.SITE / f"team_week_{last}.json").read_text(encoding="utf-8"))["weeks"]
    one = lambda d, c: {k: v for k, v in given_last(d, [c]).items() if k != "team_seasons"}[c]["r"]  # noqa: E731
    scopes = {"fbs": lambda d: d, "power4": lambda d: d[d["power4"]]}
    res = {
        "seasons": {"work": WORK_SEASONS, "share": SHARE_SEASONS, "fit": FIT, "check": CHECK, "current_through_week": int(weeks[-1])}, "boot": T.BOOT, "seed": T.SEED,
        "by_season": {str(s): {n: mean_shares(f(g)) for n, f in scopes.items()} for s, g in w.groupby("season")},
        "roster": {g: {"players": int(len(x)), **{s: round(float((x["source"] == s).mean()), 3) for s in SOURCES}} for g, x in now.groupby("group")},
        "tiers": [{"tier": n, **mean_shares(recent[recent["rank"].between(a, b)])} for n, a, b in TIERS],
        "share": {n: {c: one(f(share), c) for c in ("transfers", "transfer_new")} | {"team_seasons": int(len(f(share)))} for n, f in scopes.items()},
        "kept": {n: {p: given_last(f(q), ["kept_overall", "added_overall"]) | {"lead": lead(f(q), "kept_overall", "added_overall")}
                     for p, q in (("fit", ka[ka["season"].isin(FIT)]), ("check", ka[ka["season"].isin(CHECK)]), ("all", ka))} for n, f in scopes.items()},
        "kept_rooms": {n: {"kept": given_last(f(ka), [f"kept_{r}" for r in ROOMS]), "added": given_last(f(ka), [f"added_{r}" for r in ROOMS])} for n, f in scopes.items()},
        "forecast": {n: forecast(f(ka)) for n, f in scopes.items()},
        "rooms": {n: given_last(f(rm), [f"room_{g}" for g in BEST]) for n, f in scopes.items()},
        "qb_less_rest": {n: qb_less_rest(f(rm)) for n, f in scopes.items()},
        "money": money, "best": BEST, "labels": label_check(src[cur], cur, set(now["team"])),
        "sd_check": {c: round(float(late.groupby("season")[f"{c}_overall"].std().mean()), 3) for c in ("kept", "added")},
        "teams": [{"team": r.team, "conf": r.conf, "power": round(r.power, 1), "rank": int(r.rank), **{s: round(float(getattr(r, s)), 3) for s in SOURCES}, **{u: round(float(by_unit.loc[r.team, u]), 3) for u in UNITS}}
                  for r in wide[wide["season"] == cur].merge(rt, on=["team", "season"]).sort_values("rank").itertuples()],
        "means": {str(s): {c: round(float(g[c].mean()), 3) for c in ("kept_overall", "added_overall")} for s, g in ka.groupby("season")},
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    r = main()
    for k in ("by_season", "roster", "tiers", "share", "kept", "kept_rooms", "forecast", "rooms", "means", "qb_less_rest", "money", "labels", "sd_check"):
        print("==", k, json.dumps(r[k]))
