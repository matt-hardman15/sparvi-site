"""CFBM-0: what is in data/raw/cfb today. Seasons, row counts, and the coverage of the fields a feature store would read.

    python -m cfb.research.phase0_inventory

Reads the local raw files as they are (an inventory, not a model input) and writes aggregate counts only to
cfb/research/output/phase0_inventory.json. Makes no CFBD call. The current season's tables are counted, nothing more.
"""
from __future__ import annotations

import re

import pandas as pd

from cfb.fit.portal import link
from sparvi import io
from sparvi.config import ROOT, cfb

RAW = ROOT / "data" / "raw" / "cfb"
OUT = ROOT / "cfb" / "research" / "output" / "phase0_inventory.json"


def _files(folder, stem: str) -> dict[int, pd.DataFrame]:
    out = {}
    for p in sorted(folder.glob(f"{stem}_*.parquet")):
        m = re.fullmatch(rf"{stem}_(\d{{4}})", p.stem)
        if m:
            out[int(m.group(1))] = pd.read_parquet(p)
    return out


def _share(x) -> float:
    return round(float(pd.Series(x).mean()), 4) if len(x) else None


def _span(d: dict) -> dict:
    return {"first": min(d), "last": max(d), "seasons": len(d), "missing": sorted(set(range(min(d), max(d) + 1)) - set(d))}


def main() -> dict:
    season = cfb().season
    P = RAW / "players"
    res: dict = {"season_in_progress": season, "tables": {}}
    T = res["tables"]

    games, plays, pp = _files(RAW, "games"), _files(RAW, "plays"), _files(P, "play_players")
    by = {}
    for s in sorted(plays):
        g, p = games[s], plays[s]
        done = g[g["completed"].fillna(False).astype(bool)]
        with_plays = set(p["gameId"])
        k = pp.get(s)
        row = {"fbs_games": int(len(done)), "fbs_games_with_plays": _share(done["id"].isin(with_plays)),
               "games_in_plays": int(p["gameId"].nunique()), "games_only_in_plays": int(len(with_plays - set(g["id"]))),
               "plays": int(len(p)), "epa_missing": _share(p["ppa"].isna())}
        if k is not None:
            for role in ("passer", "rusher", "target"):
                r = k[k["role"] == role]
                row[f"{role}_rows"] = int(len(r))
                row[f"{role}_matched"] = _share(r["player_id"].notna())
        by[s] = row
    T["plays and play_players"] = {**_span(plays), "by_season": by,
                                   "note": "games_only_in_plays are games between two non-FBS teams (kept from 2022 on)"}

    ros = _files(P, "roster")
    T["roster"] = {**_span(ros), "by_season": {s: {
        "rows": int(len(r)), "teams": int(r["team"].nunique()),
        "position_usable": _share(~(r["position"].isna() | r["position"].astype(str).str.strip().isin(["?", "ATH", ""]))),
        "height": _share(r["height"].notna()), "weight": _share(r["weight"].notna()), "class_year": _share(r["year"].notna()),
        "home_state": _share(r["homeState"].notna()),
        "recruit_link": _share(r["recruitIds"].map(lambda v: hasattr(v, "__len__") and len(v) > 0))} for s, r in ros.items()}}

    por = _files(P, "portal")
    by = {}
    for s, p in por.items():
        row = {"entries": int(len(p)), "destination": _share(p["destination"].notna()), "rating": _share(p["rating"].notna()),
               "stars": _share(p["stars"].notna()), "eligibility": _share(p["eligibility"].notna()),
               "date": _share(p["transferDate"].notna())}
        if s - 1 in ros and len(p):
            lk = link(p.assign(season=s), {y: ros[y] for y in (s - 2, s - 1) if y in ros})
            row["linked_to_roster"] = _share(lk["player_id"].notna())
            filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
            row["filed_by_may1"] = _share(filed <= pd.Timestamp(f"{s}-05-01"))
            row["filed_from_april1"] = _share(filed >= pd.Timestamp(f"{s}-04-01"))
            row["filed_after_may1"] = _share(filed > pd.Timestamp(f"{s}-05-01"))
        by[s] = row
    T["portal"] = {**_span(por), "by_season": by,
                   "note": "keyed by the season a player transfers into; destination, rating and stars are today's values"}

    rec = _files(P, "recruits")
    T["recruits"] = {**_span(rec), "by_season": {s: {
        "rows": int(len(r)), "high_school": _share(r["recruitType"].eq("HighSchool")), "athlete_id": _share(r["athleteId"].notna()),
        "rating": _share(r["rating"].notna()), "committed": _share(r["committedTo"].notna()),
        "height": _share(r["height"].notna()), "state": _share(r["stateProvince"].notna())} for s, r in rec.items()}}

    for stem, idc in (("stats", "playerId"), ("usage", "id"), ("ppa", "id"), ("wepa", "athleteId")):
        d = _files(P, stem)
        extra = {}
        if stem == "stats":
            last = d[max(k for k in d if k < season)]
            extra["categories"] = sorted(last["category"].dropna().unique().tolist())
            extra["stat_types"] = int(last.groupby("category")["statType"].nunique().sum())
        T[stem] = {**_span(d), "columns": [c for c in next(iter(d.values())).columns],
                   "by_season": {s: {"rows": int(len(x)), "players": int(x[idc].nunique())} for s, x in d.items()}, **extra}

    co = pd.read_parquet(RAW / "coaches.parquet")
    oc = pd.read_parquet(RAW / "coordinators.parquet")
    teams = _files(RAW, "teams")
    fbs = {(s, t) for s, d in teams.items() for t in d["school"]}
    T["coaches"] = {"first": int(co["season"].min()), "last": int(co["season"].max()), "rows": int(len(co)),
                    "hire_date": _share(co["hire_date"].notna()),
                    "fbs_team_seasons_covered": _share([k in set(zip(co["season"], co["school"], strict=True)) for k in fbs])}
    has_oc = oc[oc["oc"].notna()]
    T["coordinators"] = {"first": int(oc["season"].min()), "last": int(oc["season"].max()), "rows": int(len(oc)),
                         "with_coordinator": _share(oc["oc"].notna()),
                         "fbs_team_seasons_covered": _share([k in set(zip(has_oc["season"], has_oc["school"], strict=True))
                                                             for k in fbs if k[0] >= int(oc["season"].min())]),
                         "note": "offense only, from Wikipedia infoboxes (current revisions); not in the point-in-time loader"}
    for stem in ("teams", "sp", "rankings", "lines"):
        d = _files(RAW, stem)
        T[stem] = {**_span(d), "columns": list(next(iter(d.values())).columns),
                   "rows_by_season": {s: int(len(x)) for s, x in d.items()}}
    ann = _files(P, "announced")
    T["announced"] = {"windows": sorted(ann), "rows": {s: int(len(x)) for s, x in ann.items()},
                      "note": "the coming window only, from Nov 30 2026 (PORTAL-ANNOUNCED); statuses recorded when first seen"}
    calls = pd.read_csv(RAW / "_calls.csv")
    month = calls["time_utc"].str[:7]
    res["call_log"] = {"calls_by_month": {m: int(n) for m, n in month.value_counts().sort_index().items()},
                       "calls_left_last": int(calls["calls_left"].dropna().iloc[-1]), "last_call": calls["time_utc"].iloc[-1][:10],
                       "note": "the monthly pool is shared with basketball; this log is football's calls from this laptop only"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    io.write_json(OUT, res, indent=1)
    return res


if __name__ == "__main__":
    r = main()
    print({k: (v.get("first"), v.get("last")) for k, v in r["tables"].items() if isinstance(v, dict) and "first" in v})
