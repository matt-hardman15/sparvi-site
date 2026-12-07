"""What the defenders' profile publishes (DEF-PROFILE Phase 3): a portal entrant's profile last season, what he
produced above a backup, and the past seasons his most resembles. The engine (cfb/defense/engine.py) is not changed
by any of this: the rates, the adjustment, the shrinkage and the percentiles are the tested ones.

    profile   season t-1 as of the board's date: for a regular (the registration's 300 plays faced and a line in 6
              games), every component's count, raw rate, adjusted rate, and for the components graded at his position
              the shrunk rate and percentile. Hurries and interceptions are counts at every position. A player under
              the minimums gets his position and plays and nothing else
    value     above a backup (registration: not_in_the_gate; Matt, D3): his adjusted, shrunk disruption rate less the
              backups' at his position and level, times the plays he faced. Tackles above a backup beside it for
              linebackers. A backup is a regular outside his team's starters at the position by tackles (settings.json
              `starters`, chosen on the development seasons); the backups' rate is their plays-weighted mean of the
              shrunk rate over the VALUE_SEASONS seasons to t-1, and a position and level with under MIN_BACKUPS of
              them has no value shown
    level     beside each percentile, the same ranking among the regulars at his position who played at his level
              (registration: amended 2026-12-07, outside the gate). The engine ranks every level together and its
              adjustment links levels only through the games between them, so this is the comparison the pages tell a
              reader to make. The same shrunk rate, ranked the same way; a position and level with under
              MIN_LEVEL_POOL regulars has none
    similar   the N_SIMILAR nearest regular seasons at his position over the SIMILAR_SEASONS seasons to t-1, on the
              shrunk rates of the components graded there plus height and weight, each standardized within the
              position; himself left out, and only seasons at his own level or above

    available(L, t)              are the tables a profile needs on this machine
    build(L, t, as_of, ids)      -> (player -> his record, the head the pages quote)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cfb.defense import engine as G

MODEL = "cfb_defender_profile"
VALUE_SEASONS, SIMILAR_SEASONS, N_SIMILAR = 5, 3, 3
MIN_BACKUPS = 30                      # backups a position and level needs over VALUE_SEASONS for a rate of its own
MIN_LEVEL_POOL = 30                   # regulars a position and level needs for a percentile within the level
LEVEL_ORDER = {"FCS": 0, "G5": 1, "Power": 2}
VALUE = {"dab": "hav", "tab": "tkl"}  # above a backup: disruption plays for everyone, tackles for linebackers
TACKLES_FOR = ("LB",)
HEIGHT, WEIGHT = (62, 84), (140, 400)


def starters() -> dict[str, int]:
    return json.loads(G.SETTINGS.read_text(encoding="utf-8"))["starters"]


def available(L, t: int) -> bool:
    """Every season the publication reads has its box-score lines and plays here. The lines are research tables: the
    daily portal job restores them, a pull request's runner and the weekly refresh do not."""
    return all(f"extra_box_players_{s}" in L.tables and f"plays_{s}" in L.tables for s in range(t - VALUE_SEASONS, t))


def people(L, s: int, as_of) -> pd.DataFrame:
    """player -> name, height and weight that season, from the FBS rosters and the FCS ones where the season has them."""
    cols = ["id", "firstName", "lastName", "height", "weight"]
    frames = [L.load(f"players_roster_{s}", as_of, columns=cols)]
    if f"extra_roster_fcs_{s}" in L.tables:
        f = L.load(f"extra_roster_fcs_{s}", as_of)
        if set(cols) <= set(f.columns):
            frames.append(f[cols])
    r = pd.concat(frames, ignore_index=True)
    r = r.assign(pid=r["id"].astype(str)).drop_duplicates("pid").set_index("pid")
    r["name"] = (r["firstName"].fillna("") + " " + r["lastName"].fillna("")).str.strip()
    for k, (lo, hi) in (("height", HEIGHT), ("weight", WEIGHT)):
        v = pd.to_numeric(r[k], errors="coerce")
        r[k] = v.where((v >= lo) & (v <= hi))
    return r[["name", "height", "weight"]]


def with_backups(prof: pd.DataFrame, n: dict[str, int]) -> pd.DataFrame:
    """One row a regular: pid, pos, level, team, plays, and whether he is a backup (outside his team's first n[pos] at
    the position by tackles; ties by id, so a rerun gives the same answer)."""
    t = prof[prof["regular"] & (prof["component"] == "tkl")].sort_values(["team", "pos", "count", "pid"], ascending=[True, True, False, True])
    rank = t.groupby(["team", "pos"]).cumcount() + 1
    return t.assign(backup=(rank > t["pos"].map(n)).to_numpy())[["season", "pid", "pos", "level", "team", "plays", "backup"]]


def replacement(profiles: dict[int, pd.DataFrame], n: dict[str, int]) -> dict[tuple[str, str], dict]:
    """(position, level) -> the backups' plays-weighted mean shrunk rate of each value component, and how many backup
    seasons it is from. Only where there are MIN_BACKUPS of them."""
    rows = []
    for p in profiles.values():
        b = with_backups(p, n)
        wide = p[p["regular"] & p["component"].isin(set(VALUE.values()))].pivot(index="pid", columns="component", values="shrunk")
        rows.append(b[b["backup"]].join(wide, on="pid"))
    d = pd.concat(rows, ignore_index=True)
    out = {}
    for (pos, lvl), g in d.groupby(["pos", "level"]):
        if len(g) < MIN_BACKUPS:
            continue
        out[(pos, lvl)] = {"n": int(len(g)), **{k: float(np.average(g[k], weights=g["plays"])) for k in VALUE.values() if g[k].notna().all()}}
    return out


def similar(profiles: dict[int, pd.DataFrame], who: dict[int, pd.DataFrame], t: int, ids: set[str]) -> dict[str, list[dict]]:
    """player -> his nearest regular seasons (name, team, season, level, id), nearest first. `who` is people() by season."""
    seasons = [s for s in range(t - SIMILAR_SEASONS, t) if s in profiles]
    out: dict[str, list[dict]] = {}
    for pos in G.POSITIONS:
        feats = list(G.GRADED[pos])
        rows = []
        for s in seasons:
            p = profiles[s]
            p = p[p["regular"] & (p["pos"] == pos) & p["component"].isin(feats)]
            if p.empty:
                continue
            w = p.pivot(index="pid", columns="component", values="shrunk").reindex(columns=feats)
            meta = p.drop_duplicates("pid").set_index("pid")[["team", "level"]]
            w = w.join(meta).join(who[s][["name", "height", "weight"]]).assign(season=s).reset_index()
            rows.append(w)
        if not rows:
            continue
        m = pd.concat(rows, ignore_index=True).sort_values(["season", "pid"]).reset_index(drop=True)
        X = m[[*feats, "height", "weight"]].to_numpy(float)
        sd = np.nanstd(X, axis=0)
        Z = np.nan_to_num((X - np.nanmean(X, axis=0)) / np.where(sd > 0, sd, 1.0))            # a missing size counts as average
        lvl = m["level"].map(LEVEL_ORDER).fillna(-1).to_numpy()
        named = (m["name"].fillna("") != "").to_numpy()
        pid = m["pid"].to_numpy()
        for i in np.flatnonzero((m["season"] == t - 1).to_numpy() & m["pid"].isin(ids).to_numpy()):
            d = np.linalg.norm(Z - Z[i], axis=1)
            d[(pid == pid[i]) | ~named | (lvl < lvl[i])] = np.inf
            near = [k for k in np.argsort(d, kind="stable")[:N_SIMILAR] if np.isfinite(d[k])]
            out[pid[i]] = [{"id": pid[k], "name": m.at[k, "name"], "team": m.at[k, "team"], "season": int(m.at[k, "season"]),
                            "lvl": m.at[k, "level"]} for k in near]
    return out


def _per100(v) -> float | None:
    return None if v is None or pd.isna(v) else round(100 * float(v), 2)


def through_day(start: pd.Series) -> str | None:
    """The day of the last game on record, as that game is listed in the US. Kickoffs are stored in UTC, where an evening
    game falls on the next day: the 2026 title games of December 5 read as December 6."""
    last = pd.to_datetime(start, utc=True, errors="coerce").max()
    return None if pd.isna(last) else str(last.tz_convert("America/New_York").date())


def level_percentiles(cur: pd.DataFrame) -> tuple[dict[str, dict[str, float]], dict[tuple[str, str], int]]:
    """(player -> component -> his percentile among the regulars at his position and level, (position, level) -> how
    many regulars that is). For the components the engine gave a percentile, ranked as the engine ranks them (the
    shrunk rate, ties sharing their average rank); only where the position and level has MIN_LEVEL_POOL regulars."""
    reg = cur[cur["regular"] & cur["level"].isin(list(LEVEL_ORDER))]
    size = reg.drop_duplicates("pid").groupby(["pos", "level"]).size()
    pools = {k: int(v) for k, v in size.items() if v >= MIN_LEVEL_POOL}
    q = reg[reg["pct"].notna()]
    q = q[np.array([(p, lv) in pools for p, lv in zip(q["pos"], q["level"], strict=True)], dtype=bool)]
    out: dict[str, dict[str, float]] = {}
    if len(q):
        lp = q.groupby(["pos", "level", "component"])["shrunk"].rank(pct=True) * 100
        for pid, k, v in zip(q["pid"], q["component"], lp, strict=True):
            out.setdefault(pid, {})[k] = float(v)
    return out, pools


def _whole(v: float) -> int:
    return int(min(99, max(1, round(float(v)))))


def record(rows: pd.DataFrame, settings: G.Settings, level: dict[str, float] | None = None) -> dict:
    """One player's profile from his rows of engine.table(). `level`: his percentiles within his level, by component."""
    r0 = rows.iloc[0]
    out = {"pos": r0["pos"], "plays": int(r0["plays"]), "g": int(r0["games"]), "reg": bool(r0["regular"])}
    if not out["reg"]:
        return out
    graded = settings.graded(r0["pos"])
    comps = []
    for r in rows.set_index("component").reindex(list(G.COMPONENTS)).itertuples():
        c = {"k": r.Index, "n": int(r.n), "ct": round(float(r.count), 1), "raw": _per100(r.raw), "adj": _per100(r.adj)}
        if r.Index in graded and pd.notna(r.pct):
            c.update(shr=_per100(r.shrunk), pct=_whole(r.pct))
            if level and r.Index in level:
                c["lp"] = _whole(level[r.Index])
        comps.append(c)
    out["c"] = comps
    if level:
        out["lvl"] = r0["level"]
    return out


def build(L, t: int, as_of, ids: set[str]) -> tuple[dict[str, dict], dict]:
    """(player -> his record for season t-1, the head). A player with no position under the registration's rule, or no
    line in a game with plays on file, has no record."""
    as_of = pd.Timestamp(as_of)
    settings, n = G.load_settings(), starters()
    seasons = list(range(t - VALUE_SEASONS, t))
    games = {s: G.games(L, s, as_of, settings) for s in seasons}
    profiles = {s: G.table(games[s], G.roster(L, s, as_of), G.conferences(L, s, as_of), s, settings) for s in seasons}
    cur = profiles[t - 1]
    rep = replacement(profiles, n)
    who = {s: people(L, s, as_of) for s in range(t - SIMILAR_SEASONS, t)}
    mine = cur[cur["pid"].isin(ids)]
    sim = similar(profiles, who, t, set(mine.loc[mine["regular"], "pid"]))
    within, pools = level_percentiles(cur)
    out = {}
    for pid, rows in mine.groupby("pid"):
        rec = record(rows, settings, within.get(pid))
        if rec["reg"]:
            base = rep.get((rec["pos"], rows["level"].iloc[0]))
            shr = rows.set_index("component")["shrunk"]
            for key, k in VALUE.items():
                if base and k in base and pd.notna(shr[k]) and (key != "tab" or rec["pos"] in TACKLES_FOR):
                    rec[key] = round(float((shr[k] - base[k]) * rec["plays"]), 1)
            if sim.get(pid):
                rec["sim"] = sim[pid]
        out[pid] = rec
    reg = cur[cur["regular"]].drop_duplicates("pid")
    head = {"season": t - 1, "games_through": through_day(games[t - 1]["startDate"]),
            "min_plays": G.MIN_PLAYS, "min_games": G.MIN_GAMES, "front_cut": G.FRONT_CUT,
            "positions": list(G.POSITIONS), "graded": {p: list(settings.graded(p)) for p in G.POSITIONS},
            "regulars": {p: int((reg["pos"] == p).sum()) for p in G.POSITIONS},
            "level_regulars": {f"{p}|{lv}": v for (p, lv), v in sorted(pools.items())}, "min_level_pool": MIN_LEVEL_POOL,
            "starters": n, "value_seasons": [seasons[0], seasons[-1]], "min_backups": MIN_BACKUPS,
            "backups": {f"{p}|{lv}": {"n": v["n"], **{k: _per100(v[k]) for k in VALUE.values() if k in v}} for (p, lv), v in sorted(rep.items())},
            "similar_seasons": [t - SIMILAR_SEASONS, t - 1], "n_similar": N_SIMILAR, "similar_from": "own level or above",
            "with_profile": int(sum(1 for r in out.values() if r["reg"])), "under_minimum": int(sum(1 for r in out.values() if not r["reg"]))}
    return out, head
