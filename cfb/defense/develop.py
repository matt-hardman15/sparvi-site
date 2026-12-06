"""DEF-PROFILE, Phase 1 (PLAN-defense.md): the settings the registration left open, chosen on the development seasons,
and the registered test rehearsed on them. Writes cfb/defense/settings.json (what the engine reads) and
cfb/defense/output/development.json (aggregates only).

Seasons 2016 to 2024 only (outcome seasons 2017 to 2024). Outcome season 2025 is the registered test and 2026 is kept
clean for the projection: this file refuses both.

    ridge      each component's penalty in the team fit: the one that best predicts a defense's rate in games held out
               of the fit (five folds of games, every season pooled)
    stadium    hurries with a home-stadium term: its penalty chosen the same way, then whether hurries clear the
               registered floor (split-half 0.25) at each position once the term is taken out. Reported only: since
               the registration's amendment of 2026-12-06 hurries are a count at every position. Sacks get the same
               search as a check: a term that helped sacks as much would not be about statisticians
    movers     the registered test on outcome seasons 2017 to 2024 with those settings
    backups    who counts as a backup for "above a backup", and what backups produce

    python -m cfb.defense.develop
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backtest import metrics
from backtest.asof import Loader
from cfb.defense import engine as G
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "defense" / "output"
SEASONS = tuple(range(2016, 2025))
OUTCOMES = SEASONS[1:]
REFUSED = (2025, 2026)
RIDGES = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
FOLDS, SEED, BOOTSTRAP = 5, 7, 2000
WITHIN = ["fold", "component", "position"]
# Starters at a position on one team, by tackles; a regular outside them is a backup. A nickel defense: two edges,
# two interior linemen, two linebackers, three corners, two safeties (five where the roster says only "DB").
STARTERS = {"EDGE": 2, "IDL": 2, "LB": 2, "CB": 3, "S": 2, "DB": 5}


def as_of(s: int) -> pd.Timestamp:
    if s in REFUSED or s > max(SEASONS):
        raise ValueError(f"season {s} is not a development season")
    return pd.Timestamp(s + 1, 3, 1)


def cells(L, s: int) -> pd.DataFrame:
    """One row a game and defense: its counts of every component and the plays it faced."""
    w, f = G.lines(L, s, as_of(s)), G.faced(L, s, as_of(s))
    return w.groupby(["gameId", "team"], as_index=False)[list(G.COMPONENTS)].sum().merge(f, on=["gameId", "team"])


def held_out(c: pd.DataFrame, k: str, ridge: float, stadium: float | None, rng_seed: int) -> tuple[float, float]:
    """Squared error (weighted by plays) of the fit on games held out of it, and of the mean alone on the same games."""
    opp = G.COMPONENTS[k]
    c = c[c[opp] > 0]
    ids = np.sort(c["gameId"].unique())
    fold = dict(zip(ids, np.random.default_rng(rng_seed).permutation(len(ids)) % FOLDS, strict=True))
    f = c["gameId"].map(fold).to_numpy()
    sse = sse0 = 0.0
    for i in range(FOLDS):
        tr, te = c[f != i], c[f == i]
        fit = G.team_fit(tr, k, opp, ridge, stadium)
        w, y = te[opp].to_numpy(float), te[k].to_numpy(float) / te[opp].to_numpy(float)
        sse += float((w * (y - G.predict_cells(fit, te)) ** 2).sum())
        sse0 += float((w * (y - fit["mean"]) ** 2).sum())
    return sse, sse0


def choose_ridge(season_cells: dict[int, pd.DataFrame]) -> tuple[dict, dict]:
    """Per component: skill (1 - held-out error over the mean's) at each ridge, pooled over the seasons, and the best.
    For hurries and sacks, the same with a stadium term at each of its penalties."""
    table, chosen = {}, {"ridge": {}, "stadium": {}}
    for k in G.COMPONENTS:
        skill = {}
        for r in RIDGES:
            tot = np.sum([held_out(c, k, r, None, SEED + s) for s, c in season_cells.items()], axis=0)
            skill[r] = 1 - tot[0] / tot[1]
        best = max(skill, key=skill.get)
        table[k] = {"skill_by_ridge": {str(int(r)): round(v, 5) for r, v in skill.items()}, "ridge": best, "skill": round(skill[best], 5)}
        chosen["ridge"][k] = best
        if k in ("hur", "sack"):
            st = {}
            for r in RIDGES:
                for q in RIDGES:
                    tot = np.sum([held_out(c, k, r, q, SEED + s) for s, c in season_cells.items()], axis=0)
                    st[(r, q)] = 1 - tot[0] / tot[1]
            (r, q) = max(st, key=st.get)
            table[k]["with_stadium"] = {"ridge": r, "stadium_ridge": q, "skill": round(st[(r, q)], 5),
                                        "skill_by_stadium_ridge_at_that_ridge": {str(int(b)): round(st[(r, b)], 5) for b in RIDGES}}
            if k == "hur":                                  # the registration gives the term to hurries only
                chosen["ridge"][k], chosen["stadium"][k] = r, q
    return table, chosen


def mean_r(per_season: list[dict], p: str) -> float | None:
    rs = [d[p][0] for d in per_season if p in d and np.isfinite(d[p][0])]
    return round(float(np.mean(rs)), 3) if rs else None


def reliability(xs: dict[int, pd.DataFrame], rosters: dict[int, pd.DataFrame]) -> dict:
    """Split-half correlation, mean over the seasons, each component and position: raw and adjusted."""
    out = {}
    for k in G.COMPONENTS:
        raw = [G.split_half(xs[s], rosters[s], k, adjusted=False) for s in SEASONS]
        adj = [G.split_half(xs[s], rosters[s], k, adjusted=True) for s in SEASONS]
        out[k] = {p: {"raw": mean_r(raw, p), "adjusted": mean_r(adj, p)} for p in G.POSITIONS}
    return out


def compare(df: pd.DataFrame, a: str, b: str, boot: bool = True) -> dict:
    out = {"n": int(len(df)), "players": int(df["player"].nunique()), a: round(metrics.score_in(df, "spearman_r", a, "y", WITHIN), 4),
           b: round(metrics.score_in(df, "spearman_r", b, "y", WITHIN), 4)}
    out["edge"] = round(out[a] - out[b], 4)
    if boot:
        pb = metrics.paired_bootstrap(df.reset_index(drop=True), "spearman_r", a, b, "y", "player", n=BOOTSTRAP, seed=SEED, within=WITHIN)
        out["edge"], out["ci90"] = round(pb["est"], 4), [round(v, 4) for v in pb["ci90"]]
    return out


def backups(profiles: dict[int, pd.DataFrame]) -> dict:
    """Backups under STARTERS: how many a season, and their shrunk disruption and tackle rates beside the starters',
    by position and level. The replacement level is the backups' plays-weighted mean of the shrunk rate."""
    rows = []
    for s, p in profiles.items():
        r = p[p["regular"]]
        t = r[r["component"] == "tkl"].copy()
        t["rank"] = t.groupby(["team", "pos"])["count"].rank(ascending=False, method="first")
        t["backup"] = t["rank"] > t["pos"].map(STARTERS)
        wide = r[r["component"].isin(["hav", "tkl"])].pivot(index="pid", columns="component", values="shrunk")
        rows.append(t[["pid", "pos", "level", "plays", "backup"]].join(wide, on="pid").assign(season=s))
    d = pd.concat(rows, ignore_index=True)
    out = {}
    for (pos, lvl), g in d.groupby(["pos", "level"]):
        b, st = g[g["backup"]], g[~g["backup"]]
        if len(b) < 30 or len(st) < 30:
            continue
        by_season = b.groupby("season").apply(lambda x: float(np.average(x["hav"], weights=x["plays"])), include_groups=False)
        out[f"{pos}|{lvl}"] = {
            "backups_a_season": int(round(len(b) / len(profiles))), "starters_a_season": int(round(len(st) / len(profiles))),
            "hav_per_100_plays": {"backups": round(100 * float(np.average(b["hav"], weights=b["plays"])), 3),
                                  "starters": round(100 * float(np.average(st["hav"], weights=st["plays"])), 3),
                                  "backups_by_season_sd": round(100 * float(by_season.std()), 3)},
            "tkl_per_100_plays": {"backups": round(100 * float(np.average(b["tkl"], weights=b["plays"])), 3),
                                  "starters": round(100 * float(np.average(st["tkl"], weights=st["plays"])), 3)}}
    return out


def tracks_offense(xs: dict[int, pd.DataFrame], rosters, settings: G.Settings) -> dict:
    """Does a regular's game still follow the offense he faced? The correlation, over regulars' games, of his game rate
    (as a ratio to his season rate) with the opposing offense's team-level effect: raw, then adjusted. Nearer zero
    after adjustment is the point."""
    out = {}
    for k, opp in G.COMPONENTS.items():
        raw, adj = [], []
        for s in SEASONS:
            x = xs[s]
            c = x.groupby(["gameId", "team"], as_index=False)[list(G.COMPONENTS)].sum().merge(
                x.drop_duplicates(["gameId", "team"])[["gameId", "team", "offense", "home", "plays", "dropbacks", "attempts"]], on=["gameId", "team"])
            fit = G.team_fit(c, k, opp, settings.ridge[k], settings.stadium.get(k))
            tot = x.groupby("pid").agg(plays=("plays", "sum"), games=("gameId", "nunique"), c=(k, "sum"), a=(f"a_{k}", "sum"), n=(opp, "sum"))
            reg = tot[(tot["plays"] >= G.MIN_PLAYS) & (tot["games"] >= G.MIN_GAMES) & (tot["c"] > 0)]
            g = x[x["pid"].isin(set(reg.index)) & (x[opp] > 0)]
            eff = g["offense"].map(fit["offense"]).fillna(0.0)
            season_raw, season_adj = g["pid"].map(reg["c"] / reg["n"]), g["pid"].map(reg["a"] / reg["n"])
            raw.append(float(((g[k] / g[opp]) / season_raw).corr(eff)))
            adj.append(float(((g[f"a_{k}"] / g[opp]) / season_adj).corr(eff)))
        out[k] = {"raw": round(float(np.mean(raw)), 4), "adjusted": round(float(np.mean(adj)), 4)}
    return out


def main() -> None:
    L = Loader()
    season_cells = {s: cells(L, s) for s in SEASONS}
    ridge_table, chosen = choose_ridge(season_cells)
    print("ridge:", json.dumps(ridge_table, indent=1))
    rosters = {s: G.roster(L, s, as_of(s)) for s in SEASONS}
    confs = {s: G.conferences(L, s, as_of(s)) for s in SEASONS}

    # Hurries: which positions clear the floor once the stadium term is taken out. Reported; none is graded
    # (registration, amended 2026-12-06).
    settings = G.Settings(ridge=chosen["ridge"], stadium=chosen["stadium"])
    xs = {s: G.games(L, s, as_of(s), settings) for s in SEASONS}
    rel = reliability(xs, rosters)
    cleared = [p for p in G.POSITIONS if (rel["hur"][p]["adjusted"] or 0) >= G.FLOOR]
    print("split-half:", json.dumps(rel, indent=1))
    print("hurries would have cleared the floor for:", cleared)

    profiles = {s: G.table(xs[s], rosters[s], confs[s], s, settings) for s in SEASONS}
    mv = pd.concat([G.movers(profiles[t - 1], profiles[t], settings) for t in OUTCOMES], ignore_index=True)
    ev = pd.concat([G.movers(profiles[t - 1], profiles[t], settings, every=True) for t in OUTCOMES], ignore_index=True)
    test = {"movers": compare(mv, "point", "last_season"),
            "movers_adjustment_alone": compare(mv, "adjusted_only", "last_season"),
            "every_regular": compare(ev, "point", "last_season", boot=False),
            "by_position": {p: compare(d, "point", "last_season", boot=False) for p, d in mv.groupby("position")},
            "by_component": {k: compare(d, "point", "last_season", boot=False) for k, d in mv.groupby("component")},
            "by_fold": {int(t): compare(d, "point", "last_season", boot=False) for t, d in mv.groupby("fold")}}
    print("movers:", json.dumps(test, indent=1))

    out = {"seasons": [SEASONS[0], SEASONS[-1]], "outcome_seasons": [OUTCOMES[0], OUTCOMES[-1]], "not_read": list(REFUSED),
           "ridge": ridge_table, "reliability": rel, "floor": G.FLOOR, "hurries_graded": [], "hurries_cleared_the_floor": cleared,
           "regulars_a_season": {p: int(round(sum(int((d["regular"] & (d["component"] == "tkl") & (d["pos"] == p)).sum())
                                                 for d in profiles.values()) / len(SEASONS))) for p in G.POSITIONS},
           "test": test, "tracks_offense": tracks_offense(xs, rosters, settings),
           "backups": {"starters_by_position": STARTERS, "by_position_and_level": backups(profiles)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "development.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    st = {"chosen_on": f"outcome seasons {OUTCOMES[0]} to {OUTCOMES[-1]} (cfb/defense/develop.py; output/development.json)",
          "ridge": chosen["ridge"], "stadium": chosen["stadium"], "hurries_graded": [], "starters": STARTERS}
    G.SETTINGS.write_text(json.dumps(st, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("backups:", json.dumps(out["backups"], indent=1))
    print("tracks offense:", out["tracks_offense"])


if __name__ == "__main__":
    main()
