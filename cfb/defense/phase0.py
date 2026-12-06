"""DEF-PROFILE, Phase 0 (PLAN-defense.md): what the record supports for a defenders' profile, measured before any
model is registered or fitted. Writes cfb/defense/output/phase0.json (aggregates only).

Seasons 2016 to 2024 only. Outcome season 2025 is the registered test of the profile and 2026 the clean test of a
projection (DEF-PROJ): neither season's lines are read here, so nothing chosen from this file has seen them.

    coverage     each season: defender-game lines, the share whose game has plays on file (a denominator), and the
                 share of defenders with a defensive position on a roster
    front        edge or interior, for linemen the statistics call only "DL": the listed weight that best separates
                 the labelled ones (DE, EDGE against DT, NT), and how well
    hurries      whether quarterback hurries depend on whose statisticians kept them: the share of the variation in a
                 game's hurries per dropback that the home stadium explains, beside the same for sacks
    reliability  odd against even games within a season, each component and position: is a player's rate his own
    sizes        how many players a season qualify at each position, and on how many plays

    python -m cfb.defense.phase0
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backtest.asof import Loader
from cfb.profile.events import PASS_TYPES, RUN_TYPES
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "defense" / "output"
SEASONS = range(2016, 2025)           # see the docstring: 2025 and 2026 are not read
STATS = {("defensive", "TOT"): "tkl", ("defensive", "SOLO"): "solo", ("defensive", "TFL"): "tfl", ("defensive", "SACKS"): "sack",
         ("defensive", "QB HUR"): "hur", ("defensive", "PD"): "pd", ("interceptions", "INT"): "int"}
KEYS = tuple(dict.fromkeys(STATS.values()))
# Each component and the plays that can produce it.
COMPONENTS = {"tkl": "plays", "tfl": "plays", "hav": "plays", "sack": "dropbacks", "hur": "dropbacks", "pd": "attempts", "int": "attempts"}
EDGE, INTERIOR = {"DE", "EDGE"}, {"DT", "NT"}
POS = {"LB": "LB", "CB": "CB", "S": "S", "DB": "DB"}
MIN_PLAYS, MIN_GAMES = 300, 6         # to count as a regular for the reliability and size tables
WEIGHTS = range(235, 305, 5)


def as_of(s: int) -> pd.Timestamp:
    return pd.Timestamp(s + 1, 3, 1)


def lines(L, s: int) -> pd.DataFrame:
    """One row a defender, game and team: his counts, the game's date and who was at home."""
    b = L.load(f"extra_box_players_{s}", as_of(s), columns=["gameId", "team", "homeAway", "athleteId", "category", "statType", "value", "startDate"])
    key = pd.Series(list(zip(b["category"], b["statType"], strict=True)), index=b.index).map(STATS)
    b = b[key.notna().to_numpy()].assign(key=key.dropna().to_numpy(), pid=lambda d: d["athleteId"].astype(str))
    w = b.pivot_table(index=["pid", "gameId", "team"], columns="key", values="value", aggfunc="sum").reindex(columns=list(KEYS)).fillna(0.0)
    meta = b.groupby(["pid", "gameId", "team"])[["homeAway", "startDate"]].first()
    w = w.join(meta).reset_index()
    w["hav"] = w["tfl"] + w["pd"] + w["int"]
    return w


def faced(L, s: int) -> pd.DataFrame:
    """One row a game and defense: the plays the offense ran against it. Every play, garbage time included: the box
    score counts a tackle whenever it was made."""
    p = L.load(f"plays_{s}", as_of(s), columns=["gameId", "defense", "playType"])
    p = p[p["playType"].isin(PASS_TYPES | RUN_TYPES)]
    is_pass, sack = p["playType"].isin(PASS_TYPES), p["playType"] == "Sack"
    g = pd.DataFrame({"gameId": p["gameId"], "team": p["defense"], "plays": 1, "dropbacks": is_pass.astype(int),
                      "attempts": (is_pass & ~sack).astype(int)})
    return g.groupby(["gameId", "team"], as_index=False).sum()


def positions(L, s: int) -> pd.DataFrame:
    """player -> his listed position and weight, from the FBS rosters and, where the season has them, the FCS ones."""
    frames = [L.load(f"players_roster_{s}", as_of(s), columns=["id", "position", "weight"])]
    if f"extra_roster_fcs_{s}" in L.tables:
        f = L.load(f"extra_roster_fcs_{s}", as_of(s))
        if {"id", "position", "weight"} <= set(f.columns):
            frames.append(f[["id", "position", "weight"]])
    r = pd.concat(frames, ignore_index=True)
    return r.assign(pid=r["id"].astype(str)).drop_duplicates("pid").set_index("pid")[["position", "weight"]]


def group(pos: pd.Series, weight: pd.Series, cut: float) -> pd.Series:
    """The profile's position: edge or interior for the front (the label, else weight against `cut`), else his own."""
    out = pos.map(POS)
    out = out.where(~pos.isin(EDGE), "EDGE").where(~pos.isin(INTERIOR), "IDL")
    dl = (pos == "DL") & weight.notna()
    return out.where(~dl, np.where(weight >= cut, "IDL", "EDGE"))


def front_rule(rosters: dict[int, pd.DataFrame]) -> dict:
    """The weight that best separates labelled interior linemen from labelled edge players: balanced accuracy at each
    candidate, pooled over the seasons."""
    r = pd.concat(rosters.values())
    r = r[r["weight"].between(180, 400)]
    e, i = r.loc[r["position"].isin(EDGE), "weight"], r.loc[r["position"].isin(INTERIOR), "weight"]
    acc = {w: round(float(((e < w).mean() + (i >= w).mean()) / 2), 4) for w in WEIGHTS}
    best = max(acc, key=acc.get)
    dl = r.loc[r["position"] == "DL", "weight"]
    return {"labelled_edge": int(len(e)), "labelled_interior": int(len(i)), "only_dl": int(len(dl)),
            "median_weight": {"edge": float(e.median()), "interior": float(i.median()), "only_dl": float(dl.median())},
            "balanced_accuracy_by_weight": acc, "best_weight": int(best), "best_accuracy": acc[best],
            "edge_right": round(float((e < best).mean()), 4), "interior_right": round(float((i >= best).mean()), 4),
            "only_dl_called_interior": round(float((dl >= best).mean()), 4)}


def stadium_share(g: pd.DataFrame, k: str) -> float:
    """Of the variation between games in both teams' `k` per dropback, the share that lies between home stadiums
    (a one-way analysis of variance on the home team, within a season)."""
    g = g[g["dropbacks"] > 0].assign(rate=lambda d: d[k] / d["dropbacks"])
    grand = g["rate"].mean()
    by = g.groupby("home")["rate"].agg(["mean", "size"])
    between = float((by["size"] * (by["mean"] - grand) ** 2).sum())
    total = float(((g["rate"] - grand) ** 2).sum())
    k_, n = len(by), len(g)
    if total <= 0 or n <= k_:
        return float("nan")
    msb, msw = between / (k_ - 1), (total - between) / (n - k_)
    n0 = (n - (by["size"] ** 2).sum() / n) / (k_ - 1)
    return round(float(max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))), 4)       # the intraclass correlation


def main() -> None:
    L = Loader()
    cov, rosters, halves, sizes, stad = {}, {}, [], [], {"hur": [], "sack": []}
    per_season = {}
    for s in SEASONS:
        w, f, pos = lines(L, s), faced(L, s), positions(L, s)
        rosters[s] = pos
        x = w.merge(f, on=["gameId", "team"], how="left")
        cov[s] = {"lines": int(len(w)), "defenders": int(w["pid"].nunique()), "games": int(w["gameId"].nunique()),
                  "lines_with_plays": round(float(x["plays"].notna().mean()), 4),
                  "defenders_with_a_defensive_position": round(float(w.drop_duplicates("pid")["pid"].map(pos["position"]).isin(
                      EDGE | INTERIOR | set(POS) | {"DL"}).mean()), 4)}
        per_season[s] = x[x["plays"].notna()]
        # Hurries and sacks by game (both teams), with the home team as the stadium.
        home = w[w["homeAway"] == "home"].drop_duplicates("gameId").set_index("gameId")["team"]
        g = per_season[s].groupby("gameId")[["hur", "sack"]].sum().join(
            per_season[s].drop_duplicates(["gameId", "team"]).groupby("gameId")["dropbacks"].sum())
        g["home"] = home
        # Games on the FBS schedule only: from 2022 the files also hold games between FCS teams, and a level's own
        # sack and hurry rates would be counted as a difference between stadiums.
        fbs_games = set(L.load(f"games_{s}", as_of(s), columns=["id"])["id"])
        g = g[g["home"].notna() & g.index.isin(fbs_games)]
        for k in stad:
            stad[k].append(stadium_share(g, k))
    front = front_rule(rosters)
    cut = front["best_weight"]
    for s in SEASONS:
        x, pos = per_season[s], rosters[s]
        x = x.assign(grp=group(x["pid"].map(pos["position"]), x["pid"].map(pos["weight"]), cut).to_numpy())
        x = x[x["grp"].notna()].sort_values(["pid", "startDate", "gameId"])
        x["half"] = x.groupby("pid").cumcount() % 2
        every = per_season[s].groupby("pid").agg(plays=("plays", "sum"), games=("gameId", "nunique"))
        every = every[(every["plays"] >= MIN_PLAYS) & (every["games"] >= MIN_GAMES)]
        cov[s]["regulars"] = int(len(every))
        cov[s]["regulars_with_a_profile_position"] = round(float(every.index.isin(set(x["pid"])).mean()), 4)
        tot = x.groupby(["pid", "grp"]).agg(plays=("plays", "sum"), games=("gameId", "nunique")).reset_index()
        reg = tot[(tot["plays"] >= MIN_PLAYS) & (tot["games"] >= MIN_GAMES)]
        sizes.append(reg.assign(season=s))
        h = x[x["pid"].isin(set(reg["pid"]))].groupby(["pid", "grp", "half"])[[*COMPONENTS, "plays", "dropbacks", "attempts"]].sum().reset_index()
        for k, opp in COMPONENTS.items():
            h[f"r_{k}"] = h[k] / h[opp].where(h[opp] > 0)
        a, b = h[h["half"] == 0].set_index(["pid", "grp"]), h[h["half"] == 1].set_index(["pid", "grp"])
        j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner").reset_index()
        halves.append(j.assign(season=s))
    hv, sz = pd.concat(halves, ignore_index=True), pd.concat(sizes, ignore_index=True)
    rel = {}
    for grp, d in hv.groupby("grp"):
        rel[grp] = {}
        for k in COMPONENTS:
            rs = [dd[[f"r_{k}_a", f"r_{k}_b"]].dropna().corr().iloc[0, 1] for _, dd in d.groupby("season") if len(dd) >= 30]
            rs = [r for r in rs if np.isfinite(r)]
            rel[grp][k] = {"r": round(float(np.mean(rs)), 3) if rs else None, "seasons": len(rs), "players": int(len(d))}
    size = {grp: {"regulars_a_season": int(round(len(d) / len(SEASONS))), "median_plays": int(d["plays"].median()), "median_games": int(d["games"].median())}
            for grp, d in sz.groupby("grp")}
    out = {"seasons": [SEASONS[0], SEASONS[-1]], "min_plays": MIN_PLAYS, "min_games": MIN_GAMES, "coverage": cov, "front": front,
           "hurries": {"stadium_share_hurries": {"mean": round(float(np.nanmean(stad["hur"])), 4), "by_season": stad["hur"]},
                       "stadium_share_sacks": {"mean": round(float(np.nanmean(stad["sack"])), 4), "by_season": stad["sack"]}},
           "reliability": rel, "sizes": size}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase0.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("front", "hurries", "sizes")}, indent=1))
    for s_, c in cov.items():
        print("coverage", s_, c)
    print("split-half r:")
    for grp, d in rel.items():
        print(f"  {grp:<5}", {k: v["r"] for k, v in d.items()}, "players", d["tkl"]["players"])


if __name__ == "__main__":
    main()
