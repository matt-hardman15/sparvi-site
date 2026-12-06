"""The defenders' profile engine (DEF-PROFILE; registered in cfb/defense/registration.yml before anything was fitted).

One season at a time, from that season's box-score lines and plays alone:

  unit       a defender and game: his counts, and the plays the opposing offense ran in that game (every play, garbage
             time included). A component's rate is his count over the plays that can produce it.
  adj        opponent-adjusted. Per component, a ridge fit of each defense's rate in each game on defense and opposing
             offense (and, where the settings say, the home stadium): rate ~ mean + defense + offense [+ stadium],
             weighted by plays. Each of his games' counts is then scaled by mean / (mean + offense [+ stadium]): what
             he would have counted against an average offense (in an average stadium). Scaled, not subtracted,
             because a team-level effect belongs to eleven players and his part of it goes with his own count.
  shrunk     empirical Bayes toward his position's mean: shrunk = mean + (adj - mean) * reliability, reliability =
             tau^2 / (tau^2 + noise / n). tau^2 is the spread between regulars at the position; the noise is a count's
             game-to-game variance (the position's mean rate times a dispersion measured on the regulars' games).
  pct        percentile among regulars at his position, higher always better.

Settings (settings.json, written by cfb/defense/develop.py from outcome seasons 2017 to 2024): the team fit's ridge
for each component and the stadium term. Everything else is fixed by the registration.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cfb.fit import labels as LB
from cfb.profile.events import PASS_TYPES, RUN_TYPES

SETTINGS = Path(__file__).with_name("settings.json")
STATS = {("defensive", "TOT"): "tkl", ("defensive", "SOLO"): "solo", ("defensive", "TFL"): "tfl", ("defensive", "SACKS"): "sack",
         ("defensive", "QB HUR"): "hur", ("defensive", "PD"): "pd", ("interceptions", "INT"): "int"}
KEYS = tuple(dict.fromkeys(STATS.values()))
# Each component and the plays that can produce it (registration: components).
COMPONENTS = {"tkl": "plays", "tfl": "plays", "hav": "plays", "sack": "dropbacks", "hur": "dropbacks", "pd": "attempts", "int": "attempts"}
EDGE, INTERIOR = {"DE", "EDGE"}, {"DT", "NT"}
POS = {"LB": "LB", "CB": "CB", "S": "S", "DB": "DB"}
POSITIONS = ("EDGE", "IDL", "LB", "CB", "S", "DB")
FRONT_CUT = 270                       # pounds: a "DL" at or above it is interior (registration: positions)
MIN_PLAYS, MIN_GAMES = 300, 6         # a regular (registration: regular)
GRADED = {"EDGE": ("tkl", "tfl", "hav", "sack"), "IDL": ("tkl", "tfl", "hav", "sack"), "LB": ("tkl", "tfl", "hav", "sack"),
          "CB": ("tkl", "hav", "pd"), "S": ("tkl", "tfl", "hav"), "DB": ("tkl", "tfl", "hav", "pd")}
FLOOR = 0.25                          # split-half correlation a component needs to be graded (registration: graded.floor)
RATIO = (0.5, 2.0)                    # an adjustment never more than halves or doubles a game's count
DEFAULT_RIDGE = 300.0


@dataclass(frozen=True)
class Settings:
    """ridge: component -> the team fit's penalty, in plays (a team's effect is shrunk as if it had that many average
    plays). stadium: component -> the home-stadium term's penalty, for the components that have the term.
    hurries: the positions hurries are graded for."""
    ridge: dict[str, float] = field(default_factory=dict)
    stadium: dict[str, float] = field(default_factory=dict)
    hurries: tuple[str, ...] = ()

    def graded(self, pos: str) -> tuple[str, ...]:
        return GRADED[pos] + (("hur",) if pos in self.hurries else ())


def load_settings(path: Path = SETTINGS) -> Settings:
    d = json.loads(path.read_text(encoding="utf-8"))
    return Settings(ridge=d["ridge"], stadium=d.get("stadium", {}), hurries=tuple(d.get("hurries_graded", ())))


def lines(L, s: int, as_of) -> pd.DataFrame:
    """One row a defender, game and team: his counts and the game's date."""
    b = L.load(f"extra_box_players_{s}", as_of, columns=["gameId", "team", "athleteId", "category", "statType", "value", "startDate"])
    key = pd.Series(list(zip(b["category"], b["statType"], strict=True)), index=b.index).map(STATS)
    b = b[key.notna().to_numpy()].assign(key=key.dropna().to_numpy(), pid=lambda d: d["athleteId"].astype(str))
    w = b.pivot_table(index=["pid", "gameId", "team"], columns="key", values="value", aggfunc="sum").reindex(columns=list(KEYS)).fillna(0.0)
    w = w.join(b.groupby(["pid", "gameId", "team"])["startDate"].first()).reset_index()
    w["hav"] = w["tfl"] + w["pd"] + w["int"]
    return w


def faced(L, s: int, as_of) -> pd.DataFrame:
    """One row a game and defense: the plays the offense ran against it, who that offense was and whose stadium."""
    p = L.load(f"plays_{s}", as_of, columns=["gameId", "offense", "defense", "home", "playType"])
    p = p[p["playType"].isin(PASS_TYPES | RUN_TYPES)]
    is_pass, sack = p["playType"].isin(PASS_TYPES), p["playType"] == "Sack"
    g = pd.DataFrame({"gameId": p["gameId"], "team": p["defense"], "offense": p["offense"], "home": p["home"], "plays": 1,
                      "dropbacks": is_pass.astype(int), "attempts": (is_pass & ~sack).astype(int)})
    return g.groupby(["gameId", "team", "offense", "home"], as_index=False).sum()


def roster(L, s: int, as_of) -> pd.DataFrame:
    """player -> his listed position and weight, from the FBS rosters and, where the season has them, the FCS ones."""
    frames = [L.load(f"players_roster_{s}", as_of, columns=["id", "position", "weight"])]
    if f"extra_roster_fcs_{s}" in L.tables:
        f = L.load(f"extra_roster_fcs_{s}", as_of)
        if {"id", "position", "weight"} <= set(f.columns):
            frames.append(f[["id", "position", "weight"]])
    r = pd.concat(frames, ignore_index=True)
    return r.assign(pid=r["id"].astype(str)).drop_duplicates("pid").set_index("pid")[["position", "weight"]]


def conferences(L, s: int, as_of) -> dict[str, str]:
    """FBS team -> its conference that season (a team not here is below FBS)."""
    g = L.load(f"games_{s}", as_of, columns=["homeTeam", "homeConference", "homeClassification", "awayTeam", "awayConference", "awayClassification"])
    out = {}
    for side in ("home", "away"):
        d = g[g[f"{side}Classification"] == "fbs"]
        out.update(dict(zip(d[f"{side}Team"], d[f"{side}Conference"], strict=True)))
    return out


def position(pos: pd.Series, weight: pd.Series, cut: float = FRONT_CUT) -> pd.Series:
    """The profile's position: edge or interior for the front (the label, else weight against `cut`), else his own. A
    "DL" with no listed weight, and anyone not listed on defense, has none."""
    out = pos.map(POS)
    out = out.where(~pos.isin(EDGE), "EDGE").where(~pos.isin(INTERIOR), "IDL")
    dl = (pos == "DL") & weight.notna()
    return out.where(~dl, pd.Series(np.where(weight >= cut, "IDL", "EDGE"), index=pos.index))


# ---- the team-level fit -------------------------------------------------------------------------------------------

def _design(cells: pd.DataFrame, stadium: bool) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    """Indicator columns for defense, offense and (optionally) stadium, and each block's team names."""
    blocks = [("defense", np.sort(cells["team"].unique())), ("offense", np.sort(cells["offense"].unique()))]
    if stadium:
        blocks.append(("stadium", np.sort(cells["home"].unique())))
    col = {"defense": "team", "offense": "offense", "stadium": "home"}
    X = np.zeros((len(cells), sum(len(n) for _, n in blocks)))
    start = 0
    for name, names in blocks:
        X[np.arange(len(cells)), start + pd.Categorical(cells[col[name]], categories=names).codes.astype(np.int64)] = 1.0
        start += len(names)
    return X, blocks


def team_fit(cells: pd.DataFrame, k: str, opp: str, ridge: float, stadium_ridge: float | None = None) -> dict:
    """rate ~ mean + defense + offense [+ stadium] on team-game cells (a defense's count of `k` over the `opp` plays it
    faced in a game), weighted by plays, with a ridge penalty in plays. Returns the mean and each block's effects,
    the offense's and stadium's centered so the average play faces none."""
    c = cells[cells[opp] > 0]
    w = c[opp].to_numpy(float)
    y = c[k].to_numpy(float) / w
    mean = float((w * y).sum() / w.sum())
    X, blocks = _design(c, stadium_ridge is not None)
    pen = np.concatenate([np.full(len(n), stadium_ridge if name == "stadium" else ridge) for name, n in blocks])
    XtW = X.T * w
    b = np.linalg.solve(XtW @ X + np.diag(pen), XtW @ (y - mean))
    out, start = {"mean": mean}, 0
    colw = XtW.sum(axis=1)
    for name, names in blocks:
        e = b[start:start + len(names)]
        if name != "defense":
            e = e - float((colw[start:start + len(names)] * e).sum() / colw[start:start + len(names)].sum())
        out[name] = dict(zip(names, e, strict=True))
        start += len(names)
    return out


def predict_cells(fit: dict, cells: pd.DataFrame) -> np.ndarray:
    """The fit's rate for each cell (a team it has not seen counts as average)."""
    p = fit["mean"] + cells["team"].map(fit["defense"]).fillna(0.0).to_numpy() + cells["offense"].map(fit["offense"]).fillna(0.0).to_numpy()
    if "stadium" in fit:
        p = p + cells["home"].map(fit["stadium"]).fillna(0.0).to_numpy()
    return p


def ratio(fit: dict, cells: pd.DataFrame) -> np.ndarray:
    """What a count in each cell is scaled by: the mean rate over the rate an average defense would have had against
    that offense (in that stadium), held to RATIO."""
    env = cells["offense"].map(fit["offense"]).fillna(0.0).to_numpy()
    if "stadium" in fit:
        env = env + cells["home"].map(fit["stadium"]).fillna(0.0).to_numpy()
    if fit["mean"] <= 0:
        return np.ones(len(cells))
    return np.clip(fit["mean"] / np.maximum(fit["mean"] + env, 1e-12), *RATIO)


# ---- one season ---------------------------------------------------------------------------------------------------

def games(L, s: int, as_of, settings: Settings, permute_seed: int | None = None) -> pd.DataFrame:
    """One row a defender and game with plays on file: his counts, the plays faced, and each component's adjusted
    count (`a_<k>`). With `permute_seed` (the backtest's label-permutation test), every line's counts are first dealt
    out again at random among the season's lines, so no player keeps anything of his own."""
    w, f = lines(L, s, as_of), faced(L, s, as_of)
    if permute_seed is not None:
        cols = [*KEYS, "hav"]
        w[cols] = w[cols].to_numpy()[np.random.default_rng(permute_seed + s).permutation(len(w))]
    x = w.merge(f, on=["gameId", "team"], how="inner")
    cells = x.groupby(["gameId", "team"], as_index=False)[list(COMPONENTS)].sum().merge(f, on=["gameId", "team"])
    for k, opp in COMPONENTS.items():
        fit = team_fit(cells, k, opp, settings.ridge.get(k, DEFAULT_RIDGE), settings.stadium.get(k))
        x[f"a_{k}"] = x[k].to_numpy(float) * ratio(fit, x)
    return x


def _shrink(d: pd.DataFrame, g: pd.DataFrame, k: str, opp: str) -> pd.DataFrame:
    """Empirical Bayes for one component and position. d: one row a player (n, adj, regular); g: the regulars' game
    rows (pid, the adjusted count `a`, the plays `n`). Adds shrunk and reliability."""
    reg = d[d["regular"] & (d["n"] > 0)]
    if len(reg) < 10:
        return d.assign(shrunk=np.nan, reliability=np.nan)
    n, x = reg["n"].to_numpy(float), reg["adj"].to_numpy(float)
    wt = n / n.sum()
    mu = float((wt * x).sum())
    # Dispersion: how much more a game's count varies than a Poisson count at his own rate would.
    exp = g["pid"].map(reg.set_index("pid")["adj"]).to_numpy(float) * g["n"].to_numpy(float)
    ok = exp > 0
    dof = max(int(ok.sum()) - g.loc[ok, "pid"].nunique(), 1)
    phi = max(float((((g["a"].to_numpy(float) - exp) ** 2)[ok] / exp[ok]).sum() / dof), 1e-6) if ok.any() else 1.0
    noise = phi * max(mu, 1e-12)                                   # a rate's variance is noise / n
    tau2 = max(float((wt * (x - mu) ** 2).sum() - (wt * noise / n).sum()), 1e-12)
    nn = d["n"].to_numpy(float)
    rel = np.where(nn > 0, tau2 / (tau2 + noise / np.maximum(nn, 1e-12)), 0.0)
    return d.assign(shrunk=mu + (d["adj"].fillna(mu).to_numpy(float) - mu) * rel, reliability=rel)


def table(x: pd.DataFrame, pos: pd.DataFrame, conf: dict[str, str], season: int, settings: Settings) -> pd.DataFrame:
    """The season's profile, long: one row a player and component (season, pid, pos, team, level, plays, games,
    regular, component, n, count, raw, adj, shrunk, reliability, graded, pct). `x` is games()."""
    x = x.assign(pos=position(x["pid"].map(pos["position"]), x["pid"].map(pos["weight"])).to_numpy())
    x = x[x["pos"].notna()]
    who = x.groupby("pid").agg(pos=("pos", "first"), plays=("plays", "sum"), games=("gameId", "nunique")).reset_index()
    main = x.groupby(["pid", "team"])["plays"].sum().reset_index().sort_values(["pid", "plays", "team"], ascending=[True, False, True])
    who["team"] = who["pid"].map(main.drop_duplicates("pid").set_index("pid")["team"])
    who["level"] = [LB.tier(t, season, conf) for t in who["team"]]
    who["regular"] = (who["plays"] >= MIN_PLAYS) & (who["games"] >= MIN_GAMES)
    regs = set(who.loc[who["regular"], "pid"])
    out = []
    for k, opp in COMPONENTS.items():
        t = x.groupby("pid").agg(n=(opp, "sum"), count=(k, "sum"), a=(f"a_{k}", "sum")).reset_index()
        d = who.merge(t, on="pid")
        d["raw"] = d["count"] / d["n"].where(d["n"] > 0)
        d["adj"] = d["a"] / d["n"].where(d["n"] > 0)
        gk = x.loc[x["pid"].isin(regs), ["pid", "pos", f"a_{k}", opp]].rename(columns={f"a_{k}": "a", opp: "n"})
        d = pd.concat([_shrink(dd, gk[gk["pos"] == p], k, opp) for p, dd in d.groupby("pos")], ignore_index=True)
        d["component"] = k
        d["graded"] = [k in settings.graded(p) for p in d["pos"]]
        q = d["regular"] & d["graded"] & d["shrunk"].notna()
        d["pct"] = np.nan
        d.loc[q, "pct"] = d.loc[q].groupby("pos")["shrunk"].rank(pct=True) * 100
        out.append(d.drop(columns="a"))
    prof = pd.concat(out, ignore_index=True).assign(season=season)
    return prof[["season", "pid", "pos", "team", "level", "plays", "games", "regular", "component", "n", "count", "raw", "adj",
                 "shrunk", "reliability", "graded", "pct"]]


def season_profile(L, s: int, as_of, settings: Settings, permute_seed: int | None = None) -> pd.DataFrame:
    return table(games(L, s, as_of, settings, permute_seed), roster(L, s, as_of), conferences(L, s, as_of), s, settings)


def tracks_offense(x: pd.DataFrame, k: str, settings: Settings) -> tuple[float, float]:
    """Does a regular's game still follow the offense he faced? The correlation, over regulars' games in one season,
    of his game rate (as a ratio to his season rate) with the opposing offense's team-level effect: raw, then
    adjusted. `x` is games()."""
    opp = COMPONENTS[k]
    c = x.groupby(["gameId", "team"], as_index=False)[list(COMPONENTS)].sum().merge(
        x.drop_duplicates(["gameId", "team"])[["gameId", "team", "offense", "home", "plays", "dropbacks", "attempts"]], on=["gameId", "team"])
    fit = team_fit(c, k, opp, settings.ridge.get(k, DEFAULT_RIDGE), settings.stadium.get(k))
    tot = x.groupby("pid").agg(plays=("plays", "sum"), games=("gameId", "nunique"), c=(k, "sum"), a=(f"a_{k}", "sum"), n=(opp, "sum"))
    reg = tot[(tot["plays"] >= MIN_PLAYS) & (tot["games"] >= MIN_GAMES) & (tot["c"] > 0)]
    g = x[x["pid"].isin(set(reg.index)) & (x[opp] > 0)]
    eff = g["offense"].map(fit["offense"]).fillna(0.0)
    raw = ((g[k] / g[opp]) / g["pid"].map(reg["c"] / reg["n"])).corr(eff)
    adj = ((g[f"a_{k}"] / g[opp]) / g["pid"].map(reg["a"] / reg["n"])).corr(eff)
    return float(raw), float(adj)


def split_half(x: pd.DataFrame, pos: pd.DataFrame, k: str, adjusted: bool = True) -> dict[str, tuple[float, int]]:
    """Odd against even games, regulars: position -> (correlation of the two halves' rates, players). `x` is games()."""
    x = x.assign(pos=position(x["pid"].map(pos["position"]), x["pid"].map(pos["weight"])).to_numpy())
    x = x[x["pos"].notna()].sort_values(["pid", "startDate", "gameId"])
    tot = x.groupby("pid").agg(plays=("plays", "sum"), games=("gameId", "nunique"))
    x = x[x["pid"].isin(set(tot.index[(tot["plays"] >= MIN_PLAYS) & (tot["games"] >= MIN_GAMES)]))]
    x = x.assign(half=x.groupby("pid").cumcount() % 2, v=x[f"a_{k}" if adjusted else k])
    h = x.groupby(["pid", "pos", "half"]).agg(v=("v", "sum"), n=(COMPONENTS[k], "sum")).reset_index()
    h["r"] = h["v"] / h["n"].where(h["n"] > 0)
    w = h.pivot(index=["pid", "pos"], columns="half", values="r").dropna().reset_index()
    return {p: (float(d[0].corr(d[1])), int(len(d))) for p, d in w.groupby("pos") if len(d) >= 30}


def movers(prev: pd.DataFrame, cur: pd.DataFrame, settings: Settings, every: bool = False) -> pd.DataFrame:
    """The registered test's rows for one outcome season (registration: backtest). prev, cur: table() for seasons t-1
    and t. One row a player and graded component: regulars in both seasons at the same position's list who played for
    a different team in t (or every regular in both, with `every`). point = his t-1 adjusted, shrunk rate;
    last_season = his t-1 raw rate; y = his season-t adjusted rate, standardized within component and position."""
    p, c = prev[prev["regular"]], cur[cur["regular"]]
    d = p.merge(c[["pid", "component", "team", "adj"]], on=["pid", "component"], suffixes=("", "_t"))
    d = d[[k in settings.graded(q) for k, q in zip(d["component"], d["pos"], strict=True)]]
    d = d[d["raw"].notna() & d["shrunk"].notna() & d["adj_t"].notna()]
    d = d.assign(mover=d["team"] != d["team_t"])
    if not every:
        d = d[d["mover"]]
    y = d.groupby(["component", "pos"])["adj_t"].transform(lambda v: (v - v.mean()) / v.std() if len(v) > 1 and v.std() > 0 else 0.0)
    return pd.DataFrame({"entity_id": d["pid"] + ":" + d["component"], "player": d["pid"], "component": d["component"],
                         "position": d["pos"], "point": d["shrunk"], "last_season": d["raw"], "adjusted_only": d["adj"], "y": y,
                         "mover": d["mover"], "fold": int(cur["season"].iloc[0])}).reset_index(drop=True)
