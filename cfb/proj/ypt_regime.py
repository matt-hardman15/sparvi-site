"""PROJ-YPT-REGIME, development: a receiver's yards per target when the source's recording of targets changes.

    python -m cfb.proj.ypt_regime --trials 40

The fault (found Dec 6, CFBM-PUBLISH (2)): the projection of record (cfb/proj/rebuilt.py `_ypt`) pulls a receiver's
yards per target toward his position's mean over every season since 2014. A target is a pass whose text names the
receiver, and the source named him on few incompletions in 2021 to 2024 and on most before and after, so seasons
recorded one way have a higher yards per target than seasons recorded the other. A mean pooled across both sits
between them, and a low-volume receiver, who is mostly the mean, is lifted or lowered with it. For the 2027 board
every season of a receiver's history is recorded the current way and the pooled mean is above it.

Four ways to make the rate, each a function of seasons before the fold only (`VARIANTS`):

  pooled   the projection of record, unchanged (rebuilt._ypt; the run asserts it gives the same numbers)
  last1    the mean is the position's yards per target in the season before the fold
  last2    ... in the two seasons before it, by their targets
  scaled   every season's yards per target is first divided by that season's position mean, so a player's history,
           the level shift and K are in one unit across recording changes; the result is multiplied back by the
           position's mean in the season before the fold

Every variant keeps the record's form (his last two seasons, the earlier at half weight, pulled toward the mean by
n / (n + K), plus a shift per level changed) and chooses its own K the same way, on outcome seasons through the
season before the fold (scaled: in its own unit). A player with no targets before gets the first-season mean,
in the variant's unit.

Two measures, on the fit search's test seasons 2023 to 2025 (never 2026, which 2.0.0's test read; 2027 is the
registered test, Matt, Dec 9 2026):

  component  every wide receiver and tight end with 20 or more targets in the fold's season and any before it: the
             rate against his yards per target that season, by targets (bias and mean absolute miss)
  assembled  the yards the board would show for that season's transfers (rebuilt.py's rows: the fit search's share
             x the program's projected pass plays x the rate), against what he gained: rank correlation within
             position, mean absolute miss and bias, each variant's paired edge over `pooled` (players resampled)

Decided before the run (the plan of PROJ-YPT-REGIME): 2023 and 2024 are the folds like 2027, with the fold season and
the two before it recorded the same way; 2025 is a fold whose season was recorded differently from its history, which
no variant can see coming, and is reported apart. A variant is put to Matt as the candidate only if, on 2023 and 2024
together, it lowers the receivers' mean absolute miss of assembled yards with a 90% interval below zero and does not
lower the rank correlation. Its registration (block, gate) is Matt's decision.

Second run (Dec 9; the first, 48463413109, met the rule with no variant): `terms` splits the assembled yards' miss
into its three terms by fold and position, each projection against its value that season. Descriptive, no verdict:
it says whether the fit's share carries the recording change as the rate does, which decides whether a fix must
move the share and the rate together. The first run's numbers must come out unchanged.

Third run (Dec 10; Matt: go): one joint variant, because the second run showed the fit's share carrying the recording
change mirrored against the rate (share 1.36 and rate 0.84 for wide receivers in 2023, share 0.79 and rate 1.20 in
2025). `joint` moves the two together, from seasons before the fold only:

  share  the fit's share x f(t), f(t) = the teams' mean targets per pass play in season t-1 over its mean across the
         seasons the fit trains on (pit.TRAIN_FIRST to t-1, each season once): the share is put on the last season's
         recording, as the last1 rate is
  rate   last1

For 2027, with 2026 recorded the current way, f is about 1.14 and the rate about 0.87 of the pooled one, so the
product barely moves; the folds say whether the parts are right. The rule is the first run's, fixed before this run: on
2023 and 2024 together the mean absolute miss of assembled yards is lower than pooled's with a 90% interval below zero,
and the rank correlation is not lower. 2025 is reported apart. The joint variant has its own resampling (seeded
R.SEED + 1), so the first two runs' numbers reproduce exactly. A pass is put to Matt; registering it is his decision.
It does not touch the second fault the terms showed (tight ends' yards high in every fold, about a third of tight end
transfers catching no target the season after).

Fourth run (Dec 10; Matt: go ahead on the share): the third run's factor moved the share a tenth while the share was a
quarter to a half high in 2023 and 2024, so the share has a fault of its own. Two parts, decided before the run:

  share_check  descriptive: for each fold and position, the fit's share against the actual share (ratio of sums) on
               every pair the fit predicted and on the transfers matched here, the fraction of each whose actual share
               was zero and the part of the excess those carry; and the fit's label mean (every entrant naming a program)
               by season 2021 to 2025, which says whether the entrants' level moved under the fit
  level        one variant, from seasons before the fold only: the share x c(t, position), c = the fit's label mean
               among that position's entrants in season t-1 over its mean on the rows the fit trains on for the fold
               (matrix_problems.FIT_FIRST to t-1, by rows, as the fit weights them): the share is put on the last
               season's entrants, whose label is recorded as the last1 rate is. Rate: last1

The rule is the first run's: on 2023 and 2024 together the mean absolute miss of assembled yards is lower than pooled's
with a 90% interval below zero, and the rank correlation is not lower; 2025 apart. Own resampling (R.SEED + 2), so the
earlier runs' numbers reproduce exactly. A pass is put to Matt; registering it is his decision.

Fifth run (Dec 10; Matt: build the chance-of-playing term and run it): the fourth run found most of the share's excess
in transfers who had no work at all the season after (a quarter of wide receivers, a third of tight ends, carrying two
thirds to four fifths of the excess). Two variants of the share, each with the record's (pooled) rate so that only the
share moves, each learned only from the fit's own out-of-sample predictions on seasons before the fold:

  calibration rows  for fold t, every receiver pair of the fit problem in seasons 2022 to t-1 with the mean prediction
                    of the trials the search chose for t (each trial predicts a season from the seasons before it,
                    search.walk_forward; clipped to 0..1 as the test predictions are). Those trials were chosen partly
                    on their ranking of t-1 and t-2, so the rows are not untouched by the choice; what is fitted on them
                    is a level and a chance, not a ranking
  play     share = P(plays) x a(position) x the fit's share. P(plays): a logistic regression (scikit-learn, L2, C = 1,
           inputs standardised, a missing input given the calibration rows' median) of "his share at the destination
           was above zero" on six inputs and a tight end indicator: log(fit share + 0.005), played last season
           (share_l1 > 0), log(share_l1 + 0.005), dst_class_change, who_elig_left, dst_room_trn_norm_share.
           a(position): his actual share over the fit's, summed over the calibration rows where it was above zero
  calib    share = c(position) x the fit's share, c the actual over the fit's summed over every calibration row: the
           control, which says whether `play` adds anything beyond the level

Decided before the run: the rule is the first run's (on 2023 and 2024 together, the mean absolute miss of assembled
yards lower than pooled's with a 90% interval below zero, and the rank correlation not lower); 2025 apart. Reported
with no verdict: P(plays) against the actual rate of playing by fold and position, with its Brier score and the base
rate's, and `play` against `calib`. Own resampling seed (R.SEED + 3), so the earlier runs' numbers reproduce. A pass is
put to Matt; registering it is his decision.

The descriptive table (each season's yards per target and targets per pass play by position) covers 2014 to 2025.
Row-level frames stay in memory; the file written holds counts and statistics only.
"""
from __future__ import annotations

import argparse
import gc
import json
import os

import numpy as np
import pandas as pd

from cfb.proj import rebuilt as R
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "proj" / "output" / "development_ypt_regime.json"
VARIANTS = ("pooled", "last1", "last2", "scaled")
CONSISTENT = (2023, 2024)            # folds recorded like their history (the 2027 case)
BREAK = (2025,)                      # the fold season recorded differently from its history
LAST_SEASON = 2025                   # nothing here reads a later season
REC = R.REC


# ---- the rate ----------------------------------------------------------------------------------------------------------
def season_means(p: pd.DataFrame) -> dict:
    """(position, season) -> yards per target over every player-season of it."""
    s = p.groupby(["pos", "season"])[["yards", "n"]].sum()
    return {k: float(v["yards"] / v["n"]) for k, v in s.iterrows() if v["n"] > 0}


def _step(q: pd.DataFrame) -> float:
    """The level shift per level changed: rebuilt._ypt's, on the player-seasons q."""
    a = q.set_index(["season", "player_id"])
    b = q.assign(season=q["season"] - 1).set_index(["season", "player_id"])
    j = a.join(b, rsuffix="_n", how="inner")
    j = j[(j["level"] != j["level_n"]) & (j["n"] >= 20) & (j["n_n"] >= 20)]
    return float(np.average((j["rate_n"] - j["rate"]) / (j["level_n"] - j["level"]), weights=np.minimum(j["n"], j["n_n"]))) if len(j) > 10 else 0.0


def _first_mean(q: pd.DataFrame) -> float:
    """Yards per target in players' first season on record (after the first season of q): rebuilt._ypt's."""
    first = q.sort_values("season").drop_duplicates("player_id")
    first = first[first["season"] > q["season"].min()]
    return float(first["yards"].sum() / max(first["n"].sum(), 1))


def _scaled(p: pd.DataFrame, sm: dict) -> pd.DataFrame:
    """p with each season's yards (and rate) divided by its position's mean that season."""
    f = np.array([sm[(g, s)] for g, s in zip(p["pos"], p["season"], strict=True)])
    return p.assign(yards=p["yards"] / f, rate=p["rate"] / f)


def rate(d: pd.DataFrame, p: pd.DataFrame, k: float, g: str, variant: str, ratio: bool = False) -> np.ndarray:
    """Yards per target for rows d of position g (season: the season predicted; n1, y1, lvl1, n2, y2: his targets,
    yards and level one and two seasons earlier; level_t: the level he plays at) from the player-seasons p, all before
    every row's season. `ratio` (scaled only): leave the result in the scaled unit, for choosing K."""
    sm = season_means(p)
    q = p[p["pos"] == g]
    s = d["season"].to_numpy(int)
    n = (d["n1"] + 0.5 * d["n2"]).to_numpy(float)
    y1, y2 = d["y1"].to_numpy(float), d["y2"].to_numpy(float)
    lvl = (d["level_t"] - d["lvl1"]).fillna(0).to_numpy(float)
    pooled = float(q["yards"].sum() / q["n"].sum())
    if variant == "scaled":
        f1 = np.array([sm.get((g, x - 1), np.nan) for x in s])
        f2 = np.array([sm.get((g, x - 2), np.nan) for x in s])
        y1 = np.where(d["n1"].to_numpy(float) > 0, y1 / f1, 0.0)
        y2 = np.where(d["n2"].to_numpy(float) > 0, y2 / f2, 0.0)
        qs = _scaled(q, sm)
        mean, step, new = 1.0, _step(qs), _first_mean(qs)
        back = np.ones(len(d)) if ratio else f1
    else:
        mean = {"pooled": np.full(len(d), pooled),
                "last1": np.array([sm.get((g, x - 1), np.nan) for x in s]),
                "last2": np.array([_two(q, x) for x in s])}[variant]
        step, new, back = _step(q), _first_mean(q) * mean / pooled, np.ones(len(d))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (y1 + 0.5 * y2) / np.where(n > 0, n, np.nan)
        own = mean + n / (n + k) * (r - mean) + step * lvl
    return np.where(n > 0, own, new) * back


def _two(q: pd.DataFrame, s: int) -> float:
    x = q[q["season"].isin([s - 1, s - 2])]
    return float(x["yards"].sum() / x["n"].sum())


def model(L, t: int, variant: str) -> dict:
    """Variant's K by position for fold t, chosen as rebuilt.receiver_model chooses it: outcome seasons TRAIN_FIRST to
    t-1, players with YPT_MIN_N targets, squared error by targets (scaled: in its own unit)."""
    from cfb.proj import pit
    p = pd.concat([R.targets(L, s)["p"] for s in range(pit.FIRST_INPUT, t)], ignore_index=True)
    tr = R._with_history(p[(p["season"] >= pit.TRAIN_FIRST) & (p["n"] >= R.YPT_MIN_N)].rename(columns={"level": "level_t"}), p)
    tr = tr[tr["n1"] + tr["n2"] > 0]
    sm = season_means(p)
    ks = {}
    for g in REC:
        x = tr[tr["pos"] == g]
        y = x["rate"].to_numpy(float)
        if variant == "scaled":
            y = y / np.array([sm[(g, s)] for s in x["season"]])
        err = {k: float(np.average((rate(x, p, k, g, variant, ratio=True) - y) ** 2, weights=x["n"])) for k in R.K_GRID}
        ks[g] = min(err, key=err.get)
    centre = {g: (float(p.loc[p["pos"] == g, "yards"].sum() / p.loc[p["pos"] == g, "n"].sum()) if variant == "pooled"
                  else sm[(g, t - 1)] if variant in ("last1", "scaled") else _two(p[p["pos"] == g], t)) for g in REC}
    return {"t": t, "p": p, "k": ks, "centre": centre}


def predict(m: dict, rows: pd.DataFrame, variant: str) -> np.ndarray:
    """rows (player_id, pos, level_t) for the model's season: each receiver's rate (NaN for other positions)."""
    c = R._with_history(rows.assign(season=m["t"]), m["p"])
    out = np.full(len(c), np.nan)
    for g in REC:
        k = (c["pos"] == g).to_numpy()
        if k.any():
            out[k] = rate(c[k], m["p"], m["k"][g], g, variant)
    return out


# ---- the two measures ----------------------------------------------------------------------------------------------------
def describe(L) -> dict:
    """Each season's yards per target and targets per pass play by position (and the teams' mean targets per pass play)."""
    out = {}
    from cfb.proj import pit
    for s in range(pit.FIRST_INPUT, LAST_SEASON + 1):
        tg = R.targets(L, s)
        p, tm = tg["p"], tg["team"]
        out[str(s)] = {g: {"players": int((p["pos"] == g).sum()), "targets": int(p.loc[p["pos"] == g, "n"].sum()),
                           "yards_per_target": round(float(p.loc[p["pos"] == g, "yards"].sum() / p.loc[p["pos"] == g, "n"].sum()), 3)} for g in REC}
        out[str(s)]["team_targets_per_pass_play"] = round(float(tm["tpp"].mean()), 4)
    return out


def component(L, models: dict) -> dict:
    """The rate against each receiver's yards per target in the fold's season, by fold and position."""
    out = {}
    for t, ms in models.items():
        p = R.targets(L, t)["p"]
        rows = p[p["n"] >= R.YPT_MIN_N].rename(columns={"level": "level_t"})
        c = R._with_history(rows.assign(season=t), ms["pooled"]["p"])
        c = c[c["n1"] + c["n2"] > 0].reset_index(drop=True)
        by = {}
        for g in REC:
            x = c[c["pos"] == g].reset_index(drop=True)
            res = {}
            for v in VARIANTS:
                e = predict(ms[v], x[["player_id", "pos", "level_t"]], v) - x["rate"].to_numpy(float)
                w = x["n"].to_numpy(float)
                res[v] = {"bias": round(float(np.average(e, weights=w)), 3), "mae": round(float(np.average(np.abs(e), weights=w)), 3)}
            by[g] = {"players": int(len(x)), "actual": round(float(x["yards"].sum() / x["n"].sum()), 3), **res}
        out[str(t)] = by
    return out


def _paired(d: pd.DataFrame, col: str, base: str, rng) -> dict:
    """col against base: the rank correlation within position and the mean absolute miss, each with its paired edge's
    90% interval (players resampled)."""
    ids = d["player"].to_numpy()
    uniq = np.unique(ids)
    by = {u: np.flatnonzero(ids == u) for u in uniq}
    rho, mae = [], []
    for _ in range(R.N_BOOT):
        b = d.iloc[np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])]
        rho.append(R._within(b, col) - R._within(b, base))
        mae.append(float((b[col] - b["y"]).abs().mean() - (b[base] - b["y"]).abs().mean()))
    q = lambda v: [round(float(np.nanquantile(v, 0.05)), 4), round(float(np.nanquantile(v, 0.95)), 4)]  # noqa: E731
    return {"within": round(R._within(d, col), 4), "mae": round(float((d[col] - d["y"]).abs().mean()), 1),
            "bias": round(float((d[col] - d["y"]).mean()), 1),
            "edge_within": {"point": round(R._within(d, col) - R._within(d, base), 4), "interval_90": q(rho)},
            "edge_mae": {"point": round(float((d[col] - d["y"]).abs().mean() - (d[base] - d["y"]).abs().mean()), 2), "interval_90": q(mae)}}


def assembled(recv: pd.DataFrame, variants: tuple[str, ...] = VARIANTS, seed: int = R.SEED) -> dict:
    """Each variant's rebuilt yards for the transfers, against `pooled`: every fold, the folds like 2027, the break."""
    VARIANTS = variants  # noqa: N806  (the variants measured; the joint run passes its own)
    rng = np.random.default_rng(seed)
    parts = {"consistent": recv[recv["season"].isin(CONSISTENT)], "break": recv[recv["season"].isin(BREAK)], "all": recv}
    out = {}
    for name, d in parts.items():
        d = d.reset_index(drop=True)
        out[name] = {"rows": int(len(d)), "players": int(d["player"].nunique()), "mean_outcome": round(float(d["y"].mean()), 1),
                     **{v: _paired(d, f"rebuilt_{v}", "rebuilt_pooled", rng) for v in VARIANTS},
                     "by_position": {str(g): {"rows": int(len(x)), "mean_outcome": round(float(x["y"].mean()), 1),
                                              **{v: _paired(x.reset_index(drop=True), f"rebuilt_{v}", "rebuilt_pooled", rng) for v in VARIANTS}}
                                     for g, x in d.groupby("position")},
                     "by_season": {str(int(s)): {v: {"within": round(R._within(x, f"rebuilt_{v}"), 4),
                                                     "mae": round(float((x[f"rebuilt_{v}"] - x["y"]).abs().mean()), 1),
                                                     "bias": round(float((x[f"rebuilt_{v}"] - x["y"]).mean()), 1)} for v in VARIANTS}
                                   for s, x in d.groupby("season")}}
    return out


def terms(L, recv: pd.DataFrame) -> dict:
    """Second run (Dec 9): the assembled yards are share x pass plays x rate. For each fold and position, each term's
    projection against its value that season, as a ratio of sums over the transfers (above 1: projected high), with a
    90% interval (players resampled): the fit's share against his actual share (the fit's own label), the program's
    projected pass plays against its pass plays, and each variant's rate against his yards per target (rows with a
    target, weighted by targets). `check` is actual share x pass plays against his targets (the units agree near 1)."""
    from cfb.proj import pit
    d = recv.copy()
    d["pass_t"], d["n_t"], d["yd_t"] = np.nan, 0.0, 0.0
    for t in sorted(d["season"].unique()):
        s = pit.season(L, int(t))
        m = (d["season"] == t).to_numpy()
        d.loc[m, "pass_t"] = d.loc[m, "team"].map(s["team"].set_index("team")["pass"]).to_numpy(float)
        tg = s["tg"]["p"].assign(player_id=lambda x: x["player_id"].astype(str)).set_index("player_id")
        d.loc[m, "n_t"] = d.loc[m, "player"].astype(str).map(tg["n"]).fillna(0.0).to_numpy(float)
        d.loc[m, "yd_t"] = d.loc[m, "player"].astype(str).map(tg["yards"]).fillna(0.0).to_numpy(float)
    rng = np.random.default_rng(R.SEED)

    def ratio(x: pd.DataFrame, num, den) -> dict:
        ids = x["player"].to_numpy()
        uniq = np.unique(ids)
        by = {u: np.flatnonzero(ids == u) for u in uniq}
        point = float(num(x).sum() / den(x).sum())
        bs = []
        for _ in range(R.N_BOOT):
            b = x.iloc[np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])]
            bs.append(float(num(b).sum() / den(b).sum()))
        return {"rows": int(len(x)), "ratio": round(point, 3), "interval_90": [round(float(np.quantile(bs, 0.05)), 3), round(float(np.quantile(bs, 0.95)), 3)]}

    out = {}
    for (t, g), x in d.groupby(["season", "position"]):
        x = x.reset_index(drop=True)
        sh = x[x["share_actual"].notna()].reset_index(drop=True)
        pl = x[x["pass_t"].notna() & (x["pass_t"] > 0)].reset_index(drop=True)
        rt = x[x["n_t"] > 0].reset_index(drop=True)
        out.setdefault(str(int(t)), {})[str(g)] = {
            "share": ratio(sh, lambda z: z["fit_share"], lambda z: z["share_actual"]),
            "pass_plays": ratio(pl, lambda z: z["dropbacks"], lambda z: z["pass_t"]),
            "rate": {v: ratio(rt, lambda z, v=v: z[f"ypt_{v}"] * z["n_t"], lambda z: z["yd_t"]) for v in VARIANTS},
            "yards": {v: ratio(x, lambda z, v=v: z[f"rebuilt_{v}"], lambda z: z["y"]) for v in VARIANTS},
            "check": ratio(pl[pl["share_actual"].notna()].reset_index(drop=True), lambda z: z["share_actual"] * z["pass_t"], lambda z: z["n_t"]),
            "played_none": round(float((x["n_t"] == 0).mean()), 3)}
    return out


def verdict(a: dict, variants: tuple[str, ...] = VARIANTS) -> dict:
    """The rule decided before the run, applied: on the consistent folds a variant lowers the receivers' mean absolute
    miss with a 90% interval below zero and does not lower the rank correlation."""
    c = a["consistent"]
    ok = {v: bool(c[v]["edge_mae"]["interval_90"][1] < 0 and c[v]["edge_within"]["point"] >= 0) for v in variants if v != "pooled"}
    best = min((v for v, y in ok.items() if y), key=lambda v: c[v]["mae"], default=None)
    return {"rule": "consistent folds: the mean absolute miss's paired edge over pooled has a 90% interval below zero, and the rank correlation is not lower",
            "meets": ok, "proposed": best}


def share_factor(tpp: dict[int, float], t: int) -> float:
    """f(t) for the joint variant: the teams' targets per pass play in t-1 over their mean across pit.TRAIN_FIRST to
    t-1 (each season once). `tpp`: season -> the teams' mean targets per pass play; seasons from t on are never read."""
    from cfb.proj import pit
    past = [tpp[s] for s in range(pit.TRAIN_FIRST, t)]
    return tpp[t - 1] / float(np.mean(past))


def joint(recv: pd.DataFrame, described: dict) -> dict:
    """Third run: the joint variant's yards (the share on the last season's recording x pass plays x the last1 rate),
    measured as the other variants are, with the share's and the yards' ratios by fold and position."""
    tpp = {int(s): v["team_targets_per_pass_play"] for s, v in described.items()}
    f = {int(t): share_factor(tpp, int(t)) for t in sorted(recv["season"].unique())}
    d = recv.assign(share_joint=lambda x: x["fit_share"] * x["season"].map(f))
    out = _share_variant(d, "joint", R.SEED + 1)
    return {"factor": {str(t): round(v, 4) for t, v in f.items()}, **out}


def share_level(lab: pd.DataFrame, t: int, segment: str) -> float:
    """c(t, position) for the level variant: the fit's label mean among the position's entrants in t-1 over its mean on
    the rows the fit trains on for fold t (FIT_FIRST to t-1, by rows). `lab`: season, segment, y (the fit problem's
    rows); seasons from t on are never read."""
    from cfb.research import matrix_problems as MP
    x = lab[(lab["segment"].astype(str) == segment) & (lab["season"] < t)]
    train = x[x["season"] >= MP.FIT_FIRST]
    last = x[x["season"] == t - 1]
    assert len(last) and len(train), (t, segment)
    return float(last["y"].mean() / train["y"].mean())


def level(recv: pd.DataFrame, lab: pd.DataFrame) -> dict:
    """Fourth run: the level variant's yards (the share on the last season's entrants x pass plays x the last1 rate)."""
    c = {(int(t), str(g)): share_level(lab, int(t), str(g)) for t, g in recv[["season", "position"]].drop_duplicates().itertuples(index=False)}
    d = recv.assign(share_level=[c[(int(t), str(g))] * s for t, g, s in zip(recv["season"], recv["position"], recv["fit_share"], strict=True)])
    out = _share_variant(d, "level", R.SEED + 2)
    return {"factor": {f"{t} {g}": round(v, 4) for (t, g), v in sorted(c.items())}, **out}


def share_check(fs: pd.DataFrame, recv: pd.DataFrame, lab: pd.DataFrame) -> dict:
    """Fourth run, descriptive: where the fit's share is high. Counts and ratios of sums only."""
    def part(x: pd.DataFrame) -> dict:
        x = x[x["share_actual"].notna()]
        zero = x["share_actual"] <= 0
        return {"rows": int(len(x)), "fit_over_actual": round(float(x["fit_share"].sum() / x["share_actual"].sum()), 3),
                "mean_fit": round(float(x["fit_share"].mean()), 4), "mean_actual": round(float(x["share_actual"].mean()), 4),
                "actual_zero": round(float(zero.mean()), 3),
                # The excess (fit minus actual, summed) carried by the rows whose actual share was zero.
                "excess_from_zero": round(float(x.loc[zero, "fit_share"].sum() / max(float((x["fit_share"] - x["share_actual"]).sum()), 1e-12)), 3),
                "fit_over_actual_when_he_had_work": round(float(x.loc[~zero, "fit_share"].sum() / x.loc[~zero, "share_actual"].sum()), 3) if (~zero).any() else None}
    out = {"all_pairs": {}, "matched": {}, "label_mean": {}}
    f = fs[fs["segment"].astype(str).isin(REC)]
    for (t, g), x in f.groupby(["season", "segment"]):
        out["all_pairs"].setdefault(str(int(t)), {})[str(g)] = part(x)
    for (t, g), x in recv.groupby(["season", "position"]):
        out["matched"].setdefault(str(int(t)), {})[str(g)] = part(x)
    lr = lab[lab["segment"].astype(str).isin(REC)]
    for (t, g), x in lr.groupby(["season", "segment"]):
        out["label_mean"].setdefault(str(int(t)), {})[str(g)] = {"rows": int(len(x)), "mean": round(float(x["y"].mean()), 4),
                                                                 "zero": round(float((x["y"] <= 0).mean()), 3)}
    return out


def calibration_rows(lab: pd.DataFrame, preds: list, chosen: list[int], t: int) -> pd.DataFrame:
    """The calibration rows for fold t: the receiver pairs of seasons FIRST_PREDICTED to t-1 with the mean walk-forward
    prediction of the trials chosen for t, clipped to 0..1. `lab`: the fit problem's rows; `preds`: by trial number."""
    x = lab[(lab["season"] >= FIRST_PREDICTED) & (lab["season"] < t) & lab["segment"].astype(str).isin(REC)]
    m = pd.concat([preds[n].reindex(x.index) for n in chosen], axis=1).mean(axis=1)
    assert m.notna().all(), f"a calibration row for {t} has no prediction"
    return x.assign(fit_share=np.clip(m.to_numpy(float), 0.0, 1.0), position=x["segment"].astype(str))


def _play_x(d: pd.DataFrame, fill: dict | None = None) -> tuple[np.ndarray, dict]:
    """The play model's inputs (fixed before the run), with a missing value given the calibration rows' median."""
    s1 = d["share_l1"].astype(float).fillna(0.0)
    x = pd.DataFrame({"fit": np.log(d["fit_share"].astype(float) + 0.005), "played": (s1 > 0).astype(float),
                      "share_l1": np.log(s1 + 0.005), "class_change": d["dst_class_change"].astype(float),
                      "elig_left": d["who_elig_left"].astype(float), "room": d["dst_room_trn_norm_share"].astype(float),
                      "te": (d["position"].astype(str) == "TE").astype(float)}, index=d.index)
    fill = fill or {c: float(x[c].median()) if x[c].notna().any() else 0.0 for c in x.columns}
    return x.fillna(fill).to_numpy(float), fill


def play_model(cal: pd.DataFrame) -> dict:
    """P(plays) and a(position) from the calibration rows; c(position) for the control."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x, fill = _play_x(cal)
    y = (cal["y"].astype(float) > 0).to_numpy()
    sc = StandardScaler().fit(x)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(x), y)
    on = cal[cal["y"] > 0]
    a = {g: float(v["y"].sum() / v["fit_share"].sum()) for g, v in on.groupby("position")}
    c = {g: float(v["y"].sum() / v["fit_share"].sum()) for g, v in cal.groupby("position")}
    return {"lr": lr, "scaler": sc, "fill": fill, "a": a, "c": c, "rows": int(len(cal)), "played": round(float(y.mean()), 3),
            "coef": dict(zip(("fit", "played", "share_l1", "class_change", "elig_left", "room", "te"), np.round(lr.coef_[0], 4).tolist(), strict=True))}


def play_prob(m: dict, d: pd.DataFrame) -> np.ndarray:
    x, _ = _play_x(d, m["fill"])
    return m["lr"].predict_proba(m["scaler"].transform(x))[:, 1]


def play(recv: pd.DataFrame, lab: pd.DataFrame) -> dict:
    """Fifth run: the `play` and `calib` variants of the share, with the record's rate."""
    preds, chosen = _search["preds"], _search["chosen"]
    feats = lab.assign(player=lab["entity"].astype(str), position=lab["segment"].astype(str))[["season", "player", "position", *PLAY_INPUTS]]
    d = recv.merge(feats, on=["season", "player", "position"], how="left", validate="one_to_one", suffixes=("", "_fit"))
    assert len(d) == len(recv)
    for c in PLAY_INPUTS:                # a column the receivers' rows already carry (share_l1) must be the fit problem's
        if f"{c}_fit" in d.columns:
            assert np.allclose(d[c].astype(float), d[f"{c}_fit"].astype(float), equal_nan=True), f"{c} differs from the fit problem's"
            d = d.drop(columns=f"{c}_fit")
    d["p_play"], d["share_play"], d["share_calib"] = np.nan, np.nan, np.nan
    models, calibration = {}, {}
    for t in sorted(int(s) for s in d["season"].unique()):
        cal = calibration_rows(lab, preds, chosen[t], t)
        # The captured trials are the search's: their mean on the fold's own rows is the fit share the rows carry.
        own = lab[(lab["season"] == t) & lab["segment"].astype(str).isin(REC)]
        mine = pd.concat([preds[n].reindex(own.index) for n in chosen[t]], axis=1).mean(axis=1).clip(0.0, 1.0)
        key = dict(zip(zip(own["entity"].astype(str), own["segment"].astype(str), strict=True), mine.to_numpy(float), strict=True))
        k_ = (d["season"] == t).to_numpy()
        got = np.array([key[(i, g)] for i, g in zip(d.loc[k_, "player"], d.loc[k_, "position"], strict=True)])
        assert np.allclose(got, d.loc[k_, "fit_share"].to_numpy(float), atol=1e-12), f"fold {t}: the captured trials are not the search's"
        m = models[t] = play_model(cal)
        k = (d["season"] == t).to_numpy()
        x = d.loc[k]
        p_ = play_prob(m, x)
        d.loc[k, "p_play"] = p_
        d.loc[k, "share_play"] = p_ * x["position"].map(m["a"]).to_numpy(float) * x["fit_share"].to_numpy(float)
        d.loc[k, "share_calib"] = x["position"].map(m["c"]).to_numpy(float) * x["fit_share"].to_numpy(float)
        for g, z in d.loc[k].groupby("position"):
            z = z[z["share_actual"].notna()]
            act = (z["share_actual"] > 0).to_numpy(float)
            calibration.setdefault(str(t), {})[str(g)] = {
                "rows": int(len(z)), "predicted": round(float(z["p_play"].mean()), 3), "actual": round(float(act.mean()), 3),
                "brier": round(float(np.mean((z["p_play"].to_numpy(float) - act) ** 2)), 4),
                "brier_base_rate": round(float(np.mean((m["played"] - act) ** 2)), 4)}
    for name in ("play", "calib"):
        d[f"rebuilt_{name}"] = d[f"share_{name}"] * d["dropbacks"] * d["ypt_pooled"]
    assert d[["rebuilt_play", "rebuilt_calib"]].notna().all().all(), "a receiver has no share under play or calib"
    a = assembled(d, ("pooled", "play", "calib"), seed=R.SEED + 3)
    rng = np.random.default_rng(R.SEED + 3)
    versus = {k: _paired(d[d["season"].isin(s)].reset_index(drop=True), "rebuilt_play", "rebuilt_calib", rng)
              for k, s in (("consistent", CONSISTENT), ("break", BREAK))}
    shares = {str(int(t)): {str(g): {v: round(float(x[f"share_{v}"].sum() / x["share_actual"].sum()), 3) for v in ("play", "calib")}
                            for g, x in z[z["share_actual"].notna()].groupby("position")} for t, z in d.groupby("season")}
    return {"models": {str(t): {"calibration_rows": m["rows"], "played": m["played"], "a": {g: round(v, 4) for g, v in m["a"].items()},
                                "c": {g: round(v, 4) for g, v in m["c"].items()}, "coef": m["coef"], "chosen": chosen[t]}
                       for t, m in models.items()},
            "calibration": calibration, "assembled": a, "verdict": verdict(a, ("pooled", "play", "calib")),
            "play_against_calib": versus, "share_over_actual": shares}


def _share_variant(d: pd.DataFrame, name: str, seed: int) -> dict:
    """A variant that changes the share (column share_<name>) and takes the last1 rate, measured as the others are."""
    d = d.copy()
    d[f"rebuilt_{name}"] = d[f"share_{name}"] * d["dropbacks"] * d["ypt_last1"]
    a = assembled(d, ("pooled", name), seed=seed)
    rng = np.random.default_rng(seed)

    def ratio(x: pd.DataFrame, num: str, den: str) -> dict:
        ids = x["player"].to_numpy()
        uniq = np.unique(ids)
        by = {u: np.flatnonzero(ids == u) for u in uniq}
        bs = []
        for _ in range(R.N_BOOT):
            b = x.iloc[np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])]
            bs.append(float(b[num].sum() / b[den].sum()))
        return {"rows": int(len(x)), "ratio": round(float(x[num].sum() / x[den].sum()), 3),
                "interval_90": [round(float(np.quantile(bs, 0.05)), 3), round(float(np.quantile(bs, 0.95)), 3)]}

    terms_ = {}
    for (t, g), x in d.groupby(["season", "position"]):
        x = x.reset_index(drop=True)
        terms_.setdefault(str(int(t)), {})[str(g)] = {
            "share": ratio(x[x["share_actual"].notna()].reset_index(drop=True), f"share_{name}", "share_actual"),
            "yards": ratio(x, f"rebuilt_{name}", "y")}
    return {"assembled": a, "verdict": verdict(a, ("pooled", name)), "terms": terms_}


# ---- the run -------------------------------------------------------------------------------------------------------------
_models: dict = {}
_loader: list = []                   # the published folds' loader, whose seasons are already built
_labels: list = []                   # the fit problem's rows (season, segment, label), kept by `_fit_with_labels`
_search: dict = {"preds": [], "chosen": {}}   # the search's walk-forward predictions by trial, and its choice by fold
PLAY_INPUTS = ("share_l1", "dst_class_change", "who_elig_left", "dst_room_trn_norm_share")
FIRST_PREDICTED = 2022               # the first season the fit search predicts (matrix_problems.FIT_FIRST + 1)


def _search_kept(S):
    """search.walk_forward and search.select, keeping each trial's predictions and each fold's chosen trials (memory)."""
    wf, sel, run = S.walk_forward, S.select, S.run

    def walk_forward(p, trial, rows=None):
        out = wf(p, trial, rows)
        _search["preds"].append(out)
        return out

    def select(p, by_season, t, *a, **k):
        out = sel(p, by_season, t, *a, **k)
        _search["chosen"][int(t)] = list(out)
        return out

    def run_(p, *a, **k):
        _search["preds"].clear()
        _search["chosen"].clear()
        return run(p, *a, **k)
    S.walk_forward, S.select, S.run = walk_forward, select, run_


def _fit_with_labels(original):
    """matrix_problems.fit, keeping its rows' season, position group and label for the level variant (in memory)."""
    def wrapped(d):
        p = original(d)
        assert int(p.rows["season"].max()) <= LAST_SEASON, "the fit problem reads a season after 2025"
        missing = [c for c in PLAY_INPUTS if c not in p.rows.columns]
        assert not missing, f"the fit problem has no {missing}"
        _labels[:] = [p.rows[["season", "segment", "y", "entity", *PLAY_INPUTS]].copy()]
        return p
    return wrapped


def _terms_with_variants(original):
    """rebuilt.receiver_terms, with each variant's rate beside the record's (`ypt_<variant>`)."""
    def wrapped(L, t, cte, log=print):
        assert t <= LAST_SEASON, f"fold {t} is after {LAST_SEASON}"
        _loader[:] = [L]
        rec, info = original(L, t, cte, log=log)
        c = cte[cte["pos"].isin(REC) & (cte["group"] == "REC")].drop_duplicates("entity_id")[["entity_id", "player_id", "pos", "level_t"]].reset_index(drop=True)
        _models[t] = {v: model(L, t, v) for v in VARIANTS}
        for v in VARIANTS:
            c[f"ypt_{v}"] = predict(_models[t][v], c[["player_id", "pos", "level_t"]], v)
        info["variants"] = {v: {"k": _models[t][v]["k"], "centre": {g: round(x, 3) for g, x in _models[t][v]["centre"].items()}} for v in VARIANTS}
        log(f"receivers, fold {t}, variants: {json.dumps(info['variants'])}")
        return rec.merge(c[["entity_id", *[f"ypt_{v}" for v in VARIANTS]]], on="entity_id", how="left"), info
    return wrapped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    a = ap.parse_args()
    from cfb.research import matrix_problems as MP
    MP.fit = _fit_with_labels(MP.fit)
    from cfb.research import search as S
    _search_kept(S)
    fs = R.fit_shares(a.trials)
    seasons = sorted(int(s) for s in fs["season"].unique())
    assert max(seasons) <= LAST_SEASON, seasons
    print(f"fit search: {len(fs):,} test pairs of {seasons}", flush=True)
    gc.collect()
    R.receiver_terms = _terms_with_variants(R.receiver_terms)
    pub_all, info = R.published(seasons)
    asm = R.assemble(pub_all, fs)
    whole = asm["whole"]
    recv = whole[whole["position"].isin(REC)].reset_index(drop=True)
    for v in VARIANTS:
        recv[f"rebuilt_{v}"] = recv["fit_share"] * recv["dropbacks"] * recv[f"ypt_{v}"]
    # The record's rate, recomputed here, must be the record's.
    assert np.allclose(recv["ypt_pooled"], recv["ypt"], rtol=1e-9, atol=1e-9, equal_nan=True), "the pooled variant is not the record's rate"
    assert np.allclose(recv["rebuilt_pooled"], recv["rebuilt_ypt"], rtol=1e-9, atol=1e-6), "the pooled variant's yards are not the record's"
    assert recv[[f"rebuilt_{v}" for v in VARIANTS]].notna().all().all(), "a receiver has no rate under a variant"
    L = _loader[0]
    a_ = assembled(recv)
    res = {"what": "development: a receiver's yards per target under four ways of handling the source's change in recording targets, on seasons 2023 to 2025",
           "exploratory": True, "trials": a.trials, "seed": 1, "folds": seasons, "consistent": list(CONSISTENT), "break": list(BREAK),
           "seasons_recorded": describe(L),
           "terms_by_fold": {str(t): info[str(t)]["variants"] for t in seasons},
           "component": component(L, _models),
           "assembled": a_,
           "verdict": verdict(a_),
           "terms": terms(L, recv),
           "joint": None,
           "share_check": None,
           "level": None,
           "play": None,
           "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}
    res["joint"] = joint(recv, res["seasons_recorded"])
    res["share_check"] = share_check(fs, recv, _labels[0])
    res["level"] = level(recv, _labels[0])
    res["play"] = play(recv, _labels[0])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res["seasons_recorded"]), flush=True)
    print(json.dumps({k: {v: a_[k][v] for v in VARIANTS} for k in ("consistent", "break")}), flush=True)
    print(json.dumps(res["verdict"]), flush=True)
    print(json.dumps({"factor": res["joint"]["factor"], "verdict": res["joint"]["verdict"],
                      **{k: res["joint"]["assembled"][k]["joint"] for k in ("consistent", "break")}}), flush=True)
    print(json.dumps({"verdict": res["play"]["verdict"], "calibration": res["play"]["calibration"],
                      **{k: {v: res["play"]["assembled"][k][v] for v in ("play", "calib")} for k in ("consistent", "break")}}), flush=True)
    print(json.dumps({"factor": res["level"]["factor"], "verdict": res["level"]["verdict"],
                      **{k: res["level"]["assembled"][k]["level"] for k in ("consistent", "break")}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
