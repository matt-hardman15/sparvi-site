"""CFBM-0: the error and power analysis of the three champions, from the scored rows phase0_rows.py kept.

    python -m cfb.research.phase0_analysis

Writes aggregates only to cfb/research/output/phase0.json (no player, no row). EXPLORATORY: folds 2021-2025 have all been
seen; nothing here is a test, and the 2026 vault is not read. Intervals are 90%, from resampling players.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from backtest import metrics
from sparvi import io, registry
from sparvi.config import ROOT

ROWS = ROOT / "data" / "raw" / "cfb" / "research"
OUT = ROOT / "cfb" / "research" / "output" / "phase0.json"
BOOT, SEED = 1000, 7
Z_ALPHA, Z_POWER = 1.6449, 0.8416          # one-sided 5% (a 90% interval above zero), 80% power
TRIALS = (10, 100, 1000, 10000)


def _r(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def _auc(y, s) -> float | None:
    y = np.asarray(y, float)
    return round(float(roc_auc_score(y, np.asarray(s, float))), 4) if 0 < y.sum() < len(y) else None


def _boot(df: pd.DataFrame, stat, block: str, n: int = BOOT, seed: int = SEED) -> dict:
    """A statistic with its bootstrap standard error and 90% interval, resampling `block` (players)."""
    codes, _ = pd.factorize(df[block])
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(codes))]
    groups = [order[starts[i]:starts[i + 1]] for i in range(len(starts) - 1)]
    rng = np.random.default_rng(seed)
    draws = np.array([stat(df.iloc[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])])
                      for _ in range(n)], float)
    draws = draws[~np.isnan(draws)]
    return {"est": round(float(stat(df)), 4), "se": round(float(draws.std(ddof=1)), 4),
            "ci90": [round(float(np.percentile(draws, 5)), 4), round(float(np.percentile(draws, 95)), 4)],
            "n": int(len(df)), "blocks": len(groups)}


def detectable(se: float, scale: float = 1.0) -> dict:
    """What a strict gate (90% interval of the edge above zero) can see at this standard error. `scale` rescales the
    standard error to another sample (sqrt of the ratio of players)."""
    se = se * scale
    out = {"se": round(se, 4), "ci90_half_width": round(Z_ALPHA * se, 4), "edge_for_80pct_power": round((Z_ALPHA + Z_POWER) * se, 4),
           "edge_for_50pct_power": round(Z_ALPHA * se, 4)}
    # The largest of K edges that are pure noise (true edge zero), on this sample: se * E[max of K standard normals].
    out["best_of_k_null_edges"] = {str(k): round(se * _expected_max(k), 4) for k in TRIALS}
    return out


def _expected_max(k: int) -> float:
    rng = np.random.default_rng(SEED)
    return float(rng.standard_normal((4000, k)).max(axis=1).mean())


def _cells(df: pd.DataFrame, by: list[str], stats) -> list[dict]:
    rows = []
    for key, g in df.groupby(by, observed=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**{b: (None if pd.isna(k) else (k.item() if hasattr(k, "item") else k)) for b, k in zip(by, key, strict=True)},
                     **stats(g)})
    return rows


# ---- projection -------------------------------------------------------------------------------------------------------
def _proj_stats(total_sse: float, total_n: int):
    def f(g: pd.DataFrame) -> dict:
        err = g["y"] - g["point"]
        sse = float((err ** 2).sum())
        return {"n": int(len(g)), "row_share": round(len(g) / total_n, 4), "zero_actual": round(float((g["y"] == 0).mean()), 4),
                "r": _r(g["point"], g["y"]), "r_carry": _r(g["carry"], g["y"]), "r_share_only": _r(g["share_only"], g["y"]),
                "mean_projected": round(float(g["point"].mean()), 1), "mean_actual": round(float(g["y"].mean()), 1),
                "bias": round(float(err.mean()), 1), "mae": round(float(err.abs().mean()), 1),
                "mae_carry": round(float((g["y"] - g["carry"]).abs().mean()), 1),
                "sse_share": round(sse / total_sse, 4), "error_concentration": round((sse / total_sse) / (len(g) / total_n), 2),
                "coverage80": round(float(((g["y"] >= g["lo80"]) & (g["y"] <= g["hi80"])).mean()), 4)}
    return f


def projection() -> dict:
    d = pd.read_parquet(ROWS / "projection_rows.parquet")
    res: dict = {"rows": int(len(d)), "players": int(d["player"].nunique()), "folds": sorted(int(x) for x in d["fold"].unique())}
    d["level_change"] = np.select([d["status"] != "transfer", d["dlvl"] > 0, d["dlvl"] < 0], ["not a transfer", "up", "down"], "same level")
    d["experience"] = np.select([d["exp"] == 0, d["exp"] == 1, d["exp"] == 2, d["exp"] == 3], ["0 (freshman)", "1", "2", "3"], "4+")
    d["role"] = pd.cut(d["last_share"].fillna(0), [-1, 0, 0.05, 0.2, 0.5, 2], labels=["none", "under 5%", "5-20%", "20-50%", "50%+"]).astype(str)
    d["head_coach"] = d["new_hc"].map({1.0: "new", 0.0: "kept"})
    d["coordinator"] = d["oc_kept"].map({True: "kept", False: "new"})
    gp = d["games_prev"] / d["team_games_prev"]
    d["last_season"] = np.select([d["status"] == "freshman", d["games_prev"].isna(), gp <= 0.5], ["freshman", "no credited play", "half the games or fewer"],
                                 "more than half the games")
    gc = d["games_cur"] / d["team_games_cur"]
    d["this_season"] = np.select([d["games_cur"].isna(), gc <= 0.5], ["no credited play", "half the games or fewer"], "more than half the games")
    res["by_position"], res["segments"], res["who_plays"], res["by_fold"] = {}, {}, {}, {}
    splits = {"status": ["status"], "level change (transfers)": ["level_change"], "experience": ["experience"],
              "last season's role (share of the team's)": ["role"], "head coach": ["head_coach"], "offensive coordinator": ["coordinator"],
              "games last season": ["last_season"], "games this season (outcome side)": ["this_season"],
              "status x role": ["status", "role"]}
    for pos, g in d.groupby("position"):
        sse = float(((g["y"] - g["point"]) ** 2).sum())
        st = _proj_stats(sse, len(g))
        res["by_position"][pos] = st(g)
        res["by_fold"][pos] = _cells(g, ["fold"], st)
        res["segments"][pos] = {name: _cells(g, by, st) for name, by in splits.items()}
        played = g["y"] > 0
        starter = g["y"] >= g.loc[played, "y"].quantile(0.75)
        err2 = (g["y"] - g["point"]) ** 2
        res["who_plays"][pos] = {
            "recorded_any_yards": round(float(played.mean()), 4), "auc_any_yards": _auc(played, g["point"]),
            "auc_any_yards_carry": _auc(played, g["carry"]),
            "auc_top_quarter_of_producers": _auc(starter, g["point"]), "auc_top_quarter_carry": _auc(starter, g["carry"]),
            "r_among_producers": _r(g.loc[played, "point"], g.loc[played, "y"]),
            "r_among_producers_carry": _r(g.loc[played, "carry"], g.loc[played, "y"]),
            "sse_share_projected_but_no_yards": round(float(err2[~played].sum() / sse), 4),
            "sse_share_under_projected": round(float(err2[played & (g["y"] > g["point"])].sum() / sse), 4),
            "sse_share_over_projected_producers": round(float(err2[played & (g["y"] <= g["point"])].sum() / sse), 4)}
    # Who was never on a projected roster: the share of each season's yards the projection could not have named.
    prod = pd.read_parquet(ROWS / "projection_produced.parquet")
    got = d.assign(group=d["position"].map({"QB": "QB", "RB": "RB", "WR": "REC", "TE": "REC"})).groupby(["fold", "group"])["y"].sum()
    # RB receiving is projected but not a registered segment, so REC here is WR + TE against every FBS receiving yard.
    res["outside_the_projection"] = [{"fold": int(r.fold), "group": r.group, "fbs_yards": round(float(r.yards)),
                                      "by_projected_rows": round(float(got.get((r.fold, r.group), 0.0))),
                                      "share_covered": round(float(got.get((r.fold, r.group), 0.0) / r.yards), 4)}
                                     for r in prod.itertuples()]
    # Returners who held a real role and then recorded nothing: who the stay model expected back (every position).
    est = d[(d["status"] == "returner") & (d["last_share"] >= 0.2)].copy()
    est["seasons"] = np.select([est["exp"] <= 2, est["exp"] == 3, est["exp"] == 4], ["1-2", "3", "4"], "5+")
    res["established_returners"] = [
        {"fold": int(f), "n": int(len(g)), "recorded_nothing": round(float((g["y"] == 0).mean()), 4),
         "by_seasons": {k: {"n": int(len(x)), "recorded_nothing": round(float((x["y"] == 0).mean()), 4)} for k, x in g.groupby("seasons")}}
        for f, g in est.groupby("fold")]
    tr = d[d["status"] == "transfer"]
    res["transfers"] = {pos: {"n": int(len(g)), "r": _r(g["point"], g["y"]), "r_carry": _r(g["carry"], g["y"]), "r_share_only": _r(g["share_only"], g["y"])}
                        for pos, g in tr.groupby("position")}
    res["power"] = _projection_power(d)
    return res


def _projection_power(d: pd.DataFrame) -> dict:
    out = {}
    last = d["fold"].max()
    for pos, g in d.groupby("position"):
        g = g.reset_index(drop=True)
        o = {}
        for b in ("carry", "share_only"):
            e = _boot(g, lambda s, b=b: metrics.pearson(s["point"], s["y"]) - metrics.pearson(s[b], s["y"]), "player")
            one = g[g["fold"] == last]
            o[b] = {"edge": e, "all_folds": detectable(e["se"]),
                    "one_season": detectable(e["se"], float(np.sqrt(e["blocks"] / one["player"].nunique()))),
                    "players_one_season": int(one["player"].nunique())}
        tr = g[g["status"] == "transfer"]
        if len(tr) > 50:
            e = _boot(tr.reset_index(drop=True), lambda s: metrics.pearson(s["point"], s["y"]) - metrics.pearson(s["carry"], s["y"]), "player")
            o["transfers_only_vs_carry"] = {"edge": e, "all_folds": detectable(e["se"])}
        out[pos] = o
    return out


def hindsight() -> dict:
    p = ROWS / "projection_hindsight.parquet"
    if not p.exists():
        return {"status": "not run"}
    d = pd.read_parquet(p)
    out = {"definition": {"as_is": "the registered run: every destination CFBD lists today",
                          "winter": "destinations withheld for entries filed from April 1 (the spring window)",
                          "none": "every destination withheld"}, "by_position": {}}
    for pos, g in d.groupby("position"):
        g = g.reset_index(drop=True)
        tr = g[g["status"] == "transfer"].reset_index(drop=True)
        o = {"n": int(len(g)), "transfers": int(len(tr)), "r_as_is": _r(g["point"], g["y"])}
        for v in ("winter", "none"):
            o[f"r_{v}"] = _r(g[v], g["y"])
            o[f"edge_as_is_minus_{v}"] = _boot(g, lambda s, v=v: metrics.pearson(s["point"], s["y"]) - metrics.pearson(s[v], s["y"]), "player", n=500)
            o[f"transfers_still_placed_{v}"] = round(float(tr[f"{v}_placed"].mean()), 4) if len(tr) else None
            o[f"transfers_r_{v}"] = _r(tr[v], tr["y"])
        o["transfers_r_as_is"] = _r(tr["point"], tr["y"])
        out["by_position"][pos] = o
    return out


# ---- system fit -------------------------------------------------------------------------------------------------------
CRED = {"fit": "fit_credit", "transfer_rating": "transfer_rating_credit", "raw_production": "raw_production_credit",
        "profile_only": "profile_only_credit", "random": "random_credit"}


def fit() -> dict:
    d = pd.read_parquet(ROWS / "fit_rows.parquet")
    d["success2"] = d["success2"].fillna(False).astype(bool)
    res: dict = {"folds": sorted(int(x) for x in d["fold"].unique())}
    res["funnel"] = [{"fold": int(f), "transfers_with_previous_id": int(len(g)), "to_fbs": int(g["fbs"].sum()),
                      "to_fbs_on_a_board": int((g["fbs"] & g["on_board"]).sum()),
                      "successes_fbs": int((g["fbs"] & g["success2"]).sum()),
                      "successes_fbs_on_a_board": int((g["fbs"] & g["success2"] & g["on_board"]).sum()),
                      "median_board_size": float(g.loc[g["on_board"], "board_size"].median())} for f, g in d.groupby("fold")]
    s = d[d["fbs"] & d["success2"] & d["on_board"]].copy()
    s["level_change"] = np.select([s["dlvl"] > 0, s["dlvl"] < 0], ["up", "down"], "same level") if "dlvl" in s else "n/a"
    s["prior"] = np.where(s["x_no_prior"] == 1, "no production last season", "produced last season")
    s["role_before"] = pd.cut(s["x_share"].fillna(0), [-1, 0.05, 0.2, 0.5, 2], labels=["under 5%", "5-20%", "20-50%", "50%+"]).astype(str)
    s["experience"] = np.select([s["x_exp"] <= 2, s["x_exp"] == 3], ["1-2 seasons", "3"], "4+")
    s["rank_pct"] = s["rank"] / s["board_size"]

    def st(g: pd.DataFrame) -> dict:
        return {"successes": int(len(g)), **{f"recall10_{k}": round(float(g[c].mean()), 4) for k, c in CRED.items()},
                "recall25_fit": round(float(g["credit25"].mean()), 4), "recall25_raw_production": round(float(g["raw_production_credit25"].mean()), 4),
                "median_rank_share": round(float(g["rank_pct"].median()), 3), "median_board": float(g["board_size"].median())}
    res["successes"] = {"all": st(s), **{name: _cells(s, [col], st) for name, col in
                                         (("position", "group"), ("destination level", "dest_tier"), ("origin level", "tier_from"),
                                          ("previous production", "prior"), ("role before the move", "role_before"),
                                          ("experience", "experience"), ("fold", "fold"))}}
    # Among the players each program actually signed off its board: can the score tell success from failure?
    g = d[d["fbs"] & d["on_board"]].copy()
    g["rating_score"] = g["stars"].fillna(0) + g["rating"].fillna(0) / 10

    def disc(x: pd.DataFrame) -> dict:
        y = x["success2"].astype(float)
        return {"signees": int(len(x)), "success_rate": round(float(y.mean()), 4), "auc_fit": _auc(y, x["p"]),
                "auc_raw_production": _auc(y, x["yards"]), "auc_profile_only": _auc(y, x["eff"].fillna(-1e9)),
                "auc_transfer_rating": _auc(y, x["rating_score"]), "auc_share_before": _auc(y, x["x_share"].fillna(0)),
                "brier": round(metrics.brier(x["p"], y), 4), "brier_base_rate": round(float(y.mean() * (1 - y.mean())), 4),
                "mean_predicted": round(float(x["p"].mean()), 4)}
    res["signees"] = {"all": disc(g), "position": _cells(g, ["group"], disc), "destination level": _cells(g, ["dest_tier"], disc),
                      "calibration": metrics.calibration(g["p"], g["success2"].astype(float), 10)}
    top = g[g["p"] >= g["p"].quantile(0.8)]
    fail = top[~top["success2"]]
    res["top_fifth_failures"] = {"signees": int(len(top)), "failed": int(len(fail)),
                                 "never_won_the_role": round(float((~fail["won_role2"].fillna(False).astype(bool)).mean()), 4),
                                 "never_played_there_in_year_1": round(float((~fail["played"].fillna(False).astype(bool)).mean()), 4),
                                 "won_the_role_but_below_the_bar": round(float(fail["won_role2"].fillna(False).astype(bool).mean()), 4)}
    y1 = g["played"].fillna(False).astype(bool)
    res["label_parts"] = {"played_in_year_1": round(float(y1.mean()), 4),
                          "won_the_role_within_two_years": round(float(g["won_role2"].fillna(False).mean()), 4),
                          "success_given_role": round(float(g.loc[g["won_role2"].fillna(False).astype(bool), "success2"].mean()), 4),
                          "auc_fit_for_winning_the_role": _auc(g["won_role2"].fillna(False).astype(float), g["p"]),
                          "auc_share_before_for_winning_the_role": _auc(g["won_role2"].fillna(False).astype(float), g["x_share"].fillna(0))}
    res["power"] = _fit_power(s, g, d)
    return res


def _fit_power(s: pd.DataFrame, g: pd.DataFrame, d: pd.DataFrame) -> dict:
    s, g = s.reset_index(drop=True), g.reset_index(drop=True)
    last = s["fold"].max()
    n_last = int(s.loc[s["fold"] == last, "player"].nunique())
    out: dict = {"successes": int(len(s)), "successes_last_window": n_last, "registered": {}, "alternatives": {}}
    for b in ("transfer_rating", "raw_production", "profile_only"):
        e = _boot(s, lambda x, b=b: float(x["fit_credit"].mean() - x[CRED[b]].mean()), "player")
        out["registered"][b] = {"edge": e, "all_windows": detectable(e["se"]),
                                "one_window": detectable(e["se"], float(np.sqrt(e["blocks"] / n_last)))}
    span = float(s["fit_credit"].mean() - s["random_credit"].mean())
    out["skill_over_random"] = round(span, 4)
    # Candidate primaries, each as the same comparison (the fit score against profile only), so their noise is comparable:
    # the whole known signal (the champion's distance from chance) in units of the edge's standard error.
    alts = {
        "recall at 10 (registered)": (s, lambda x: float(x["fit_credit"].mean() - x["profile_only_credit"].mean()),
                                      lambda x: float(x["fit_credit"].mean() - x["random_credit"].mean())),
        "recall at 25": (s, lambda x: float(x["credit25"].mean() - x["profile_only_credit25"].mean()),
                         lambda x: float(x["credit25"].mean() - np.minimum(1, 25 / x["board_size"]).mean())),
        "mean rank share of successes (lower is better; sign flipped)":
            (s, None, lambda x: float(0.5 - (x["rank"] / x["board_size"]).mean())),
        "AUC, success among signees": (g, lambda x: float(roc_auc_score(x["success2"], x["p"]) - roc_auc_score(x["success2"], x["eff"].fillna(-1e9))),
                                       lambda x: float(roc_auc_score(x["success2"], x["p"]) - 0.5)),
        "AUC, won the role among signees": (g, lambda x: float(roc_auc_score(x["won_role2"].fillna(False).astype(bool), x["p"])
                                                                - roc_auc_score(x["won_role2"].fillna(False).astype(bool), x["eff"].fillna(-1e9))),
                                            lambda x: float(roc_auc_score(x["won_role2"].fillna(False).astype(bool), x["p"]) - 0.5)),
        "rank correlation with year-1 share among signees":
            (g, lambda x: float(x["p"].corr(x["share"].fillna(0), method="spearman") - x["eff"].fillna(x["eff"].min()).corr(x["share"].fillna(0), method="spearman")),
             lambda x: float(x["p"].corr(x["share"].fillna(0), method="spearman"))),
    }
    def partial(x: pd.DataFrame, col: str = "p") -> float:
        r = x[[col, "yards", "share"]].fillna(0).rank()
        return metrics.partial_r(r[col], r["share"], r["yards"])
    pr = _boot(g, partial, "player", n=400)
    n_last_g = int(g.loc[g["fold"] == g["fold"].max(), "player"].nunique())
    out["proposed_gate"] = {
        "definition": "partial rank correlation of the score with his year-1 share of the destination's work, given raw production, among signees on a board",
        "champion": pr, "all_windows": detectable(pr["se"]), "signees_last_window": n_last_g,
        "one_window": detectable(pr["se"], float(np.sqrt(pr["blocks"] / n_last_g))),
        "share_before_given_production": _boot(g.assign(q=g["x_share"].fillna(0)), lambda x: partial(x, "q"), "player", n=400),
        "profile_only_given_production": _boot(g.assign(q=g["eff"].fillna(g["eff"].min())), lambda x: partial(x, "q"), "player", n=400)}
    # The same outcome as a plain comparison: each score's rank correlation with what the signee did in year one, and the
    # fit score's paired edge over each. Two outcomes: his share of the team's work, and value over replacement.
    gg = g.assign(s_fit=g["p"], s_raw_production=g["yards"].fillna(0), s_share_before=g["x_share"].fillna(0),
                  s_profile_only=g["eff"].fillna(g["eff"].min()), s_transfer_rating=g["stars"].fillna(0) + g["rating"].fillna(0) / 10,
                  o_share=g["share"].fillna(0), o_vor=g["vor"].fillna(0))
    scores = ["fit", "raw_production", "share_before", "profile_only", "transfer_rating"]
    out["year_one"] = {}
    for oc in ("share", "vor"):
        rk = gg[[f"s_{k}" for k in scores] + [f"o_{oc}", "player"]].copy()
        for c in rk.columns[:-1]:
            rk[c] = rk[c].rank()
        o = {"rank_correlation": {k: _r(rk[f"s_{k}"], rk[f"o_{oc}"]) for k in scores}, "fit_edge_over": {}}
        for k in scores[1:]:
            e = _boot(rk, lambda x, k=k, oc=oc: metrics.pearson(x["s_fit"], x[f"o_{oc}"]) - metrics.pearson(x[f"s_{k}"], x[f"o_{oc}"]), "player", n=400)
            o["fit_edge_over"][k] = {"edge": e, "all_windows": detectable(e["se"]),
                                     "one_window": detectable(e["se"], float(np.sqrt(e["blocks"] / n_last_g)))}
        out["year_one"][oc] = o
    for name, (df, edge, skill) in alts.items():
        sk = _boot(df, skill, "player", n=400)
        o = {"rows": int(len(df)), "skill_over_chance": sk, "skill_in_standard_errors": round(sk["est"] / sk["se"], 1) if sk["se"] else None}
        if edge is not None:
            e = _boot(df, edge, "player", n=400)
            o["edge_vs_profile_only"] = e
            o["detectable"] = detectable(e["se"])
            o["detectable_as_share_of_skill"] = round((Z_ALPHA + Z_POWER) * e["se"] / abs(sk["est"]), 2) if sk["est"] else None
        out["alternatives"][name] = o
    return out


# ---- profile ----------------------------------------------------------------------------------------------------------
def profile() -> dict:
    d = pd.read_parquet(ROWS / "profile_rows.parquet")
    m = d[d["mover"]].reset_index(drop=True)
    res: dict = {"rows": int(len(d)), "mover_rows": int(len(m)), "mover_players": int(m["player"].nunique()),
                 "folds": sorted(int(x) for x in d["fold"].unique())}

    def st(g: pd.DataFrame) -> dict:
        return {"n": int(len(g)), "players": int(g["player"].nunique()), "r_adjusted": _r(g["point"], g["y"]), "r_raw": _r(g["last_season"], g["y"]),
                "edge": None if _r(g["point"], g["y"]) is None else round(_r(g["point"], g["y"]) - _r(g["last_season"], g["y"]), 4)}
    m["move"] = m["tier_prev"] + " to " + m["tier_cur"]
    m["level_change"] = np.select([m["tier_prev"] == m["tier_cur"]], ["same level"], "changed level")
    m["sample"] = pd.qcut(m["n_prev"], 4, labels=["smallest quarter", "second", "third", "largest quarter"]).astype(str)
    kinds = {"epa": "EPA", "success": "success rate", "share": "share"}
    m["family"] = m["feature"].map(lambda f: next((v for k, v in kinds.items() if k in f), "other rate"))
    res["movers"] = {"all": st(m), **{name: _cells(m, [col], st) for name, col in
                                      (("position", "group"), ("move", "move"), ("level change", "level_change"), ("sample last season", "sample"),
                                       ("feature", "feature"), ("fold", "fold"))}}
    res["stayers"] = {"all": st(d[~d["mover"]]), "position": _cells(d[~d["mover"]], ["group"], st)}
    e = _boot(m, lambda s: metrics.pearson(s["point"], s["y"]) - metrics.pearson(s["last_season"], s["y"]), "player")
    last = m["fold"].max()
    n_last = int(m.loc[m["fold"] == last, "player"].nunique())
    res["power"] = {"edge": e, "all_folds": detectable(e["se"]), "movers_last_fold": n_last,
                    "one_season": detectable(e["se"], float(np.sqrt(e["blocks"] / n_last)))}
    return res


def reproduction() -> dict:
    """The laptop's rows against the registered reports (CI): a result that doesn't reproduce stops the work."""
    out = {}
    for name, f in (("cfb_player_projection", "projection_rows"), ("cfb_system_fit", "fit_rows"), ("cfb_player_profile", "profile_rows")):
        m = registry.get(name)
        rep = json.loads((m.dir / "backtest" / f"{m.card['backtest'].get('candidate', None) or _latest(m)}.json").read_text(encoding="utf-8"))
        d = pd.read_parquet(ROWS / f"{f}.parquet")
        if name == "cfb_player_projection":
            mine = {"n": int(len(d)), "point": metrics.pearson(d["point"], d["y"])}
        elif name == "cfb_system_fit":
            s = d[d["fbs"] & d["success2"].fillna(False).astype(bool) & d["on_board"]]
            mine = {"n": int(len(s)), "point": float(s["fit_credit"].mean())}
        else:
            s = d[d["mover"]]
            mine = {"n": int(len(s)), "point": metrics.pearson(s["point"], s["y"])}
        out[name] = {"report_version": rep["version"], "report_ran_at": rep["ran_at"], "report_n": rep["evaluation"]["n"],
                     "report_point": round(rep["evaluation"]["point"], 4), "laptop_n": mine["n"], "laptop_point": round(mine["point"], 4),
                     "difference": round(mine["point"] - rep["evaluation"]["point"], 4)}
    return out


def _latest(m) -> str:
    """The newest backtest report on file for the model (a patch version with identical outputs has none of its own)."""
    def key(p):
        return tuple(int(x) for x in p.stem.split("."))
    return max((m.dir / "backtest").glob("*.json"), key=key).stem


def main() -> dict:
    res = {"status": "EXPLORATORY (CFBM-0): folds 2021-2025 have all been seen; the 2026 vault is not read. Laptop rows, checked "
                     "against the registered reports under `reproduction`.",
           "intervals": "90%, resampling players", "reproduction": reproduction(),
           "projection": projection(), "hindsight": hindsight(), "fit": fit(), "profile": profile()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    io.write_json(OUT, res, indent=1)
    return res


def only(part: str) -> dict:
    """Recompute one part of the result file (the bootstraps take a while) and leave the rest as written."""
    res = json.loads(OUT.read_text(encoding="utf-8"))
    res[part] = {"projection": projection, "hindsight": hindsight, "fit": fit, "profile": profile, "reproduction": reproduction}[part]()
    io.write_json(OUT, res, indent=1)
    return res


if __name__ == "__main__":
    import sys
    r = only(sys.argv[1]) if len(sys.argv) > 1 else main()
    print(json.dumps(r["reproduction"], indent=1))
