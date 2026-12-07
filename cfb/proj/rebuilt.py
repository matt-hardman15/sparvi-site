"""CFBM-PUBLISH (2), development: projected yards rebuilt from the fit model's share, against the published projection.

    python -m cfb.proj.rebuilt --trials 40

The proposal (Matt, Dec 3): a transfer's projected yards at a program become the fit model's projected share of that
program's work, times the program's projected volume, times the player's projected efficiency, in place of the
published projection's own share. This measures that on seasons already seen, before anything is built for the board:

  rows      transfers of the fit search's test seasons (never the vault season) whose destination was on record by the
            research decision date and who are on that program's projected roster in the published projection's own
            registered fold (as of May 1), in the position's own category (QB passing, RB rushing, WR and TE receiving)
  share     the fit search's prediction for the pair, made without that season (cfb/research/search.py, the procedure
            of record: same space, seed and trials as the served ranges)
  volume    the published projection's team terms for that fold: dropbacks and run plays (pit's ridge)
  rate      the published projection's rate for him: yards per dropback (QB), yards per carry (RB)
  rebuilt   QB: share x dropbacks x rate.  RB: share x run plays x rate (the fit's share is of all the team's run
            plays, so the running backs' fraction of them is not applied).  WR, TE: share x dropbacks x the team's
            receiving yards per dropback. That last one is mis-scaled (found Dec 6, kept as the first run recorded
            it): the fit's share for a receiver is his targets per team PASS PLAY (cfb/research/groups/own.py
            `by_game`: the denominator is the team's plays of the kind), and receiving yards per pass play already
            holds the team's targets per pass play, so that factor is in twice and the yards come out low
  outcome   his yards that season in the category, as the published projection's backtest counts them

Compared, within position: the rebuilt yards, the published projection, and his last season's yards, by rank
correlation with the outcome, with the rebuilt's edge over each (players resampled), mean absolute error, and bias.
A second variant keeps the published projection wherever the fit has no prediction, which is what a board would do.

Receivers, second run (Matt, Dec 6: the first run left wide receivers 52 yards low on average). Three more versions
for wide receivers and tight ends, in the fit's own unit (his targets per team pass play):

  rebuilt_ypt   share x the program's projected pass plays x his own projected yards per target
  rebuilt_pos   share x the program's projected pass plays x his position's mean yards per target (nothing of his
                own: what the player's term adds is the gap between the two)
  rebuilt_team  share x the program's projected pass plays x the program's projected yards per target (its receiving
                yards per pass play over its targets per pass play): the first run's version with the scale put right

  targets per   the program's, from its last two seasons by a line fit on the seasons before the fold (as the
  pass play     published projection does receiving yards per pass play)
  yards per     his last two seasons' receiving yards per target (the earlier at half weight), pulled toward his
  target        position's mean by n / (n + K), plus a shift per level changed; the mean, the shift and K all from the
                seasons before the fold (K by squared error on those seasons' players, weighted by targets). The same
                form as the published projection's rates for quarterbacks and running backs (cfb/proj/efficiency.py)

A target here is a pass whose text names the receiver, which under-counts incompletions; it is the fit's definition.
The file also says how far the fit's share is from the actual share on average by position, and why a fit pair has no
row in the published projection.

EXPLORATORY: every season here has been seen, and the published projection was debugged on them. Row-level frames
stay in memory; the file written holds counts and statistics only.
"""
from __future__ import annotations

import argparse
import gc
import json
import os

import numpy as np
import pandas as pd

from sparvi.config import ROOT

OUT = ROOT / "cfb" / "proj" / "output" / "development_rebuilt.json"
# The range a rebuilt projection is shown with (2.0.0): the procedure's own misses on the development seasons' transfers.
RANGES = ROOT / "cfb" / "proj" / "output" / "development_rebuilt_ranges.json"
# The one-time test of the registered procedure on the 2026 season's transfers (cfb/research/vault.py `yards`).
TEST = ROOT / "cfb" / "research" / "output" / "vault_2026_yards_first.json"
RANGE_BINS = 5
RANGE_MIN_ROWS = 30                 # a band of the projection with fewer rows than this is not trusted on its own
CATEGORY = {"QB": "QB", "RB": "RB", "WR": "WR_rec", "TE": "TE_rec"}
N_BOOT, SEED = 1000, 7
REC = ("WR", "TE")
K_GRID = (10, 25, 50, 100, 150, 200, 300, 400, 600, 800)
YPT_MIN_N = 20                      # targets in the outcome season for a row to count when K is chosen


def targets(L, s: int) -> dict:
    """Season s: each wide receiver's and tight end's targets and receiving yards on them, and each team's targets per
    pass play (made with the season's other tables: cfb/proj/pit.py `_targets`)."""
    from cfb.proj import pit
    return pit.season(L, s)["tg"]


def _ypt(d: pd.DataFrame, tr: pd.DataFrame, k: float) -> np.ndarray:
    """Shrunk yards per target for rows d (pos, n1, y1, lvl1, n2, y2, level_t), with the means and the level shift from
    the player-seasons tr."""
    out = np.full(len(d), np.nan)
    for g in REC:
        q = tr[tr["pos"] == g]
        mean = q["yards"].sum() / q["n"].sum()
        a = q.set_index(["season", "player_id"])
        b = q.assign(season=q["season"] - 1).set_index(["season", "player_id"])
        j = a.join(b, rsuffix="_n", how="inner")
        j = j[(j["level"] != j["level_n"]) & (j["n"] >= 20) & (j["n_n"] >= 20)]
        step = float(np.average((j["rate_n"] - j["rate"]) / (j["level_n"] - j["level"]), weights=np.minimum(j["n"], j["n_n"]))) if len(j) > 10 else 0.0
        first = q.sort_values("season").drop_duplicates("player_id")
        first = first[first["season"] > q["season"].min()]
        new_mean = first["yards"].sum() / max(first["n"].sum(), 1)
        m = (d["pos"] == g).to_numpy()
        x = d[m]
        n = x["n1"] + 0.5 * x["n2"]
        rate = (x["y1"] + 0.5 * x["y2"]) / n.where(n > 0, np.nan)
        shift = step * (x["level_t"] - x["lvl1"]).fillna(0)
        out[m] = np.where(n > 0, mean + n / (n + k) * (rate - mean) + shift, new_mean)
    return out


def _with_history(rows: pd.DataFrame, p: pd.DataFrame, t_col: str = "season") -> pd.DataFrame:
    """rows (player_id, a season column) with his targets and yards one and two seasons earlier."""
    k = p.set_index(["season", "player_id"])[["n", "yards", "level"]]
    out = rows.copy()
    for lag in (1, 2):
        h = k.reindex(pd.MultiIndex.from_arrays([out[t_col] - lag, out["player_id"]]))
        out[f"n{lag}"], out[f"y{lag}"] = h["n"].fillna(0.0).to_numpy(), h["yards"].fillna(0.0).to_numpy()
        if lag == 1:
            out["lvl1"] = h["level"].to_numpy()
    return out


def receiver_model(L, t: int, last_train: int | None = None) -> dict:
    """What a receiver's yards per target for season t are made from, seasons before t only: every past player-season
    by targets (`p`), the teams' (`teams`), and K by position (`k`). K is chosen with the seasons before the fold as
    outcomes, each player's rate that season against his history's projection; `last_train` caps those outcome
    seasons, as it caps the published projection's own training (the board's projection learns from outcomes through
    2025). The mean and the level shift are read from every season before t, as the published projection's rates are."""
    from cfb.proj import pit
    past = list(range(pit.FIRST_INPUT, t))
    p = pd.concat([targets(L, s)["p"] for s in past], ignore_index=True)
    teams = pd.concat([targets(L, s)["team"] for s in past], ignore_index=True).set_index(["season", "team"])
    last = t - 1 if last_train is None else min(t - 1, last_train)
    tr = _with_history(p[(p["season"] >= pit.TRAIN_FIRST) & (p["season"] <= last) & (p["n"] >= YPT_MIN_N)].rename(columns={"level": "level_t"}), p)
    tr = tr[tr["n1"] + tr["n2"] > 0]
    ks = {}
    for g in REC:
        x = tr[tr["pos"] == g]
        err = {k: float(np.average((_ypt(x, p, k) - x["rate"].to_numpy()) ** 2, weights=x["n"])) for k in K_GRID}
        ks[g] = min(err, key=err.get)
    return {"t": t, "p": p, "teams": teams, "k": ks, "rows_for_k": {g: int((tr["pos"] == g).sum()) for g in REC}, "last": last,
            "position_mean": {g: float(p.loc[p["pos"] == g, "yards"].sum() / p.loc[p["pos"] == g, "n"].sum()) for g in REC}}


def yards_per_target(model: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """rows (player_id, pos, level_t: the level of the program he would play at) with `ypt`, his own projected yards
    per target for the model's season, and `ypt_pos`, his position's mean. Other positions' rows get neither."""
    c = _with_history(rows.assign(season=model["t"]), model["p"])
    c["ypt"] = np.nan
    for g in REC:
        m = (c["pos"] == g).to_numpy()
        if m.any():
            c.loc[m, "ypt"] = _ypt(c[m], model["p"], model["k"][g])
    c["ypt_pos"] = c["pos"].map(model["position_mean"])
    return c


def receiver_terms(L, t: int, cte: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
    """For fold t, from seasons before t only: each projected receiver's yards per target (his own and his position's
    mean) and each program's projected targets per pass play."""
    from cfb.proj import pit
    model = receiver_model(L, t)
    teams, ks = model["teams"], model["k"]
    c = cte[cte["pos"].isin(REC) & (cte["group"] == "REC")]
    c = yards_per_target(model, c[["team", "player_id", "pos", "level_t", "entity_id"]])
    # The program's targets per pass play: a line on its last two seasons, fit on the seasons before the fold.
    def rows(seasons, with_y):
        out = []
        for s in seasons:
            for tm in [x for (ss, x) in teams.index if ss == s - 1]:
                r = {"team": tm, "a": teams.loc[(s - 1, tm), "tpp"],
                     "b": teams.loc[(s - 2, tm), "tpp"] if (s - 2, tm) in teams.index else teams.loc[(s - 1, tm), "tpp"]}
                if with_y:
                    if (s, tm) not in teams.index:
                        continue
                    r["y"] = teams.loc[(s, tm), "tpp"]
                out.append(r)
        return pd.DataFrame(out)
    ftr, fte = rows(range(pit.TRAIN_FIRST, t), True), rows([t], False)
    beta = np.linalg.lstsq(np.c_[np.ones(len(ftr)), ftr[["a", "b"]].to_numpy(float)], ftr["y"].to_numpy(float), rcond=None)[0]
    tpp = pd.Series(np.c_[np.ones(len(fte)), fte[["a", "b"]].to_numpy(float)] @ beta, index=fte["team"])
    c["tpp"] = c["team"].map(tpp).to_numpy(float)
    info = {"k": ks, "position_mean": {g: round(float(c.loc[c["pos"] == g, "ypt_pos"].iloc[0]), 3) for g in REC if (c["pos"] == g).any()},
            "rows_for_k": model["rows_for_k"], "targets_per_pass_play_line": [round(float(b), 4) for b in beta]}
    log(f"receivers, fold {t}: {json.dumps(info)}")
    return c[["entity_id", "ypt", "ypt_pos", "tpp"]].drop_duplicates("entity_id"), info


def with_terms(L, df: pd.DataFrame, t: int, decision_date, log=print) -> tuple[pd.DataFrame, dict]:
    """The published projection's scored rows for fold t (just made on loader L) with the terms the rebuilt yards
    reuse: the program's projected pass and run plays, the player's projected rate, and the receivers' terms."""
    st = L.__dict__["_proj_state"][(t, pd.Timestamp(decision_date), None, None)]
    cte = st["cte"].assign(entity_id=[f"{t}|{tm}|{c}|{k}" for tm, c, k in zip(st["cte"]["team"], st["cte"]["category"], st["cte"]["key"], strict=True)])
    df = df.merge(cte[["entity_id", "team", "group", "pos", "category", "share", "rate", "last_share"]].drop_duplicates("entity_id"), on="entity_id", how="left")
    assert df["category"].notna().all(), "a scored row has no row in the projection's state"
    vol, ctx = st["vol"], st["ctx"]
    games = df["team"].map(vol["games"]).to_numpy(float)
    df["dropbacks"] = df["team"].map(vol["pass_pg"]).to_numpy(float) * games
    df["runs"] = df["team"].map(vol["run_pg"]).to_numpy(float) * games
    df["rec_ypd"] = df["team"].map(ctx["rec_ypd_hat"]).to_numpy(float)
    rec, info = receiver_terms(L, t, cte, log=log)
    df = df.merge(rec, on="entity_id", how="left").assign(season=t)
    # Whether he reached last season's backup minimum at his position (dropbacks, carries, targets): the players a
    # board shows yards for. Not an input to the yards.
    df["shown"] = at_backup_minimum(L, t, df["entity_id"].map(cte.drop_duplicates("entity_id").set_index("entity_id")["player_id"]), df["pos"])
    return df, info


def at_backup_minimum(L, t: int, player_id: pd.Series, pos: pd.Series) -> np.ndarray:
    """True where the player had his position's backup minimum in season t-1 (cfb/fit/labels.py BACKUP_MIN: dropbacks,
    carries, or targets as the fit counts them)."""
    from cfb.fit import labels as LB
    from cfb.proj import pit
    base = pit.season(L, t - 1)
    p = base["p"]
    n = {**{("QB", i): v for i, v in p[p["group"] == "QB"].set_index("player_id")["n"].items()},
         **{("RB", i): v for i, v in p[p["group"] == "RB"].set_index("player_id")["n"].items()},
         **{(g, i): v for g, i, v in zip(base["tg"]["p"]["pos"], base["tg"]["p"]["player_id"], base["tg"]["p"]["n"], strict=True)}}
    return np.array([n.get((g, i), 0) >= LB.BACKUP_MIN.get(g, np.inf) for g, i in zip(pos, player_id, strict=True)], dtype=bool)


def destinations(seasons) -> dict:
    """(season, player) -> the destination on record for his portal entry into that season (filed by the research
    decision date; the fit's prediction for him is a share at that program)."""
    from cfb.research import store
    from cfb.research.groups import destination as D
    ctx = store.Ctx()
    dest = {}
    for t in sorted(int(x) for x in seasons):
        e = D.entries(ctx, t)
        e = e[e["player_id"].notna() & e["destination"].notna()].drop_duplicates("player_id", keep="last")
        dest.update({(t, str(i)): tm for i, tm in zip(e["player_id"], e["destination"], strict=True)})
    return dest


REGISTERED = "rebuilt_ypt"          # the version of record: receivers on the player's own yards per target


def assemble(pub_all: pd.DataFrame, fs: pd.DataFrame) -> dict:
    """The comparison's rows. `pub_all`: the published projection's scored rows with their terms (`with_terms`). `fs`:
    one fit prediction per season and player (segment, destination, fit_share). A published transfer is matched when
    the fit predicted him at the program the projection has him at, in the same position; the rest are counted."""
    pub = pub_all[pub_all["category"] == pub_all["pos"].map(CATEGORY)].reset_index(drop=True)
    tr = pub[pub["status"] == "transfer"]
    fs = fs.assign(segment=fs["segment"].astype(str))
    assert not fs.duplicated(["season", "player", "segment"]).any(), "more than one fit prediction for a player and position"
    here = ["season", "player", "team"]
    d = tr.assign(position=tr["position"].astype(str)).merge(fs, left_on=[*here, "position"], right_on=["season", "player", "destination", "segment"], how="left")
    assert len(d) == len(tr)
    # The fit predicted him there, in another position: its share is of another kind of work, so he is not matched.
    there = tr[here].merge(fs.rename(columns={"destination": "team"})[here].drop_duplicates(), on=here, how="left", indicator=True)["_merge"].eq("both").to_numpy()
    other = there & d["fit_share"].isna().to_numpy()
    matched = d[d["fit_share"].notna()].reset_index(drop=True)
    matched["rebuilt"] = rebuild(matched)
    matched = matched[matched["rebuilt"].notna()].reset_index(drop=True)
    matched["ypt_team"] = matched["rec_ypd"] / matched["tpp"].clip(lower=0.3)
    for col, rate in (("rebuilt_ypt", "ypt"), ("rebuilt_pos", "ypt_pos"), ("rebuilt_team", "ypt_team")):
        matched[col] = rebuild_targets(matched, rate)
    ok = matched[["rebuilt_ypt", "rebuilt_pos", "rebuilt_team"]].notna().all(axis=1)
    return {"pub": pub, "transfers": tr, "joined": d, "matched": matched, "whole": matched[ok].reset_index(drop=True),
            "counts": {"published_transfers": int(len(tr)), "with_a_fit_prediction_there": int(len(matched) + 0),
                       "fit_prediction_in_another_position": int(other.sum()), "without_a_term": int((~ok).sum()),
                       "scored": int(ok.sum())}}


def published(seasons: list[int], log=print) -> tuple[pd.DataFrame, dict]:
    """The published projection's registered folds for `seasons`: every projected player's row with its outcome, and
    the team and player terms the rebuilt yards reuse. Also the receivers' terms for the second run, by fold."""
    from backtest import runner
    from backtest.asof import Loader
    from cfb.research.phase0_rows import _spec
    mod, _, folds = _spec("cfb_player_projection")
    L = Loader()
    out, info = [], {}
    for f in folds:
        t = f.test_season
        if t not in seasons:
            continue
        pred, audit = runner.fold_predictions(mod, L, f)
        assert audit["passes"], audit
        df = runner.score_fold(mod, L, f, pred)
        df, info[str(t)] = with_terms(L, df, t, f.decision_date, log=log)
        out.append(df)
        log(f"published projection, fold {t}: {len(df):,} scored rows, {int((df['status'] == 'transfer').sum()):,} transfers")
        L.__dict__["_proj_state"].clear()
        gc.collect()
    return pd.concat(out, ignore_index=True), info


def fit_shares(trials: int, seed: int = 1, log=print) -> pd.DataFrame:
    """The fit search's prediction for every test-season pair: season, player, destination, position group, share."""
    from cfb.research import matrix_problems as MP
    from cfb.research import search as S
    from cfb.research import store, targets
    store.load_groups()
    p = MP.fit(MP.frames(targets.VAULT - 1, ctx=store.Ctx()))
    r = S.run(p, trials, seed, log=log)
    pred = r["_predictions"]
    d = p.rows.loc[pred.index, ["season", "entity", "segment", "y", "share_l1"]].assign(fit_share=np.clip(pred.to_numpy(float), 0.0, 1.0))
    dest = destinations(d["season"].unique())
    d["player"] = d["entity"].astype(str)
    d["destination"] = [dest.get((int(s), i)) for s, i in zip(d["season"], d["player"], strict=True)]
    return d.rename(columns={"y": "share_actual"})[["season", "player", "segment", "destination", "fit_share", "share_actual", "share_l1"]]


def rebuild(d: pd.DataFrame) -> np.ndarray:
    """Yards from the fit's share and the published projection's team and player terms (see the module's note)."""
    return np.select([d["group"] == "QB", d["group"] == "RB"],
                     [d["fit_share"] * d["dropbacks"] * d["rate"], d["fit_share"] * d["runs"] * d["rate"]],
                     d["fit_share"] * d["dropbacks"] * d["rec_ypd"])


def rebuild_targets(d: pd.DataFrame, rate: str) -> np.ndarray:
    """Receivers in the fit's own unit (targets per team pass play): share x projected pass plays x yards per target
    (`rate`: his own, his position's or the program's). Other positions keep the first run's yards."""
    return np.where(d["position"].isin(REC), d["fit_share"] * d["dropbacks"] * d[rate], rebuild(d))


# ---- the range (2.0.0) ---------------------------------------------------------------------------------------------------
def range_table(d: pd.DataFrame, col: str = REGISTERED) -> dict:
    """Per category: bands of the projection (fifths of the rows) and the 10th and 90th percentiles of outcome minus
    projection in each. The shape of the published projection's own table (cfb/proj/output/interval_bins.json), so
    cfb/proj/pit.py `_intervals` applies it."""
    out = {}
    for g, x in d.groupby("position"):
        edges = np.unique(np.quantile(x[col], np.linspace(0, 1, RANGE_BINS + 1)))
        b = np.clip(np.searchsorted(edges, x[col], side="right") - 1, 0, len(edges) - 2)
        res = (x["y"] - x[col]).to_numpy(float)
        out[CATEGORY[str(g)]] = {"edges": [round(float(e), 3) for e in edges[:-1]],
                                 "q10": [round(float(np.quantile(res[b == i], 0.10)), 3) for i in range(len(edges) - 1)],
                                 "q90": [round(float(np.quantile(res[b == i], 0.90)), 3) for i in range(len(edges) - 1)],
                                 "rows": [int((b == i).sum()) for i in range(len(edges) - 1)]}
    return out


def with_range(d: pd.DataFrame, table: dict, col: str) -> pd.DataFrame:
    """d with `lo80` and `hi80` around `col` from a table of ranges (the range always holds the projection)."""
    from cfb.proj import pit
    c = pit._intervals(d.assign(proj=d[col].to_numpy(float), category=d["position"].astype(str).map(CATEGORY)), table)
    return d.assign(lo80=c["lo80"].to_numpy(float), hi80=c["hi80"].to_numpy(float))


def ranges(whole: pd.DataFrame, col: str = REGISTERED) -> dict:
    """The table of record and how often its ranges held on a season it was not made from. Two tables: from every
    scored transfer, and from those at last season's backup minimum (`shown`: the players a board shows yards for).
    Each is checked the same way: every season's rows against a table made from the other seasons, on the shown rows."""
    out = {"level": 0.8, "seasons": sorted(int(s) for s in whole["season"].unique()), "version": col}
    for name, rows in (("every_transfer", whole), ("shown", whole[whole["shown"]].reset_index(drop=True))):
        held = []
        for s in out["seasons"]:
            te = whole[(whole["season"] == s) & whole["shown"]]
            r = with_range(te, range_table(rows[rows["season"] != s], col), col)
            held.append(r.assign(held=(r["y"] >= r["lo80"]) & (r["y"] <= r["hi80"]), width=r["hi80"] - r["lo80"]))
        h = pd.concat(held, ignore_index=True)
        out[name] = {"rows": int(len(rows)), "table": range_table(rows, col),
                     "held_out": {"rows": int(len(h)), "all": round(float(h["held"].mean()), 4),
                                  "by_position": {str(k): round(float(v), 4) for k, v in h.groupby("position")["held"].mean().items()},
                                  "by_season": {str(int(k)): round(float(v), 4) for k, v in h.groupby("season")["held"].mean().items()},
                                  "below": round(float((h["y"] < h["lo80"]).mean()), 4), "above": round(float((h["y"] > h["hi80"]).mean()), 4),
                                  "median_width": {str(k): round(float(v), 1) for k, v in h.groupby("position")["width"].median().items()}}}
    thin = [f"{c} band {i + 1}: {n}" for c, b in out["shown"]["table"].items() for i, n in enumerate(b["rows"]) if n < RANGE_MIN_ROWS]
    # The board's table is the one made from the players it shows, unless a band of it rests on too few rows.
    out["of_record"] = "every_transfer" if thin else "shown"
    out["thin_bands"] = thin
    return out


def table_of_record() -> dict:
    """The ranges file on record, cut to what a board needs: the table and what the page says about it."""
    if not RANGES.exists():
        raise FileNotFoundError(f"no table of ranges on record ({RANGES.relative_to(ROOT)})")
    r = json.loads(RANGES.read_text(encoding="utf-8"))
    k = r[r["of_record"]]
    return {"table": {c: {x: b[x] for x in ("edges", "q10", "q90")} for c, b in k["table"].items()}, "level": r["level"],
            "seasons": r["seasons"], "rows": k["rows"], "held": k["held_out"]["all"], "held_rows": k["held_out"]["rows"], "from": r["of_record"]}


def test_of_record() -> dict | None:
    """The one-time test's result, cut to what a page states: the rank correlations, the gated edge with its interval,
    and by position the rows, the edge's interval, and how far off the yards were on average (`bias`: with the
    sign; `mae`: the size of the miss, which is what a page states in place of a range, 2.0.1)."""
    if not TEST.exists():
        return None
    r = json.loads(TEST.read_text(encoding="utf-8"))
    y = r["yards"]
    if not y.get("run"):
        return None
    v = y["version"]
    return {"season": r["opening"]["season"], "as_of": r["opening"]["as_of"], "rows": y["rows"], "passed": bool(y["passed"]),
            "rho": y["within"][v], "rho_published": y["within"]["point"], "rho_last_yards": y["within"]["carry"],
            "edge": y["edge"]["point"]["point"], "edge_90": y["edge"]["point"]["interval_90"],
            "positions": {g: {"n": p["rows"], "edge_90": p["edge"]["point"]["interval_90"], "bias": p["bias"][v], "mae": p["mae"][v], "mean": p["mean_outcome"]}
                          for g, p in y["by_position"].items()}}


# ---- the board (2.0.0) ---------------------------------------------------------------------------------------------------
def board_yards(L, t: int, as_of, entrants: pd.DataFrame, programs: list[str], sc: pd.DataFrame, last_train: int | None = None,
                table: dict | None = None) -> pd.DataFrame:
    """Each entrant's rebuilt yards at each program (the registered procedure, `REGISTERED`), in the shape of
    cfb/proj/pit.py `whatif` and in his position's own category: `proj` (the rebuilt yards), `lo80` and `hi80`, `share`
    (the fit model's projected share there, inside 0 and 1), and `published` (what the 1.x projection gives the same
    pair, for comparison; nothing shows it).

    `sc`: the served fit's scored pairs for this window and day (cfb/portal/served.py: player_id, team, segment,
    prediction). The plays and the quarterbacks' and running backs' rates are the published projection's terms for the
    same pair (`whatif`); a receiver's rate is his own yards per target at the program's level. A pair the fit has no
    prediction for, or predicts in another position, has no rebuilt yards and is left out: `attrs` counts those."""
    from cfb.proj import pit
    as_of = pd.Timestamp(as_of)
    w = pit.whatif(L, t, as_of, entrants, programs, last_train=last_train)
    w = w[w["category"] == w["pos"].map(CATEGORY)].reset_index(drop=True)
    st = L.__dict__["_proj_state"][(t, as_of, None, last_train)]
    s = sc.assign(key=sc["player_id"].astype(str), segment=sc["segment"].astype(str)).drop_duplicates(["key", "team"])
    w = w.merge(s[["key", "team", "segment", "prediction"]], on=["key", "team"], how="left")
    same = (w["segment"] == w["pos"]).to_numpy()
    w["fit_share"] = w["prediction"].clip(0.0, 1.0).where(same)
    games = w["team"].map(st["vol"]["games"]).to_numpy(float)
    w["dropbacks"] = w["team"].map(st["vol"]["pass_pg"]).to_numpy(float) * games
    w["runs"] = w["team"].map(st["vol"]["run_pg"]).to_numpy(float) * games
    w["rec_ypd"] = np.nan                                   # the first run's receiver term: not part of the version of record
    w["position"] = w["pos"]
    model = receiver_model(L, t, last_train)
    w["ypt"] = yards_per_target(model, w[["player_id", "pos", "level_t"]])["ypt"].to_numpy(float)
    w["published"], w["published_share"] = w["proj"], w["share"]
    w["proj"], w["share"] = rebuild_targets(w, "ypt"), w["fit_share"]
    counts = {"pairs": int(len(w)), "players": int(w["key"].nunique()),
              "players_without_a_fit_prediction": int(w.loc[w["prediction"].isna(), "key"].nunique()),
              "players_predicted_in_another_position": int(w.loc[w["prediction"].notna() & ~same, "key"].nunique()),
              "pairs_without_a_term": int((w["fit_share"].notna() & w["proj"].isna()).sum()),
              "receivers_k": model["k"], "k_outcome_seasons_through": model["last"]}
    w = w[w["proj"].notna()].reset_index(drop=True)
    pit.validate_counterfactual(w)
    w = pit._intervals(w, table_of_record()["table"] if table is None else table)
    w.attrs["counts"] = {**counts, "pairs_with_yards": int(len(w)), "players_with_yards": int(w["key"].nunique())}
    return w


def unmatched(fs: pd.DataFrame, pub: pd.DataFrame, tr: pd.DataFrame) -> dict:
    """Why a fit pair has no row among the published projection's transfers, as counts."""
    key = ["season", "player"]
    hit = fs.merge(tr[["season", "player", "team"]].drop_duplicates(), left_on=[*key, "destination"], right_on=[*key, "team"], how="left")["team"].notna().to_numpy()
    u = fs[~hit]
    a = pub.groupby(key).agg(teams=("team", lambda x: set(x)), statuses=("status", lambda x: set(x)), cats=("category", lambda x: set(x)))
    j = u.join(a, on=key)
    why = []
    for r in j.itertuples():
        if r.destination is None or r.destination != r.destination:
            why.append("no destination on record")
        elif not isinstance(r.teams, set):
            why.append("not in the published projection that season")
        elif r.destination not in r.teams:
            why.append("projected at another program")
        elif "transfer" not in r.statuses:
            why.append("projected there, not as a transfer")
        else:
            why.append("projected there as a transfer, in another category only")
    return {"pairs": int(len(u)), "why": {k: int(v) for k, v in pd.Series(why).value_counts().items()},
            "by_segment": {str(k): int(v) for k, v in u["segment"].value_counts().items()}}


def _rho(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank())) if a.nunique() > 1 and b.nunique() > 1 else float("nan")


def _within(d: pd.DataFrame, col: str) -> float:
    """Rank correlation with the outcome inside each position, averaged by rows."""
    parts = [(len(g), _rho(g[col], g["y"])) for _, g in d.groupby("position")]
    parts = [(n, r) for n, r in parts if r == r]
    return float(sum(n * r for n, r in parts) / sum(n for n, _ in parts)) if parts else float("nan")


def compare(d: pd.DataFrame, col: str, others: tuple[str, ...]) -> dict:
    rng = np.random.default_rng(SEED)
    out = {"rows": int(len(d)), "players": int(d["player"].nunique()), "outcome_zero": round(float((d["y"] == 0).mean()), 4),
           "within": {c: round(_within(d, c), 4) for c in (col, *others)},
           "mae": {c: round(float((d[c] - d["y"]).abs().mean()), 1) for c in (col, *others)},
           "bias": {c: round(float((d[c] - d["y"]).mean()), 1) for c in (col, *others)},
           "mean_outcome": round(float(d["y"].mean()), 1)}
    ids = d["player"].to_numpy()
    uniq = np.unique(ids)
    by = {u: np.flatnonzero(ids == u) for u in uniq}
    draws = {o: [] for o in others}
    for _ in range(N_BOOT):
        idx = np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])
        b = d.iloc[idx]
        base = _within(b, col)
        for o in others:
            draws[o].append(base - _within(b, o))
    out["edge"] = {o: {"point": round(out["within"][col] - out["within"][o], 4),
                       "interval_90": [round(float(np.nanquantile(v, 0.05)), 4), round(float(np.nanquantile(v, 0.95)), 4)]} for o, v in draws.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    a = ap.parse_args()
    fs = fit_shares(a.trials)
    seasons = sorted(int(s) for s in fs["season"].unique())
    print(f"fit search: {len(fs):,} test pairs of {seasons}", flush=True)
    gc.collect()
    pub_all, rec_info = published(seasons)
    asm = assemble(pub_all, fs)
    tr, d, matched, whole = asm["transfers"], asm["joined"], asm["matched"], asm["whole"]
    missing = unmatched(fs, pub_all, tr)
    recv = whole[whole["position"].isin(REC)].reset_index(drop=True)
    others = ("rebuilt_team", "rebuilt_pos", "rebuilt", "point", "carry")
    every = d.assign(rebuilt_or_published=np.where(d["fit_share"].notna(), np.nan, d["point"]))
    every.loc[d["fit_share"].notna(), "rebuilt_or_published"] = rebuild(d[d["fit_share"].notna()])
    every["rebuilt_or_published"] = every["rebuilt_or_published"].fillna(every["point"])
    res = {"what": "development: projected yards rebuilt from the fit search's share, against the published projection, on transfers of seasons already seen",
           "exploratory": True, "trials": a.trials, "seed": 1, "seasons": seasons,
           "fit_pairs": int(len(fs)), "published_transfers": int(len(tr)), "matched": int(len(matched)), "rows": asm["counts"],
           "of_record": {"version": REGISTERED, **compare(whole, REGISTERED, ("point", "carry")),
                         "by_position": {str(k): compare(g, REGISTERED, ("point", "carry")) for k, g in whole.groupby("position")},
                         "by_season": {str(int(k)): compare(g, REGISTERED, ("point", "carry")) for k, g in whole.groupby("season")}},
           "fit_pairs_not_in_the_published_projection": int(len(fs) - d["fit_share"].notna().sum()),
           "fit_pairs_without_a_published_transfer_row": missing,
           "share_by_position": {str(k): {"rows": int(len(g)), "fit_share_mean": round(float(g["fit_share"].mean()), 4),
                                          "actual_share_mean": round(float(g["share_actual"].mean()), 4),
                                          "published_share_mean": round(float(g["share"].mean()), 4),
                                          "fit_share_vs_actual_share": round(_rho(g["fit_share"], g["share_actual"]), 4)}
                                 for k, g in matched.groupby("position")},
           "receivers_by_targets": {"terms_by_fold": rec_info,
                                    "receivers": compare(recv, "rebuilt_ypt", others),
                                    "by_position": {str(k): compare(g, "rebuilt_ypt", others) for k, g in recv.groupby("position")},
                                    "by_season": {str(int(k)): compare(g, "rebuilt_ypt", others) for k, g in recv.groupby("season")},
                                    "every_position": compare(whole, "rebuilt_ypt", others)},
           "share": {"rows": int(len(matched)),
                     "fit_share_vs_actual_share": round(_rho(matched["fit_share"], matched["share_actual"]), 4),
                     "published_share_vs_actual_share": round(_rho(matched["share"], matched["share_actual"]), 4)},
           "matched_rows": {"all": compare(matched, "rebuilt", ("point", "carry")),
                            "by_position": {str(k): compare(g, "rebuilt", ("point", "carry")) for k, g in matched.groupby("position")},
                            "by_season": {str(int(k)): compare(g, "rebuilt", ("point", "carry")) for k, g in matched.groupby("season")}},
           "every_published_transfer": {"all": compare(every, "rebuilt_or_published", ("point", "carry")),
                                        "by_position": {str(k): compare(g, "rebuilt_or_published", ("point", "carry")) for k, g in every.groupby("position")}},
           "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", "")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    rg = {"what": "the range a rebuilt projection is shown with: outcome minus projection on the development seasons' transfers, by position and band of the projection",
          **ranges(whole), "trials": a.trials, "seed": 1, "code": res["code"], "run": res["run"]}
    RANGES.write_text(json.dumps(rg, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: {"rows": rg[k]["rows"], "held_out": rg[k]["held_out"]} for k in ("every_transfer", "shown")} | {"of_record": rg["of_record"], "thin": rg["thin_bands"]}), flush=True)
    print(json.dumps({k: res[k] for k in ("fit_pairs", "published_transfers", "matched", "share")}), flush=True)
    print(json.dumps(res["matched_rows"]["all"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
