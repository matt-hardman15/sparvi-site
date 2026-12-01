"""Each entry of the register examined alone (CFBM-N): does it add to a strong simple model for its target?

    python -m cfb.research.novel_exam            # needs the feature matrices; writes the aggregate result and the report
    python -m cfb.research.novel_exam --report   # the report again from the committed result (no data needed)

For every entry and every model the entry names, on development seasons only (outcome seasons DEV; never the vault):

  the simple model   a ridge regression on a short, fixed list of inputs for that target (SIMPLE), with position
                     dummies; fitted for outcome season t on the outcome seasons before it (walk-forward)
  the entry          the same model with the entry's columns added
  the edge           the rank correlation of the second model's predictions with the outcome, minus the first's,
                     on the same rows, pooled over DEV; its 90% interval from resampling players
  the null           the same with the entry's columns shuffled among players of the same season and position
                     group, NULL_DRAWS times: what a signal that says nothing shows

Nothing is promoted on this. An entry stays in the store whatever it shows, and the nested search decides what any model
uses. The report states how many entries the register holds, how many tries were made here (an entry counts once
for each model it names), and what the best of that many useless ideas shows: the largest null edge across all tries,
draw by draw. A real edge has to stand clear of that, not of zero.

Everything written is an aggregate: one line a try. Rows stay where the matrices are.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cfb.research import features_build as FB
from cfb.research import novel as register
from cfb.research import store, targets
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output" / "novel_exam.json"
DOC = ROOT / "review" / "cfb-models" / "novel.md"
DEV = (2022, 2023, 2024, 2025)         # outcome seasons examined
FIRST_TRAIN = 2018                     # the first outcome season a simple model may train on
RIDGE = 1.0                            # on standardised inputs; fixed, not tuned
BOOT, NULL_DRAWS, SEED = 1000, 200, 7
KIND = {"QB": "dropback", "RB": "carry", "WR": "target", "TE": "target"}
EFF = {"dropback": "qb_epa", "carry": "rb_epa", "target": "rec_epa"}

# The simple model for each target: the outcome, which rows, and its inputs. Written before any entry was examined.
SIMPLE = {
    "projection": {"y": "y_share", "rows": "on a team last season",
                   "x": ["share_l1", "share_l2", "eff_l1", "who_roster_seasons", "who_portal_in"]},
    "fit": {"y": "y_share_dst", "rows": "a portal entry that names a program",
            "x": ["share_l1", "eff_l1", "dst_class_change", "dst_trn_share_w5_expected", "who_roster_seasons"]},
    "profile": {"y": "y_eff", "rows": "had the opportunities next season, and a number last season",
                "x": ["eff_l1", "eff_raw_l1", "eff_l2", "eff_l3", "share_l1"]},
    "stay": {"y": "y_stay", "rows": "on a team last season",
             "x": ["share_l1", "who_roster_seasons", "who_elig_left", "who_portal_in"]},
}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    sa, sb = ra.std(), rb.std()
    return float(np.corrcoef(ra, rb)[0, 1]) if sa > 0 and sb > 0 else float("nan")


def by_kind(x: pd.DataFrame, template: str) -> pd.Series:
    """Each row's column for its own kind of opportunity: `template` with {kind} or {eff} filled in."""
    v = pd.Series(np.nan, index=x.index)
    for pg, kind in KIND.items():
        col = template.format(kind=kind, eff=EFF[kind])
        if col in x.columns:
            v = v.where((x["group"] != pg).to_numpy(), x[col].to_numpy(float))
    return v


def derive(x: pd.DataFrame) -> pd.DataFrame:
    """The simple models' inputs that depend on the player's position."""
    d = pd.DataFrame({"share_l1": by_kind(x, "own_role_{kind}_season_share_l1").fillna(0.0),
                      "share_l2": by_kind(x, "own_role_{kind}_season_share_l2").fillna(0.0),
                      "eff_l1": by_kind(x, "own_prof_{eff}_shrunk_l1"), "eff_raw_l1": by_kind(x, "own_prof_{eff}_raw_l1"),
                      "eff_l2": by_kind(x, "own_prof_{eff}_shrunk_l2"), "eff_l3": by_kind(x, "own_prof_{eff}_shrunk_l3")}, index=x.index)
    return d


def season_rows(t: int, ctx: store.Ctx, columns: set[str]) -> pd.DataFrame:
    """Rows of outcome season t for the skill positions: the matrix's columns that are needed, the derived inputs and
    the outcomes."""
    x = pd.read_parquet(FB.OUT / f"features_{t}.parquet")
    x = x[x["group"].isin(KIND)]
    keep = ["group", "last_season"] + sorted(c for c in columns if c in x.columns)
    d = pd.concat([x[keep], derive(x), targets.outcomes(ctx, t).reindex(x.index)], axis=1)
    for c in columns - set(d.columns):
        d[c] = np.nan
    return d.assign(season=t, player_id=x.index.to_numpy())


def task_rows(d: pd.DataFrame, model: str) -> pd.DataFrame:
    y = SIMPLE[model]["y"]
    ok = d[y].notna()
    if model in ("projection", "stay"):
        ok &= d["last_season"] == d["season"] - 1
    if model == "profile":
        ok &= d["eff_l1"].notna()
    return d[ok]


def design(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Standardised inputs with a flag for a missing value (filled with the training median), and position dummies."""
    a, b = [], []
    for c in cols:
        tr, te = train[c].to_numpy(float), test[c].to_numpy(float)
        if np.isnan(tr).all():
            continue
        med = np.nanmedian(tr)
        miss_tr, miss_te = np.isnan(tr), np.isnan(te)
        tr, te = np.where(miss_tr, med, tr), np.where(miss_te, med, te)
        sd = tr.std()
        if sd > 0:
            a.append((tr - tr.mean()) / sd)
            b.append((te - tr.mean()) / sd)
        if miss_tr.any() and not miss_tr.all():
            a.append(miss_tr.astype(float))
            b.append(miss_te.astype(float))
    for pg in sorted(KIND)[1:]:
        a.append((train["group"] == pg).to_numpy(float))
        b.append((test["group"] == pg).to_numpy(float))
    return np.column_stack(a), np.column_stack(b)


def ridge_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], y: str) -> np.ndarray:
    A, B = design(train, test, cols)
    yy = train[y].to_numpy(float)
    mu = yy.mean()
    A1 = np.column_stack([np.ones(len(A)), A])
    pen = np.eye(A1.shape[1]) * RIDGE
    pen[0, 0] = 0.0
    beta = np.linalg.solve(A1.T @ A1 + pen, A1.T @ (yy - mu))
    return mu + np.column_stack([np.ones(len(B)), B]) @ beta


def walk(rows: pd.DataFrame, cols: list[str], y: str) -> pd.Series:
    """Predictions for every DEV season from a model fitted on the outcome seasons before it."""
    out = []
    for t in DEV:
        train, test = rows[(rows["season"] < t) & (rows["season"] >= FIRST_TRAIN)], rows[rows["season"] == t]
        if len(train) < 50 or not len(test):
            continue
        out.append(pd.Series(ridge_predict(train, test, cols, y), index=test.index))
    return pd.concat(out) if out else pd.Series(dtype=float)


def shuffled(rows: pd.DataFrame, cols: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """The entry's columns moved together among players of the same season and position group."""
    r = rows.copy()
    for _, idx in rows.groupby(["season", "group"]).indices.items():
        r.iloc[idx, [r.columns.get_loc(c) for c in cols]] = rows.iloc[rng.permutation(idx)][cols].to_numpy()
    return r


def examine(rows: pd.DataFrame, model: str, cols: list[str], rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    y, base_cols = SIMPLE[model]["y"], SIMPLE[model]["x"]
    base = walk(rows, base_cols, y)
    aug = walk(rows, base_cols + cols, y)
    test = rows.loc[base.index]
    yy = test[y].to_numpy(float)
    b, a = base.to_numpy(), aug.reindex(base.index).to_numpy()
    edge = spearman(a, yy) - spearman(b, yy)
    # The interval: players resampled, each with all his rows.
    codes, n_players = pd.factorize(test["player_id"])[0], test["player_id"].nunique()
    members = [np.flatnonzero(codes == k) for k in range(n_players)]
    draws = np.empty(BOOT)
    for i in range(BOOT):
        pick = np.concatenate([members[k] for k in rng.integers(0, n_players, n_players)])
        draws[i] = spearman(a[pick], yy[pick]) - spearman(b[pick], yy[pick])
    null = np.empty(NULL_DRAWS)
    sb = spearman(b, yy)
    for i in range(NULL_DRAWS):
        sh = shuffled(rows, cols, rng)
        null[i] = spearman(walk(sh, base_cols + cols, y).reindex(base.index).to_numpy(), yy) - sb
    filled = float(test[cols].notna().any(axis=1).mean())
    res = {"model": model, "outcome": y, "rows": int(len(test)), "players": int(n_players), "seasons": sorted(int(s) for s in test["season"].unique()),
           "filled": round(filled, 4), "simple_r": round(spearman(b, yy), 4), "with_entry_r": round(spearman(a, yy), 4),
           "edge": round(edge, 4), "ci90": [round(float(np.nanquantile(draws, 0.05)), 4), round(float(np.nanquantile(draws, 0.95)), 4)],
           "null_p95": round(float(np.nanquantile(null, 0.95)), 4)}
    return res, null


def run() -> dict:
    entries = register.load()
    need = {c for m in SIMPLE.values() for c in m["x"]} | {"nov_" + c for e in entries for c in e["columns"]}
    for kind in set(KIND.values()):
        need |= {f"own_role_{kind}_season_share_l{k}" for k in (1, 2)}
        need |= {f"own_prof_{EFF[kind]}_{s}_l{k}" for s in ("shrunk", "raw") for k in (1, 2, 3)}
    ctx = store.Ctx()
    d = pd.concat([season_rows(t, ctx, need) for t in range(FIRST_TRAIN, DEV[-1] + 1)], ignore_index=True)
    rng = np.random.default_rng(SEED)
    tries, nulls = [], []
    for e in entries:
        cols = ["nov_" + c for c in e["columns"]]
        for model in e["models"]:
            rows = task_rows(d, model)
            if rows[rows["season"].isin(DEV)][cols].notna().any(axis=1).sum() < 30:
                tries.append({"entry": e["name"], "model": model, "outcome": SIMPLE[model]["y"], "skipped": "under 30 rows hold a value"})
                continue
            res, null = examine(rows, model, cols, rng)
            tries.append({"entry": e["name"], "columns": e["columns"], **res})
            nulls.append(null)
            print(f"{e['name']:28s} {model:10s} rows {res['rows']:6d} edge {res['edge']:+.4f} ({res['ci90'][0]:+.4f} to {res['ci90'][1]:+.4f}) null p95 {res['null_p95']:+.4f}", flush=True)
    best = np.max(np.vstack(nulls), axis=0) if nulls else np.array([np.nan])
    done = [t for t in tries if "edge" in t]
    return {"register": register.counts(entries), "dev_seasons": list(DEV), "first_train": FIRST_TRAIN, "ridge": RIDGE, "bootstrap": BOOT,
            "null_draws": NULL_DRAWS, "seed": SEED, "simple": SIMPLE, "tries": tries, "tries_made": len(done),
            "best_of_null": {"median": round(float(np.nanmedian(best)), 4), "p95": round(float(np.nanquantile(best, 0.95)), 4)}}


def report(res: dict) -> str:
    b, n = res["best_of_null"], res["tries_made"]
    done = [t for t in res["tries"] if "edge" in t]
    clear = [t for t in done if t["ci90"][0] > 0 and t["edge"] > b["p95"]]
    L = ["# CFB player models: our own new signals, each examined alone", "",
         "*Written by `python -m cfb.research.novel_exam` from `cfb/research/output/novel_exam.json`. Aggregates only.*", "",
         f"The register (`cfb/research/novel_signals.yml`) holds **{res['register']['entries']} entries**, each written with "
         f"its football reason and exact definition before it was built. An entry is tried once for each model it names: "
         f"**{n} tries** here.", "",
         f"Each try asks whether the entry adds to a short, fixed model for its target, on outcome seasons "
         f"{res['dev_seasons'][0]} to {res['dev_seasons'][-1]}, each predicted from the seasons before it. The edge is the gain in "
         "rank correlation with the outcome; its interval comes from resampling players.", "",
         "## What the best of that many useless ideas shows", "",
         f"With every entry's columns shuffled among players of the same season and position, the largest edge across "
         f"all {n} tries is {b['median']:+.4f} at the median and **{b['p95']:+.4f}** at the 95th percentile. That, not zero, "
         "is the bar: one of this many tries will look that good by luck.", "",
         f"**{len(clear)} of {n} tries** have an interval above zero and an edge above that bar"
         + (": " + ", ".join(f"`{t['entry']}` for {t['model']}" for t in clear) + "." if clear else "."), "",
         "Nothing is promoted on this. Every entry stays in the store and the nested search decides what any model uses.", "",
         "## Every try", "",
         "| Entry | Model | Outcome | Rows | Filled | Simple model | With the entry | Edge | 90% interval | Its own shuffled 95th |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t in res["tries"]:
        if "edge" not in t:
            L.append(f"| `{t['entry']}` | {t['model']} | {t['outcome']} | | | | | not examined: {t['skipped']} | | |")
            continue
        L.append(f"| `{t['entry']}` | {t['model']} | {t['outcome']} | {t['rows']:,} | {t['filled']:.0%} | {t['simple_r']:.3f} | "
                 f"{t['with_entry_r']:.3f} | {t['edge']:+.4f} | {t['ci90'][0]:+.4f} to {t['ci90'][1]:+.4f} | {t['null_p95']:+.4f} |")
    L += ["", "## The simple models", "",
          "Fixed before any entry was examined: a ridge regression on standardised inputs with position dummies "
          f"(penalty {res['ridge']}), a flag for each missing input.", "",
          "| Model | Outcome | Rows | Inputs |", "|---|---|---|---|"]
    for m, s in res["simple"].items():
        L.append(f"| {m} | {s['y']} | {s['rows']} | {', '.join(s['x'])} |")
    L += ["", "## Limits", "",
          "- These seasons have been looked at before (they are the champions' registered folds), so this is a screen, "
          "not a test. The sealed 2026 season is the test.",
          "- An entry examined alone can fail here and still help a model that has its interactions, and the reverse.",
          "- The simple model for the projection knows nothing about where a player is going. An entry that carries the "
          "destination can gain there from that alone, not from its own idea. The fit rows, where the simple model already "
          "holds the destination and the level translation, are the fair test of such an entry.",
          "- With tens of thousands of rows the shuffled copies cluster tightly around zero, so the bar is low and a gain "
          "can clear it while being small. Read the size of an edge against the simple model's own correlation, in the "
          "table.",
          "- A negative edge with an interval below zero means the entry made the simple model worse out of sample.",
          "- The destination entries carry the hindsight of the destination group: the program named is the one the source "
          "shows now.",
          f"- {res['null_draws']} shuffles and {res['bootstrap']} resamples a try; seed {res['seed']}.", ""]
    return "\n".join(L)


def main() -> None:
    import sys
    if "--report" in sys.argv:
        DOC.write_text(report(json.loads(OUT.read_text(encoding="utf-8"))), encoding="utf-8", newline="\n")
        print(f"wrote {DOC.relative_to(ROOT)} from {OUT.relative_to(ROOT)}")
        return
    res = run()
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    DOC.write_text(report(res), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)} and {DOC.relative_to(ROOT)}: {res['tries_made']} tries; best of null p95 {res['best_of_null']['p95']:+.4f}")


if __name__ == "__main__":
    main()
