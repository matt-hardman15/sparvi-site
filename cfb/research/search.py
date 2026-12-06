"""The search harness (CFBM-2a): many candidate models tried without fooling ourselves.

A search is a way to find a model that looks good by luck. This harness is built so that the number it reports for a
season comes from choices that never saw that season, and so that the luck in the choosing is measured, not assumed away.

  problem      rows (a unit and an outcome season), their outcome, the feature groups a trial may use, the baselines
               every search must beat, and the rows' position group (segment) and player (entity)
  space        the fixed, written-down list of choices a trial is drawn from: model family, which feature groups, how
               older seasons are weighted, one model or one per position group, and the family's own settings
  trial        a draw from the space, a function of (seed, number) alone: any trial can be made again from its number
  walk-forward each trial predicts every season s from the seasons before s. One pass gives its prediction for every row
  selection    for season t, trials are ranked on their scores in the INNER seasons before t and the best KEEP are
               averaged. The prediction for t therefore comes from a choice that never saw t. The candidate is this
               procedure, never a model picked by hand
  the checks   the whole procedure run on outcomes shuffled within season and position (what it finds when there is
               nothing to find); rerun under other seeds (a win smaller than the spread between seeds is a tie); and
               the probability that the search overfit (Bailey et al.: is the trial that is best on half the blocks
               above the median on the other half?)

Two measures of a prediction. `pooled` is the rank correlation over all rows of a season: it rewards knowing which
segment (position group, or profile component) runs higher as well as which player does. `within` is the rank
correlation inside each segment and season, averaged by rows: it rewards only telling players apart. A problem says
which one ranks its trials (`rank_by`); both are reported for the result and every baseline. The shuffled-outcome run
moves outcomes among players of the same season and segment, so `within` must come back near zero on it, while
`pooled` keeps whatever the segments' own averages give away (found on the first profile search, Dec 1 2026: +0.07).

What leaves a run is one line a trial (its choices and its score by season) and the summaries. Predictions are
row-level and stay where they were made.
"""
from __future__ import annotations

import dataclasses
import gc
import hashlib
import itertools
import time
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

INNER = 2                  # seasons before t on which trials are ranked for t
KEEP = 3                   # the best trials averaged
BOOT = 1000
GBM_FIXED = dict(objective="regression", verbosity=-1, deterministic=True, force_row_wise=True, num_threads=4)

# The space. A trial draws one value for every line that applies to its family. Written before any search ran; a change
# is a new space with its own name, never an edit to one that trials were drawn from.
SPACE = {
    "name": "v1",
    "family": ["ridge", "gbm"],
    "segmented": [False, True],                    # one model with position dummies, or one model per position group
    "half_life": [None, 2.0, 4.0],                 # training rows weighted by 0.5 ** (seasons before the test season / half-life)
    "group_in": 0.6,                               # each optional feature group enters with this chance
    "ridge": {"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
    "gbm": {"num_leaves": [4, 8, 16, 31], "learning_rate": [0.02, 0.05, 0.1], "n_estimators": [100, 200, 400],
            "min_child_samples": [20, 50, 100], "subsample": [0.7, 1.0], "colsample_bytree": [0.3, 0.6, 1.0],
            "reg_lambda": [0.0, 1.0, 10.0]},
}


@dataclass
class Problem:
    name: str
    rows: pd.DataFrame                 # columns: season, entity, segment, y, every feature column, every baseline column
    groups: dict[str, list[str]]       # feature group -> its columns; the group "core" is in every trial
    baselines: list[str]               # columns of `rows` holding each baseline's prediction
    test_seasons: tuple[int, ...]
    first_train: int
    space: dict = field(default_factory=lambda: SPACE)
    rank_by: str = "pooled"            # the measure trials are ranked on: "pooled" or "within"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")


def within(rows: pd.DataFrame, pred: np.ndarray, min_rows: int = 20) -> float:
    """Rank correlation inside each season and segment, averaged with each cell's rows as its weight. `rows` and `pred`
    are aligned; a cell under `min_rows`, or with no spread, is left out."""
    y, total, n = rows["y"].to_numpy(float), 0.0, 0
    for idx in rows.groupby(["season", "segment"]).indices.values():
        if len(idx) < min_rows:
            continue
        r = spearman(pred[idx], y[idx])
        if not np.isnan(r):
            total, n = total + r * len(idx), n + len(idx)
    return total / n if n else float("nan")


def draw(p: Problem, seed: int, number: int) -> dict:
    """Trial `number` of the search with this seed: a function of the two numbers and the space alone."""
    sp, rng = p.space, np.random.default_rng([seed, number])
    pick = lambda options: options[int(rng.integers(len(options)))]          # noqa: E731
    t = {"number": number, "seed": seed, "space": sp["name"], "family": pick(sp["family"]), "segmented": pick(sp["segmented"]),
         "half_life": pick(sp["half_life"])}
    optional = sorted(g for g in p.groups if g != "core")
    t["groups"] = ["core"] + [g for g in optional if rng.random() < sp["group_in"]]
    t["params"] = {k: pick(v) for k, v in sorted(sp[t["family"]].items())}
    return t


def _design(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], dummies: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Inputs as numbers: a missing value filled with the training median and flagged; with `dummies`, the position
    group as indicator columns. Nothing here reads the test rows' outcomes or their distribution.

    The matrix is sized first and filled a column at a time, so it exists once: built as a list of columns and then
    stacked it existed twice, and the share and stay searches (53,073 rows, several thousand columns) ran their
    16 GB runners out of memory (Dec 2 2026)."""
    kept = []                                                                  # (column, has a missing training value)
    for c in cols:
        miss = np.isnan(train[c].to_numpy(float))
        if not miss.all():
            kept.append((c, bool(miss.any())))
    segs = sorted(train["segment"].unique())[1:] if dummies else []
    k = sum(1 + flag for _, flag in kept) + len(segs)
    if not k:
        return np.zeros((len(train), 0)), np.zeros((len(test), 0)), []
    A, B, names, j = np.empty((len(train), k)), np.empty((len(test), k)), [], 0
    for c, flag in kept:
        tr, te = train[c].to_numpy(float), test[c].to_numpy(float)
        miss_tr, miss_te = np.isnan(tr), np.isnan(te)
        med = float(np.nanmedian(tr))
        A[:, j], B[:, j] = np.where(miss_tr, med, tr), np.where(miss_te, med, te)
        names.append(c)
        j += 1
        if flag:
            A[:, j], B[:, j] = miss_tr, miss_te
            names.append(c + "__missing")
            j += 1
    for s in segs:
        A[:, j], B[:, j] = (train["segment"] == s).to_numpy(), (test["segment"] == s).to_numpy()
        names.append(f"segment__{s}")
        j += 1
    return A, B, names


def _fit_predict(trial: dict, train: pd.DataFrame, test: pd.DataFrame, cols: list[str], test_season: int, dummies: bool) -> np.ndarray:
    held = list(_design(train, test, cols, dummies)[:2])
    return _fit_arrays(trial, held, train["y"].to_numpy(float), train["season"].to_numpy(float), test_season)


def _fit_arrays(trial: dict, held: list, y: np.ndarray, season: np.ndarray, test_season: int) -> np.ndarray:
    """The fit and the prediction from the design matrices alone, so a caller can let the tables go first (the same
    arithmetic in the same order as before it was split out of _fit_predict, Dec 3 2026).

    `held` is [A, B] and is emptied here: the matrices are this call's from then on. A ridge fit makes its own copy
    of the training matrix and a weighted one; with the caller still holding the first, three were alive at once,
    and the share refit lost its runner a second time (run 47209184490)."""
    A, B = held
    held.clear()
    w = np.ones(len(y))
    if trial["half_life"]:
        w = 0.5 ** ((test_season - season) / trial["half_life"])
    if A.shape[1] == 0:
        return np.full(len(B), np.average(y, weights=w))
    if trial["family"] == "ridge":
        mu, sd = A.mean(axis=0), A.std(axis=0)
        ok = sd > 0
        # The selection is kept even when every column passes: it sets the matrix's memory layout, and the products
        # below give other last digits on another layout. The scaling is then done in place, on this call's own copy.
        A, B = A[:, ok], B[:, ok]
        for M in (A, B):
            M -= mu[ok]
            M /= sd[ok]
        ym = np.average(y, weights=w)
        held = [A]
        del A, M
        return ym + B @ ridge_beta(held, w, y - ym, trial["params"]["alpha"])
    m = lgb.LGBMRegressor(**GBM_FIXED, **trial["params"], subsample_freq=1, random_state=trial["seed"] * 100003 + trial["number"])
    m.fit(A, y, sample_weight=w)
    return m.predict(B)


def ridge_beta(held: list, w: np.ndarray, r: np.ndarray, alpha: float) -> np.ndarray:
    """The ridge coefficients from the standardized training matrix (`held` is [A] and is emptied: the matrix is this
    call's), the row weights and the centered outcome: solve(A'WA + alpha I, A'W r).

    Memory is the reason this is its own function. The widest share trial's matrix is about 61,000 rows by 11,700
    columns of float64, 5.7 GB. The one-line form held the matrix, its weighted copy and the caller's original through
    the solve (17 GB: the refit lost its 16 GB runner three times, Dec 3 2026). Here two exist while the products are
    taken and none during the solve. Every number is the one-line form's, bit for bit (tests/test_cfb_refit.py):
    the same products of the same arrays, and adding alpha to the diagonal in place is `G + alpha * eye` (the `+= 0.0`
    is that sum's effect on a negative zero off the diagonal)."""
    A = held.pop()
    Aw = A * w[:, None]                        # a copy even when every weight is one: A.T @ A takes another routine, and other last digits
    G = A.T @ Aw
    rhs = Aw.T @ r
    del A, Aw
    G += 0.0
    G[np.diag_indices_from(G)] += alpha
    return np.linalg.solve(G, rhs)


def _release() -> None:
    """Give back what the last fit held. A fitted boosted model and its training matrix are left in reference cycles,
    which Python frees only when its collector next runs: measured on the share rehearsal (run 47263371329), 4.7 GB
    was held before a boosted trial and 12.8 GB after it, and the next ridge trial started from there and went into
    swap. Collecting changes no number. The C library is then asked to return its freed memory (Linux)."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _peak() -> str:
    """The most memory this process has held, for the log (Linux and macOS; nothing elsewhere)."""
    try:
        import resource
        import sys
    except ImportError:
        return ""
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform == "darwin" else 1)
    now = ""
    try:                                       # held now and in swap now (Linux): the peak alone cannot say what a step costs
        with open("/proc/self/status", encoding="utf-8") as f:
            held = {line.split()[0]: int(line.split()[1]) for line in f if line.startswith(("VmRSS:", "VmSwap:"))}
        now = "".join(f", {said} {held[k] / 1e6:.1f} GB" for k, said in (("VmRSS:", "now"), ("VmSwap:", "in swap")) if k in held)
    except OSError:
        pass
    return f", peak {kb / 1e6:.1f} GB{now}"


def predicted_seasons(p: Problem, rows: pd.DataFrame) -> list[int]:
    """The seasons a trial predicts: the test seasons and the INNER seasons before the first of them, on which trials
    are ranked. Earlier seasons are only ever trained on, so predicting them would be work nothing reads."""
    first = max(p.first_train + 1, min(p.test_seasons) - INNER)
    return sorted(int(x) for x in rows["season"].unique() if x >= first)


def walk_forward(p: Problem, trial: dict, rows: pd.DataFrame | None = None) -> pd.Series:
    """The trial's prediction for every row of every predicted season, each season from the seasons before it. Rows
    are `p.rows` unless given (the shuffled-outcome run passes its own)."""
    rows = p.rows if rows is None else rows
    cols = [c for g in trial["groups"] for c in p.groups[g]]
    out = []
    seasons = predicted_seasons(p, rows)
    keep = ["season", "segment", "y", *cols]                                     # only the trial's columns are copied
    for s in seasons:
        # Memory (the share refit with 2026 among its seasons lost its 16 GB runner, Dec 3 2026): each table is taken
        # from `rows` once, with no copy of the whole table between, and the one-model fit lets them go before it runs.
        train, test = rows.loc[(rows["season"] < s) & (rows["season"] >= p.first_train), keep], rows.loc[rows["season"] == s, keep]
        if not trial["segmented"]:
            held = list(_design(train, test, cols, True)[:2])
            y, season, index = train["y"].to_numpy(float), train["season"].to_numpy(float), test.index
            del train, test
            out.append(pd.Series(_fit_arrays(trial, held, y, season, s), index=index))
            _release()
            continue
        if trial["segmented"]:
            for seg, te in test.groupby("segment"):
                tr = train[train["segment"] == seg]
                pred = _fit_predict(trial, tr, te, cols, s, False) if len(tr) >= 30 else np.full(len(te), train["y"].mean())
                out.append(pd.Series(pred, index=te.index))
                del tr
                _release()
        del train, test
    return pd.concat(out).reindex(rows.index[rows["season"].isin(seasons)])


def scores(rows: pd.DataFrame, pred: pd.Series, by: str = "pooled") -> dict[int, float]:
    """A prediction's rank correlation with the outcome, season by season: over the season's rows (`pooled`) or inside
    each segment (`within`)."""
    d = rows.loc[pred.index]
    if by == "within":
        return {int(s): within(g, pred[g.index].to_numpy()) for s, g in d.groupby("season")}
    return {int(s): spearman(pred[g.index].to_numpy(), g["y"].to_numpy()) for s, g in d.groupby("season")}


def select(p: Problem, by_season: dict[int, dict[int, float]], t: int, inner: int = INNER, keep: int = KEEP) -> list[int]:
    """The trials chosen for season t: the best `keep` by mean score over the `inner` seasons before t. Only scores of
    seasons before t are read. Ties and missing scores go by trial number, so the choice is repeatable."""
    seasons = [s for s in range(t - inner, t) if s > p.first_train and any(s in sc for sc in by_season.values())]
    if not seasons:
        raise ValueError(f"season {t} has no earlier season to rank trials on")
    mean = {n: np.nanmean([sc.get(s, np.nan) for s in seasons]) for n, sc in by_season.items()}
    ranked = sorted(mean, key=lambda n: (-(mean[n] if not np.isnan(mean[n]) else -np.inf), n))
    return ranked[:keep]


def paired(rows: pd.DataFrame, a: np.ndarray, b: np.ndarray, rng: np.random.Generator, boot: int = BOOT, by: str = "pooled") -> dict:
    """The edge of prediction a over prediction b in rank correlation with the outcome (`pooled` or `within`), players
    resampled."""
    rows = rows.reset_index(drop=True)
    y = rows["y"].to_numpy(float)
    measure = (lambda idx, v: within(rows.iloc[idx], v[idx])) if by == "within" else (lambda idx, v: spearman(v[idx], y[idx]))
    codes, n = pd.factorize(rows["entity"])[0], rows["entity"].nunique()
    members = [np.flatnonzero(codes == k) for k in range(n)]
    draws = np.empty(boot)
    for i in range(boot):
        pick = np.concatenate([members[k] for k in rng.integers(0, n, n)])
        draws[i] = measure(pick, a) - measure(pick, b)
    everything = np.arange(len(rows))
    return {"est": round(measure(everything, a) - measure(everything, b), 4),
            "ci90": [round(float(np.nanquantile(draws, 0.05)), 4), round(float(np.nanquantile(draws, 0.95)), 4)]}


def overfit_probability(by_block: pd.DataFrame, max_blocks: int = 16) -> dict:
    """The probability the search overfit (combinatorially symmetric cross-validation): over every way of splitting
    the blocks in half, how often the trial that is best on one half is below the median of all trials on the other.
    `by_block`: trials in rows, blocks (a season and position group) in columns, a score in each cell."""
    m = by_block.dropna(axis=1, how="any")
    if m.shape[1] > max_blocks:
        m = m.iloc[:, -max_blocks:]
    if m.shape[1] % 2:
        m = m.iloc[:, 1:]
    k, v = m.shape[1], m.to_numpy(float)
    if k < 4 or len(m) < 4:
        return {"blocks": int(k), "trials": int(len(m)), "pbo": None}
    below = total = 0
    for inside in itertools.combinations(range(k), k // 2):
        outside = [j for j in range(k) if j not in inside]
        best = int(np.argmax(v[:, inside].mean(axis=1)))
        oos = v[:, outside].mean(axis=1)
        rank = (oos < oos[best]).sum() + 0.5 * ((oos == oos[best]).sum() - 1)          # trials it beats out of sample
        below += (rank + 0.5) / len(oos) < 0.5
        total += 1
    return {"blocks": int(k), "trials": int(len(m)), "splits": total, "pbo": round(below / total, 3)}


def check(p: Problem, rows: pd.DataFrame) -> None:
    """A problem that cannot be searched is refused before any trial runs: every test season needs rows, a season to
    train on before its ranking seasons, and at least one predicted season before it to rank trials on."""
    have, predicted = set(int(x) for x in rows["season"].unique()), set(predicted_seasons(p, rows))
    for t in p.test_seasons:
        if t not in have:
            raise ValueError(f"{p.name}: no rows for test season {t}")
        if not [s for s in range(t - INNER, t) if s in predicted]:
            raise ValueError(f"{p.name}: test season {t} has no predicted season before it to rank trials on "
                             f"(first training season {p.first_train}); start the test seasons later")
    unknown = [b for b in p.baselines if b not in rows.columns] + [c for cols in p.groups.values() for c in cols if c not in rows.columns]
    if unknown:
        raise ValueError(f"{p.name}: columns named and not in the rows: {unknown[:8]}")
    leaked = [c for cols in p.groups.values() for c in cols if c in ("y", *p.baselines) or c.startswith("y_")]
    if leaked:
        raise ValueError(f"{p.name}: an outcome or a baseline is listed as an input: {leaked[:8]}")


def run(p: Problem, n_trials: int, seed: int, rows: pd.DataFrame | None = None, log=None) -> dict:
    """One search: `n_trials` trials, the nested selection for every test season, and the result against the baselines.
    Returns the summary (aggregates) and, under "_predictions", the selected prediction for the test rows (row-level: the
    caller keeps it out of anything that is written)."""
    rows = p.rows if rows is None else rows
    check(p, rows)
    trials, preds, by_season = [], {}, {}
    started = time.monotonic()
    for n in range(n_trials):
        t = draw(p, seed, n)
        preds[n] = walk_forward(p, t, rows)
        by_season[n] = scores(rows, preds[n], p.rank_by)
        trials.append({**t, "score_by_season": {str(s): (None if np.isnan(v) else round(v, 4)) for s, v in by_season[n].items()}})
        if log:
            log(f"{p.name} seed {seed} trial {n}: {t['family']} {len(t['groups'])} groups, mean {np.nanmean(list(by_season[n].values())):.4f}, "
                f"{time.monotonic() - started:.0f} s so far{_peak()}")
    chosen, parts = {}, []
    for t in p.test_seasons:
        chosen[t] = select(p, by_season, t)
        idx = rows.index[rows["season"] == t]
        parts.append(pd.concat([preds[n].reindex(idx) for n in chosen[t]], axis=1).mean(axis=1))
    final = pd.concat(parts)
    test = rows.loc[final.index]
    rng = np.random.default_rng(seed)
    f = final.to_numpy()
    yt = test["y"].to_numpy(float)
    res = {"problem": p.name, "space": p.space["name"], "seed": seed, "trials": n_trials, "test_seasons": list(p.test_seasons),
           "rank_by": p.rank_by, "rows": int(len(test)), "players": int(test["entity"].nunique()),
           "selected": {str(t): c for t, c in chosen.items()},
           "selected_r": round(spearman(f, yt), 4), "selected_within": round(within(test, f), 4),
           "by_season": {str(s): round(v, 4) for s, v in scores(rows, final, p.rank_by).items()}, "baselines": {}}
    for b in p.baselines:
        v = test[b].to_numpy(float)
        res["baselines"][b] = {"r": round(spearman(v, yt), 4), "within": round(within(test, v), 4), "edge": paired(test, f, v, rng),
                               "edge_within": paired(test, f, v, rng, boot=max(BOOT // 4, 50), by="within")}
    # The best single trial by its test-season scores: what a search that peeked would have reported.
    peek = max(by_season, key=lambda n: np.nanmean([by_season[n].get(t, np.nan) for t in p.test_seasons]))
    hind = preds[peek].reindex(final.index).to_numpy()
    res["best_trial_in_hindsight_r"] = round(within(test, hind) if p.rank_by == "within" else spearman(hind, yt), 4)
    blocks = {}
    for n in preds:
        d = rows.loc[preds[n].index].assign(pred=preds[n])
        d = d[d["season"].isin(p.test_seasons) | d["season"].isin([t - k for t in p.test_seasons for k in range(1, INNER + 1)])]
        blocks[n] = {f"{int(s)}:{g}": spearman(x["pred"].to_numpy(), x["y"].to_numpy()) for (s, g), x in d.groupby(["season", "segment"]) if len(x) >= 30}
    res["overfit"] = overfit_probability(pd.DataFrame(blocks).T)
    return {"summary": res, "trials": trials, "_predictions": final}


def shuffled(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The same rows with outcomes moved among players of the same season and position group."""
    rng, r = np.random.default_rng(seed), rows.copy()
    y = r["y"].to_numpy(float).copy()
    for _, idx in r.groupby(["season", "segment"]).indices.items():
        y[idx] = y[rng.permutation(idx)]
    r["y"] = y
    return r


def search(p: Problem, n_trials: int, seeds: tuple[int, ...], log=None) -> dict:
    """The search under every seed, and the whole procedure once on shuffled outcomes. The first seed is the search of
    record; the others say how much of its result is the luck of which trials were drawn."""
    runs = [run(p, n_trials, s, log=log) for s in seeds]
    null = run(p, n_trials, seeds[0], rows=shuffled(p.rows, seeds[0]))
    out = combine(runs, null)
    out["_predictions"] = runs[0]["_predictions"]
    return out


def part(p: Problem, n_trials: int, which: str, first_seed: int = 1, log=None) -> dict:
    """One piece of a search, so the pieces can run side by side: `which` is a seed's number, or "shuffled" (the whole
    procedure on shuffled outcomes, under the first seed). Aggregates only: the predictions are dropped here."""
    r = run(p, n_trials, first_seed, rows=shuffled(p.rows, first_seed), log=log) if which == "shuffled" else run(p, n_trials, int(which), log=log)
    return {"part": which, "summary": r["summary"], "trials": r["trials"]}


def combine(runs: list[dict], null: dict) -> dict:
    """A search's result from its pieces: the runs under each seed (the first is the search of record) and the run on
    shuffled outcomes. The same figures whether the pieces ran in one process or in several."""
    main = runs[0]["summary"]
    rank_by = main["rank_by"]
    if len({(r["summary"]["problem"], r["summary"]["trials"], r["summary"]["rows"], r["summary"]["rank_by"]) for r in [*runs, null]}) != 1:
        raise ValueError("the pieces are not of one search: problem, trials, rows or measure differ")
    seeds = [r["summary"]["seed"] for r in runs]
    if len(set(seeds)) != len(seeds) or null["summary"]["seed"] != seeds[0]:
        raise ValueError(f"the pieces' seeds are {seeds} and the shuffled run's is {null['summary']['seed']}")
    key = "selected_within" if rank_by == "within" else "selected_r"
    rs = [r["summary"][key] for r in runs]
    out = {"summary": main, "trials": runs[0]["trials"],
           "seeds": {"seeds": seeds, "measure": rank_by, "selected_r": rs, "spread": round(float(max(rs) - min(rs)), 4)},
           "shuffled": {"selected_r": null["summary"]["selected_r"], "selected_within": null["summary"]["selected_within"],
                        "best_trial_in_hindsight_r": null["summary"]["best_trial_in_hindsight_r"]}}
    # A win smaller than the spread between seeds is a tie.
    for v in main["baselines"].values():
        e = v["edge_within"] if rank_by == "within" else v["edge"]
        v["clear"] = bool(e["ci90"][0] > 0 and e["est"] > out["seeds"]["spread"])
    return out


def check_frozen_rows(p: Problem, vault: pd.DataFrame, before: int | None = None) -> int:
    """What a freeze requires of the rows it is given: no outcome, one season after every season of the problem, the
    problem's columns, no player and segment twice. Returns the season."""
    if "y" in vault.columns and vault["y"].notna().any():
        raise ValueError(f"{p.name}: the rows to freeze carry outcomes; a freeze is written before any is read")
    seasons = [int(x) for x in vault["season"].unique()]
    last = int(p.rows["season"].max()) if before is None else before - 1
    if len(seasons) != 1 or seasons[0] <= last:
        raise ValueError(f"{p.name}: the rows to freeze must be one season after every season of the problem, not {seasons}")
    need = ["entity", "segment", *p.baselines, *[c for cols in p.groups.values() for c in cols]]
    missing = [c for c in need if c not in vault.columns]
    if missing:
        raise ValueError(f"{p.name}: the rows to freeze lack columns the problem uses: {missing[:8]}")
    if vault.duplicated(["entity", "segment"]).any():
        raise ValueError(f"{p.name}: a player and segment appears twice in the rows to freeze")
    return seasons[0]


def freeze(p: Problem, vault: pd.DataFrame, n_trials: int, seed: int, log=None, before: int | None = None,
           season: int | None = None, consume: bool = False) -> dict:
    """The search's procedure applied to a season whose outcomes nobody has read (CFBM-V). `vault` holds that season's
    rows: the same columns as `p.rows`, every outcome missing. The trials are the search's own (same space, seed and
    numbers); they are ranked on the INNER seasons before the vault season, the best KEEP are fitted on every earlier
    season and averaged. Nothing here can read a vault outcome, because there is none in the rows: a frame that
    carries one is refused. Returns the summary (counts and trial numbers) and, under "_predictions", one row a player
    and segment: the prediction and each baseline's value (row-level: the caller stores it privately).

    With `before` (a rehearsal), the problem is cut to the seasons before that one first: no row of that season or a
    later one in `p.rows` is used, only `vault`'s. The table is held twice here (the problem's and the one with the
    frozen rows appended), not once more for each step: the share rehearsal ran a 16 GB runner out of memory.

    `season` names the season when `vault` may hold no row at all (a refit of the fit in December: no portal entry of
    the coming window names a program yet). The trials are still ranked and selected, which is what a served model
    needs; there is nothing to predict. With rows, `season` must be theirs."""
    if before is not None:
        if len(vault) and int(vault["season"].iloc[0]) != before:
            raise ValueError(f"{p.name}: a rehearsal on {before} freezes that season's rows")
        p = dataclasses.replace(p, test_seasons=tuple(t for t in p.test_seasons if t < before))
    if season is not None and not len(vault):
        last = int(p.rows["season"].max()) if before is None else before - 1
        if season != last + 1:
            raise ValueError(f"{p.name}: season {season} does not follow the problem's last season, {last}")
        v = season
    else:
        v = check_frozen_rows(p, vault, before)
        if season is not None and season != v:
            raise ValueError(f"{p.name}: the rows to freeze are season {v}, not {season}")
    earlier = p.rows if before is None else p.rows[p.rows["season"] < before]
    n_known = len(earlier)
    # With no row to freeze the table is the problem's own: appending an empty frame would only risk its column types.
    rows = pd.concat([earlier, vault.assign(y=np.nan)], ignore_index=True) if len(vault) else earlier.reset_index(drop=True)
    del earlier
    if consume:                                                 # the caller is done with the problem's table: hold it once, not twice
        p.rows = rows.iloc[:0]
    q = dataclasses.replace(p, rows=rows, test_seasons=(v,))
    known = rows.iloc[:n_known]                                # the seasons before v, by position: no copy of the table
    if not (known["season"] < v).all():
        raise ValueError(f"{p.name}: a row of season {v} or later is among the rows to learn from")
    check(dataclasses.replace(q, rows=known, test_seasons=(v - 1,)), known)
    by_season, preds = {}, {}
    for n in range(n_trials):
        t = draw(p, seed, n)
        pred = walk_forward(q, t, rows)
        by_season[n] = scores(known, pred[pred.index.isin(known.index)], p.rank_by)
        preds[n] = pred[~pred.index.isin(known.index)]
        if log:
            log(f"{p.name} freeze seed {seed} trial {n}: {t['family']} {'+'.join(t['groups'])} mean {np.nanmean(list(by_season[n].values())):.4f}{_peak()}")
    chosen = select(q, by_season, v)
    idx = rows.index[rows["season"] == v]
    final = pd.concat([preds[n].reindex(idx) for n in chosen], axis=1).mean(axis=1) if len(idx) else pd.Series(dtype=float, index=idx)
    if final.isna().any():
        raise ValueError(f"{p.name}: {int(final.isna().sum())} rows of season {v} have no prediction")
    out = rows.loc[idx, ["entity", "segment", *p.baselines]].assign(prediction=final.to_numpy()).reset_index(drop=True)
    ranked_on = sorted({s for sc in by_season.values() for s in sc if v - INNER <= s < v})
    summary = {"problem": p.name, "space": p.space["name"], "seed": seed, "trials": n_trials, "season": v, "rank_by": p.rank_by,
               "rows": int(len(out)), "players": int(out["entity"].nunique()), "segments": int(out["segment"].nunique()),
               "trained_on": [int(known["season"].min()), int(known["season"].max())], "ranked_on": ranked_on, "selected": chosen,
               "selected_score_on_ranking_seasons": {str(n): round(float(np.nanmean([by_season[n].get(s, np.nan) for s in ranked_on])), 4) for n in chosen},
               "baselines": list(p.baselines)}
    return {"summary": summary, "_predictions": out}


def frozen_bytes(pred: pd.DataFrame) -> bytes:
    """The file of record for a freeze: its rows in a fixed order and number format, so the same predictions always give
    the same bytes. The hash registered in a card is the sha256 of these bytes."""
    d = pred.assign(_e=pred["entity"].astype(str), _s=pred["segment"].astype(str)).sort_values(["_e", "_s"]).drop(columns=["_e", "_s"])
    return d.to_csv(index=False, float_format="%.10g", lineterminator="\n").encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
