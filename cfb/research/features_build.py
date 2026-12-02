"""Build the feature matrices and describe them (CFBM-1a onward).

    python -m cfb.research.features_build                 # every target season: matrices (private) and the catalog
    python -m cfb.research.features_build --invariance 2024   # rebuild one season with every later row scrambled

Matrices go to data/raw/cfb/research/features/features_<t>.parquet (never committed). The catalog,
cfb/research/output/features.json, holds column names and aggregates only: how many features each block and suffix
has, and the share of rows that hold a value, for all players and for skill-position players who were on a roster the
season before. `python -m cfb.research.features_report` writes review/cfb-models/features.md from it.

Target seasons run from FIRST_TARGET to the vault season. The vault season's features use data through the season
before it, as any other target's do; its outcomes are not read anywhere (the loader refuses the dates).
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import pandas as pd

from cfb.research import store
from cfb.research.loader import SEAL
from sparvi.config import RAW, ROOT, cfb

OUT = RAW / "cfb" / "research" / "features"
CATALOG = ROOT / "cfb" / "research" / "output" / "features.json"
FIRST_TARGET = 2017                 # three seasons of record behind the first target (data starts in 2014)
SKILL = ("QB", "RB", "WR", "TE")
EARLY = "02-01"                     # the profile's decision date; the full matrix is as of May 1 (store.Ctx.decision)
# Tables of the target season that a May 1 decision may read: what is filed or signed before the season.
OF_THE_TARGET = ("players_portal_{t}", "players_recruits_{t}", "extra_recruits_juco_{t}")
# The head coaches and coordinators tables hold every season in one file: they stay, and the loader's dates do the work.


def targets() -> list[int]:
    return list(range(FIRST_TARGET, cfb().season + 1))


def block_of(col: str) -> str:
    """The season block a feature comes from; a group that reads the decision date itself has none."""
    b = col.split("_")[1]
    return b if b in store.BLOCKS else "(as of the decision date)"


def describe(x: pd.DataFrame, t: int) -> dict:
    c = store.catalog(x)
    skill = x[x["group"].isin(SKILL) & (x["last_season"] == t - 1)]
    c["block"] = c["feature"].map(block_of)
    c["filled_skill"] = [float(skill[f].notna().mean()) if len(skill) else None for f in c["feature"]]
    by = c.groupby(["group", "block", "suffix"]).agg(n=("feature", "size"), filled=("filled", "mean"), filled_skill=("filled_skill", "mean"))
    return {"rows": int(len(x)), "features": int(len(c)), "skill_rows": int(len(skill)),
            "positions": {k: int(v) for k, v in x["group"].value_counts().sort_index().items()},
            "empty_features": int((c["filled"] == 0).sum()),
            "by_block": [{"group": g, "block": b, "suffix": s, "n": int(r.n), "filled": round(r.filled, 4), "filled_skill": round(r.filled_skill, 4)}
                         for (g, b, s), r in by.iterrows()],
            "names": sorted(c["feature"])}


def warm(ctx: store.Ctx, last: int) -> None:
    """Every block of every season through `last`, one season at a time, letting go of each season's large inputs
    before the next. Left to the groups, a block is made for all seasons before the next block starts, which holds
    every season's plays at once when the cache is empty. With a full cache this only reads the files."""
    store.load_groups()
    for s in range(store.first_season(), last + 1):
        for name in store.BLOCKS:
            store.season_block(ctx, name, s)
        ctx.release(before=s + 1)
        gc.collect()


def build_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = store.Ctx()
    warm(ctx, targets()[-1] - 1)
    res = {}
    for t in targets():
        t0 = time.time()
        x = store.build(t, ctx)
        x.to_parquet(OUT / f"features_{t}.parquet")
        # The profile decides on February 1: only the groups that read the decision date itself differ on that day.
        early = store.Ctx(loader=ctx.loader, decision=EARLY, _memo=ctx._memo)
        dated = sorted(n for n, g in store.GROUPS.items() if g.dated)
        store.build(t, early, groups=dated).to_parquet(OUT / f"features_{t}_dated_{EARLY.replace('-', '')}.parquet")
        (OUT / f"features_{t}_who_{EARLY.replace('-', '')}.parquet").unlink(missing_ok=True)          # the file's name before CFBM-1d
        res[str(t)] = describe(x, t)
        print(f"{t}: {x.shape[0]:,} rows x {res[str(t)]['features']:,} features ({time.time() - t0:.0f}s)", flush=True)
        # Memory: a finished matrix is not held while the next is put together, and the large season inputs go once no
        # later target reads them (units() looks three seasons back, so target t + 1 starts at t - 2).
        del x
        ctx.release(before=t - 2)
        gc.collect()
    names = sorted({n for r in res.values() for n in r["names"]})
    for r in res.values():
        r["missing_names"] = len(set(names) - set(r.pop("names")))
    store.load_groups()
    prior = json.loads(CATALOG.read_text(encoding="utf-8")) if CATALOG.exists() else {}
    CATALOG.write_text(json.dumps({
        "targets": res, "names": names, "seal": str(SEAL.date()),
        "groups": {g.name: g.doc for g in store.GROUPS.values()}, "blocks": {b.name: b.doc for b in store.BLOCKS.values()},
        "invariance": prior.get("invariance", {}),
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {CATALOG.relative_to(ROOT)}: {len(names):,} feature names")


def invariance(t: int) -> None:
    """The saved matrix for t against a rebuild from scratch (no cached block) under two handicaps:

    - every table of season t or later is taken away from the loader, so reading one is an error, not a quiet success
      (except the three a May 1 decision may read: the window's portal entries and the signing classes, by filing date);
    - every row dated after a read's date is overwritten inside the loader (numbers set to a sentinel).

    On finished seasons few rows are dated after the read (the store reads a season after it ends), so the first
    handicap is the one that bites on real data; the planted-leak test on a made-up league (tests/test_cfb_store.py)
    exercises the second. Numbers are compared exactly, text by value. The result goes into the catalog."""
    import re

    import numpy as np
    scrambled = {"rows": 0}

    def scramble(df, avail, as_of):
        late = (avail > as_of).to_numpy()
        if not late.any():
            return df
        scrambled["rows"] += int(late.sum())
        df = df.copy()
        for c in df.select_dtypes("number").columns:
            df[c] = df[c].astype("float64")
            df.loc[late, c] = -9999.0
        return df

    saved = pd.read_parquet(OUT / f"features_{t}.parquet")
    L = store.ResearchLoader(poison=scramble)
    held = len(L.tables)
    allowed = {n.format(t=t) for n in OF_THE_TARGET}
    L.tables = {k: v for k, v in L.tables.items() if k in allowed or not ((m := re.search(r"_(\d{4})$", k)) and int(m.group(1)) >= t)}
    again = store.build(t, store.Ctx(loader=L, cache_dir=None))
    again = again.reindex(index=saved.index, columns=saved.columns) if set(again.columns) == set(saved.columns) else again
    text = [c for c in saved.columns if saved[c].dtype.kind not in "fiu"]
    num = [c for c in saved.columns if c not in text]
    same = (saved.shape == again.shape and list(saved.columns) == list(again.columns) and saved.index.equals(again.index)
            and all((saved[c].astype("object").fillna("") == again[c].astype("object").fillna("")).all() for c in text)
            and np.array_equal(saved[num].to_numpy(float), again[num].to_numpy(float), equal_nan=True))
    cat = json.loads(CATALOG.read_text(encoding="utf-8"))
    cat.setdefault("invariance", {})[str(t)] = {"identical": bool(same), "rows": int(len(saved)), "features": int(saved.shape[1] - 4),
                                                "tables_removed": held - len(L.tables), "reads": len(L.served),
                                                "rows_overwritten": scrambled["rows"]}
    CATALOG.write_text(json.dumps(cat, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"invariance {t}: identical={same} ({len(saved):,} rows, {saved.shape[1] - 4:,} features; {held - len(L.tables)} later tables "
          f"removed, {len(L.served)} reads, {scrambled['rows']:,} later rows overwritten)")
    if not same:
        # Which columns, and on how many rows (names and counts only): enough to find the read that leaked.
        if list(saved.columns) != list(again.columns) or not saved.index.equals(again.index):
            print(f"  columns only in the saved matrix: {sorted(set(saved.columns) - set(again.columns))[:20]}; only in the rebuild: "
                  f"{sorted(set(again.columns) - set(saved.columns))[:20]}; rows {len(saved):,} against {len(again):,}")
        else:
            a, b = saved[num].to_numpy(float), again[num].to_numpy(float)
            bad = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            per = bad.sum(axis=0)
            order = np.argsort(-per)
            print(f"  {int((per > 0).sum())} numeric columns differ, on up to {int(per.max())} rows:")
            one_sided = int((np.isnan(a) != np.isnan(b)).sum())
            with np.errstate(invalid="ignore"):
                rel = np.nanmax(np.where(bad & ~np.isnan(a) & ~np.isnan(b), np.abs(a - b) / np.maximum(np.abs(a), 1e-300), 0.0))
            if not one_sided and rel < 1e-9:
                print(f"  every difference is rounding (largest relative gap {rel:.2g}; no value missing on one side only): the "
                      "blocks behind the saved matrix were made on another machine, not from other data. Rebuild both on one.")
            for j in order[:40]:
                if per[j]:
                    gap = np.nanmax(np.abs(a[bad[:, j], j] - b[bad[:, j], j])) if np.isfinite(a[bad[:, j], j] - b[bad[:, j], j]).any() else float("nan")
                    one_missing = int((np.isnan(a[:, j]) != np.isnan(b[:, j])).sum())
                    print(f"    {num[j]}: {int(per[j])} rows (missing on one side only: {one_missing}; largest gap {gap:.3g})")
            for c in text:
                n = int((saved[c].astype("object").fillna("") != again[c].astype("object").fillna("")).sum())
                if n:
                    print(f"    {c}: {n} rows (text)")
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--invariance", type=int)
    a = ap.parse_args()
    invariance(a.invariance) if a.invariance else build_all()
