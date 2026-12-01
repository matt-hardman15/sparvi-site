"""Feature reliability (CFBM-1g): before the search, how much of each input is signal and how much of it lasts.

    python -m cfb.research.reliability            # needs the raw tables and a built matrix; writes the aggregate result
    python -m cfb.research.reliability --report   # the report again from the committed result (no data needed)

Three questions, asked of every column of every season block, within position group (the reading's list 1; the method
is Franks et al.'s three properties of a metric, with the simplest honest estimator of each):

  reliability   Is the spread between players real, or the luck of which plays happened? Each block is made twice for a
                season, once from the games with an even id and once from the odd ones, and the two halves are
                correlated across players. A full season is twice a half, so the figure reported is the split-half
                correlation stepped up by the Spearman-Brown formula. A number that comes from a season table and not
                from games cannot be split; it is marked so and not given a figure.
  stability     Does it last? The rank correlation of a player's value in one season with his value the season before.
  redundancy    How many independent things does a group of features hold? The participation ratio of the eigenvalues
                of the columns' correlation matrix: equal to the number of columns when they are unrelated, and to one
                when they all say the same thing.

Nothing here reads an outcome of the vault season: blocks are finished seasons through the last development season,
and the matrix used for redundancy is a target season's features, which hold only earlier data.

What is written is one line a column and position group (correlations and counts). Rows stay where the blocks are.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cfb.research import features_build as FB
from cfb.research import store
from cfb.research.loader import ResearchLoader
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output" / "reliability.json"
DOC = ROOT / "review" / "cfb-models" / "reliability.md"
SPLIT_SEASONS = (2021, 2022, 2023, 2024, 2025)       # seasons whose blocks are made from each half of their games
STABILITY_SEASONS = (2019, 2020, 2021, 2022, 2023, 2024, 2025)   # each against the season before it
REDUNDANCY_TARGET = 2025                             # the matrix whose columns are compared with each other
MIN_N = 40                                           # players (or teams) with a value in both, for a correlation
MIN_FILL = 0.5                                       # a column enters the redundancy count when this share of rows holds it
POSITIONS = ("QB", "RB", "WR", "TE")
GAME_KEYS = ("gameId", "game_id")
GAME_TABLES = re.compile(r"^(games|extra_games_fcs)_\d{4}$")


@dataclass
class HalfLoader(ResearchLoader):
    """The research loader with half the games taken away: every row that belongs to a game is kept only when the
    game's id has the given parity. Season tables are served whole (they cannot be split)."""
    parity: int = 0

    def _dated(self, table: str):
        df, avail = super()._dated(table)
        key = next((k for k in GAME_KEYS if k in df.columns), "id" if GAME_TABLES.match(table) else None)
        if key is None:
            return df, avail
        ids = pd.to_numeric(df[key], errors="coerce")
        keep = ((ids % 2) == self.parity).fillna(False).to_numpy()
        return df[keep].reset_index(drop=True), avail[keep].reset_index(drop=True)


def rank_corr(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    ok = a.notna() & b.notna()
    n = int(ok.sum())
    if n < MIN_N:
        return float("nan"), n
    x, y = a[ok].rank().to_numpy(), b[ok].rank().to_numpy()
    if x.std() == 0 or y.std() == 0:
        return float("nan"), n
    return float(np.corrcoef(x, y)[0, 1]), n


def stepped_up(r: float) -> float:
    """Spearman-Brown: the reliability of the whole from the correlation of its two halves."""
    return float("nan") if np.isnan(r) or r <= -1 else 2 * r / (1 + r)


def groups_of(index_name: str, ids: pd.Index, pos: pd.Series | None) -> dict[str, pd.Index]:
    """Rows by position group for a player block; one group, "team", for a team block."""
    if index_name != "player_id" or pos is None:
        return {"team": ids}
    p = pos.reindex(ids)
    return {g: ids[(p == g).to_numpy()] for g in POSITIONS}


def pooled(parts: list[tuple[float, int]]) -> tuple[float | None, int]:
    """Correlations from several seasons as one: their mean weighted by the rows behind each."""
    parts = [(r, n) for r, n in parts if not np.isnan(r)]
    if not parts:
        return None, 0
    w = np.array([n for _, n in parts], float)
    return float(np.average([r for r, _ in parts], weights=w)), int(w.sum())


def positions(ctx: store.Ctx, s: int) -> pd.Series:
    """player_id -> position group, as the store lists him for the season after s."""
    return store.units(ctx, s + 1)["group"]


def split_half(names: list[str]) -> dict:
    """{block: {column: {group: (r of the two halves, n) per season}}} and which columns cannot be split."""
    full = store.Ctx()
    halves = [store.Ctx(loader=HalfLoader(parity=p), cache_dir=None) for p in (0, 1)]
    out: dict = {b: {} for b in names}
    same: dict = {b: {} for b in names}                 # column -> [seasons it was identical in both halves, seasons seen]
    for s in SPLIT_SEASONS:
        pos = positions(full, s)
        for b in names:
            a, c = (store.season_block(h, b, s) for h in halves)
            for h in halves:
                h._memo.pop(("block", b, s), None)
            ids = a.index.intersection(c.index)
            for col in a.columns.intersection(c.columns):
                x, y = a.loc[ids, col], c.loc[ids, col]
                seen = same[b].setdefault(col, [0, 0])
                seen[1] += 1
                if len(ids) and x.equals(y):
                    seen[0] += 1                       # the same in both halves this season: not made from games
                    continue
                for g, rows in groups_of(store.BLOCKS[b].index, ids, pos).items():
                    out[b].setdefault(col, {}).setdefault(g, []).append(rank_corr(x.reindex(rows), y.reindex(rows)))
        for h in halves:
            h.release(before=s + 1, over=0)
        print(f"split halves {s}", flush=True)
    # Not made from games: identical in both halves in every season (a column that is constant in one small season is not).
    never = {b: {col for col, (eq, n) in cols.items() if n and eq == n} for b, cols in same.items()}
    for b in names:
        for col in never[b]:
            out[b].pop(col, None)
    return {"r": out, "unsplittable": never}


def stability(names: list[str]) -> dict:
    ctx = store.Ctx()
    out: dict = {b: {} for b in names}
    for s in STABILITY_SEASONS:
        pos = positions(ctx, s)
        for b in names:
            now, before = store.season_block(ctx, b, s), store.season_block(ctx, b, s - 1)
            ids = now.index.intersection(before.index)
            for col in now.columns.intersection(before.columns):
                for g, rows in groups_of(store.BLOCKS[b].index, ids, pos).items():
                    out[b].setdefault(col, {}).setdefault(g, []).append(rank_corr(now[col].reindex(rows), before[col].reindex(rows)))
        ctx.release(before=s)
        print(f"stability {s}", flush=True)
    return out


def participation(x: pd.DataFrame) -> tuple[float, int]:
    """The effective number of independent columns, and how many columns went in."""
    x = x.loc[:, x.notna().mean() >= MIN_FILL]
    x = x.loc[:, x.std() > 0]
    if x.shape[1] < 2 or len(x) < MIN_N:
        return float("nan"), int(x.shape[1])
    z = ((x - x.mean()) / x.std()).fillna(0.0).to_numpy()
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(z, rowvar=False)), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum()), int(x.shape[1])


def redundancy() -> dict:
    x = pd.read_parquet(FB.OUT / f"features_{REDUNDANCY_TARGET}.parquet")
    x = x[x["group"].isin(POSITIONS) & (x["last_season"] == REDUNDANCY_TARGET - 1)]
    feats = [c for c in x.columns if c not in ("last_season", "last_team", "position", "group")]
    by_group: dict = {}
    for prefix in sorted({c.split("_", 1)[0] for c in feats}):
        cols = [c for c in feats if c.split("_", 1)[0] == prefix]
        by_group[prefix] = {}
        for pg in POSITIONS:
            eff, n = participation(x.loc[x["group"] == pg, cols])
            by_group[prefix][pg] = {"columns": n, "effective": None if np.isnan(eff) else round(eff, 1), "rows": int((x["group"] == pg).sum())}
    everything = {}
    for pg in POSITIONS:
        eff, n = participation(x.loc[x["group"] == pg, feats])
        everything[pg] = {"columns": n, "effective": None if np.isnan(eff) else round(eff, 1)}
    return {"target": REDUNDANCY_TARGET, "by_group": by_group, "all": everything}


def run() -> dict:
    store.load_groups()
    names = sorted(store.BLOCKS)
    sh, st = split_half(names), stability(names)
    cols = []
    for b in names:
        for col in sorted(set(sh["r"][b]) | set(st[b]) | sh["unsplittable"][b]):
            for g in sorted(set(sh["r"][b].get(col, {})) | set(st[b].get(col, {}))) or ["all"]:
                r, n = pooled(sh["r"][b].get(col, {}).get(g, []))
                s_, m = pooled(st[b].get(col, {}).get(g, []))
                cols.append({"block": b, "column": col, "group": g, "splittable": col not in sh["unsplittable"][b],
                             "reliability": None if r is None else round(stepped_up(r), 3), "n_split": n,
                             "stability": None if s_ is None else round(s_, 3), "n_stability": m})
    return {"split_seasons": list(SPLIT_SEASONS), "stability_seasons": list(STABILITY_SEASONS), "min_n": MIN_N, "min_fill": MIN_FILL,
            "blocks": {b: {"index": store.BLOCKS[b].index, "doc": store.BLOCKS[b].doc} for b in names},
            "columns": cols, "redundancy": redundancy()}


# ---- the report --------------------------------------------------------------------------------------------------------
def _med(v: list[float]) -> str:
    v = [x for x in v if x is not None]
    return f"{float(np.median(v)):.2f}" if v else ""


def report(res: dict) -> str:
    c = pd.DataFrame(res["columns"])
    measured = c[c["reliability"].notna()]
    L = ["# CFB player models: how reliable the inputs are", "",
         "*Written by `python -m cfb.research.reliability` from `cfb/research/output/reliability.json`. Aggregates only.*", "",
         "Before the search, three questions of every column of every season block, within position group: is the spread "
         "between players real or the luck of which plays happened (**reliability**: the block made from each half of a "
         "season's games, the halves correlated and stepped up to a full season); does it last (**stability**: this "
         "season against the one before, same player); and how many independent things a group of features holds "
         "(**redundancy**).", "",
         f"Reliability from seasons {res['split_seasons'][0]} to {res['split_seasons'][-1]}; stability from "
         f"{res['stability_seasons'][0]} to {res['stability_seasons'][-1]}, each against the season before. A correlation needs "
         f"{res['min_n']} players (or teams) with a value on both sides. **{len(c['column'].unique()):,} columns** in "
         f"{len(res['blocks'])} blocks; {int((~c['splittable']).groupby(c['column']).any().sum()):,} come from season tables and "
         "cannot be split into halves.", "",
         "## By block", "",
         "The median over a block's columns and position groups, and the share of its measured columns under one half: "
         "a column under one half is more luck than player.", "",
         "| Block | What it holds | Columns | Reliability (median) | Under 0.5 | Stability (median) |", "|---|---|---|---|---|---|"]
    for b, info in res["blocks"].items():
        d = c[c["block"] == b]
        m = d[d["reliability"].notna()]
        low = f"{(m['reliability'] < 0.5).mean():.0%}" if len(m) else ""
        L.append(f"| `{b}` | {info['doc'].rstrip('.')} | {d['column'].nunique():,} | {_med(list(m['reliability']))} | {low} | "
                 f"{_med(list(d['stability'].dropna()))} |")

    prof = c[(c["block"] == "prof") & c["column"].str.endswith(("_shrunk", "_raw", "_adj"))].copy()
    if len(prof):
        prof["stat"] = prof["column"].str.rsplit("_", n=1).str[1]
        prof["component"] = prof["column"].str.replace(r"^prof_", "", regex=True).str.rsplit("_", n=1).str[0]
        L += ["", "## The profile's components", "",
              "Each component as the profile publishes it (opponent-adjusted and shrunk) beside its raw value: how reliable "
              "within a season and how well it lasts to the next. The reading said volume and style persist and "
              "per-opportunity efficiency, touchdowns and turnovers least; this is that claim in our own data.", "",
              "| Component | Position | Reliability, shrunk | Reliability, raw | Stability, shrunk | Stability, raw |", "|---|---|---|---|---|---|"]
        wide = prof.pivot_table(index=["component", "group"], columns="stat", values=["reliability", "stability"], aggfunc="first")
        wide = wide[wide[("stability", "shrunk")].notna()] if ("stability", "shrunk") in wide.columns else wide
        f = lambda v: "" if v is None or pd.isna(v) else f"{v:.2f}"  # noqa: E731
        for (comp, g), r in wide.sort_values(("stability", "shrunk"), ascending=False).iterrows():
            L.append(f"| `{comp}` | {g} | {f(r.get(('reliability', 'shrunk')))} | {f(r.get(('reliability', 'raw')))} | "
                     f"{f(r.get(('stability', 'shrunk')))} | {f(r.get(('stability', 'raw')))} |")

    L += ["", "## The least reliable columns", "",
          "The thirty measured columns with the lowest reliability (with at least twice the minimum count behind them). "
          "Candidates to shrink harder or to leave out of a search space; nothing is removed by this report.", "",
          "| Block | Column | Position | Reliability | Stability | Players behind it |", "|---|---|---|---|---|---|"]
    for _, r in measured[measured["n_split"] >= 2 * res["min_n"]].sort_values("reliability").head(30).iterrows():
        stab = "" if pd.isna(r["stability"]) else f"{r['stability']:.2f}"
        L.append(f"| `{r['block']}` | `{r['column']}` | {r['group']} | {r['reliability']:.2f} | {stab} | {int(r['n_split']):,} |")

    red = res["redundancy"]
    L += ["", "## Redundancy", "",
          f"From the feature matrix for target season {red['target']} (players on a roster the season before). \"Columns\" "
          f"counts those at least {res['min_fill']:.0%} filled for the position; \"effective\" is how many independent "
          "columns they amount to. The store's thousands of columns are far fewer signals than that.", "",
          "| Feature group | " + " | ".join(f"{pg}: columns | {pg}: effective" for pg in POSITIONS) + " |",
          "|---|" + "---|" * (2 * len(POSITIONS))]
    for g, d in list(red["by_group"].items()) + [("**all groups together**", red["all"])]:
        cells = []
        for pg in POSITIONS:
            v = d.get(pg, {})
            cells += [f"{v.get('columns', 0):,}", "" if v.get("effective") is None else f"{v['effective']:.0f}"]
        L.append(f"| {g if g.startswith('**') else '`' + g + '`'} | " + " | ".join(cells) + " |")

    L += ["", "## Limits", "",
          "- Halves by game id are two random halves of a schedule, not two samples of the same opponents; a number that "
          "depends on who was played is a little less reliable by this measure than it would be against a fixed schedule.",
          "- A count (plays, attempts) is reliable by construction: both halves of a starter's season are large. "
          "Reliability says a number separates players, not that it is useful.",
          "- Stability mixes a player's own change with his team's and his role's. A number can be reliable within a "
          "season and unstable across seasons for good reasons (a new quarterback, a new scheme).",
          "- Columns from season tables (the source's ratings, recruiting, rosters) have no reliability figure here; their "
          "stability is reported.",
          "- These are finished seasons that have been looked at before. Nothing here is a test of a model.", ""]
    return "\n".join(L)


def main() -> None:
    if "--report" in sys.argv:
        DOC.write_text(report(json.loads(OUT.read_text(encoding="utf-8"))), encoding="utf-8", newline="\n")
        print(f"wrote {DOC.relative_to(ROOT)} from {OUT.relative_to(ROOT)}")
        return
    res = run()
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    DOC.write_text(report(res), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)} and {DOC.relative_to(ROOT)}: {len(res['columns']):,} lines")


if __name__ == "__main__":
    main()
