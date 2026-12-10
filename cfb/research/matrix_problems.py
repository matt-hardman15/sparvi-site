"""The projection's and the fit's search problems (CFBM-3b, 3c), built from the feature matrices and the outcomes.

Three problems, each a row a player and an outcome season, each with the baselines a search must beat:

  share   Does he have a role next season? Every skill-position player on a team last season; the outcome is his share
          of his team's work of his kind (zero if he had none or was on no team). Baselines: `continues` (last season's
          share), `three_season` (his last three shares weighted 5, 4, 3), and `translated` (for a player whose portal
          entry names a program, the share the level translation expects there; otherwise last season's share).
  fit     For a player whose portal entry names a program: his share of that program's work (zero if he was not
          there). The fit model's registered outcome. Baselines: `share_before`, `translated`, and `room` (his
          translated share as a part of everyone expected in that program's room).
  share_back  The share problem on players who were on the same team next season and had not filed a portal entry by
          the decision date (SHARE-LEVEL, Dec 9 2026): his share given that he is back. Same outcome and baselines.
  stay    Is he on the same team next season? Baselines: `no_entry` (he has not entered the portal) and `eligibility`
          (seasons he has left).

Share across a move is not expected to carry (Matt, Dec 1 2026): that is why `continues` is a baseline to beat and
not the model.

Feature groups are the store's blocks and groups, one group a block, so a trial takes a block or leaves it; `core` is
the few columns every trial has. The weak blocks the reliability audit found (the situational splits, the source's
game-by-game points) are groups like any other: in or out is the search's choice.
"""
from __future__ import annotations

import dataclasses
import re

import numpy as np
import pandas as pd

from cfb.research import features_build as FB
from cfb.research import store, targets
from cfb.research.groups import context as C
from cfb.research.groups import destination as D
from cfb.research.search import Problem

FIRST_OUTCOME = 2018
TEST = (2022, 2023, 2024, 2025)
FIT_FIRST = 2021                       # the first window with portal entries
KIND = {"QB": "dropback", "RB": "carry", "WR": "target", "TE": "target"}
META = ("last_season", "last_team", "position", "group")
SHARE_WEIGHTS = (5.0, 4.0, 3.0)
# Trials are ranked inside a position group. The first fit search, ranked on the pooled measure, scored +0.25 pooled on
# outcomes shuffled within season and position group (and -0.04 within): position groups differ in share (one
# quarterback takes most of the dropbacks, a receiver a fraction of the targets), and the pooled measure pays a model
# for knowing a player's position.
RANK_BY = "within"


def group_of(col: str, blocks: set[str]) -> str:
    """The feature group a matrix column belongs to: its store group, and inside `own` and `ctx` its block."""
    parts = col.split("_")
    if parts[0] in ("own", "ctx", "src") and len(parts) > 1 and parts[1] in blocks:
        return f"{parts[0]}_{parts[1]}"
    return parts[0]


def by_kind(x: pd.DataFrame, template: str) -> np.ndarray:
    v = np.full(len(x), np.nan)
    for pg, kind in KIND.items():
        c = template.format(kind=kind)
        if c in x.columns:
            v = np.where((x["group"] == pg).to_numpy(), x[c].to_numpy(float), v)
    return v


def season_frame(ctx: store.Ctx, t: int, with_outcomes: bool = True, features=None) -> pd.DataFrame:
    """Outcome season t: the matrix's rows for the skill positions, the derived core columns and the outcomes. Without
    outcomes (the season to freeze: nothing of it is read but what was known before it), the `y_` columns are absent.
    `m_last` and `m_dst` say which rows a problem holds, from what is known before the season: he was on a team's roster
    last season; his portal entry names a destination."""
    x = pd.read_parquet((features or FB.OUT) / f"features_{t}.parquet")       # `features`: a refit's own folder
    x = x[x["group"].isin(KIND)]
    feats = [c for c in x.columns if c not in META]
    d = x[feats].astype("float32")
    d["share_l1"] = np.nan_to_num(by_kind(x, "own_role_{kind}_season_share_l1"))
    for k in (2, 3):
        d[f"share_l{k}"] = by_kind(x, f"own_role_{{kind}}_season_share_l{k}")
    w = np.array(SHARE_WEIGHTS)
    s = np.column_stack([d["share_l1"], d["share_l2"], d["share_l3"]]).astype(float)
    have = ~np.isnan(s)
    d["share_three"] = np.nansum(s * w, axis=1) / np.where(have.any(axis=1), (have * w).sum(axis=1), 1.0)
    d["on_team_last_season"] = (x["last_season"] == t - 1).to_numpy(float)
    before = C.team_in(ctx, t - 1)
    d["m_last"] = pd.Series(x.index.map(before), index=x.index, dtype=object).notna().to_numpy(float)
    e = D.entries(ctx, t)
    e = e[e["player_id"].notna() & e["destination"].notna()]
    d["m_dst"] = x.index.isin(e["player_id"]).astype(float)
    if with_outcomes:
        d = pd.concat([d, targets.outcomes(ctx, t).reindex(x.index)], axis=1)
    return d.assign(season=t, entity=x.index.to_numpy(), segment=x["group"].to_numpy())


def frames(last_outcome: int = TEST[-1], first: int = FIRST_OUTCOME, ctx: store.Ctx | None = None) -> pd.DataFrame:
    store.load_groups()
    ctx = ctx or store.Ctx()
    parts = []
    for t in range(first, last_outcome + 1):
        parts.append(season_frame(ctx, t))
        ctx.release(before=t, over=0)
    return pd.concat(parts, ignore_index=True)


def groups(d: pd.DataFrame, core: list[str], leave_out: tuple[str, ...] = (), baselines: tuple[str, ...] = ()) -> dict[str, list[str]]:
    blocks = set(store.BLOCKS)
    skip = set(core) | set(baselines) | {"y", "season", "entity", "segment", "on_team_last_season", "share_l1", "share_l2", "share_l3", "share_three",
                                         "m_last", "m_dst"}
    out: dict[str, list[str]] = {"core": list(core)}
    for c in d.columns:
        if c in skip or c.startswith("y_") or not re.match(r"^[a-z]+_", c):
            continue
        g = group_of(c, blocks)
        if g in leave_out or not d[c].notna().any():
            continue
        out.setdefault(g, []).append(c)
    return out


def _share_cols(r: pd.DataFrame) -> pd.DataFrame:
    r["continues"], r["three_season"] = r["share_l1"], r["share_three"]
    r["translated"] = r["dst_trn_share_w5_expected"].astype(float).fillna(r["share_l1"]) if "dst_trn_share_w5_expected" in r.columns else r["share_l1"]
    return r


def _fit_cols(r: pd.DataFrame) -> pd.DataFrame:
    r["share_before"] = r["share_l1"]
    r["translated"] = r["dst_trn_share_w5_expected"].astype(float).fillna(r["share_l1"])
    r["room"] = r["dst_room_trn_norm_share"].astype(float).fillna(r["translated"])
    return r


def _stay_cols(r: pd.DataFrame, elig_median: float | None = None) -> pd.DataFrame:
    r["no_entry"] = 1.0 - r["who_portal_in"].astype(float).fillna(0.0)
    e = r["who_elig_left"].astype(float)
    r["eligibility"] = e.fillna(e.median() if elig_median is None else elig_median)
    return r


# Which rows of a season each problem holds, from what is known before the season. For a finished season this is the
# same set as "the outcome exists" (the freeze job checks that on the last finished season before it writes anything).
def _no_entry(d: pd.DataFrame) -> pd.Series:
    return d["who_portal_in"].astype(float).fillna(0.0) == 0


MEMBER = {"share": lambda d: d["on_team_last_season"] == 1,
          "share_back": lambda d: (d["on_team_last_season"] == 1) & _no_entry(d),
          "fit": lambda d: (d["m_dst"] == 1) & (d["season"] >= FIT_FIRST),
          "stay": lambda d: (d["on_team_last_season"] == 1) & (d["m_last"] == 1)}
COLS = {"share": _share_cols, "share_back": _share_cols, "fit": _fit_cols, "stay": _stay_cols}


def vault_rows(name: str, season: int, ctx: store.Ctx | None = None, features=None) -> pd.DataFrame:
    """The rows of `name` for a season, built without reading any of its outcomes: for the freeze."""
    store.load_groups()
    d = season_frame(ctx or store.Ctx(), season, with_outcomes=False, features=features)
    return COLS[name](d[MEMBER[name](d)].reset_index(drop=True))


def share(d: pd.DataFrame) -> Problem:
    r = d[(d["on_team_last_season"] == 1) & d["y_share"].notna()].reset_index(drop=True)
    r["y"] = r["y_share"]
    r = _share_cols(r)
    base = ["continues", "three_season", "translated"]
    return Problem("share", r, groups(r, ["share_l1", "share_l2", "share_l3"], baselines=tuple(base)), base,
                   test_seasons=tuple(t for t in TEST if t <= r["season"].max()), first_train=FIRST_OUTCOME, rank_by=RANK_BY)


def share_back(d: pd.DataFrame) -> Problem:
    """`share` on the players who were back with no entry filed: the rows of cfb/research/share_back.py `back`, the
    problem its registered test froze (models/cfb/player_share/card.yml `clean_test`)."""
    r = d[(d["on_team_last_season"] == 1) & (d["y_stay"] == 1) & _no_entry(d)]
    return dataclasses.replace(share(r), name="share_back")


def fit(d: pd.DataFrame) -> Problem:
    r = d[d["y_share_dst"].notna() & (d["season"] >= FIT_FIRST)].reset_index(drop=True)
    r["y"] = r["y_share_dst"]
    r = _fit_cols(r)
    base = ["share_before", "translated", "room"]
    # The first window is only ever trained on, and the second is the first that can be predicted; trials for a test
    # season are ranked on a predicted season before it, so the first test season is the third window.
    return Problem("fit", r, groups(r, ["share_l1", "dst_trn_share_w5_expected", "dst_room_trn_norm_share", "dst_class_change"], baselines=tuple(base)),
                   base, test_seasons=tuple(t for t in TEST if t >= FIT_FIRST + 2 and t <= r["season"].max()), first_train=FIT_FIRST, rank_by=RANK_BY)


def stay(d: pd.DataFrame) -> Problem:
    r = d[d["y_stay"].notna() & (d["on_team_last_season"] == 1)].reset_index(drop=True)
    r["y"] = r["y_stay"]
    r = _stay_cols(r)
    # A destination is known only for a player who has entered, and the source shows it in hindsight: the destination
    # group and the new signals that read it would hand the model the answer.
    base = ["no_entry", "eligibility"]
    return Problem("stay", r, groups(r, ["share_l1", "who_portal_in", "who_elig_left", "who_roster_seasons"], leave_out=("dst", "nov"), baselines=tuple(base)),
                   base, test_seasons=tuple(t for t in TEST if t <= r["season"].max()), first_train=FIRST_OUTCOME, rank_by=RANK_BY)


BUILDERS = {"share": share, "share_back": share_back, "fit": fit, "stay": stay}


def build(name: str) -> Problem:
    return BUILDERS[name](frames())
