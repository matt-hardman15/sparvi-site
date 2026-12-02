"""Outcomes for the research work (CFBM-N, CFBM-2a): what happened in season t to every player the store has a row for.

A feature row for target season t says what was public on the decision date. This says what then happened in t, from
the finished season's blocks, read through the same sealed loader. A season is an outcome only once it is finished,
and the vault season is refused here in words as well as by the loader's dates: no research code reads a 2026 outcome
before VAULT-1.

    y_on_team     1 if he was on a team in t (a roster row or a box-score line), else 0
    y_stay        1 if that team is the one he was on in t-1; 0 if he was elsewhere or on no team; missing unless he
                  was on a team in t-1
    y_opps        his opportunities of his kind in t (dropbacks, carries or targets), 0 when he had none
    y_share       his share of his team's opportunities of his kind in t; 0 when he was on no team or had no work
    y_eff         his opponent-adjusted efficiency in t (the position's expected-points component, unshrunk), where
                  he had the component's minimum number of opportunities; missing otherwise
    y_at_dst      for a player whose portal entry (filed by the decision date) names a program: 1 if that is his team
                  in t, else 0; missing with no destination
    y_share_dst   the same player's share of that program's work of his kind in t, 0 if he was not there (the fit
                  model's registered outcome); missing with no destination

Share answers "did he have a role"; efficiency answers "how well did he play, given that he played". They are kept
apart on purpose (review/cfb-models/literature.md): share is set by who he joins, and efficiency exists only for
players who had the opportunities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.profile import engine as G
from cfb.research.groups import context as C
from cfb.research.groups import destination as D
from cfb.research.store import Ctx, season_block, units

VAULT = 2026
EFF_ID = {"dropback": "qb_epa", "carry": "rb_epa", "target": "rec_epa"}


class VaultOutcome(RuntimeError):
    pass


def outcomes(ctx: Ctx, t: int) -> pd.DataFrame:
    if t > VAULT or (t == VAULT and not ctx.vault_open):
        raise VaultOutcome(f"season {t} is sealed: its outcomes are read once, at VAULT-1")
    u = units(ctx, t)
    u = u[u["group"].isin(D.OPP_OF)]
    opp = u["group"].map(D.OPP_OF)
    now, before = C.team_in(ctx, t), C.team_in(ctx, t - 1)
    team = pd.Series(u.index.map(now), index=u.index, dtype=object)
    last = pd.Series(u.index.map(before), index=u.index, dtype=object)
    out = pd.DataFrame(index=u.index)
    out["y_on_team"] = team.notna().astype(float)
    out["y_stay"] = (team == last).astype(float).where(last.notna())
    role, prof = season_block(ctx, "role", t), season_block(ctx, "prof", t)
    mins = {f["id"]: float(f["min_n"]) for f in G.load_features()}
    n, share, eff = (pd.Series(np.nan, index=u.index) for _ in range(3))
    for o in D.OPPS:
        pick = (opp != o).to_numpy()
        if f"role_{o}_n" in role.columns:
            n = n.where(pick, role[f"role_{o}_n"].reindex(u.index).to_numpy(float))
            share = share.where(pick, role[f"role_{o}_season_share"].reindex(u.index).to_numpy(float))
        fid = EFF_ID[o]
        if f"prof_{fid}_adj" in prof.columns:
            adj, cnt = prof[f"prof_{fid}_adj"].reindex(u.index), prof[f"prof_{fid}_n"].reindex(u.index)
            eff = eff.where(pick, adj.where(cnt >= mins[fid]).to_numpy(float))
    out["y_opps"], out["y_share"], out["y_eff"] = n.fillna(0.0), share.fillna(0.0), eff
    e = D.entries(ctx, t)
    e = e[e["player_id"].notna() & e["destination"].notna()].drop_duplicates("player_id", keep="last").set_index("player_id")
    dest = e["destination"].reindex(u.index)
    there = (team == dest).astype(float).where(dest.notna())
    out["y_at_dst"] = there
    out["y_share_dst"] = (out["y_share"] * there).where(dest.notna())
    return out
