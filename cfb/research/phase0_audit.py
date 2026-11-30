"""CFBM-0: sizes for the leakage audit's findings (the audit itself is a reading of every read path; see the report).

    python -m cfb.research.phase0_audit

Counts from the raw files, aggregates only, to cfb/research/output/phase0_audit.json. Each block measures one way a
backtest row can depend on something that was not public on its decision date and that the timestamp and
future-poisoning tests cannot see: those tests check which rows are served, not when a served row's values were
last rewritten by the source.
"""
from __future__ import annotations

import pandas as pd

from cfb.fit.portal import link
from cfb.profile.engine import POSITION_GROUP
from cfb.proj.shares import RECRUIT_POS
from sparvi import io
from sparvi.config import ROOT, cfb

RAW = ROOT / "data" / "raw" / "cfb"
P = RAW / "players"
OUT = ROOT / "cfb" / "research" / "output" / "phase0_audit.json"
FOLDS = range(2021, 2026)                # the registered folds; 2026 is counted for rosters and entries only, no outcome
YARDS = {"QB": ("passing", "YDS"), "RB": ("rushing", "YDS"), "WR": ("receiving", "YDS"), "TE": ("receiving", "YDS")}


def _rd(name: str) -> pd.DataFrame:
    return pd.read_parquet(P / f"{name}.parquet")


def _fbs(s: int) -> set[str]:
    return set(pd.read_parquet(RAW / f"teams_{s}.parquet")["school"])


def recruits() -> dict:
    """The projection's freshmen are the signing class's rows that carry a college athlete id. The id is attached by
    the source after the fact (when he appears on a roster), so the set is not what was public on May 1."""
    out = {}
    for t in [*FOLDS, cfb().season, cfb().season + 1]:
        r = _rd(f"recruits_{t}")
        r = r[(r["year"] == t) & r["committedTo"].isin(_fbs(min(t, cfb().season))) & r["position"].map(RECRUIT_POS).notna()]
        row = {"skill_commits_to_fbs": int(len(r)), "with_athlete_id": round(float(r["athleteId"].notna().mean()), 4) if len(r) else None,
               "by_stars": {str(int(k)): round(float(v), 3) for k, v in r.groupby("stars")["athleteId"].apply(lambda x: x.notna().mean()).items()}}
        if t <= cfb().season and r["athleteId"].notna().any():
            ids = set(_rd(f"roster_{t}")["id"].astype(str))
            row["linked_on_that_seasons_roster"] = round(float(r.loc[r["athleteId"].notna(), "athleteId"].astype("int64").astype(str).isin(ids).mean()), 4)
        out[t] = row
    return out


def portal() -> dict:
    """Entries filed by May 1 and where they went, by filing window. A destination is today's value."""
    out = {}
    for t in [*FOLDS, cfb().season]:
        p = _rd(f"portal_{t}").assign(season=t)
        ros = {s: _rd(f"roster_{s}") for s in (t - 2, t - 1, t)}
        p = link(p, {s: ros[s] for s in (t - 2, t - 1)})
        filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
        rpos = ros[t - 1].assign(pid=ros[t - 1]["id"].astype(str)).drop_duplicates("pid").set_index("pid")["position"]
        p["group"] = p["player_id"].map(rpos).map(POSITION_GROUP).fillna(p["position"].map(POSITION_GROUP))
        e = p[(filed <= pd.Timestamp(f"{t}-05-01")) & p["player_id"].notna() & p["group"].notna()].copy()
        e["spring"] = (filed.loc[e.index] >= pd.Timestamp(f"{t}-04-01")).to_numpy()
        fbs = _fbs(t)
        placed = e[e["destination"].isin(fbs) & (e["destination"] != e["origin"])]
        row = {"skill_entrants_by_may1": int(len(e)), "filed_in_spring_window": round(float(e["spring"].mean()), 4),
               "placed_at_an_fbs_program": int(len(placed)), "placed_filed_in_spring_window": round(float(placed["spring"].mean()), 4),
               "rated": round(float(e["rating"].notna().mean()), 4), "starred": round(float(e["stars"].notna().mean()), 4)}
        # Entrants with no FBS destination who are back on their own school's roster that season: the projection drops
        # them from the returners (they filed) and places them nowhere.
        on_t = set(zip(ros[t]["id"].astype(str), ros[t]["team"], strict=True))
        back = e[~e.index.isin(placed.index) & [(str(i), o) in on_t for i, o in zip(e["player_id"], e["origin"], strict=True)]
                 & e["origin"].isin(fbs)]
        row["returned_to_own_fbs_school"] = int(len(back))
        if t < cfb().season:                             # their production that season (never the vault season)
            st = _rd(f"stats_{t}")
            st = st[st["statType"] == "YDS"].assign(pid=st["playerId"].astype(str), stat=pd.to_numeric(st["stat"], errors="coerce"))
            tot, got = 0.0, 0.0
            for g, (cat, _) in YARDS.items():
                s = st[(st["category"] == cat) & st["team"].isin(fbs)]
                tot += float(s["stat"].sum()) if g != "TE" else 0.0
                got += float(s[s["pid"].isin(set(back.loc[back["group"] == g, "player_id"].astype(str)))]["stat"].sum())
            row["returned_share_of_fbs_yards"] = round(got / tot, 4)
        out[t] = row
    return out


def rosters() -> dict:
    """A roster is an attribute table: the source's current listing, served from September 1. Ids listed on two teams
    in one season are listings rewritten after the fact."""
    out = {}
    for s in range(2017, cfb().season + 1):
        r = _rd(f"roster_{s}")
        r = r[r["position"].map(POSITION_GROUP).notna()].drop_duplicates(["id", "team"])
        out[s] = {"skill_players": int(r["id"].nunique()), "ids_on_two_teams": int((r.groupby("id")["team"].nunique() > 1).sum())}
    return out


def main() -> dict:
    res = {"recruits": recruits(), "portal": portal(), "rosters": rosters()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    io.write_json(OUT, res, indent=1)
    return res


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=0)[:6000])
