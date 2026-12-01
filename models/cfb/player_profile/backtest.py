"""PLAYER-PROFILE in the backtest harness: does a player's profile say who will play well next season, better than
his raw numbers and better than a plain average of his last three seasons? (Amended Dec 1, 2026, Matt: until then the
question was asked of players who changed teams only; that test is still reported, see cfb/profile/validate.py.)

Fold (outcome season t): no fitted weights (each season's profile comes from that season's plays alone), so fit only
records the label-permutation seed.
  predict   as of February 1 of season t: the season t-1 profile. For every opponent-adjusted feature and player with
            the feature's minimum: point = shrunk (adjusted, reliability-weighted) value, last_season = raw value,
            three_season = the weighted mean of his raw values in t-1, t-2 and t-3 (THREE_SEASON), all standardized
            within feature. entity_id = "<athlete id>:<feature>"; `player` is the bootstrap block.
  outcome   the season t profile: the opponent-adjusted (unshrunk) value, standardized within feature, for every
            player with the minimum in both seasons, and `move` (mover: his main team in season t differs from
            season t-1; stayer otherwise), the segment the report splits on.
FBS games only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.profile import engine as G
from cfb.profile import events as E

OUTCOME_COLS = ["epa", "yards", "success", "first_down", "td", "complete", "sack", "interception", "explosive",
                "stuffed", "run10", "attempt"]


def _events(loader, s: int, as_of, permute_seed: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    games = loader.load(f"games_{s}", as_of, columns=["id"])
    plays = loader.load(f"plays_{s}", as_of)
    ev = E.plays(plays[plays["gameId"].isin(set(games["id"]))], loader.load(f"play_players_{s}", as_of))
    if permute_seed is not None:     # label permutation: every outcome shuffled across plays of the same opportunity
        rng = np.random.default_rng(permute_seed + s)
        for o in ev["opp"].unique():
            idx = np.flatnonzero(ev["opp"].to_numpy() == o)
            perm = rng.permutation(idx)
            cols = [c for c in OUTCOME_COLS if c in ev]
            ev.loc[idx, cols] = ev.loc[perm, cols].to_numpy()
            # Who got each play is shuffled too (1.1.0): per-team-play features carry usage (a receiver's catch count
            # survives an outcome-only shuffle), so with real player assignments a shuffled-outcome season still
            # predicts the next. With both shuffled, no real player information is left.
            ev.loc[idx, "player_id"] = ev["player_id"].to_numpy()[rng.permutation(idx)]
    ros = loader.load(f"players_roster_{s}", as_of, columns=["id", "position"])
    pos = ros.assign(id=ros["id"].astype(str)).drop_duplicates("id").set_index("id")["position"]
    return ev, pos


# The three-season baseline (registered Dec 1, 2026; fixed, not fitted): a season counts by its opportunities times its
# weight, most recent first, and the feature's minimum number of opportunities at the feature's average is added, so a
# thin record is pulled toward average and a full one barely moves. The weights are the published baseline's
# (review/cfb-models/literature.md, the weighted-mean row), taken as given; no fold was used to choose them.
THREE_SEASON = (5.0, 4.0, 3.0)


def _minimums() -> dict[str, float]:
    return {f["id"]: f["min_n"] for f in G.load_features() if f["adjust"] == "opponent"}


def _all(loader, s: int, as_of, permute_seed: int | None = None) -> pd.DataFrame:
    """Every opponent-adjusted feature of every player in season s, below the feature's minimum too."""
    ev, pos = _events(loader, s, as_of, permute_seed)
    prof = G.season_profile(ev, pos, s)
    return prof[prof["feature"].isin(_minimums())]


def _profile(loader, s: int, as_of, permute_seed: int | None = None) -> pd.DataFrame:
    prof = _all(loader, s, as_of, permute_seed)
    return prof[prof["n"] >= prof["feature"].map(_minimums())]


def three_season(seasons: list[pd.DataFrame]) -> pd.Series:
    """The baseline for the rows of seasons[0] (the latest season, players with the minimum): see THREE_SEASON.
    seasons[k] holds season t-1-k, every player; a season he did not play adds nothing."""
    last = seasons[0]
    key = pd.MultiIndex.from_frame(last[["player_id", "feature"]])
    mins = last["feature"].map(_minimums()).to_numpy(float)
    mean = last.groupby("feature")["raw"].transform("mean").to_numpy(float)
    num, den = mins * mean, mins.copy()
    for w, df in zip(THREE_SEASON, seasons, strict=False):
        d = df.dropna(subset=["raw"]).drop_duplicates(["player_id", "feature"]).set_index(["player_id", "feature"])
        n = d["n"].reindex(key).fillna(0.0).to_numpy(float)
        num += w * n * d["raw"].reindex(key).fillna(0.0).to_numpy(float)
        den += w * n
    return pd.Series(num / den, index=last.index)


def _z(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = out.groupby("feature")[c].transform(lambda v: (v - v.mean()) / v.std())
    return out


def fit(loader, fold, permute_seed: int | None = None) -> dict:
    return {"permute_seed": permute_seed}


def predict(fitted, loader, fold) -> pd.DataFrame:
    t, seed = fold.test_season, fitted["permute_seed"]
    back = [_all(loader, s, fold.decision_date, seed) for s in range(t - 1, t - 1 - len(THREE_SEASON), -1)
            if f"plays_{s}" in loader.tables]
    mins = back[0]["feature"].map(_minimums())
    last = back[0][back[0]["n"] >= mins]
    p = _z(last.assign(three_season=three_season([last, *back[1:]])), ["shrunk", "raw", "three_season"])
    return pd.DataFrame({"entity_id": p["player_id"] + ":" + p["feature"], "point": p["shrunk"], "last_season": p["raw"],
                         "three_season": p["three_season"],
                         "player": p["player_id"], "feature": p["feature"], "team_prev": p["team"]})


def pairs(loader, fold) -> pd.DataFrame:
    """Season t outcome (adjusted, standardized within feature) for every player-feature with the minimum, with the
    season t-1 team, so callers can split movers and stayers."""
    t = fold.test_season
    cur = _z(_profile(loader, t, fold.resolve_after), ["adj", "raw"])
    prev = _profile(loader, t - 1, fold.resolve_after)
    team_prev = prev.drop_duplicates("player_id").set_index("player_id")["team"]
    cur["team_prev"] = cur["player_id"].map(team_prev)
    cur = cur[cur["team_prev"].notna()]
    return cur.assign(entity_id=cur["player_id"] + ":" + cur["feature"], mover=cur["team"] != cur["team_prev"])


def outcome(loader, fold) -> pd.DataFrame:
    d = pairs(loader, fold)
    return pd.DataFrame({"entity_id": d["entity_id"], "y": d["adj"], "move": np.where(d["mover"], "mover", "stayer")})
