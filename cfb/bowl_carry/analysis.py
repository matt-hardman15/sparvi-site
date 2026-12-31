"""Does a bowl win carry into next season? (CFB-BOWL): the teams that won their bowl against the teams that lost, in
the regular season that followed.

    python -m cfb.bowl_carry.analysis      # writes cfb/bowl_carry/output/results.json (aggregates only)

The bowl. A team's first postseason game of a season against an FBS opponent: its bowl, or its first playoff game.
Later playoff rounds are left out, so every team is counted once a season and every game has one winner and one loser.

Known before the bowl, for each team:

    wp      the share of its regular-season games it won (conference title games included)
    elo     its Elo rating going into the bowl, as the data source publishes it: one number for how strong the team was,
            schedule included

The next season: the share of its regular-season games it won (`wp_next`).

The tests.
  gap        winners' next-season share less losers', as it stands.
  paired     the same, game by game: the winner's next season less the loser's, with how far apart the two already were.
  adjusted   the bowl result's coefficient in a least-squares fit of next season's share on this season's share, the
             pre-bowl Elo and whether the bowl was won: what the result says once the team's strength is known.
  margin     the same fit with the bowl's scoring margin in place of the result.
  fade       how far bowl teams as a group fall the next season, winners and losers alike.
Intervals are 90%, from resampling bowl games (both teams of a game stay together).

Seasons: FIT is the bowls after the 2014 to 2023 seasons; CHECK is the bowls after 2024 and 2025, described the same
way and chosen on nowhere. Only aggregates are written; a row of the published scatter is a team-season with no name.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sparvi.config import RAW, ROOT

OUT = ROOT / "cfb" / "bowl_carry" / "output" / "results.json"
FIRST, FIT_LAST, CHECK_LAST = 2014, 2023, 2025      # bowl seasons; each needs the next season's regular season
MIN_GAMES = 8                                       # regular-season games, this season and the next, for a team to count
BOOT, SEED = 2000, 7


def load(seasons: list[int]) -> pd.DataFrame:
    g = pd.concat([pd.read_parquet(RAW / "cfb" / f"games_{s}.parquet") for s in seasons], ignore_index=True)
    return g[g["homePoints"].notna() & g["awayPoints"].notna()]


def long_games(g: pd.DataFrame) -> pd.DataFrame:
    """Two rows a game, one from each side."""
    side = lambda me, opp: g.assign(team=g[f"{me}Team"], cls=g[f"{me}Classification"], opp_cls=g[f"{opp}Classification"],  # noqa: E731
                                    m=g[f"{me}Points"] - g[f"{opp}Points"], elo=g[f"{me}PregameElo"])
    long = pd.concat([side("home", "away"), side("away", "home")], ignore_index=True)
    return long.assign(won=(long["m"] > 0).astype(float))


def team_rows(g: pd.DataFrame) -> pd.DataFrame:
    """One row per team and bowl season: game id, won, margin, pre-bowl Elo, this season's and next season's
    regular-season share of games won."""
    long = long_games(g)
    fbs = long[long["cls"] == "fbs"]
    reg = fbs[fbs["seasonType"] == "regular"].groupby(["season", "team"]).agg(games=("m", "size"), wp=("won", "mean")).reset_index()
    post = fbs[(fbs["seasonType"] == "postseason") & (fbs["opp_cls"] == "fbs")].sort_values(["startDate", "id"])
    bowl = post.groupby(["season", "team"], as_index=False).first()[["season", "team", "id", "won", "m", "elo"]]
    bowl = bowl[bowl.groupby("id")["team"].transform("size") == 2]            # both teams' first postseason game
    nxt = reg.assign(season=reg["season"] - 1).rename(columns={"wp": "wp_next", "games": "games_next"})
    t = bowl.merge(reg, on=["season", "team"]).merge(nxt, on=["season", "team"])
    t = t[(t["games"] >= MIN_GAMES) & (t["games_next"] >= MIN_GAMES) & t["elo"].notna()]
    t = t[t.groupby("id")["team"].transform("size") == 2]                     # a game counts with both teams or not at all
    return t.sort_values(["season", "id", "won"]).reset_index(drop=True)


def _fit(t: pd.DataFrame, last: str) -> np.ndarray:
    x = np.c_[np.ones(len(t)), t["wp"], t["elo"] / 100, t[last]]
    return np.linalg.lstsq(x, t["wp_next"].to_numpy(), rcond=None)[0]


def _stats(t: pd.DataFrame) -> dict:
    w, lo = t[t["won"] == 1].set_index("id"), t[t["won"] == 0].set_index("id")
    lo = lo.loc[w.index]
    b, bm = _fit(t, "won"), _fit(t.assign(m10=t["m"] / 10), "m10")
    return {"gap": float(w["wp_next"].mean() - lo["wp_next"].mean()), "before_gap": float(w["wp"].mean() - lo["wp"].mean()),
            "elo_gap": float(w["elo"].mean() - lo["elo"].mean()), "adjusted": float(b[3]), "wp_coef": float(b[1]), "elo_coef": float(b[2]),
            "margin": float(bm[3]), "fade": float(t["wp_next"].mean() - t["wp"].mean()),
            "winner_better_next": float(((w["wp_next"] - lo["wp_next"]) > 0).mean()), "winner_same_next": float(((w["wp_next"] - lo["wp_next"]) == 0).mean())}


def describe(t: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> dict:
    t = t.reset_index(drop=True)
    est = _stats(t)
    games = [ix.to_numpy() for _, ix in t.groupby("id").groups.items()]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        pick = rng.integers(0, len(games), len(games))
        d = pd.concat([t.iloc[games[i]].assign(id=n) for n, i in enumerate(pick)], ignore_index=True)
        draws.append(_stats(d))
    ci = lambda k: [round(float(np.percentile([d[k] for d in draws], 5)), 3), round(float(np.percentile([d[k] for d in draws], 95)), 3)]  # noqa: E731
    w, lo = t[t["won"] == 1], t[t["won"] == 0]
    side = lambda x: {"teams": int(len(x)), "wp": round(float(x["wp"].mean()), 3), "wp_next": round(float(x["wp_next"].mean()), 3),  # noqa: E731
                      "elo": round(float(x["elo"].mean()), 0), "games_next": round(float(x["games_next"].mean()), 1)}
    return {"games": int(len(games)), "teams": int(len(t)), "winners": side(w), "losers": side(lo),
            **{k: {"est": round(est[k], 3), "ci90": ci(k)} for k in ("gap", "before_gap", "adjusted", "margin", "fade")},
            "elo_gap": round(est["elo_gap"], 1), "wp_coef": round(est["wp_coef"], 3), "elo_coef": round(est["elo_coef"], 3),
            "winner_better_next": round(est["winner_better_next"], 3), "winner_same_next": round(est["winner_same_next"], 3),
            "r_wp": round(float(np.corrcoef(t["wp"], t["wp_next"])[0, 1]), 3), "r_elo": round(float(np.corrcoef(t["elo"], t["wp_next"])[0, 1]), 3)}


def points(t: pd.DataFrame) -> list[list[float]]:
    """The scatter the page draws: [bowl season, share won that season, share won the next, won the bowl]. No names."""
    return sorted([int(r.season), round(float(r.wp), 3), round(float(r.wp_next), 3), int(r.won)] for r in t.itertuples())


def main() -> dict:
    t = team_rows(load(list(range(FIRST, CHECK_LAST + 2))))
    fit, check = t[t["season"] <= FIT_LAST], t[t["season"] > FIT_LAST]
    res = {"seasons": {"first": FIRST, "fit_last": FIT_LAST, "check": [FIT_LAST + 1, CHECK_LAST]}, "min_games": MIN_GAMES, "boot": BOOT, "seed": SEED,
           "fit": describe(fit), "check": describe(check),
           "by_season": [{"season": int(s), "games": int(len(x) // 2), "gap": round(_stats(x)["gap"], 3)} for s, x in t.groupby("season")],
           "points": points(t)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main()
    for k in ("fit", "check"):
        print(k, json.dumps(r[k]))
    print(r["by_season"])
