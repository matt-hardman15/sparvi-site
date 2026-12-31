"""What the bowl article reads (CFB-BOWL): `bowl_carry.json` for its explorers, the numbers its sentences print, and
the claims those sentences make. The past seasons come from the analysis's committed results; this season's table is
each team's bowl (its first postseason game against an FBS opponent) once it is played, from the games the export read
the same day. Called by cfb/export_site_data.py."""
from __future__ import annotations

import json

import pandas as pd

from cfb.bowl_carry import analysis as A
from sparvi.io import StaleProse

GAMES_A_SEASON = 12


def results() -> dict:
    return json.loads(A.OUT.read_text(encoding="utf-8"))


def this_season(games: pd.DataFrame, season: int) -> dict:
    """This season's bowls so far: a row a team, with its regular-season record. `games`: the season's games table. A
    playoff team that had a bye meets an opponent on its second game, so that game is nobody's bowl and neither is listed for it."""
    g = games[games["homePoints"].notna() & games["awayPoints"].notna()]
    long = A.long_games(g)
    opp = pd.concat([g["awayTeam"], g["homeTeam"]], ignore_index=True)
    long = long.assign(opp=opp.to_numpy(), pf=pd.concat([g["homePoints"], g["awayPoints"]], ignore_index=True).to_numpy(),
                       pa=pd.concat([g["awayPoints"], g["homePoints"]], ignore_index=True).to_numpy())
    fbs = long[long["cls"] == "fbs"]
    reg = fbs[fbs["seasonType"] == "regular"].groupby("team").agg(w=("won", "sum"), n=("won", "size"))
    post = fbs[(fbs["seasonType"] == "postseason") & (fbs["opp_cls"] == "fbs")].sort_values(["startDate", "id"])
    bowl = post.groupby("team", as_index=False).first()
    bowl = bowl[bowl.groupby("id")["team"].transform("size") == 2]      # as in the analysis: the first postseason game of both teams
    rows = [{"team": r.team, "opp": r.opp, "pf": int(r.pf), "pa": int(r.pa), "won": bool(r.won), "date": str(pd.Timestamp(r.startDate).date()),
             "w": int(reg.loc[r.team, "w"]), "l": int(reg.loc[r.team, "n"] - reg.loc[r.team, "w"])} for r in bowl.itertuples() if r.team in reg.index]
    rows.sort(key=lambda r: (r["date"], r["team"]))
    return {"season": int(season), "teams": rows}


def document(games: pd.DataFrame, season: int) -> dict:
    """bowl_carry.json."""
    res = results()
    keep = lambda d: {k: d[k] for k in ("games", "teams", "winners", "losers", "gap", "before_gap", "adjusted", "margin", "fade")}  # noqa: E731
    return {"seasons": res["seasons"], "min_games": res["min_games"], "fit": keep(res["fit"]), "check": keep(res["check"]),
            "by_season": res["by_season"], "points": res["points"], "now": this_season(games, season)}


def numbers(doc: dict) -> dict[str, str]:
    """The article's prose numbers, and the claims it makes (StaleProse)."""
    res = results()
    fit, check = res["fit"], res["check"]
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    pts = lambda v: f"{100 * abs(v):.1f}"  # noqa: E731
    span = lambda c: f"{100 * c[0]:.1f} to {100 * c[1]:.1f}".replace("-", "−")  # noqa: E731
    wins = lambda v: f"{GAMES_A_SEASON * v:.1f}"  # noqa: E731
    now = doc["now"]["teams"]
    N = {
        "bc_first": str(res["seasons"]["first"]), "bc_fit_last": str(res["seasons"]["fit_last"]),
        "bc_check_first": str(res["seasons"]["check"][0]), "bc_check_last": str(res["seasons"]["check"][1]),
        "bc_games": str(fit["games"]), "bc_teams": str(fit["teams"]), "bc_check_games": str(check["games"]),
        "bc_min_games": str(res["min_games"]), "bc_boot": f"{res['boot']:,}", "bc_games_a_season": str(GAMES_A_SEASON),
        "bc_win_next": pct(fit["winners"]["wp_next"]), "bc_lose_next": pct(fit["losers"]["wp_next"]),
        "bc_win_before": pct(fit["winners"]["wp"]), "bc_lose_before": pct(fit["losers"]["wp"]),
        "bc_gap": pts(fit["gap"]["est"]), "bc_gap_ci": span(fit["gap"]["ci90"]), "bc_gap_wins": wins(fit["gap"]["est"]),
        "bc_before_gap": pts(fit["before_gap"]["est"]), "bc_elo_gap": f"{fit['elo_gap']:.0f}",
        "bc_adj": pts(fit["adjusted"]["est"]), "bc_adj_ci": span(fit["adjusted"]["ci90"]), "bc_adj_wins": wins(fit["adjusted"]["est"]),
        "bc_margin": pts(fit["margin"]["est"]), "bc_margin_ci": span(fit["margin"]["ci90"]),
        "bc_fade": pts(fit["fade"]["est"]), "bc_fade_ci": span([-fit["fade"]["ci90"][1], -fit["fade"]["ci90"][0]]), "bc_fade_wins": wins(abs(fit["fade"]["est"])),
        "bc_better_next": f"{100 * fit['winner_better_next']:.0f}%", "bc_same_next": f"{100 * fit['winner_same_next']:.0f}%",
        "bc_check_win_next": pct(check["winners"]["wp_next"]), "bc_check_lose_next": pct(check["losers"]["wp_next"]),
        "bc_check_gap": pts(check["gap"]["est"]), "bc_check_gap_ci": span(check["gap"]["ci90"]),
        "bc_check_adj": pts(check["adjusted"]["est"]), "bc_check_adj_ci": span(check["adjusted"]["ci90"]),
        "bc_check_fade": pts(check["fade"]["est"]),
        "bc_now_season": str(doc["now"]["season"]), "bc_now_teams": str(len(now)), "bc_now_games": str(len(now) // 2),
    }
    # Claims the article makes. If one stops holding, rewrite the sentence.
    for name, d in (("the earlier seasons", fit), ("the check seasons", check)):
        if not (d["gap"]["est"] > 0.02 and d["gap"]["ci90"][0] > 0):
            raise StaleProse(f"Bowl article: 'winners did better the next season, clear of chance' no longer holds in {name}.")
        if not 0 < d["adjusted"]["est"] < d["gap"]["est"]:
            raise StaleProse(f"Bowl article: 'part of the gap is the better team winning the bowl' no longer holds in {name}.")
        if not d["fade"]["ci90"][1] < -0.03:
            raise StaleProse(f"Bowl article: 'bowl teams as a group fall back the next season' no longer holds in {name}.")
        if not abs(d["fade"]["est"]) > d["gap"]["est"]:
            raise StaleProse(f"Bowl article: 'the fall is larger than the gap between winners and losers' no longer holds in {name}.")
        if not d["before_gap"]["est"] > 0:
            raise StaleProse(f"Bowl article: 'winners already had the better record' no longer holds in {name}.")
    if not fit["adjusted"]["ci90"][0] > 0 > check["adjusted"]["ci90"][0]:
        raise StaleProse("Bowl article: 'the adjusted gap is clear of zero in the earlier seasons and not in the check seasons' no longer holds.")
    if not 0.2 < GAMES_A_SEASON * fit["adjusted"]["est"] < 0.5:
        raise StaleProse("Bowl article: 'about a third of a win' no longer holds.")
    if not 0.45 < fit["winner_better_next"] < 0.6:
        raise StaleProse("Bowl article: 'the winner had the better next season in a little over half the games' no longer holds.")
    return N
