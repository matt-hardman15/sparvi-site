"""What the recent-form article shows (NFL-FORM): this season's teams from the per-game aggregates the site publishes,
beside the past seasons' results from nfl/recent_form/output/results.json. Called by nfl/export_site_data.py, which
writes the file and the prose numbers.

For each team: net EPA per play over its season and over its last four games, the gap between them, and the scoring
margin a game the tested weights expect from here on. Beside it, what its last four games would say on their own.
The weights are the ones fitted on the analysis's FIT seasons, at cuts of 8 to 13 games; later in a season they are
used as they stand.

Until every team has played more than four games there is no "last four" apart from the season, so the table shows the
season before, at its end.
"""
from __future__ import annotations

import json
from pathlib import Path

from nfl.recent_form import analysis as A
from sparvi.io import StaleProse

RESULTS = A.OUT


def season_table(tg, teams: list[dict], w: dict, recent: int = A.RECENT) -> list[dict]:
    """One row per team, the team furthest above its season first."""
    names = {t["id"]: t["name"] for t in teams}
    rows = []
    for team, x in tg.groupby("team", sort=True):
        n = int(len(x))
        last = x[x["g"] > n - recent]
        a, r = A.net(x), A.net(last)
        won, lost = int((x["margin"] > 0).sum()), int((x["margin"] < 0).sum())
        rows.append({"id": team, "name": names[team], "games": n, "w": won, "l": lost, "t": n - won - lost,
                     "all": round(a, 4), "recent": round(r, 4), "gap": round(r - a, 4), "margin": round(float(x["margin"].mean()), 2),
                     "recent_margin": round(float(last["margin"].mean()), 2), "from_week": int(last["week"].min()),
                     "exp": round(w["both"][0] + w["both"][1] * a + w["both"][2] * (r - a), 1),
                     "exp_recent": round(w["recent"][0] + w["recent"][1] * r, 1)})
    return sorted(rows, key=lambda d: (-d["gap"], d["id"]))


def document(season: int, teams: list[dict], data: Path = A.DATA) -> dict:
    """recent_form.json. `teams`: the site's NFL teams ({id, name, ...}); `data`: where the per-game files are."""
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    tg = A.games(season, data)
    if tg.groupby("team").size().min() <= res["recent"]:            # too early for a "last four" apart from the season
        season -= 1
        tg = A.games(season, data)
    fit, check = res["seasons"]["fit"], res["seasons"]["check"]
    keep = ("rows", "team_seasons", "r_all", "r_all_ci90", "r_recent", "r_recent_ci90", "r_diff", "r_diff_ci90", "slope_all", "slope_gap", "slope_gap_ci90", "gap_sd")
    return {"season": season, "through_week": int(tg["week"].max()), "recent": res["recent"], "show_cut": res["show_cut"],
            "fit_label": f"{fit[0]} to {fit[-1]}", "check_label": f"{check[0]} to {check[-1]}", "check_from": check[0],
            "weights": res["weights"], "teams": season_table(tg, teams, res["weights"], res["recent"]),
            "fit": {k: res["fit"][k] for k in keep}, "check": {k: res["check"][k] for k in keep},
            "cuts": [{"cut": f["cut"], "fit": {"r_all": f["r_all"], "r_recent": f["r_recent"]}, "check": {"r_all": c["r_all"], "r_recent": c["r_recent"]}}
                     for f, c in zip(res["fit"]["by_cut"], res["check"]["by_cut"], strict=True)],
            "test": res["test"], "history": res["points"]}


def numbers(doc: dict) -> dict:
    """The article's prose numbers, and the claims it makes (StaleProse)."""
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    f, c, t, w = res["fit"], res["check"], res["test"], res["weights"]
    m = lambda v: f"{v:.2f}".replace("-", "−")                           # noqa: E731
    n1 = lambda v: f"{v:.1f}".replace("-", "−")                          # noqa: E731
    s1 = lambda v: f"{v:+.1f}".replace("-", "−")                         # noqa: E731
    s3 = lambda v: f"{v:+.3f}".replace("-", "−")                         # noqa: E731
    ci = lambda x, fmt=m: f"{fmt(x[0])} to {fmt(x[1])}"                  # noqa: E731
    hot, cold = doc["teams"][0], doc["teams"][-1]
    sd_points = f["gap_sd"] * f["slope_all"]                 # what a one-standard-deviation gap is in points a game, at the season's slope
    N = {
        "form_fit_first": str(res["seasons"]["fit"][0]), "form_fit_last": str(res["seasons"]["fit"][-1]),
        "form_check_first": str(res["seasons"]["check"][0]), "form_check_last": str(res["seasons"]["check"][-1]),
        "form_fit_n": str(f["team_seasons"]), "form_check_n": str(c["team_seasons"]), "form_fit_games": f"{res['games']['fit']:,}",
        "form_cut_first": str(res["cuts"][0]), "form_cut_last": str(res["cuts"][-1]), "form_show_cut": str(res["show_cut"]),
        "form_recent": {4: "four"}.get(res["recent"], str(res["recent"])), "form_min_rest": {4: "four"}.get(res["min_rest"], str(res["min_rest"])),
        "form_r_all": m(f["r_all"]), "form_r_all_ci": ci(f["r_all_ci90"]), "form_r_recent": m(f["r_recent"]), "form_r_recent_ci": ci(f["r_recent_ci90"]),
        "form_r_diff": m(f["r_diff"]), "form_r_diff_ci": ci(f["r_diff_ci90"]),
        "form_r_all_check": m(c["r_all"]), "form_r_recent_check": m(c["r_recent"]), "form_r_diff_check": m(c["r_diff"]), "form_r_diff_check_ci": ci(c["r_diff_ci90"]),
        "form_mae_all": n1(t["all"]), "form_mae_recent": n1(t["recent"]), "form_mae_both": n1(t["both"]), "form_mae_league": n1(t["league"]),
        "form_mae_all_2": m(t["all"]), "form_mae_both_2": m(t["both"]),
        "form_recent_vs_all": m(t["recent_vs_all"]["est"]), "form_recent_vs_all_ci": ci(t["recent_vs_all"]["ci90"]),
        "form_both_vs_all": m(abs(t["both_vs_all"]["est"])), "form_both_vs_all_ci": ci(t["both_vs_all"]["ci90"]),
        "form_gap_sd": f"{f['gap_sd']:.2f}", "form_gap_sd_points": n1(sd_points),
        "form_gap_tenth": n1(0.1 * f["slope_gap"]), "form_gap_tenth_ci": ci([0.1 * v for v in f["slope_gap_ci90"]], n1),
        "form_gap_tenth_check": n1(0.1 * c["slope_gap"]), "form_gap_tenth_check_ci": ci([0.1 * v for v in c["slope_gap_ci90"]], n1),
        "form_sd_keep": n1(f["gap_sd"] * f["slope_gap"]), "form_sd_keep_check": n1(f["gap_sd"] * c["slope_gap"]),
        "form_share_keep": f"{100 * f['slope_gap'] / f['slope_all']:.0f}%", "form_share_keep_check": f"{100 * c['slope_gap'] / c['slope_all']:.0f}%",
        "form_points_per_tenth": n1(0.1 * w["all"][1]),
        "form_season": str(doc["season"]), "form_week": str(doc["through_week"]),
        "form_hot_team": hot["name"], "form_hot_all": s3(hot["all"]), "form_hot_recent": s3(hot["recent"]), "form_hot_exp": s1(hot["exp"]), "form_hot_exp_recent": s1(hot["exp_recent"]),
        "form_cold_team": cold["name"], "form_cold_all": s3(cold["all"]), "form_cold_recent": s3(cold["recent"]), "form_cold_exp": s1(cold["exp"]), "form_cold_exp_recent": s1(cold["exp_recent"]),
        "form_boot": f"{res['boot']:,}",
    }
    # Claims the article makes. If one stops holding, rewrite the sentence.
    if not (res["recent"] == 4 and res["min_rest"] == 4):
        raise StaleProse("Recent form: the title, description, chart labels and card say 'last four games'; the window changed.")
    if not (f["r_all"] > f["r_recent"] and f["r_diff_ci90"][0] > 0):
        raise StaleProse("Recent form: 'the whole season went with the rest of the season more closely than the last four games, clearly' no longer holds on the fitted seasons.")
    if not (c["r_all"] > c["r_recent"] and c["r_diff"] < f["r_diff"] and c["r_diff_ci90"][0] <= 0):
        raise StaleProse("Recent form: 'in the later seasons the season still led, by less, with an interval that reaches zero' no longer holds.")
    if not (f["slope_gap_ci90"][0] < 0 < f["slope_gap_ci90"][1] and c["slope_gap_ci90"][0] > 0 and c["slope_gap"] > f["slope_gap"]):
        raise StaleProse("Recent form: 'no extra weight on recent games in the fitted seasons, a little in the later ones' no longer holds.")
    if not (f["slope_gap"] / f["slope_all"] < 0.3 and c["slope_gap"] / c["slope_all"] < 0.3 and f["gap_sd"] * c["slope_gap"] < 1 and sd_points > 2):
        raise StaleProse("Recent form: 'well under a third of a hot stretch stays; under a point a game of a three-point one' no longer holds.")
    if not (t["recent"] > t["all"] and t["recent_vs_all"]["ci90"][0] <= 0 and abs(t["both_vs_all"]["est"]) < 0.1
            and t["both_vs_all"]["ci90"][0] < 0 < t["both_vs_all"]["ci90"][1] and t["all_vs_league"]["ci90"][1] < 0):
        raise StaleProse("Recent form: the test's reading (the last four alone missed by more, not clearly; adding them to the season changed "
                         "nothing measurable; the season clearly beat the league average) no longer holds.")
    if not (hot["gap"] > 0.03 and cold["gap"] < -0.03):
        raise StaleProse("Recent form: the first and last teams of the table are no longer clearly above and below their seasons.")
    return N
