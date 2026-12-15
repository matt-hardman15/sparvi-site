"""What the turnover article shows (NFL-TURNOVERS): this season's teams from the pulled play-by-play, beside the past
seasons' results from nfl/turnovers/output/results.json. Called by nfl/export_site_data.py, which writes the file and
the prose numbers.

A team's rates this season are measured from this season's league average. The rule from the analysis says how much of
each gap to expect from here: n / (n + m) of it after n games. What is left over, in points a game at the analysis's
cost of a turnover, is the part of the team's results so far that is not expected to last:

    fade = cost x [(1 - w_take) x (takeaways a game - league) - (1 - w_give) x (giveaways a game - league)]

Positive: turnovers have helped the team's results more than they are expected to from here.
"""
from __future__ import annotations

import json

import pandas as pd

from nfl.turnovers import analysis as A
from sparvi.config import RAW
from sparvi.io import StaleProse

RESULTS = A.OUT


def weight(n: int, m: float) -> float:
    return n / (n + m)


def season_table(tg: pd.DataFrame, sched: pd.DataFrame, teams: list[dict], m: dict, cost: float) -> list[dict]:
    """One row per team this season, most helped first."""
    lg_take, lg_give = float(tg["take"].mean()), float(tg["give"].mean())
    done = sched[sched["result"].notna()]
    rec = {}
    for r in done.itertuples():
        for team, diff in ((r.home_team, r.result), (r.away_team, -r.result)):
            won, lost, tied = rec.get(team, (0, 0, 0))
            rec[team] = (won + (diff > 0), lost + (diff < 0), tied + (diff == 0))
    names = {t["id"]: t["name"] for t in teams}
    rows = []
    for team, x in tg.groupby("team"):
        n = int(len(x))
        take, give = float(x["take"].sum()), float(x["give"].sum())
        dt, dg = take / n - lg_take, give / n - lg_give
        wt, wg = weight(n, m["take"]), weight(n, m["give"])
        won, lost, tied = rec.get(team, (0, 0, 0))
        rows.append({"id": team, "name": names[team], "games": n, "w": int(won), "l": int(lost), "t": int(tied), "take": int(take), "give": int(give),
                     "take_int": int(x["take_int"].sum()), "give_int": int(x["give_int"].sum()),
                     "take_pg": round(take / n, 3), "give_pg": round(give / n, 3),
                     "expected": round(wt * dt - wg * dg, 3), "fade": round(cost * ((1 - wt) * dt - (1 - wg) * dg), 2)})
    return sorted(rows, key=lambda r: (-r["fade"], r["id"]))


def document(season: int, teams: list[dict], raw=RAW) -> dict:
    """turnovers.json. `teams`: the site's NFL teams ({id, name, ...})."""
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    sched = pd.read_parquet(raw / "nfl" / "schedules.parquet")
    sched = sched[(sched["season"] == season) & (sched["game_type"] == "REG")]
    tg = A.team_games(A.plays([season], raw), sched)
    cost = res["value"]["turnover"]
    rows = season_table(tg, sched, teams, res["m"], cost)
    fit, check = res["seasons"]["fit"], res["seasons"]["check"]
    at = lambda part, k: next(c for c in res[part]["cuts"] if c["cut"] == k)  # noqa: E731
    cuts = [{"cut": k, **{side: {"fit": at("fit", k)[side]["kept"], "fit_ci90": at("fit", k)[side]["ci90"],
                                 "check": at("check", k)[side]["kept"], "check_ci90": at("check", k)[side]["ci90"]} for side in A.SIDES}}
            for k in res["cuts"]]
    return {"season": season, "through_week": int(tg["week"].max()), "games": int(len(tg) // 2),
            "fit_label": f"{fit[0]} to {fit[-1]}", "check_label": f"{check[0]} to {check[-1]}", "check_from": check[0],
            "show_cut": res["show_cut"], "cost": cost, "m": res["m"],
            "league": {"take": round(float(tg["take"].mean()), 3), "give": round(float(tg["give"].mean()), 3)},
            "teams": rows, "cuts": cuts,
            "history": {"fields": res["points"]["fields"], "rows": res["points"]["rows"]}}


def numbers(doc: dict) -> dict:
    """The article's prose numbers, and the claims it makes (StaleProse)."""
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    k = res["show_cut"]
    at = lambda part: next(c for c in res[part]["cuts"] if c["cut"] == k)  # noqa: E731
    f, c = at("fit"), at("check")
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    pci = lambda ci: f"{100 * ci[0]:.0f}% to {100 * ci[1]:.0f}%".replace("-", "−")  # noqa: E731
    n1, n2 = lambda v: f"{v:.1f}".replace("-", "−"), lambda v: f"{v:.2f}".replace("-", "−")  # noqa: E731
    ci = lambda x, fmt=n2: f"{fmt(x[0])} to {fmt(x[1])}"  # noqa: E731
    val, m = res["value"], res["m"]
    top, low = doc["teams"][0], doc["teams"][-1]
    wt, wg = weight(k, m["take"]), weight(k, m["give"])
    ex_keep = 0.5 * wt + 0.5 * wg                       # a team +1 a game: half from takeaways, half from giveaways
    pf, pc = f["predict"], c["predict"]
    N = {
        "to_fit_first": str(res["seasons"]["fit"][0]), "to_fit_last": str(res["seasons"]["fit"][-1]),
        "to_check_first": str(res["seasons"]["check"][0]), "to_check_last": str(res["seasons"]["check"][-1]),
        "to_fit_n": str(f["take"]["team_seasons"]), "to_check_n": str(c["take"]["team_seasons"]), "to_fit_games": f"{res['fit']['games']:,}",
        "to_cut": str(k),
        "to_take_kept": pct(f["take"]["kept"]), "to_take_ci": pci(f["take"]["ci90"]), "to_take_kept_check": pct(c["take"]["kept"]), "to_take_check_ci": pci(c["take"]["ci90"]),
        "to_give_kept": pct(f["give"]["kept"]), "to_give_ci": pci(f["give"]["ci90"]), "to_give_kept_check": pct(c["give"]["kept"]), "to_give_check_ci": pci(c["give"]["ci90"]),
        "to_margin_kept": pct(f["margin"]["kept"]), "to_margin_ci": pci(f["margin"]["ci90"]),
        "to_margin_kept_check": pct(c["margin"]["kept"]), "to_margin_check_ci": pci(c["margin"]["ci90"]),
        "to_cost": n1(val["turnover"]), "to_cost_int": n1(val["interception"]), "to_cost_fum": n1(val["fumble"]), "to_cost_n": f"{val['turnovers']:,}",
        "to_rate": n1(res["fit"]["take"]), "to_margin_sd": n2(res["fit"]["margin_sd_full"]),
        "to_next_r": n2(res["next_season"]["r"]), "to_next_ci": ci(res["next_season"]["ci90"]), "to_next_n": str(res["next_season"]["pairs"]),
        "to_m_give": f"{m['give']:.0f}", "to_m_take": f"{m['take']:.0f}", "to_w_give": pct(wg), "to_w_take": pct(wt),
        "to_ex_points": n1(val["turnover"]), "to_ex_keep": n2(ex_keep), "to_ex_keep_points": n1(ex_keep * val["turnover"]),
        "to_pred_give_rule": n2(pc["give"]["rule"]), "to_pred_give_so_far": n2(pc["give"]["so_far"]), "to_pred_give_league": n2(pc["give"]["league"]),
        "to_pred_take_rule": n2(pc["take"]["rule"]), "to_pred_take_so_far": n2(pc["take"]["so_far"]), "to_pred_take_league": n2(pc["take"]["league"]),
        "to_res_fit": n1(f["results"]["turnovers"]), "to_res_fit_ci": ci(f["results"]["turnovers_ci90"], n1),
        "to_res_check": n1(c["results"]["turnovers"]), "to_res_check_ci": ci(c["results"]["turnovers_ci90"], n1),
        "to_res_points": n2(f["results"]["points"]),
        "to_season": str(doc["season"]), "to_week": str(doc["through_week"]),
        "to_top_team": top["name"], "to_top_fade": n1(top["fade"]), "to_top_margin": f"{top['take'] - top['give']:+d}".replace("-", "−"),
        "to_low_team": low["name"], "to_low_fade": n1(abs(low["fade"])), "to_low_margin": f"{low['take'] - low['give']:+d}".replace("-", "−"),
        "to_boot": f"{res['boot']:,}", "to_min_rest": str(res["min_rest"]),
    }
    # Claims the article makes. If one stops holding, rewrite the sentence.
    if not (k == 8 and f["take"]["kept"] < 0.12 and 0.15 <= f["give"]["kept"] <= 0.25):
        raise StaleProse("Turnover article: the title, description and card say 'after eight games', 'almost none' of a takeaway edge and "
                         "'about a fifth' of a giveaway edge; one no longer holds.")
    if not (f["take"]["kept"] < 0.2 and f["take"]["ci90"][0] <= 0.02):
        raise StaleProse("Turnover article: 'a takeaway edge after eight games is not clearly kept at all' no longer holds.")
    if not (f["give"]["ci90"][0] > 0 and f["give"]["kept"] > f["take"]["kept"] and c["give"]["kept"] > c["take"]["kept"] and f["give"]["kept"] < 0.4):
        raise StaleProse("Turnover article: 'giveaways carry over a little, and more than takeaways, in both sets of seasons' no longer holds.")
    if not (c["take"]["kept"] > f["take"]["kept"] and c["give"]["kept"] > f["give"]["kept"] and max(c[s]["kept"] for s in A.SIDES) < 0.45):
        raise StaleProse("Turnover article: 'the later seasons kept more, but still well under half' no longer holds.")
    if not 3.4 <= val["turnover"] <= 4.5:
        raise StaleProse("Turnover article: 'a turnover costs about four points' no longer holds.")
    if not (0 < res["next_season"]["ci90"][0] and res["next_season"]["r"] < 0.3):
        raise StaleProse("Turnover article: 'a weak link from one season's margin to the next' no longer holds.")
    for side in ("take", "give"):
        if not (pc[side]["rule_vs_so_far"]["ci90"][1] < 0 and pf[side]["rule_vs_so_far"]["ci90"][1] < 0):
            raise StaleProse(f"Turnover article: 'the rule beat taking the rate so far at face value' no longer holds ({side}).")
        if not -0.03 < pc[side]["rule_vs_league"]["est"] < 0:
            raise StaleProse(f"Turnover article: 'the rule was only slightly better than the league average' no longer holds ({side}).")
    if not (f["results"]["turnovers_ci90"][0] < 0 < f["results"]["turnovers_ci90"][1] and c["results"]["turnovers_ci90"][0] < 0 < c["results"]["turnovers_ci90"][1]):
        raise StaleProse("Turnover article: 'the results test is too noisy to show the effect either way' no longer holds.")
    if not (m["take"] > 2 * m["give"] > 2 * 17 and wt < 0.1 and 0.1 < wg < 0.3):
        raise StaleProse("Turnover article: the rule's weights after eight games (under a tenth for takeaways, a tenth to three tenths for giveaways) no longer hold.")
    if not (top["fade"] > 0.5 and low["fade"] < -0.5 and top["take"] - top["give"] > 0 > low["take"] - low["give"]):
        raise StaleProse("Turnover article: the most helped and most hurt teams no longer have a positive and a negative margin worth half a point a game.")
    return N
