"""What the New Year's article reads (CBB-NONCONF): `nonconf.json` for its explorers, the numbers its sentences print,
and the claims those sentences make. The past seasons come from the analysis's committed results; this season's table
comes from the ratings the export wrote the same morning. Called by cbb/export_site_data.py.

This season's table is made each morning until January 1 and then kept: from that day the article's question is about
the games still to come, so the table stays as it stood on New Year's morning (or the last morning before it that the
export ran) and says so."""
from __future__ import annotations

import json

import pandas as pd

from cbb.nonconf import analysis as A
from sparvi.io import SchemaError, StaleProse

LABELS = {"record": "Record", "margin": "Scoring margin", "rating": "Sparvi rating", "prior": "Last season's rating"}
GAP = 3                 # places between a team's rank in its conference by record and by rating for it to be listed


def season_label(s: int) -> str:
    return f"{s - 1}–{str(s)[2:]}"


def results() -> dict:
    return json.loads(A.OUT.read_text(encoding="utf-8"))


def this_season(ratings: dict) -> dict:
    """Each team's rank in its conference by record and by rating this morning, for teams with the analysis's minimum
    of games in conferences with its minimum of teams. `gap` is places the record ranks a team above its rating."""
    t = pd.DataFrame(ratings["teams"])
    t["g"] = t["w"] + t["l"]
    t = t[t["g"] >= A.MIN_BEFORE].copy()
    t = t[t.groupby("conf")["id"].transform("size") >= A.MIN_TEAMS].copy()
    t["pct"] = t["w"] / t["g"]
    grp = t.groupby("conf")
    t["gap"] = grp["net"].rank(ascending=False, method="average") - grp["pct"].rank(ascending=False, method="average")
    t["rec_rank"] = grp["pct"].rank(ascending=False, method="min").astype(int)
    t["rate_rank"] = grp["net"].rank(ascending=False, method="min").astype(int)
    t["of"] = grp["id"].transform("size").astype(int)
    t = t.sort_values(["gap", "net", "team"], ascending=[False, True, True])
    rows = [{"slug": r.slug, "team": r.team, "conf": r.conf, "w": int(r.w), "l": int(r.l), "net": float(r.net), "rec_rank": int(r.rec_rank),
             "rate_rank": int(r.rate_rank), "of": int(r.of), "gap": float(r.gap)} for r in t.itertuples()]
    return {"through": ratings["through"], "season": ratings["season"], "frozen": False, "teams": rows}


def document(ratings: dict, on: pd.Timestamp, existing: dict | None) -> dict:
    """nonconf.json. `on`: the morning the export runs for; `existing`: the file as published, or None."""
    res = results()
    cut = A.cut_of(ratings["season"])
    if on <= cut:
        now = this_season(ratings)
    elif existing and existing.get("now", {}).get("season") == ratings["season"]:
        now = {**existing["now"], "frozen": True}
    else:
        raise SchemaError("nonconf.json: January 1 has passed and no table from before it is published to keep")
    fit, check = res["fit"], res["check"]
    part = lambda m: {k: m[k] for k in ("n", "r", "ci90", "r_win")}  # noqa: E731
    return {
        "fit_label": f"{season_label(res['seasons']['fit'][0])} to {season_label(res['seasons']['fit'][-1])}",
        "check_label": season_label(res["seasons"]["check"]), "check": res["seasons"]["check"],
        "min_before": res["min_before"], "min_after": res["min_after"], "gap": GAP,
        "measures": [{"key": k, "label": LABELS[k], "fit": part(fit["measures"][k]), "check": part(check["measures"][k])} for k in A.MEASURES],
        "seasons": [{"season": int(s), "label": season_label(int(s)), "teams": v["teams"], "r": {k: v["measures"][k]["r"] for k in A.MEASURES}}
                    for s, v in res["by_season"].items()],
        "bands": {"fit": fit["bands"], "check": check["bands"]},
        "slope": fit["slope"]["per_point"],
        "points": res["points"],
        "now": now,
    }


def numbers(doc: dict) -> dict[str, str]:
    """The article's prose numbers, and the claims it makes (StaleProse)."""
    res = results()
    fit, check = res["fit"], res["check"]
    fm, cm = fit["measures"], check["measures"]
    n2 = lambda v: f"{v:.2f}".replace("-", "−")  # noqa: E731
    n1 = lambda v: f"{abs(v):.1f}"  # noqa: E731
    ci = lambda c: f"{n2(c[0])} to {n2(c[1])}"  # noqa: E731
    share = lambda a, b: f"{100 * a / b:.0f}%"  # noqa: E731
    fl, cl = fit["leaders"], check["leaders"]
    over_f, mid_f, under_f = fit["bands"]
    over_c, _, under_c = check["bands"]
    now = doc["now"]["teams"]
    over = [t for t in now if t["gap"] >= GAP]
    under = [t for t in now if t["gap"] <= -GAP]
    through = pd.Timestamp(doc["now"]["through"])
    N = {
        "nc_fit_first": season_label(res["seasons"]["fit"][0]), "nc_fit_last": season_label(res["seasons"]["fit"][-1]),
        "nc_check": season_label(res["seasons"]["check"]),
        "nc_teams": f"{fit['teams']:,}", "nc_confs": str(fit["conferences"]), "nc_check_teams": str(check["teams"]), "nc_check_confs": str(check["conferences"]),
        "nc_games_before": f"{fit['games_before']:.0f}", "nc_games_after": f"{fit['games_after']:.0f}",
        "nc_min_before": str(res["min_before"]), "nc_min_after": str(res["min_after"]), "nc_min_teams": str(res["min_teams"]),
        "nc_boot": f"{res['boot']:,}", "nc_gap": str(GAP),
        **{f"nc_r_{k}": n2(fm[k]["r"]) for k in A.MEASURES}, **{f"nc_r_{k}_ci": ci(fm[k]["ci90"]) for k in A.MEASURES},
        **{f"nc_check_r_{k}": n2(cm[k]["r"]) for k in A.MEASURES}, **{f"nc_check_r_{k}_ci": ci(cm[k]["ci90"]) for k in A.MEASURES},
        "nc_rwin_rating": n2(fm["rating"]["r_win"]), "nc_rwin_record": n2(fm["record"]["r_win"]),
        "nc_diff_record": n2(fm["record"]["rating_less"]["diff"]), "nc_diff_record_ci": ci(fm["record"]["rating_less"]["ci90"]),
        "nc_check_diff_record": n2(cm["record"]["rating_less"]["diff"]), "nc_check_diff_record_ci": ci(cm["record"]["rating_less"]["ci90"]),
        "nc_diff_margin": n2(fm["margin"]["rating_less"]["diff"]), "nc_diff_margin_ci": ci(fm["margin"]["rating_less"]["ci90"]),
        "nc_partial_record": n2(fit["partial"]["record_given_rating"]["r"]), "nc_partial_record_ci": ci(fit["partial"]["record_given_rating"]["ci90"]),
        "nc_partial_rating": n2(fit["partial"]["rating_given_record"]["r"]), "nc_partial_rating_ci": ci(fit["partial"]["rating_given_record"]["ci90"]),
        "nc_check_partial_record": n2(check["partial"]["record_given_rating"]["r"]),
        "nc_check_partial_record_ci": ci(check["partial"]["record_given_rating"]["ci90"]),
        "nc_check_partial_rating": n2(check["partial"]["rating_given_record"]["r"]),
        "nc_explained": f"{100 * (1 - fit['unexplained']):.0f}%", "nc_unexplained": f"{100 * fit['unexplained']:.0f}%",
        "nc_miss": n1(fit["spread"]["miss"]), "nc_spread": n1(fit["spread"]["conf_margin"]),
        "nc_slope": n2(fit["slope"]["per_point"]), "nc_slope_ci": ci(fit["slope"]["ci90"]), "nc_slope_ten": n1(10 * fit["slope"]["per_point"]),
        "nc_lead_rating": str(fl["rating"]), "nc_lead_record": str(fl["record"]), "nc_lead_n": str(fl["conferences"]),
        "nc_lead_rating_share": share(fl["rating"], fl["conferences"]), "nc_lead_record_share": share(fl["record"], fl["conferences"]),
        "nc_lead_rating_top3": share(fl["rating_top3"], fl["conferences"]), "nc_lead_record_top3": share(fl["record_top3"], fl["conferences"]),
        "nc_lead_same": share(fl["same_team"], fl["conferences"]),
        "nc_check_lead_rating": str(cl["rating"]), "nc_check_lead_record": str(cl["record"]), "nc_check_lead_n": str(cl["conferences"]),
        "nc_over_teams": str(over_f["teams"]), "nc_over_margin": n1(over_f["d_conf_margin"]), "nc_over_record": f"{100 * over_f['d_record']:.0f}",
        "nc_over_win": f"{100 * abs(over_f['d_conf_win']):.0f}",
        "nc_under_teams": str(under_f["teams"]), "nc_under_margin": n1(under_f["d_conf_margin"]), "nc_under_record": f"{100 * abs(under_f['d_record']):.0f}",
        "nc_under_win": f"{100 * under_f['d_conf_win']:.0f}",
        "nc_check_over_margin": n1(over_c["d_conf_margin"]), "nc_check_under_margin": n1(under_c["d_conf_margin"]),
        "nc_band_share": share(over_f["teams"] + under_f["teams"], fit["teams"]),
        "nc_now_through": f"{through:%B} {through.day}, {through.year}", "nc_now_teams": str(len(now)),
        "nc_now_over": str(len(over)), "nc_now_under": str(len(under)),
    }
    # Claims the article makes. If one stops holding, rewrite the sentence.
    for name, d in (("the earlier seasons", fit), ("the check season", check)):
        m = d["measures"]
        if not m["rating"]["r"] > m["margin"]["r"] > m["record"]["r"] > m["prior"]["r"]:
            raise StaleProse(f"New Year's article: the order rating, scoring margin, record, last season's rating no longer holds in {name}.")
        if not (m["record"]["rating_less"]["ci90"][0] > 0 and m["margin"]["rating_less"]["ci90"][0] > 0):
            raise StaleProse(f"New Year's article: 'the rating's lead over the record and the margin is clear of chance' no longer holds in {name}.")
        if not (d["partial"]["record_given_rating"]["r"] < 0.15 and d["partial"]["rating_given_record"]["r"] > 0.5):
            raise StaleProse(f"New Year's article: 'the record adds almost nothing once the rating is known, and not the reverse' no longer holds in {name}.")
        if not (d["bands"][0]["d_conf_margin"] < -1 and d["bands"][2]["d_conf_margin"] > 1 and d["bands"][0]["d_record"] > 0 > d["bands"][2]["d_record"]):
            raise StaleProse(f"New Year's article: 'teams the record flatters finish below their conference's average, and the reverse' no longer holds in {name}.")
        if not 0.5 < d["slope"]["per_point"] < 0.75:
            raise StaleProse(f"New Year's article: 'a point of rating is worth a little over half a point a game' no longer holds in {name}.")
    if not fm["record"]["r"] - fm["prior"]["r"] < 0.05:
        raise StaleProse("New Year's article: 'the record says little more than last season's rating' no longer holds.")
    if not cm["record"]["r"] - cm["prior"]["r"] > 0.05:
        raise StaleProse("New Year's article: 'in the check season the record was further ahead of last season's rating' no longer holds.")
    if not fit["partial"]["record_given_rating"]["ci90"][0] > 0 > check["partial"]["record_given_rating"]["ci90"][0]:
        raise StaleProse("New Year's article: 'what the record adds is just clear of zero in the earlier seasons and not in the check season' no longer holds.")
    if not 0.35 < fit["unexplained"] < 0.45:
        raise StaleProse("New Year's article: 'about 40% of the differences within a conference are still open' no longer holds.")
    if not (0.45 <= fl["rating"] / fl["conferences"] <= 0.55 and fl["rating"] > fl["record"] and fl["rating_top3"] > fl["record_top3"]):
        raise StaleProse("New Year's article: 'the rating's leader finished on top in about half the conferences, more often than the record's' no longer holds.")
    if not cl["record"] >= cl["rating"]:
        raise StaleProse("New Year's article: 'in the check season the record's leader did at least as well' no longer holds.")
    if not (over and under):
        raise StaleProse("New Year's article: this season's table has no team on one side.")
    return N
