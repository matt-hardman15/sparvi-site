"""What the close-games article reads (CBB-CLOSE): `close.json` for its explorers, the numbers its sentences print, and
the claims those sentences make. The past seasons come from the analysis's committed results; this season's table is
each team's close-game record so far, from the games the export wrote the same morning. Called by
cbb/export_site_data.py."""
from __future__ import annotations

import json

import pandas as pd

from cbb.close import analysis as A
from sparvi.io import StaleProse

MIN_NOW = 3             # close games so far for a team to be listed this season


def season_label(s: int) -> str:
    return f"{s - 1}–{str(s)[2:]}"


def results() -> dict:
    return json.loads(A.OUT.read_text(encoding="utf-8"))


def close_record(games: list[list], fields: list[str]) -> tuple[int, int]:
    """A team's wins and losses in finished games against Division I opponents decided by the analysis's margin or less."""
    i = {f: n for n, f in enumerate(fields)}
    w = lost = 0
    for g in games:
        if g[i["status"]] != "final" or g[i["opp"]] is None or g[i["pf"]] is None or g[i["pa"]] is None:
            continue
        m = g[i["pf"]] - g[i["pa"]]
        if m != 0 and abs(m) <= A.CLOSE:
            w, lost = w + (m > 0), lost + (m < 0)
    return w, lost


def this_season(ratings: dict, team_games: dict) -> dict:
    """Every rated team's close-game record so far, most one-sided first among teams with MIN_NOW close games or more."""
    rows = []
    for t in ratings["teams"]:
        w, lost = close_record(team_games["teams"].get(str(t["id"]), []), team_games["fields"])
        rows.append({"slug": t["slug"], "team": t["team"], "conf": t["conf"], "w": int(t["w"]), "l": int(t["l"]), "net": float(t["net"]),
                     "cw": int(w), "cl": int(lost)})
    rows.sort(key=lambda r: (-(r["cw"] - r["cl"]), -(r["cw"] + r["cl"]), r["team"]))
    return {"through": team_games["through"], "season": ratings["season"], "min": MIN_NOW, "teams": rows}


def document(ratings: dict, team_games: dict) -> dict:
    """close.json."""
    res = results()
    fit, check = res["fit"], res["check"]
    part = lambda m: {k: m[k] for k in ("r_close", "ci90_close", "r_win", "ci90_win")}  # noqa: E731
    return {
        "fit_label": f"{season_label(res['seasons']['fit'][0])} to {season_label(res['seasons']['fit'][-1])}",
        "check_label": season_label(res["seasons"]["check"]), "check": res["seasons"]["check"],
        "close": res["close"], "min_close_before": res["min_close_before"], "min_close_after": res["min_close_after"],
        "measures": [{"key": k, "fit": part(fit["measures"][k]), "check": part(check["measures"][k])} for k in A.MEASURES],
        "seasons": [{"season": int(s), "label": season_label(int(s)), "teams": v["teams"], "r": v["measures"]["close"]["r_close"]}
                    for s, v in res["by_season"].items()],
        "bands": {"fit": fit["bands"], "check": check["bands"]},
        "points": res["points"],
        "now": this_season(ratings, team_games),
    }


def numbers(doc: dict) -> dict[str, str]:
    """The article's prose numbers, and the claims it makes (StaleProse)."""
    res = results()
    fit, check = res["fit"], res["check"]
    fm, cm = fit["measures"], check["measures"]
    n2 = lambda v: f"{v:.2f}".replace("-", "−")  # noqa: E731
    ci = lambda c: f"{n2(c[0])} to {n2(c[1])}"  # noqa: E731
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    hi_f, mid_f, lo_f = fit["bands"]
    hi_c, _, lo_c = check["bands"]
    now = [t for t in doc["now"]["teams"] if t["cw"] + t["cl"] >= MIN_NOW]
    hot = [t for t in now if t["cw"] / (t["cw"] + t["cl"]) >= A.HIGH]
    cold = [t for t in now if t["cw"] / (t["cw"] + t["cl"]) <= A.LOW]
    through = pd.Timestamp(doc["now"]["through"])
    N = {
        "cl_fit_first": season_label(res["seasons"]["fit"][0]), "cl_fit_last": season_label(res["seasons"]["fit"][-1]),
        "cl_check": season_label(res["seasons"]["check"]),
        "cl_points": str(res["close"]), "cl_min_before": str(res["min_close_before"]), "cl_min_after": str(res["min_close_after"]),
        "cl_min_now": str(MIN_NOW), "cl_boot": f"{res['boot']:,}",
        "cl_teams": f"{fit['teams']:,}", "cl_programs": str(fit["programs"]), "cl_check_teams": str(check["teams"]),
        "cl_share_of_games": pct(fit["close_share_of_games"]),
        "cl_games_before": f"{fit['close_games_before']:.0f}", "cl_games_after": f"{fit['close_games_after']:.0f}",
        "cl_r": n2(fm["close"]["r_close"]), "cl_r_hi": n2(fm["close"]["ci90_close"][1]), "cl_r_ci": ci(fm["close"]["ci90_close"]),
        "cl_check_r": n2(cm["close"]["r_close"]), "cl_check_r_ci": ci(cm["close"]["ci90_close"]),
        "cl_r_rating": n2(fm["rating"]["r_close"]), "cl_r_rating_ci": ci(fm["rating"]["ci90_close"]),
        "cl_rwin_rating": n2(fm["rating"]["r_win"]), "cl_rwin_record": n2(fm["record"]["r_win"]), "cl_rwin_close": n2(fm["close"]["r_win"]),
        "cl_partial": n2(fit["partial"]["close_given_rating_win"]["r"]), "cl_partial_ci": ci(fit["partial"]["close_given_rating_win"]["ci90"]),
        "cl_check_partial": n2(check["partial"]["close_given_rating_win"]["r"]),
        "cl_check_partial_ci": ci(check["partial"]["close_given_rating_win"]["ci90"]),
        "cl_hi_teams": str(hi_f["teams"]), "cl_hi_before": pct(hi_f["before"]["share"]), "cl_hi_after": pct(hi_f["after"]["share"]),
        "cl_hi_after_ci": f"{pct(hi_f['after']['ci90'][0])} to {pct(hi_f['after']['ci90'][1])}",
        "cl_hi_w": f"{hi_f['before']['wins']:,}", "cl_hi_g": f"{hi_f['before']['games']:,}",
        "cl_hi_after_w": f"{hi_f['after']['wins']:,}", "cl_hi_after_g": f"{hi_f['after']['games']:,}", "cl_hi_rating": f"{hi_f['rating']:.1f}",
        "cl_lo_teams": str(lo_f["teams"]), "cl_lo_before": pct(lo_f["before"]["share"]), "cl_lo_after": pct(lo_f["after"]["share"]),
        "cl_lo_after_ci": f"{pct(lo_f['after']['ci90'][0])} to {pct(lo_f['after']['ci90'][1])}",
        "cl_lo_w": f"{lo_f['before']['wins']:,}", "cl_lo_g": f"{lo_f['before']['games']:,}",
        "cl_lo_after_w": f"{lo_f['after']['wins']:,}", "cl_lo_after_g": f"{lo_f['after']['games']:,}",
        "cl_mid_after": pct(mid_f["after"]["share"]),
        "cl_check_hi_before": pct(hi_c["before"]["share"]), "cl_check_hi_after": pct(hi_c["after"]["share"]),
        "cl_check_lo_before": pct(lo_c["before"]["share"]), "cl_check_lo_after": pct(lo_c["after"]["share"]),
        "cl_high": pct(A.HIGH), "cl_low": pct(A.LOW),
        "cl_now_through": f"{through:%B} {through.day}, {through.year}", "cl_now_teams": str(len(now)),
        "cl_now_hot": str(len(hot)), "cl_now_cold": str(len(cold)),
    }
    # Claims the article makes. If one stops holding, rewrite the sentence.
    for name, d in (("the earlier seasons", fit), ("the check season", check)):
        hi, _, lo = d["bands"]
        if not (hi["before"]["share"] > 0.75 and lo["before"]["share"] < 0.25):
            raise StaleProse(f"Close-games article: the bands no longer start far apart in {name}.")
        if not (hi["after"]["share"] < 0.62 and lo["after"]["share"] > 0.42):
            raise StaleProse(f"Close-games article: 'both groups end up near even in close games afterwards' no longer holds in {name}.")
        if not d["measures"]["close"]["r_close"] < 0.15:
            raise StaleProse(f"Close-games article: 'an early close-game record says almost nothing about later close games' no longer holds in {name}.")
        if not d["measures"]["rating"]["r_win"] > d["measures"]["close"]["r_win"] + 0.1:
            raise StaleProse(f"Close-games article: 'the rating says far more about the rest of the season than the close record' no longer holds in {name}.")
    if not hi_f["after"]["ci90"][0] > 0.5 > lo_f["after"]["ci90"][1] - 0.02:
        raise StaleProse("Close-games article: 'a small edge remains for the teams that had won their close games' no longer holds.")
    if not hi_f["rating"] > lo_f["rating"]:
        raise StaleProse("Close-games article: 'the teams that won their close games were the better teams on average' no longer holds.")
    if not fit["measures"]["close"]["ci90_close"][0] > 0 > check["measures"]["close"]["ci90_close"][0]:
        raise StaleProse("Close-games article: 'the link is just clear of zero in the earlier seasons and not in the check season' no longer holds.")
    if not 0.3 < fit["close_share_of_games"] < 0.37:
        raise StaleProse("Close-games article: 'about a third of games are close' no longer holds.")
    if not (hot and cold):
        raise StaleProse("Close-games article: this season's table has no team on one side.")
    return N
