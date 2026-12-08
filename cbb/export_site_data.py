"""College basketball site data (CBB-PAGES-1): the ONLY thing that writes site/data/cbb/*.json and
site/_generated/cbb.yml.

    python cbb/export_site_data.py           # run each morning by .github/workflows/cbb.yml, after the pull

Writes:
    site/data/cbb/ratings.json   every Division I team's rating this morning: net, offense, defense, tempo, record
    site/data/cbb/meta.json      the season, the date the ratings run through, league terms, the model's version and state
    site/data/cbb/teams.json     every Division I team: id, page slug, name, conference (CBB-PAGES-1b)
    site/data/cbb/team_games.json  each team's games this season: date, opponent, site and, once final, the score
    site/data/cbb/three_point.json  the three-point luck article (CBB-3PT): each team's three-point rate so far, for and
                                 against, the rate expected from here, and the points per game not expected to continue;
                                 with the past seasons' results from cbb/three_point_luck/output/results.json
    site/data/cbb/graded.json    the live record (CBB-PAGES-2, cbb/graded.py): the ledger's resolved forecasts against their
                                 baselines, overall, by month and by game type; the favorite's chance against how often
                                 it won; the record day by day; the closing line as two averages over the same games;
                                 and the registered backtest's numbers, labeled as a backtest
    site/_generated/cbb.yml      every number quoted in basketball prose
    site/data/status/cbb.json    the data checks' result for /status/ (check names, pass or fail, row counts: no data),
                                 copied from where ingest/cbb/checks.py writes it beside the raw files

The ratings are the published team rating's (cbb/ratings/daily.py `morning`): this season's counted games before today,
with last season's final ratings as the prior. Only our own ratings, team names, conferences and win-loss records are
written, and for the three-point article each team's season-to-date three-point rates and attempts per game: no box
scores, no lines, none of the source's ratings (no raw data in site/ or the repo). The live record holds averages over
games and no game's forecast, score or line.

    python cbb/export_site_data.py --graded  # the live record alone (it needs only the ledger and this season's lines)
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from backtest.asof import Loader
from backtest.gate import require_passing
from cbb import graded as G
from cbb.ratings import daily as D
from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.three_point_luck import analysis as TP
from sparvi import ledger, registry
from sparvi.config import RAW, ROOT, cbb
from sparvi.io import SchemaError, StaleProse, write_json, write_numbers
from sparvi.urls import slug

MODEL = "cbb_team_rating"
OUT = ROOT / "site" / "data" / "cbb"
DEV = ROOT / "cbb" / "ratings" / "output" / "development.json"
TP_RESULTS = ROOT / "cbb" / "three_point_luck" / "output" / "results.json"
MIN_TEAMS = 300
TP_MIN_GAMES = 4          # counted games before a team is listed in the three-point article


def records(loader, season: int, as_of, on: pd.Timestamp) -> pd.DataFrame:
    """Wins and losses in every final game before game day `on` (all opponents, not only the games the ratings count).
    A final game the source lists without a score (0-0, seen for a few games against teams outside Division I) is in
    neither column."""
    g = loader.load(f"cbb_games_{season}", as_of, columns=["id", "startDate", "status", "homeTeamId", "awayTeamId", "homePoints", "awayPoints"])
    g = g[g["status"].eq("final") & g["homePoints"].notna() & g["awayPoints"].notna() & g["homePoints"].ne(g["awayPoints"])
          & (M.game_day(g["startDate"]) < on)].drop_duplicates("id")
    home = pd.DataFrame({"team": g["homeTeamId"], "w": g["homePoints"] > g["awayPoints"]})
    away = pd.DataFrame({"team": g["awayTeamId"], "w": g["awayPoints"] > g["homePoints"]})
    x = pd.concat([home, away])
    return x.groupby("team")["w"].agg(w="sum", n="size").assign(l=lambda d: d["n"] - d["w"]).drop(columns="n").astype(int).reset_index()


def team_list(loader, season: int, as_of) -> pd.DataFrame:
    """Division I teams with the slug of their page (/cbb/teams/<slug>/). A slug is the school's name; two schools that
    would share one stop the export (a published URL never changes, so this has to be settled by hand)."""
    t = loader.load(f"cbb_teams_{season}", as_of, columns=["id", "school", "conference"])
    t = t[t["conference"].notna()].drop_duplicates("id").sort_values("school").reset_index(drop=True)
    t["slug"] = t["school"].map(slug)
    dup = t[t["slug"].duplicated(keep=False)]
    if len(dup) or (t["slug"].str.len() < 2).any():
        raise SchemaError(f"cbb teams: page slugs are not unique or are empty: {sorted(dup['school'])[:6]}")
    return t


def team_games(loader, season: int, as_of, teams: pd.DataFrame, on: pd.Timestamp) -> dict:
    """{team id: [[game day, opponent id or None, opponent name, 'H' | 'A' | 'N', status, points for, points against], ...]}
    for every game on the schedule (any opponent), in date order; status is final, scheduled, postponed or "no score"
    (played, but the source has no score). A score is shown once the game is final and was
    played before game day `on`, the same games the records and ratings run through."""
    cols = ["id", "startDate", "status", "neutralSite", "homeTeamId", "homeTeam", "awayTeamId", "awayTeam", "homePoints", "awayPoints"]
    g = loader.load(f"cbb_games_{season}", as_of, columns=cols).drop_duplicates("id")
    g = g[g["status"].isin(["final", "scheduled", "in_progress", "postponed"])].assign(day=M.game_day(g["startDate"]))
    g = g.sort_values(["day", "startDate", "id"])
    known = set(teams["id"])
    out: dict[int, list] = {int(t): [] for t in teams["id"]}
    for r in g.itertuples():
        played = r.status == "final" and r.day < on
        final = played and pd.notna(r.homePoints) and pd.notna(r.awayPoints) and r.homePoints != r.awayPoints
        neutral = bool(r.neutralSite) if pd.notna(r.neutralSite) else False
        for me, opp, opp_name, site, pf, pa in ((r.homeTeamId, r.awayTeamId, r.awayTeam, "N" if neutral else "H", r.homePoints, r.awayPoints),
                                                (r.awayTeamId, r.homeTeamId, r.homeTeam, "N" if neutral else "A", r.awayPoints, r.homePoints)):
            if me in out:
                out[int(me)].append([str(r.day.date()), int(opp) if opp in known else None, str(opp_name), site,
                                     "final" if final else "no score" if played else "postponed" if r.status == "postponed" else "scheduled",
                                     int(pf) if final else None, int(pa) if final else None])
    return out


def margin_sd(loader, earlier: list[int], season: int) -> float:
    """The spread of the ratings' margin error on the forecast seasons before this one (the first only seeds a prior):
    what the win probability and the 80% interval of a ratings-only forecast use."""
    g = M.load_games(loader, earlier, pd.Timestamp(f"{season - 1}-10-31"))
    return S.fixed_from(M.walk(g, earlier[1:], M.PUBLISHED))["margin_sd"]


AP_POLL = "AP Top 25"


def ap_poll(loader, season: int, as_of) -> tuple[dict[int, int], str | None]:
    """({team id: rank}, the poll's date) of the latest AP Top 25 known by `as_of`, or ({}, None) before the first one.
    Teams that only received votes have no rank. Shown beside Sparvi's rank (TRAFFIC-3); never an input to a rating."""
    r = loader.load(f"cbb_rankings_{season}", as_of, columns=["pollDate", "pollType", "teamId", "ranking"])
    r = r[(r["pollType"] == AP_POLL) & r["ranking"].notna() & r["pollDate"].notna()]
    if r.empty:
        return {}, None
    last = r["pollDate"].max()                       # ISO timestamps: the latest sorts last
    r = r[r["pollDate"] == last]
    return {int(t): int(k) for t, k in zip(r["teamId"], r["ranking"], strict=True)}, str(last)[:10]


def build(loader, on: pd.Timestamp, season: int, earlier: list[int]) -> tuple[dict, dict]:
    """(ratings.json, meta.json without the model stamp) for the morning of game day `on`."""
    as_of = on + pd.Timedelta(days=2)
    r, league = D.morning(loader, on, season, earlier, as_of)
    teams = team_list(loader, season, as_of)
    d = teams.rename(columns={"id": "team"}).merge(r, on="team", how="inner").merge(records(loader, season, as_of, on), on="team", how="left")
    d[["w", "l"]] = d[["w", "l"]].fillna(0).astype(int)
    if len(d) < MIN_TEAMS:
        raise SchemaError(f"cbb ratings: {len(d)} Division I teams with a rating, expected at least {MIN_TEAMS}")
    for col, key in (("net", "rank"), ("offense", "off_rank"), ("defense", "def_rank")):
        d[key] = d[col].rank(ascending=False, method="min").astype(int)
    d = d.sort_values(["rank", "school"]).reset_index(drop=True)
    ap, ap_date = ap_poll(loader, season, as_of)
    rows = [{"id": int(x.team), "slug": x.slug, "team": x.school, "conf": x.conference, "w": int(x.w), "l": int(x.l), "games": int(x.games),
             "net": round(float(x.net), 1), "off": round(float(x.offense), 1), "def": round(float(x.defense), 1),
             "tempo": round(float(x.tempo), 1), "rank": int(x["rank"]), "off_rank": int(x.off_rank), "def_rank": int(x.def_rank), "ap": ap.get(int(x.team))}
            for _, x in d.iterrows()]
    poss = league["mu_t"]
    meta = {"season": season, "season_label": f"{season - 1}–{str(season)[2:]}", "through": str(league["through"].date()),
            "teams": len(rows), "games": league["games"], "league_efficiency": round(league["mu"], 1), "league_tempo": round(poss, 1),
            # Home court in the ratings is per 100 possessions and applies to both offenses: in points of margin at league tempo.
            "home_court_points": round(2 * league["hca"] * poss / 100, 1),
            "conferences": sorted({x["conf"] for x in rows}),
            # The league terms the matchup page needs, unrounded enough to redo the forecast (cbb/ratings/matchup.py).
            "matchup": {"efficiency": round(league["mu"], 3), "tempo": round(poss, 3), "home_court": round(league["hca"], 3),
                        "margin_sd": round(margin_sd(loader, earlier, season), 2)}}
    meta["ap_date"] = ap_date
    return {"season": season, "through": meta["through"], "ap_date": ap_date, "teams": rows}, meta


def three_point(loader, on: pd.Timestamp, season: int, ratings: dict) -> dict:
    """three_point.json: this season's teams (those with TP_MIN_GAMES counted games) and the past seasons' results the
    page draws. Rates are fractions; fades are points per game."""
    res = json.loads(TP_RESULTS.read_text(encoding="utf-8"))
    as_of = on + pd.Timedelta(days=2)
    played = M.load_games(loader, [season], as_of)
    played = played[played["date"] < on]
    k = {side: res["sides"][side]["k"] for side in ("own", "opp")}
    d, p0 = TP.now(loader, played, season, as_of, k["own"], k["opp"])
    d = d[d["games"] >= TP_MIN_GAMES]
    rated = {t["id"]: t for t in ratings["teams"]}
    d = d[d["team"].isin(rated)].sort_values(["fade", "team"], ascending=[False, True])
    if len(d) < MIN_TEAMS:
        raise SchemaError(f"cbb three-point: {len(d)} teams with {TP_MIN_GAMES} counted games, expected at least {MIN_TEAMS}")
    r3, r2 = lambda v: round(float(v), 3), lambda v: round(float(v), 2)  # noqa: E731
    rows = []
    for x in d.itertuples():
        t = rated[int(x.team)]
        rows.append({"id": t["id"], "slug": t["slug"], "team": t["team"], "conf": t["conf"], "w": t["w"], "l": t["l"], "rank": t["rank"],
                     "net": t["net"], "games": int(x.games), "att": round(float(x.a) / x.games, 1), "opp_att": round(float(x.oa) / x.games, 1),
                     "own": r3(x.own_pct), "own_exp": r3(x.own_exp), "own_lo": r3(x.own_lo), "own_hi": r3(x.own_hi),
                     "opp": r3(x.opp_pct), "opp_exp": r3(x.opp_exp), "opp_lo": r3(x.opp_lo), "opp_hi": r3(x.opp_hi),
                     "fade_own": r2(x.fade_own), "fade_opp": r2(x.fade_opp), "fade": r2(x.fade)})
    fit, check = res["margin"]["fit"], res["margin"]["check"]
    return {"season": season, "through": ratings["through"], "min_games": TP_MIN_GAMES, "league": r3(p0),
            "k": {side: round(k[side]) for side in k}, "teams": rows,
            "history": {"fit": res["seasons"]["fit"], "check": res["seasons"]["check"], "cut": res["points"]["cut"],
                        "kept": {side: {"fit": r3(next(c["kept"] for c in res["sides"][side]["kept_by_cut_fit"] if c["cut"] == res["show_cut"])),
                                        "check": r3(next(c["kept"] for c in res["sides"][side]["kept_by_cut_check"] if c["cut"] == res["show_cut"]))}
                                 for side in ("own", "opp")},
                        "fields": res["points"]["fields"], "rows": res["points"]["rows"],
                        "margin_slope": {"fit": r3(fit["slope"]["est"]), "check": r3(check["slope"]["est"])}}}


def three_point_numbers(tp: dict) -> dict:
    """The three-point article's prose numbers, and the claims it makes (StaleProse)."""
    res = json.loads(TP_RESULTS.read_text(encoding="utf-8"))
    own, opp, mf, mc = res["sides"]["own"], res["sides"]["opp"], res["margin"]["fit"], res["margin"]["check"]
    cut = res["show_cut"]
    at = lambda side, key, which="fit": next(c[key] for c in res["sides"][side][f"kept_by_cut_{which}"] if c["cut"] == cut)  # noqa: E731
    pct0, n1, n2 = lambda v: f"{100 * v:.0f}%", lambda v: f"{v:.1f}", lambda v: f"{v:.2f}"  # noqa: E731
    pos = lambda v, f=n1: f(abs(v))  # noqa: E731
    label = lambda s: f"{s - 1}–{str(s)[2:]}"  # noqa: E731
    rng = lambda ci, f=n2: f"{f(min(abs(ci[0]), abs(ci[1])))} to {f(max(abs(ci[0]), abs(ci[1])))}"  # noqa: E731
    teams = tp["teams"]
    top, bottom = teams[0], teams[-1]
    big = res["fade_at_show_cut"]["p90_abs"]
    early_f, early_c = mf["by_games_played"][0], mc["by_games_played"][0]
    N = {
        "luck_fit_first": label(res["seasons"]["fit"][0]), "luck_fit_last": label(res["seasons"]["fit"][-1]), "luck_check": label(res["seasons"]["check"]),
        "luck_fit_team_seasons": f"{res['team_seasons']['fit']:,}", "luck_check_team_seasons": f"{res['team_seasons']['check']:,}",
        "luck_cut": str(cut), "luck_cut_attempts": f"{at('own', 'attempts'):.0f}",
        "luck_k_own": f"{own['k']:,.0f}", "luck_k_own_ci": f"{own['k_ci90'][0]:,.0f} to {own['k_ci90'][1]:,.0f}",
        "luck_k_opp": f"{opp['k']:,.0f}", "luck_k_opp_ci": f"{opp['k_ci90'][0]:,.0f} to {opp['k_ci90'][1]:,.0f}",
        "luck_k_own_games": f"{own['k'] / res['attempts_per_game']:.0f}", "luck_k_opp_games": f"{opp['k'] / res['attempts_per_game']:.0f}",
        "luck_attempts_per_game": f"{res['attempts_per_game']:.0f}",
        "luck_keep_own": pct0(at("own", "kept_estimate")), "luck_keep_opp": pct0(at("opp", "kept_estimate")),
        "luck_kept_own_fit": pct0(at("own", "kept")), "luck_kept_opp_fit": pct0(at("opp", "kept")),
        "luck_kept_own_check": pct0(at("own", "kept", "check")), "luck_kept_opp_check": pct0(at("opp", "kept", "check")),
        "luck_rmse_own": n1(own["rmse_check"]["estimate"]), "luck_rmse_own_face": n1(own["rmse_check"]["so_far"]), "luck_rmse_own_league": n1(own["rmse_check"]["league"]),
        "luck_rmse_opp": n1(opp["rmse_check"]["estimate"]), "luck_rmse_opp_face": n1(opp["rmse_check"]["so_far"]), "luck_rmse_opp_league": n1(opp["rmse_check"]["league"]),
        "luck_cover_own": pct0(own["coverage_check"]["inside80"]), "luck_cover_opp": pct0(opp["coverage_check"]["inside80"]),
        "luck_slope_fit": pos(mf["slope"]["est"], n2), "luck_slope_fit_ci": rng(mf["slope"]["ci90"]), "luck_slope_fit_games": f"{mf['slope']['games']:,}",
        "luck_slope_check": pos(mc["slope"]["est"], n2), "luck_slope_check_ci": rng(mc["slope"]["ci90"]), "luck_slope_check_games": f"{mc['slope']['games']:,}",
        "luck_slope_early_fit": pos(early_f["est"], n2), "luck_slope_early_check": pos(early_c["est"], n2), "luck_slope_early_check_ci": rng(early_c["ci90"]),
        "luck_early_from": str(early_f["from"]), "luck_early_to": str(early_f["to"]),
        "luck_top_gap": n1(mf["top_tenth"]["min_gap"]), "luck_top_mean_gap": n1(mf["top_tenth"]["mean_gap"]),
        "luck_top_miss_fit": pos(mf["top_tenth"]["mean_error"]), "luck_top_miss_fit_ci": rng(mf["top_tenth"]["ci90"], n1), "luck_top_games_fit": f"{mf['top_tenth']['games']:,}",
        "luck_top_miss_check": pos(mc["top_tenth"]["mean_error"]), "luck_top_miss_check_ci": rng(mc["top_tenth"]["ci90"], n1), "luck_top_games_check": f"{mc['top_tenth']['games']:,}",
        "luck_big": n1(big), "luck_league": f"{100 * tp['league']:.1f}%", "luck_n_teams": str(len(teams)), "luck_min_games": str(tp["min_games"]),
        "luck_n_big_up": str(sum(t["fade"] >= big for t in teams)), "luck_n_big_down": str(sum(t["fade"] <= -big for t in teams)),
        "luck_top_team": top["team"], "luck_top_fade": n1(top["fade"]), "luck_top_own": f"{100 * top['own']:.1f}%", "luck_top_opp": f"{100 * top['opp']:.1f}%",
        "luck_top_own_exp": f"{100 * top['own_exp']:.1f}%", "luck_top_opp_exp": f"{100 * top['opp_exp']:.1f}%", "luck_top_games": str(top["games"]),
        "luck_top_slug": top["slug"], "luck_bottom_slug": bottom["slug"],
        "luck_cuts": ", ".join(map(str, res["cuts"][:-1])) + f" and {res['cuts'][-1]}", "luck_boot": f"{res['bootstrap']['samples']:,}",
        "luck_margin_min_games": str(res["margin_min_games"]),
        "luck_bottom_team": bottom["team"], "luck_bottom_fade": pos(bottom["fade"]), "luck_bottom_own": f"{100 * bottom['own']:.1f}%", "luck_bottom_opp": f"{100 * bottom['opp']:.1f}%",
    }
    # Claims the three-point article makes. If one stops holding, rewrite the sentence.
    for side, x in (("own", own), ("opp", opp)):
        if not x["rmse_check"]["estimate"] < x["rmse_check"]["so_far"] - 1.0:
            raise StaleProse(f"Three-point article: on the check season the estimate no longer beats the rate so far by more than a point ({side}).")
    if not own["rmse_check"]["estimate"] < own["rmse_check"]["league"]:
        raise StaleProse("Three-point article: for a team's own shooting the estimate no longer beats the league rate on the check season.")
    if not abs(opp["rmse_check"]["estimate"] - opp["rmse_check"]["league"]) < 0.05:
        raise StaleProse("Three-point article: for opponents' shooting the estimate is no longer about as good as the league rate for everyone.")
    if not (at("opp", "kept_estimate") < 0.12 < at("own", "kept_estimate") < 0.25 and at("opp", "kept", "check") < at("own", "kept", "check") < 0.25):
        raise StaleProse("Three-point article: 'a team keeps under a quarter of its own gap and about half as much of its opponents'' no longer holds.")
    if not own["k"] / res["attempts_per_game"] > 36:
        raise StaleProse("Three-point article: 'half of a team's own gap takes longer than a season to trust' no longer holds.")
    if not opp["k"] > 1.5 * own["k"]:
        raise StaleProse("Three-point article: 'opponents' shooting takes about twice as many attempts to trust' no longer holds.")
    for x in (mf, mc):
        if not (x["slope"]["ci90"][1] < 0 and 0.25 <= -x["slope"]["est"] <= 0.42 and x["top_tenth"]["ci90"][1] < 0):
            raise StaleProse("Three-point article: 'about a third of the gap shows up as forecast error, with an interval clear of zero' no longer holds.")
    if not (early_c["ci90"][1] < 0 and -early_f["est"] < -mf["slope"]["est"]):
        raise StaleProse("Three-point article: 'smaller but still clear of zero early in the season' no longer holds.")
    if not (top["fade"] > big and bottom["fade"] < -big and top["own"] > top["own_exp"] > tp["league"] and top["opp"] < top["opp_exp"] < tp["league"]):
        raise StaleProse("Three-point article: the most-helped team no longer shoots above the league rate with opponents below it, or no "
                         "team is past the large-gap line in one of the directions.")
    return N


def backtest_reference() -> dict:
    """The registered backtest of the published version, for the live record's page: a backtest, labeled as one."""
    m = registry.get(MODEL)
    rep = json.loads((ROOT / "models" / "cbb" / "team_rating" / "backtest" / f"{m.version}.json").read_text(encoding="utf-8"))
    ev = rep["evaluation"]
    return {"version": rep["version"], "seasons": rep["folds"], "games": int(ev["n"]), "mae": round(ev["point"], 3),
            **{f"mae_{b}": round(ev["baselines"][b]["value"], 3) for b in G.BASELINES}}


def graded(loader, season: int, as_of) -> dict:
    """The live record from the forecast ledger. The lines are read for two averages only (cbb/graded.py `market`)."""
    forecasts, resolutions = ledger.read("cbb", season)
    doc = G.document(forecasts, resolutions, season, S.closing(loader, [season], as_of))
    G.check(doc)
    doc["season_label"] = f"{season - 1}–{str(season)[2:]}"
    doc["model"] = registry.stamp(MODEL)
    doc["backtest"] = backtest_reference()
    return doc


def main() -> None:
    cfg = cbb()
    if "--graded" in sys.argv[1:]:
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        doc = graded(Loader(), cfg.season, (now - M.UTC_TO_GAME_DAY).normalize() + pd.Timedelta(days=2))
        write_json(OUT / "graded.json", doc, indent=1)
        print(f"cbb: {doc['games']} graded games on {doc['days']} days through {doc['through']}")
        return
    status = require_passing(MODEL)       # ships only with a passing backtest or the card's experimental flag (the page says which)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    on = (now - M.UTC_TO_GAME_DAY).normalize()
    ratings, meta = build(Loader(), on, cfg.season, cfg.history_seasons)
    meta["model"] = {**registry.stamp(MODEL), "state": status["state"]}
    write_json(OUT / "ratings.json", ratings)
    checks = RAW / "cbb" / "_status" / "cbb.json"
    if checks.exists():        # now that there are pages, the checks' result is shown on /status/ like the other sports'
        write_json(ROOT / "site" / "data" / "status" / "cbb.json", json.loads(checks.read_text(encoding="utf-8")), indent=1)
    write_json(OUT / "meta.json", meta, indent=1)
    loader, as_of = Loader(), on + pd.Timedelta(days=2)
    tl = team_list(loader, cfg.season, as_of)
    write_json(OUT / "teams.json", [{"id": int(r.id), "slug": r.slug, "team": r.school, "conf": r.conference} for r in tl.itertuples()])
    write_json(OUT / "team_games.json", {"season": cfg.season, "through": meta["through"],
                                         "fields": ["date", "opp", "opp_name", "site", "status", "pf", "pa"],
                                         "teams": team_games(loader, cfg.season, as_of, tl, on)})

    tp = three_point(loader, on, cfg.season, ratings)
    write_json(OUT / "three_point.json", tp)
    write_json(OUT / "graded.json", graded(loader, cfg.season, as_of), indent=1)

    dev = json.loads(DEV.read_text(encoding="utf-8"))
    p = dev["development"]["pooled"]
    top, through = ratings["teams"][0], pd.Timestamp(meta["through"])
    n1 = lambda v: f"{v:.1f}"  # noqa: E731
    N = {
        "season": str(cfg.season), "season_label": meta["season_label"], "through": f"{through:%B} {through.day}, {through.year}",
        "n_teams": str(meta["teams"]), "n_games": f"{meta['games']:,}", "home_court": n1(meta["home_court_points"]),
        "league_efficiency": n1(meta["league_efficiency"]), "league_tempo": n1(meta["league_tempo"]),
        "margin_sd": n1(meta["matchup"]["margin_sd"]), "top_team": top["team"], "top_net": f"{top['net']:+.1f}".replace("-", "−"),
        "prior_games": f"{M.PUBLISHED.prior_weight:.0f}",
        "dev_seasons": " and ".join(str(s) for s in dev["seasons"]["develop"]), "dev_games": f"{p['games']:,}",
        "dev_mae": n1(p["margin_mae"]["second_stage"]), "dev_mae_ratings": n1(p["margin_mae"]["ratings"]),
        "dev_mae_elo": n1(p["margin_mae"]["elo"]), "dev_mae_prior": n1(p["margin_mae"]["prior"]), "dev_mae_home": n1(p["margin_mae"]["home"]),
        "dev_total_mae": n1(p["total_mae"]["model"]), "dev_accuracy": f"{100 * p['win']['second_stage']['accuracy']:.0f}%",
    }
    # Claims the ratings page makes. If one stops holding, rewrite the sentence.
    m = p["margin_mae"]
    if not m["second_stage"] < m["ratings"] < m["elo"] < m["prior"] < m["home"]:
        raise StaleProse("Basketball ratings page: the order of the development errors (model, ratings alone, Elo, last season's "
                         "ratings, home court) no longer holds.")
    if not 1.0 < meta["home_court_points"] < 6.0:
        raise StaleProse("Basketball ratings page: 'home court is worth a few points' no longer holds.")
    N.update(three_point_numbers(tp))
    write_numbers("cbb", N, "cbb/export_site_data.py")
    print(f"cbb: {meta['teams']} teams through {meta['through']} ({meta['games']:,} counted games); model {status['state']}")


if __name__ == "__main__":
    main()
