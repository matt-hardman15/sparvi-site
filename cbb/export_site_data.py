"""College basketball site data (CBB-PAGES-1): the ONLY thing that writes site/data/cbb/*.json and
site/_generated/cbb.yml.

    python cbb/export_site_data.py           # run each morning by .github/workflows/cbb.yml, after the pull

Writes:
    site/data/cbb/ratings.json   every Division I team's rating this morning: net, offense, defense, tempo, record
    site/data/cbb/meta.json      the season, the date the ratings run through, league terms, the model's version and state
    site/data/cbb/teams.json     every Division I team: id, page slug, name, conference (CBB-PAGES-1b)
    site/data/cbb/team_games.json  each team's games this season: date, opponent, site and, once final, the score
    site/data/cbb/team_players.json  each team's players this season (CBB-ROSTER): games, starts, and season totals of
                                 minutes, points, rebounds, assists, steals, blocks, turnovers and shots made and tried
    site/data/cbb/player_urls.json   the address of each player's page (CBB-PLAYERS): only grows
    site/data/cbb/player_bio.json    jersey, height, weight and hometown of each player with a page (CBB-BIO), from the
                                     roster; read by the page generator and not published as a file
    site/data/cbb/three_point.json  the three-point luck article (CBB-3PT): each team's three-point rate so far, for and
                                 against, the rate expected from here, and the points per game not expected to continue;
                                 with the past seasons' results from cbb/three_point_luck/output/results.json
    site/data/cbb/home_court.json  the home court article (CBB-HOME): past seasons' results from cbb/home_court/output/results.json
                                 with each team's name and page beside its estimate
    site/data/cbb/nonconf.json   the New Year's article (CBB-NONCONF, cbb/nonconf/export.py): past seasons' results from
                                 cbb/nonconf/output/results.json, and each team's rank in its conference by record and by
                                 rating this morning (kept as it stood on January 1 from then on)
    site/data/cbb/close.json     the close-games article (CBB-CLOSE, cbb/close/export.py): past seasons' results from
                                 cbb/close/output/results.json, and each team's record this season in games decided by
                                 five points or fewer
    site/data/cbb/lines.json     one sportsbook's line for each scheduled game of the next three game days, shown by the
                                 matchup tool beside its expectation (REV-8 M3); never a model input
    site/data/cbb/tempo.json     the tempo article (CBB-TEMPO): past seasons' results from cbb/tempo/output/results.json (the
                                 underdog's win rate by pace within gap bands, the spread of results by pace, the rule's curves)
    site/data/cbb/tournament_history.json  the tournament hub's past record (REV-8): main-bracket teams by rating rank on the
                                 tournament's first morning, 2022 to 2025, from cbb/tournament/output/history.json
    site/data/cbb/races.json     each conference's regular-season title race (CBB-CONF-RACE, card cbb_conf_race): every
                                 team's chance to finish first from simulating the conference games left
    site/data/cbb/graded.json    the live record (CBB-PAGES-2, cbb/graded.py): the ledger's resolved forecasts against their
                                 baselines, overall, by month and by game type; the favorite's chance against how often
                                 it won; the record day by day; the closing line as two averages over the same games;
                                 and the registered backtest's numbers, labeled as a backtest
    site/_generated/cbb.yml      every number quoted in basketball prose
    site/data/status/cbb.json    the data checks' result for /status/ (check names, pass or fail, row counts: no data),
                                 copied from where ingest/cbb/checks.py writes it beside the raw files

The ratings are the published team rating's (cbb/ratings/daily.py `morning`): this season's counted games before today,
with last season's final ratings as the prior. Only our own ratings, team names, conferences and win-loss records are
written, for the three-point article each team's season-to-date three-point rates and attempts per game, and for the
team pages each player's season totals (CBB-ROSTER: sums over his games, never a game's line): no box
scores, no lines, none of the source's ratings (no raw data in site/ or the repo). The live record holds averages over
games and no game's forecast, score or line.

    python cbb/export_site_data.py --graded  # the live record alone (it needs only the ledger and this season's lines)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from backtest.asof import Loader
from backtest.gate import require_passing
from cbb import graded as G
from cbb.close import export as CL
from cbb.nonconf import export as NC
from cbb.ratings import daily as D
from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.three_point_luck import analysis as TP
from cbb.tournament import race as R
from sparvi import ledger, registry
from sparvi.config import RAW, ROOT, cbb
from sparvi.io import SchemaError, StaleProse, write_json, write_numbers
from sparvi.urls import slug, update_registry

MODEL = "cbb_team_rating"
RACE_MODEL = "cbb_conf_race"
OUT = ROOT / "site" / "data" / "cbb"
DEV = ROOT / "cbb" / "ratings" / "output" / "development.json"
TP_RESULTS = ROOT / "cbb" / "three_point_luck" / "output" / "results.json"
TEMPO_RESULTS = ROOT / "cbb" / "tempo" / "output" / "results.json"
RACE_DEV = ROOT / "cbb" / "tournament" / "output" / "race_development.json"   # python -m cbb.tournament.race_develop (2022-2025)
TOURNAMENT_HISTORY = ROOT / "cbb" / "tournament" / "output" / "history.json"   # python -m cbb.tournament.history (2022-2025 only)
HOME_RESULTS = ROOT / "cbb" / "home_court" / "output" / "results.json"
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
    """{team id: [[game day, opponent id or None, opponent name, 'H' | 'A' | 'N', status, points for, points against,
    conference game], ...]}
    for every game on the schedule (any opponent), in date order; status is final, scheduled, postponed or "no score"
    (played, but the source has no score). A score is shown once the game is final and was
    played before game day `on`, the same games the records and ratings run through. Conference game is the source's
    flag: two members can meet in a game that does not count in their conference's standings (CBB-CONF)."""
    cols = ["id", "startDate", "status", "neutralSite", "homeTeamId", "homeTeam", "awayTeamId", "awayTeam", "homePoints", "awayPoints", "conferenceGame"]
    g = loader.load(f"cbb_games_{season}", as_of, columns=cols).drop_duplicates("id")
    g = g[g["status"].isin(["final", "scheduled", "in_progress", "postponed"])].assign(day=M.game_day(g["startDate"]))
    g = g.sort_values(["day", "startDate", "id"])
    known = set(teams["id"])
    out: dict[int, list] = {int(t): [] for t in teams["id"]}
    for r in g.itertuples():
        played = r.status == "final" and r.day < on
        final = played and pd.notna(r.homePoints) and pd.notna(r.awayPoints) and r.homePoints != r.awayPoints
        neutral = bool(r.neutralSite) if pd.notna(r.neutralSite) else False
        conf = bool(r.conferenceGame) if pd.notna(r.conferenceGame) else False
        for me, opp, opp_name, site, pf, pa in ((r.homeTeamId, r.awayTeamId, r.awayTeam, "N" if neutral else "H", r.homePoints, r.awayPoints),
                                                (r.awayTeamId, r.homeTeamId, r.homeTeam, "N" if neutral else "A", r.awayPoints, r.homePoints)):
            if me in out:
                out[int(me)].append([str(r.day.date()), int(opp) if opp in known else None, str(opp_name), site,
                                     "final" if final else "no score" if played else "postponed" if r.status == "postponed" else "scheduled",
                                     int(pf) if final else None, int(pa) if final else None, conf])
    return out


PLAYER_FIELDS = ["id", "name", "pos", "g", "gs", "min", "pts", "reb", "ast", "stl", "blk", "tov", "fgm", "fga", "tpm", "tpa", "ftm", "fta"]
_PLAYER_SUMS = {"min": "player_minutes", "pts": "player_points", "reb": "player_rebounds_total", "ast": "player_assists",
                "stl": "player_steals", "blk": "player_blocks", "tov": "player_turnovers", "fgm": "player_fieldGoals_made",
                "fga": "player_fieldGoals_attempted", "tpm": "player_threePointFieldGoals_made", "tpa": "player_threePointFieldGoals_attempted",
                "ftm": "player_freeThrows_made", "fta": "player_freeThrows_attempted"}


def team_players(loader, season: int, as_of, teams: pd.DataFrame, on: pd.Timestamp) -> dict:
    """{team id: [PLAYER_FIELDS values, ...]} for every player with a minute in a game before game day `on` (the games
    the records run through): games played, starts, and season totals. Most minutes first. Totals, so a page can show
    a per-game figure or a percentage and a reader can check either; a position the source leaves blank is None."""
    cols = ["gameId", "teamId", "startDate", "player_athleteId", "player_name", "player_position", "player_starter", *_PLAYER_SUMS.values()]
    p = loader.load(f"cbb_player_games_{season}", as_of, columns=cols).drop_duplicates(["gameId", "teamId", "player_athleteId"])
    p = p[p["teamId"].isin(set(teams["id"])) & (M.game_day(p["startDate"]) < on) & (p["player_minutes"].fillna(0) > 0)]
    p = p.sort_values(["startDate", "gameId"])
    out: dict[int, list] = {int(t): [] for t in teams["id"]}
    if p.empty:
        return out
    g = p.groupby(["teamId", "player_athleteId"], sort=False)
    d = g[list(_PLAYER_SUMS.values())].sum().rename(columns={v: k for k, v in _PLAYER_SUMS.items()})
    d["g"], d["gs"] = g.size(), g["player_starter"].apply(lambda s: int(s.fillna(False).astype(bool).sum()))
    d["name"], d["pos"] = g["player_name"].last(), g["player_position"].last()
    d = d.reset_index().sort_values(["teamId", "min", "name", "player_athleteId"], ascending=[True, False, True, True])
    for r in d.itertuples():
        pos = r.pos if isinstance(r.pos, str) and r.pos.strip() and r.pos != "NA" else None
        out[int(r.teamId)].append([int(r.player_athleteId), str(r.name), pos, int(r.g), int(r.gs),
                                   *(int(round(float(getattr(r, k)))) for k in PLAYER_FIELDS[5:])])
    return out


PAGE_MINUTES = 100            # a player has a page of his own once he has played this much in a season (CBB-PLAYERS)


def page_players(teams: dict) -> dict[int, str]:
    """{player id: name} of the players in a team_players document who have a page: PAGE_MINUTES or more this season."""
    k_id, k_name, k_min = (PLAYER_FIELDS.index(k) for k in ("id", "name", "min"))
    return {int(p[k_id]): str(p[k_name]) for ps in teams.values() for p in ps if p[k_min] >= PAGE_MINUTES}


BIO_FIELDS = ["jersey", "height", "weight", "hometown"]


def _text(v) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() and v.strip() != "NA" else None


def player_bio(loader, season: int, as_of, teams: dict) -> dict[str, list]:
    """{player id: BIO_FIELDS values} for the players with a page whose roster row is theirs: the same id on the same
    team under the same name (a row left from another team, or another man's, is not used). Height in inches, weight in
    pounds; hometown is 'City, ST' or 'City, Country'. A value the roster lacks is None; a player with none is left out.
    The date of birth is never read."""
    cols = ["player_id", "teamId", "player_name", "player_jersey", "player_height", "player_weight",
            "player_hometown_city", "player_hometown_state", "player_hometown_country"]
    r = loader.load(f"cbb_roster_{season}", as_of, columns=cols).drop_duplicates(["teamId", "player_id"])
    rows = {(int(x.teamId), int(x.player_id)): x for x in r.itertuples()}
    k_id, k_name, k_min = (PLAYER_FIELDS.index(k) for k in ("id", "name", "min"))
    out = {}
    for tid, ps in teams.items():
        for p in ps:
            x = rows.get((int(tid), int(p[k_id])))
            if p[k_min] < PAGE_MINUTES or x is None or _text(x.player_name) != p[k_name]:
                continue
            city, place = _text(x.player_hometown_city), _text(x.player_hometown_state) or _text(x.player_hometown_country)
            jersey = _text(x.player_jersey)
            bio = [jersey if jersey and jersey.isdigit() and len(jersey) <= 2 else None,
                   int(x.player_height) if pd.notna(x.player_height) and x.player_height > 0 else None,
                   int(x.player_weight) if pd.notna(x.player_weight) and x.player_weight > 0 else None,
                   (f"{city}, {place}" if place else city) if city else None]
            if any(v is not None for v in bio):
                out[str(int(p[k_id]))] = bio
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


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


def tournament_history() -> dict:
    """tournament_history.json: how main-bracket teams did by their rating rank on the tournament's first morning, and how
    often the higher-rated team and the better seed won, from the analysis's committed aggregates (2022 to 2025; the
    2026 tournament is the coming tournament model's registered test and is not read)."""
    res = json.loads(TOURNAMENT_HISTORY.read_text(encoding="utf-8"))
    keep = ("seasons", "bracket_teams", "bracket_games", "bands", "higher_rated_won", "rated_games", "better_seed_won", "seeded_games")
    return {k: res[k] for k in keep}


RACE_STATUS = ("final", "scheduled")       # postponed and cancelled games are not played as scheduled


def conference_races(loader, season: int, on: pd.Timestamp, as_of, earlier: list[int], sd: float) -> dict:
    """races.json: each conference's title race on the morning of game day `on`, the way the card's test made its chances
    (cbb/tournament/race.py): the ratings of this morning (the published ones, daily.morning), the published spread, and
    5,000 simulations of the conference games left on top of the standings. A game not final by `on` is a game left;
    only the schedule of games left is read. Chances are shares of the title (tied teams share it)."""
    g = loader.load(f"cbb_games_{season}", as_of, columns=R.COLS).drop_duplicates("id")
    g = g[g["conferenceGame"].fillna(False).astype(bool) & g["gameType"].eq("STD") & g["status"].isin(RACE_STATUS)
          & g["homeConference"].eq(g["awayConference"])].copy()
    g["day"] = M.game_day(g["startDate"])
    g["home_won"] = (g["homePoints"] > g["awayPoints"]).astype(int)
    done = g["status"].eq("final") & (g["day"] < on)
    g.loc[~done, "day"] = g.loc[~done, "day"].clip(lower=on)          # an unplayed game is left, whatever its listed day
    g = g.sort_values(["day", "id"]).reset_index(drop=True)
    prev, prev_teams = D.final_ratings(M.load_games(loader, earlier, pd.Timestamp(f"{season - 1}-10-31")))
    played = M.load_games(loader, [season], as_of)
    played = played[played["date"] < on]
    teams = pd.unique(pd.concat([pd.Series(M.teams_of(played)), g["homeTeamId"], g["awayTeamId"]])).astype("int64")
    teams.sort()
    r = M.fit_ratings(played, on, teams, M.season_prior(prev, prev_teams, teams, M.PUBLISHED.carry, {}), M.PUBLISHED)
    rng = np.random.default_rng(R.SEED)
    out = {}
    for conf, x in sorted(g.groupby("homeConference"), key=lambda kv: kv[0]):
        left = x[x["day"] >= on]
        d = pd.DataFrame({"game_id": left["id"].to_numpy(), "home": left["homeTeamId"].to_numpy(), "away": left["awayTeamId"].to_numpy(),
                          "neutral": left["neutralSite"].fillna(False).to_numpy(bool)})
        p = M.win_probability(M.forecast(r, teams, d)["pred_margin"].to_numpy(), sd) if len(left) else np.empty(0)
        t, chance, _ = R.race(x, on, p, rng)
        out[conf] = {"left": int(len(left)), "played": int(len(x) - len(left)),
                     "chance": {str(int(k)): round(float(c), 4) for k, c in sorted(zip(t, chance, strict=True), key=lambda kv: (-kv[1], kv[0]))}}
    return {"season": season, "on": str(on.date()), "sims": R.SIMS, "conferences": out}


def tempo() -> dict:
    """tempo.json: what the tempo article's two explorers draw, from the analysis's committed results (past seasons only)."""
    res = json.loads(TEMPO_RESULTS.read_text(encoding="utf-8"))
    label = lambda s: f"{s - 1}–{str(s)[2:]}"  # noqa: E731
    part = lambda x: {"games": x["games"], "spread": x["spread"], "bands": x["underdogs"]["bands"],  # noqa: E731
                      "slow_minus_fast": x["underdogs"]["slow_minus_fast"], "ci90": x["underdogs"]["slow_minus_fast_ci90"],
                      "rule_slow_minus_fast": x["underdogs"]["rule_slow_minus_fast"],
                      "slow_poss": x["underdogs"]["slow_poss"], "fast_poss": x["underdogs"]["fast_poss"]}
    fit = res["seasons"]["fit"]
    return {"fit_label": f"{label(fit[0])} to {label(fit[-1])}", "check_label": label(res["seasons"]["check"]),
            "rule": {"s0": res["rule"]["s0"], "b": res["rule"]["b"], "sd_fixed": res["rule"]["sd_fixed"], "p0": res["p0"]},
            "third_cuts": res["pace"]["third_cuts"], "curve_poss": res["curve_poss"], "curves": res["curves"],
            "fit": part(res["fit"]), "check": part(res["check"])}


def _season_label(s: int) -> str:
    return f"{s - 1}–{str(s)[2:]}"


LINE_BOOKS = ["Draft Kings", "Bovada"]      # the book shown when both have a line: the first in this list that has one
LINE_DAYS = 3                               # game days ahead with a line shown (today and the next two)


def upcoming_lines(loader, season: int, on: pd.Timestamp, as_of) -> dict:
    """lines.json (REV-8 M3; CLAUDE.md's one exception to market data as an aggregate benchmark): one sportsbook's line for
    each scheduled game of game days `on` to `on` + 2 that has one, for the matchup tool to show beside its own
    expectation as a published fact with its book and date. The spread is the home team's (negative: home favored).
    Never an input to any model; no difference, value or pick is computed from it."""
    g = loader.load(f"cbb_games_{season}", as_of, columns=["id", "startDate", "status", "neutralSite", "homeTeamId", "awayTeamId"])
    g = g.drop_duplicates("id")
    g["day"] = M.game_day(g["startDate"])
    g = g[g["status"].eq("scheduled") & (g["day"] >= on) & (g["day"] < on + pd.Timedelta(days=LINE_DAYS))]
    li = loader.load(f"cbb_lines_{season}", as_of, columns=["gameId", "provider", "spread", "overUnder"])
    li = li[li["gameId"].isin(set(g["id"])) & li["spread"].notna() & li["provider"].isin(LINE_BOOKS)].copy()
    li["order"] = li["provider"].map({b: i for i, b in enumerate(LINE_BOOKS)})
    li = li.sort_values(["gameId", "order"]).drop_duplicates("gameId")
    x = g.rename(columns={"id": "gameId"}).merge(li, on="gameId").sort_values(["day", "gameId"])
    games = [{"id": int(r.gameId), "day": r.day.strftime("%Y-%m-%d"), "home_id": int(r.homeTeamId), "away_id": int(r.awayTeamId),
              "neutral": bool(r.neutralSite), "book": r.provider, "spread": float(r.spread),
              "total": None if pd.isna(r.overUnder) else float(r.overUnder)} for r in x.itertuples()]
    return {"as_of": on.strftime("%Y-%m-%d"), "games": games}


def home_court(teams: list[dict]) -> dict:
    """home_court.json: what the home court article's explorers draw, from the analysis's committed results (past seasons
    only). `teams`: this season's {id, slug, team, conf}; a team no longer in Division I is left out of the table."""
    res = json.loads(HOME_RESULTS.read_text(encoding="utf-8"))
    by = {t["id"]: t for t in teams}
    fit = res["seasons"]["fit"]
    rows = [{"slug": by[r["team"]]["slug"], "team": by[r["team"]]["team"], "conf": by[r["team"]]["conf"], "home_games": r["home_games"],
             "road_games": r["road_games"], "raw": r["raw"], "se": r["se"], "edge": r["edge"], "lo": r["lo"], "hi": r["hi"]}
            for r in res["teams"] if r["team"] in by]
    part = lambda x: {k: x[k] for k in ("games", "edge", "ci90")}  # noqa: E731
    lg = res["league"]
    return {"fit_label": f"{_season_label(fit[0])} to {_season_label(fit[-1])}", "check_label": _season_label(res["seasons"]["check"]),
            "league": lg["fit"]["edge"], "min_games": res["min_games"],
            "seasons": [{"label": _season_label(x["season"]), **part(x), "crowd_median": x["crowd_median"], "crowd_share": x["crowd_share"]} for x in lg["by_season"]],
            "kinds": [{"label": "Conference games", **part(lg["conference"])}, {"label": "Non-conference games", **part(lg["non_conference"])},
                      {"label": "Neutral floors", **part(lg["neutral"])}],
            "crowds": [{"label": f"About {b['crowd']:,}", "crowd": b["crowd"], **part(b)} for b in res["crowd"]["bands"]],
            "conferences": [{"label": c["conf"], **part(c)} for c in res["conferences"]],
            "teams": rows}


PLAIN_CONFERENCES = {"ACC", "Big 12", "Big East", "Big Ten", "SEC", "Pac-12", "Ivy", "Patriot", "Southland", "Big Sky", "Big South", "Big West",
                     "Horizon", "Mountain West", "Sun Belt", "WCC", "Missouri Valley", "Atlantic 10", "A-10", "MAC", "SWAC", "MEAC"}


def home_court_numbers(doc: dict) -> dict:
    """The home court article's prose numbers, and the claims it makes (StaleProse)."""
    from statistics import NormalDist
    res = json.loads(HOME_RESULTS.read_text(encoding="utf-8"))
    lg, sp, per, fc, crowd = res["league"], res["spread"], res["persistence"], res["forecast"], res["crowd"]["bands"]
    fit, check = lg["fit"], lg["check"]
    empty = lg["by_season"][0]
    later = lg["by_season"][1:]
    n1, n2 = lambda v: f"{v:.1f}", lambda v: f"{v:.2f}"  # noqa: E731
    ci = lambda c, f=n1: f"{f(c[0])} to {f(c[1])}"  # noqa: E731
    top_c, low_c = res["conferences"][0], res["conferences"][-1]
    top = doc["teams"][0]
    N = {
        "home_fit_first": _season_label(res["seasons"]["fit"][0]), "home_fit_last": _season_label(res["seasons"]["fit"][-1]),
        "home_check": _season_label(res["seasons"]["check"]), "home_empty": _season_label(res["seasons"]["empty"]),
        "home_edge": n1(fit["edge"]), "home_edge_ci": ci(fit["ci90"]), "home_games": f"{fit['games']:,}", "home_swing": n1(2 * fit["edge"]),
        "home_edge_check": n1(check["edge"]), "home_edge_check_ci": ci(check["ci90"]), "home_check_games": f"{check['games']:,}",
        "home_win": f"{100 * fit['home_win']:.0f}%", "home_even_win": f"{100 * NormalDist().cdf(fit['edge'] / res['resid_sd']):.0f}%",
        "home_edge_empty": n1(empty["edge"]), "home_edge_empty_ci": ci(empty["ci90"]), "home_empty_games": f"{empty['games']:,}",
        "home_empty_share": f"{100 * empty['crowd_share']:.0f}%", "home_empty_crowd": f"{empty['crowd_median']:,}",
        "home_later_crowd_lo": f"{min(x['crowd_median'] for x in later):,}", "home_later_crowd_hi": f"{max(x['crowd_median'] for x in later):,}",
        "home_season_lo": n1(min(x["edge"] for x in later)), "home_season_hi": n1(max(x["edge"] for x in later)),
        "home_conf_edge": n1(lg["conference"]["edge"]), "home_conf_ci": ci(lg["conference"]["ci90"]),
        "home_nonconf_edge": n1(lg["non_conference"]["edge"]), "home_nonconf_ci": ci(lg["non_conference"]["ci90"]),
        "home_neutral_edge": n1(abs(lg["neutral"]["edge"])), "home_neutral_games": f"{lg['neutral']['games']:,}",
        "home_crowd_small": f"{crowd[0]['crowd']:,}", "home_crowd_small_edge": n1(crowd[0]["edge"]), "home_crowd_small_ci": ci(crowd[0]["ci90"]),
        "home_crowd_big": f"{crowd[-1]['crowd']:,}", "home_crowd_big_edge": n1(crowd[-1]["edge"]), "home_crowd_big_ci": ci(crowd[-1]["ci90"]),
        "home_crowd_games": f"{res['crowd']['games']:,}",
        "home_conf_top": top_c["conf"], "home_conf_top_edge": n1(top_c["edge"]), "home_conf_top_ci": ci(top_c["ci90"]),
        "home_conf_low": low_c["conf"], "home_conf_low_edge": n1(low_c["edge"]), "home_conf_low_ci": ci(low_c["ci90"]),
        "home_teams": str(sp["teams"]), "home_teams_listed": str(len(doc["teams"])), "home_min_games": str(res["min_games"]),
        "home_sd_raw": n1(sp["sd_raw"]), "home_sd_noise": n1(sp["sd_noise"]), "home_sd_true": n1(sp["sd_true"]),
        "home_real_share": f"{100 * sp['reliability']:.0f}%", "home_weight": f"{100 * sp['mean_weight']:.0f}%",
        "home_r_check": n2(per["fit_to_check"]["r"]), "home_r_check_ci": ci(per["fit_to_check"]["ci90"], n2), "home_r_check_teams": str(per["fit_to_check"]["teams"]),
        "home_r_halves": n2(per["halves"]["r"]), "home_r_halves_ci": ci(per["halves"]["ci90"], n2),
        "home_fc_games": f"{fc['games']:,}", "home_fc_mae": n2(fc["mae"]), "home_fc_shrunk": n2(fc["shrunk"]["change"]), "home_fc_shrunk_ci": ci(fc["shrunk"]["ci90"], n2),
        "home_fc_raw": n2(fc["raw"]["change"]), "home_fc_raw_ci": ci(fc["raw"]["ci90"], n2),
        "home_top_team": top["team"], "home_top_raw": n1(top["raw"]), "home_top_edge": n1(top["edge"]), "home_top_ci": ci([top["lo"], top["hi"]]),
        "home_top_over": n1(top["edge"] - fit["edge"]), "home_top_games": str(top["home_games"]),
        "home_low_edge": n1(doc["teams"][-1]["edge"]),
        "home_compression": f"{100 * res['compression']:.0f}%", "home_resid_sd": n1(res["resid_sd"]), "home_boot": f"{res['boot']:,}",
        "home_min_check": str(res["min_check"]),
    }
    # Claims the home court article makes. If one stops holding, rewrite the sentence.
    if not (2.5 <= fit["ci90"][0] and fit["ci90"][1] <= 3.5):
        raise StaleProse("Home court article: 'about three points' no longer holds.")
    if not (abs(check["edge"] - fit["edge"]) < 0.6 and check["ci90"][0] > 2.0):
        raise StaleProse("Home court article: 'the check season was close to the others' no longer holds.")
    if not (empty["ci90"][0] <= fit["edge"] <= empty["ci90"][1] and empty["crowd_share"] < 0.6 and empty["crowd_median"] < 0.5 * min(x["crowd_median"] for x in later)):
        raise StaleProse("Home court article: 'the edge was the same size in the season of empty and near-empty buildings' no longer holds.")
    edges = [b["edge"] for b in crowd]
    if not (edges == sorted(edges) and crowd[-1]["ci90"][0] > crowd[0]["ci90"][1]):
        raise StaleProse("Home court article: 'the edge rises with the size of the crowd, clear of chance at the ends' no longer holds.")
    if not (top_c["ci90"][0] > low_c["ci90"][1] and top_c["conf"] in PLAIN_CONFERENCES and low_c["conf"] == "Patriot"):
        raise StaleProse("Home court article: the strongest and weakest conferences' edges are no longer clearly apart, the weakest is no "
                         "longer the Patriot League (the sentence adds 'League'), or the strongest has a name it would print as a code.")
    if not (len(crowd) == 4 and [t["team"] for t in doc["teams"] if t["lo"] > fit["edge"]] == [top["team"]] and not any(t["hi"] < fit["edge"] for t in doc["teams"])):
        raise StaleProse("Home court article: 'the quarter of games with the smallest crowds', 'the only building whose range clears the "
                         "league's edge' or 'none clearly below it' no longer holds.")
    if not lg["non_conference"]["ci90"][0] > lg["conference"]["ci90"][1]:
        raise StaleProse("Home court article: 'larger in non-conference games' no longer holds.")
    if not (abs(lg["neutral"]["edge"]) < 0.5 and lg["neutral"]["ci90"][0] < 0 < lg["neutral"]["ci90"][1]):
        raise StaleProse("Home court article: 'the listed home team has no edge on a neutral floor' no longer holds.")
    if not 0.15 <= sp["reliability"] <= 0.35:
        raise StaleProse("Home court article: 'about a quarter of the spread among teams is real' no longer holds.")
    for k in ("fit_to_check", "halves"):
        if not (0 < per[k]["ci90"][0] and per[k]["r"] < 0.25):
            raise StaleProse(f"Home court article: 'a weak carry-over that is not zero' no longer holds ({k}).")
    if not (fc["shrunk"]["change"] > 0 and fc["shrunk"]["ci90"][0] > -0.005 and abs(fc["shrunk"]["change"]) < 0.05):
        raise StaleProse("Home court article: 'a team's own edge, even shrunk, did not improve the forecasts' no longer holds.")
    if not fc["raw"]["ci90"][0] > 0.05:
        raise StaleProse("Home court article: 'the unshrunk edges made the forecasts clearly worse' no longer holds.")
    if not (top["raw"] > 2 * top["edge"] and top["lo"] > fit["edge"] and 1.5 < top["edge"] - fit["edge"] < 3):
        raise StaleProse("Home court article: 'the top building's measured edge is more than twice its best estimate, which is about two "
                         "points above the league's and clear of it' no longer holds.")
    if not doc["teams"][-1]["edge"] > 1.0:
        raise StaleProse("Home court article: 'no building's best estimate is under a point' no longer holds.")
    return N


def tempo_numbers() -> dict:
    """The tempo article's prose numbers, and the claims it makes (StaleProse)."""
    res = json.loads(TEMPO_RESULTS.read_text(encoding="utf-8"))
    rule, pace, fit, check = res["rule"], res["pace"], res["fit"], res["check"]
    label = lambda s: f"{s - 1}–{str(s)[2:]}"  # noqa: E731
    pp = lambda v: f"{100 * v:.1f}"  # noqa: E731
    ppci = lambda ci: f"{100 * ci[0]:.1f} to {100 * ci[1]:.1f}".replace("-", "−")  # noqa: E731
    n1, n2 = lambda v: f"{v:.1f}", lambda v: f"{v:.2f}"  # noqa: E731
    ex = res["trade"][str(10)]
    uf, uc = fit["underdogs"], check["underdogs"]
    sf, sc = fit["spread"], check["spread"]
    ll_f, ll_c = fit["log_loss"], check["log_loss"]
    b_season = [v["b"] for v in rule["by_season"].values()]
    ll = lambda v: f"{v:.5f}"  # noqa: E731
    llci = lambda ci: f"{ci[0]:.5f} to {ci[1]:.5f}"  # noqa: E731
    N = {
        "tempo_fit_first": label(res["seasons"]["fit"][0]), "tempo_fit_last": label(res["seasons"]["fit"][-1]),
        "tempo_check": label(res["seasons"]["check"]), "tempo_fit_games": f"{fit['games']:,}", "tempo_check_games": f"{check['games']:,}",
        "tempo_diff": pp(uf["slow_minus_fast"]), "tempo_diff_ci": ppci(uf["slow_minus_fast_ci90"]),
        "tempo_diff_check": pp(uc["slow_minus_fast"]), "tempo_diff_check_ci": ppci(uc["slow_minus_fast_ci90"]),
        "tempo_rule_diff": pp(uf["rule_slow_minus_fast"]),
        "tempo_beyond": pp(fit["beyond_rule"]["est"]), "tempo_beyond_ci": ppci(fit["beyond_rule"]["ci90"]),
        "tempo_slow_poss": f"{uf['slow_poss']:.0f}", "tempo_fast_poss": f"{uf['fast_poss']:.0f}",
        "tempo_third_lo": n1(pace["third_cuts"][0]), "tempo_third_hi": n1(pace["third_cuts"][1]),
        "tempo_same_pts": n1(fit["same_as_points"]["est"]), "tempo_same_pts_ci": f"{fit['same_as_points']['ci90'][0]:.1f} to {fit['same_as_points']['ci90'][1]:.1f}",
        "tempo_ex_gap": f"{ex['gap']:.0f}", "tempo_ex_poss": f"{ex['poss']:.0f}", "tempo_ex_short": f"{ex['poss'] - ex['cut']:.0f}", "tempo_ex_cut": f"{ex['cut']:.0f}",
        "tempo_ex_p": f"{100 * ex['p']:.1f}%", "tempo_ex_p_short": f"{100 * ex['p_short']:.1f}%",
        "tempo_ex_same_pts": n1(ex["same_as_points"]), "tempo_ex_poss_per_point": f"{ex['poss_per_point']:.0f}",
        "tempo_sd_fixed": n1(rule["sd_fixed"]), "tempo_sd_slow": n1(sf[0]["sd"]), "tempo_sd_fast": n1(sf[-1]["sd"]),
        "tempo_sd_slow_poss": f"{sf[0]['poss']:.0f}", "tempo_sd_fast_poss": f"{sf[-1]['poss']:.0f}",
        "tempo_sd_slow_check": n1(sc[0]["sd"]), "tempo_sd_fast_check": n1(sc[-1]["sd"]),
        "tempo_b": n2(rule["b"]), "tempo_b_ci": f"{rule['b_ci90'][0]:.2f} to {rule['b_ci90'][1]:.2f}",
        "tempo_b_min": n2(min(b_season)), "tempo_b_max": n2(max(b_season)),
        "tempo_pace_p05": f"{pace['p05']:.0f}", "tempo_pace_p95": f"{pace['p95']:.0f}", "tempo_pace_mean": f"{pace['mean']:.0f}",
        "tempo_actual_sd": n1(pace["actual_sd"]),
        "tempo_ll_fixed": ll(ll_f["fixed"]), "tempo_ll_pace": ll(ll_f["pace"]), "tempo_ll_gain": ll(ll_f["gain"]), "tempo_ll_gain_ci": llci(ll_f["gain_ci90"]),
        "tempo_ll_gain_check": ll(ll_c["gain"]), "tempo_ll_gain_check_ci": llci(ll_c["gain_ci90"]),
        "tempo_p95_change": pp(max(ll_f["p95_change"], ll_c["p95_change"])), "tempo_max_change": pp(max(ll_f["max_change"], ll_c["max_change"])),
        "tempo_boot": f"{res['boot']:,}", "tempo_p0": f"{res['p0']:.0f}", "tempo_s0": n1(rule["s0"]),
    }
    # Claims the tempo article makes. If one stops holding, rewrite the sentence.
    if not (uf["slow_minus_fast_ci90"][0] > 0 and uf["slow_minus_fast"] < 0.04):
        raise StaleProse("Tempo article: 'underdogs win a little more often in slow games, with an interval clear of zero' no longer holds.")
    if not uc["slow_minus_fast"] > 0:
        raise StaleProse("Tempo article: 'the check season pointed the same way' no longer holds.")
    if not 0.3 < uf["rule_slow_minus_fast"] / uf["slow_minus_fast"] < 0.7:
        raise StaleProse("Tempo article: 'the square-root rule accounts for about half of the difference' no longer holds.")
    if not (fit["beyond_rule"]["ci90"][0] < 0 < fit["beyond_rule"]["ci90"][1]):
        raise StaleProse("Tempo article: 'the rest of the difference is not clearly more than chance' no longer holds.")
    if not 0.6 < fit["same_as_points"]["est"] < 1.4:
        raise StaleProse("Tempo article: 'the whole difference is worth about one point per 100 possessions' no longer holds.")
    if not (ex["same_as_points"] < 0.5 and ex["gain"] < 0.015):
        raise StaleProse("Tempo article: 'five fewer possessions are worth under half a point per 100 and about a point of win chance' no longer holds.")
    for sp in (sf, sc):
        if not sp[-1]["sd"] > sp[0]["sd"]:
            raise StaleProse("Tempo article: 'results land closer to the forecast in the slowest games than in the fastest' no longer holds.")
    if not (0 < rule["b_ci90"][0] < 0.5 < rule["b_ci90"][1]):
        raise StaleProse("Tempo article: 'the spread grows with pace, in line with the square-root rule' no longer holds.")
    for x in (ll_f, ll_c):
        if not (x["gain_ci90"][0] > 0 and x["gain"] < 0.001):
            raise StaleProse("Tempo article: 'a pace-aware spread was slightly better on games it was not fitted on' no longer holds.")
        if not x["p95_change"] < 0.01:
            raise StaleProse("Tempo article: 'the pace-aware spread moves a win probability by under a point in 95 games of 100' no longer holds.")
    return N


def backtest_reference() -> dict:
    """The registered backtest of the published version, for the live record's page: a backtest, labeled as one."""
    m = registry.get(MODEL)
    rep = json.loads((ROOT / "models" / "cbb" / "team_rating" / "backtest" / f"{m.version}.json").read_text(encoding="utf-8"))
    ev = rep["evaluation"]
    return {"version": rep["version"], "seasons": rep["folds"], "games": int(ev["n"]), "mae": round(ev["point"], 3),
            **{f"mae_{b}": round(ev["baselines"][b]["value"], 3) for b in G.BASELINES}}


def today_games(season: int, on: pd.Timestamp, slugs: dict[int, str]) -> dict:
    """today.json (HAB-6, /cbb/today/): the ledger's own forecasts for game day `on`, as frozen before tip-off (never
    recomputed), and the results of the last earlier game day whose games are all resolved, beside their forecasts.
    Tip-off in US Eastern time."""
    forecasts, resolutions = ledger.read("cbb", season)
    res = {r["forecast_id"]: r for r in resolutions}
    done = {k: r for k, r in res.items() if r.get("status") == "scored"}
    games = [f for f in forecasts if f.get("target") == "home_margin" and f["detail"].get("kind") == "game"]
    day = on.strftime("%Y-%m-%d")

    def row(f: dict) -> dict:
        d = f["detail"]
        tip = pd.Timestamp(d["tipoff"]).tz_convert("America/New_York")
        return {"id": int(f["entity_id"]), "tip": tip.strftime("%Y-%m-%dT%H:%M"), "home_id": int(d["home_id"]), "away_id": int(d["away_id"]),
                "home": d["home"], "away": d["away"], "home_slug": slugs.get(int(d["home_id"])), "away_slug": slugs.get(int(d["away_id"])),
                "neutral": bool(d["neutral"]), "type": d["game_type"], "margin": f["point"], "lo80": f["lo80"], "hi80": f["hi80"],
                "p_home": d["p_home"], "total": d["total"]}

    today = sorted((row(f) for f in games if f["detail"]["game_day"] == day), key=lambda r: (r["tip"], r["id"]))
    by_day: dict[str, list[dict]] = {}
    for f in games:
        by_day.setdefault(f["detail"]["game_day"], []).append(f)
    # the last game day whose every forecast is resolved (resolutions come two days on), with at least one scored game
    past_days = sorted(d for d, fs in by_day.items() if d < day and all(f["forecast_id"] in res for f in fs)
                       and any(f["forecast_id"] in done for f in fs))
    last = []
    if past_days:
        for f in games:
            if f["detail"]["game_day"] == past_days[-1] and f["forecast_id"] in done:
                r = done[f["forecast_id"]]
                last.append({**row(f), "actual": r["actual"], "score": r.get("sample")})
        last.sort(key=lambda r: (r["tip"], r["id"]))
    stamp = registry.stamp(MODEL)
    return {"day": day, "games": today, "last_day": past_days[-1] if past_days else None, "last": last,
            "model": stamp["label"], "version": stamp["version"]}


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
    write_json(OUT / "today.json", today_games(cfg.season, on, {int(r.id): r.slug for r in tl.itertuples()}), indent=1)
    tg = {"season": cfg.season, "through": meta["through"],
          "fields": ["date", "opp", "opp_name", "site", "status", "pf", "pa", "conf"],
          "teams": team_games(loader, cfg.season, as_of, tl, on)}
    write_json(OUT / "team_games.json", tg)
    by_team = team_players(loader, cfg.season, as_of, tl, on)
    write_json(OUT / "team_players.json", {"season": cfg.season, "through": meta["through"], "fields": PLAYER_FIELDS, "teams": by_team})
    # The address of every player page (CBB-PLAYERS): only grows, so a page never loses its address and a changed
    # spelling keeps the old one as a redirect (site/build/cbb_players.py).
    write_json(OUT / "player_urls.json", update_registry(OUT / "player_urls.json", page_players(by_team)))
    write_json(OUT / "player_bio.json", {"season": cfg.season, "fields": BIO_FIELDS, "players": player_bio(loader, cfg.season, as_of, by_team)})

    tp = three_point(loader, on, cfg.season, ratings)
    write_json(OUT / "three_point.json", tp)
    write_json(OUT / "tempo.json", tempo())
    write_json(OUT / "tournament_history.json", tournament_history(), indent=1)
    hc = home_court([{"id": int(r.id), "slug": r.slug, "team": r.school, "conf": r.conference} for r in tl.itertuples()])
    write_json(OUT / "home_court.json", hc)
    published = OUT / "nonconf.json"
    nc = NC.document(ratings, on, json.loads(published.read_text(encoding="utf-8")) if published.exists() else None)
    write_json(published, nc)
    tg["teams"] = {str(k): v for k, v in tg["teams"].items()}
    cl = CL.document(ratings, tg)
    write_json(OUT / "close.json", cl)
    write_json(OUT / "lines.json", upcoming_lines(loader, cfg.season, on, as_of))
    write_json(OUT / "graded.json", graded(loader, cfg.season, as_of), indent=1)
    races = conference_races(loader, cfg.season, on, as_of, cfg.history_seasons, meta["matchup"]["margin_sd"])
    races["model"] = {**registry.stamp(RACE_MODEL), "state": require_passing(RACE_MODEL)["state"]}
    races["calibration"] = json.loads(RACE_DEV.read_text(encoding="utf-8"))["calibration"]   # stated on the pages (2022-2025)
    write_json(OUT / "races.json", races, indent=1)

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
    N.update(tempo_numbers())
    N.update(home_court_numbers(hc))
    N.update(NC.numbers(nc))
    N.update(CL.numbers(cl))
    write_numbers("cbb", N, "cbb/export_site_data.py")
    print(f"cbb: {meta['teams']} teams through {meta['through']} ({meta['games']:,} counted games); model {status['state']}")


if __name__ == "__main__":
    main()
