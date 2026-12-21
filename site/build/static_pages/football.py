"""Static first paint for the football tools (TRAFFIC-2): the default views of site/nfl/tools/team-efficiency.qmd,
site/nfl/tools/matchup.qmd, site/cfb/tools/team-ratings.qmd and site/cfb/tools/matchup.qmd, from site/data/nfl and
site/data/cfb. The as-of date is the last game's date in the sport's data-check status (site/data/status/<sport>.json,
`data_through.last_game`): the tools' own files carry a season and a week, no date.

Numbers are formatted here, not with static_tools' `num`/`signed`/`pct`: these pages print four-decimal values to three
places and differences of two values, where JavaScript's toFixed rounds the stored binary value (0.0345 can go either
way) and a rounding of the decimal as written would differ in some cells."""
from __future__ import annotations

import math

from static_tools import DASH, ROWS, Static, esc, fixed, link, load
from team_logos import img as logo

Z80 = 1.2815515655446004
MINUS = "−"


# ---- the page scripts' formatting (assets/js/sparvi.js `S.fmt`) ----
_fixed = fixed


def _num(v, d: int = 1) -> str:
    return DASH if v is None else _fixed(v, d)


def _signed(v, d: int = 1) -> str:
    return DASH if v is None else ("+" if v > 0 else "") + _fixed(v, d)


def _pct(v, d: int = 1) -> str:
    return DASH if v is None else _fixed(100 * v, d) + "%"


def _int(v) -> str:
    return DASH if v is None else f"{math.floor(v + 0.5):,}"


def _sgn(v, d: int = 1) -> str:
    """The matchup pages' `sgn`: a true minus sign."""
    return ("+" if v > 0 else MINUS if v < 0 else "") + _fixed(abs(v), d)


def _plain(v) -> str:
    """A value the script prints as it is (a poll rank); nothing when there is none."""
    return "" if v is None else str(int(v)) if float(v).is_integer() else str(v)


def _through(sport: str, season: int) -> str:
    """The date of the last game in the sport's data, from its data checks. The checks run before every build, so the
    status and the tool files describe the same pull; a status for another season is refused."""
    t = load(f"status/{sport}.json")["data_through"]
    if int(t["season"]) != int(season) or not t.get("last_game"):
        raise ValueError(f"status/{sport}.json: data_through {t} has no last game for season {season}")
    return str(t["last_game"])[:10]


def _rows_at(file: dict, k: int, gt: str = "no_gt") -> list[dict]:
    """The scripts' `rowsAt`: one row per team with every field's value in week index `k`, teams with a game only."""
    out = []
    for t in file["teams"]:
        s = t["series"][gt]
        r = {"id": t["id"], "conf": t.get("conf")}
        for fld in file["fields"]:
            r[fld] = s[fld][k] if s.get(fld) else None
        if r["games"] is not None and r["games"] > 0:
            out.append(r)
    return out


def expected(margin: float, sd: float) -> dict:
    """The last lines of nfl/team_efficiency/matchup.py `expected` and cfb/adjusted_ratings/matchup.py `expected`,
    restated here because build steps use the standard library only: the 80% range and team A's win chance from an
    expected margin and its spread. Each builder works out the margin as its page's script does."""
    return {"margin": margin, "lo": margin - Z80 * sd, "hi": margin + Z80 * sd, "p": 0.5 * (1 + math.erf(margin / (sd * math.sqrt(2))))}


# ---- NFL ----
def _nfl_href(team_id: str) -> str:
    return f"/nfl/teams/{team_id.lower()}/"


def nfl_efficiency() -> Static:
    """Default view: the current season through its latest week, season to date, opponent-adjusted, garbage time
    removed, all plays; sorted by net EPA/play, best first."""
    meta = load("nfl/meta.json")
    season = meta["season"]
    weeks = meta["weeks"][str(season)]
    k, week = len(weeks) - 1, weeks[-1]
    info = {t["id"]: t for t in load("nfl/teams.json")}
    rows = [r for r in _rows_at(load(f"nfl/team_week_{season}.json"), k) if r["off_epa_adj"] is not None and r["def_epa_adj"] is not None]
    for r in rows:
        r["net"] = r["off_epa_adj"] - r["def_epa_adj"]
    rows.sort(key=lambda r: r["net"], reverse=True)

    def name(r: dict) -> str:
        return link(_nfl_href(r["id"]), esc(info[r["id"]]["name"]))

    top, second = rows[0], rows[1]
    best_off = max(rows, key=lambda r: r["off_epa_adj"])
    best_def = min(rows, key=lambda r: r["def_epa_adj"])
    summary = (f"Through week {week} of the {season} season, the {name(top)} have the best net EPA per play of the {len(rows)} NFL teams: "
               f"{_signed(top['net'], 3)}, ahead of the {name(second)} at {_signed(second['net'], 3)}. "
               f"The {name(best_off)} have the best offense ({_signed(best_off['off_epa_adj'], 3)} EPA per play) and the {name(best_def)} "
               f"the best defense ({_signed(best_def['def_epa_adj'], 3)} allowed). "
               f"These numbers are adjusted for opponents, with garbage time removed.")
    cols = [("Team", "l"), ("G", ""), ("Net EPA/play", ""), ("Off EPA/play", ""), ("Def EPA/play", ""), ("Off success", ""), ("Def success", ""),
            ("Early-down pass", ""), ("PROE", ""), ("Off explosive", ""), ("Def explosive", ""), ("Off TO", ""), ("Def TO", "")]
    out = [[logo("nfl", r["id"].lower()) + link(_nfl_href(r["id"]), f'{esc(r["id"])} <span class="muted">{esc(info[r["id"]]["nick"])}</span>'), _int(r["games"]),
            _signed(r["net"], 3), _signed(r["off_epa_adj"], 3), _signed(r["def_epa_adj"], 3), _pct(r["off_sr"]), _pct(r["def_sr"]),
            _pct(r["off_edpr"]), DASH if r["off_proe"] is None else ("+" if r["off_proe"] > 0 else "") + _fixed(100 * r["off_proe"], 1),
            _pct(r["off_expl"]), _pct(r["def_expl"]), _pct(r["off_to"]), _pct(r["def_to"])] for r in rows[:ROWS]]
    return Static(summary, _through("nfl", season), cols, out, asof_label="Through the games of",
                  caption=f"The top {len(out)} of {len(rows)} teams by net EPA per play. Every team, week and split loads with the page.")


def nfl_matchup() -> Static:
    """Default view: the two top-rated teams at a neutral site; the table is those two teams' ratings."""
    d = load("nfl/matchup.json")
    line, teams = d["line"], d["teams"]
    a, b = sorted(teams, key=lambda t: t["rank"])[:2]
    x = expected(line["points_per_net"] * (a["net"] - b["net"]), line["margin_sd"])
    fav, other = (a, b) if x["margin"] >= 0 else (b, a)

    def name(t: dict) -> str:
        return link(_nfl_href(t["id"]), esc(t["name"]))

    summary = (f"The two top-rated teams at a neutral site, from the ratings through week {d['through_week']} of {d['season']}: "
               f"the {name(fav)} by {_num(abs(x['margin']))} points over the {name(other)}. "
               f"The ratings give the {esc(a['name'])} a {_num(100 * x['p'], 0)}% chance to win and the {esc(b['name'])} {_num(100 * (1 - x['p']), 0)}%. "
               f"Four games in five like this one should land between {esc(a['name'])} {_sgn(x['lo'])} and {esc(a['name'])} {_sgn(x['hi'])}; "
               f"home field is worth {_num(line['home_points'])} points. Choose any two of the {len(teams)} teams and a site to see the same for them.")
    cols = [("Team", "l"), ("Net rating", ""), ("Offense", ""), ("Defense", ""), ("Rank", "")]
    rows = [[name(t), _sgn(t["net"], 3), _sgn(t["off"], 3), _sgn(t["def"], 3), f"{t['rank']} of {len(teams)}"]
            for t in sorted((a, b), key=lambda t: t["rank"])]
    return Static(summary, _through("nfl", d["season"]), cols, rows, asof_label="From the ratings through the games of")


# ---- college football ----
def _cfb_link(info: dict | None, label: str) -> str:
    return link(f"/cfb/teams/{info['slug']}/", esc(label)) if info else esc(label)


def cfb_ratings() -> Static:
    """Default view: the current season through its latest week, all FBS, season to date, opponent-adjusted, garbage
    time removed, all plays; sorted by power rating rank."""
    meta = load("cfb/meta.json")
    season = meta["season"]
    weeks = meta["weeks"][str(season)]
    k, week = len(weeks) - 1, weeks[-1]
    info = {t["id"]: t for t in load("cfb/teams.json")}
    rows = [r for r in _rows_at(load(f"cfb/team_week_{season}.json"), k) if r["off_epa_adj"] is not None and r["def_epa_adj"] is not None]
    # Files from before the rating's two parts were exported: the script's split from the published weight.
    rated = [r for r in rows if r["power"] is not None and r["elo"] is not None]
    if any(r.get("pw_epa") is None for r in rated):
        mean_elo = sum(r["elo"] for r in rated) / len(rated)
        for r in rated:
            if r.get("pw_epa") is None:
                r["pw_elo"] = meta["power_model"]["points_per_elo"] * (r["elo"] - mean_elo)
                r["pw_epa"] = r["power"] - r["pw_elo"]
    n_at: dict = {}
    for r in rows:
        if r["rank"] is not None:
            n_at[r["rank"]] = n_at.get(r["rank"], 0) + 1
    for r in rows:
        r["net"] = r["off_epa_adj"] - r["def_epa_adj"]
        r["gap"] = r["rank"] - r["ap"] if r["ap"] is not None and r["rank"] is not None else None
        r["tied"] = n_at.get(r["rank"], 0) > 1
    rows.sort(key=lambda r: 999 if r["rank"] is None else r["rank"])

    def team(r: dict) -> str:
        return _cfb_link(info.get(r["id"]), r["id"])

    def gap(v) -> str:
        return "" if v is None else f"{_plain(v)} spots lower" if v > 0 else f"{_plain(-v)} spots higher" if v < 0 else "same"

    top, second = rows[0], rows[1]
    summary = (f"Through week {week} of the {season} season, {team(top)} has the highest power rating of the {len(rows)} FBS teams: "
               f"{_signed(top['power'])} points against an average FBS team on a neutral field, {_signed(top['pw_epa'])} from this season's "
               f"opponent-adjusted efficiency and {_signed(top['pw_elo'])} from Elo. {team(second)} is second at {_signed(second['power'])}. "
               f"Home field is worth {_num(meta['power_model']['home_points'])} points.")
    cols = [("#", ""), ("Team", "l"), ("Conf", "l"), ("G", ""), ("Power", ""), ("EPA part", ""), ("Elo part", ""), ("AP", ""), ("CFP", ""),
            ("AP vs power", ""), ("Net EPA/play", ""), ("Off EPA/play", ""), ("Def EPA/play", ""), ("Off success", ""), ("Def success", ""), ("Elo", "")]
    out = [[DASH if r["rank"] is None else ("T-" if r["tied"] else "") + _plain(r["rank"]), logo("cfb", (info.get(r["id"]) or {}).get("slug")) + team(r), DASH if r["conf"] is None else esc(r["conf"]),
            _int(r["games"]), _signed(r["power"]), _signed(r.get("pw_epa")), _signed(r.get("pw_elo")), _plain(r["ap"]), _plain(r["cfp"]), gap(r["gap"]),
            _signed(r["net"], 3), _signed(r["off_epa_adj"], 3), _signed(r["def_epa_adj"], 3), _pct(r["off_sr"]), _pct(r["def_sr"]), _int(r["elo"])]
           for r in rows[:ROWS]]
    return Static(summary, _through("cfb", season), cols, out, asof_label="Through the games of",
                  caption=f"The top {len(out)} of {len(rows)} teams by power rating. Every team, week and conference loads with the page.")


def cfb_matchup() -> Static:
    """Default view: the two teams with the highest power ratings at a neutral site; the table is those two teams'
    ratings and their parts."""
    meta = load("cfb/meta.json")
    wk = load(f"cfb/team_week_{meta['season']}.json")
    info = {t["id"]: t for t in load("cfb/teams.json")}
    pm, week = meta["power_model"], wk["weeks"][-1]
    teams = []
    for t in wk["teams"]:
        s = t["series"]["no_gt"]
        if s["power"][-1] is not None and info.get(t["id"], {}).get("slug"):
            teams.append({"id": t["id"], "conf": t["conf"], "power": s["power"][-1], "epa": s["pw_epa"][-1], "elo": s["pw_elo"][-1], "rank": s["rank"][-1]})
    teams.sort(key=lambda t: t["id"])
    a, b = sorted(teams, key=lambda t: -t["power"])[:2]
    x = expected(a["power"] - b["power"], pm["margin_sd"])
    fav, other = (a, b) if x["margin"] >= 0 else (b, a)

    def team(t: dict) -> str:
        return _cfb_link(info[t["id"]], t["id"])

    summary = (f"The two top-rated teams at a neutral site, from the power ratings through week {week} of {meta['season']}: "
               f"{team(fav)} by {_num(abs(x['margin']))} points over {team(other)}. "
               f"The ratings give {esc(a['id'])} a {_num(100 * x['p'], 0)}% chance to win and {esc(b['id'])} {_num(100 * (1 - x['p']), 0)}%. "
               f"Four games in five like this one should land between {esc(a['id'])} {_sgn(x['lo'])} and {esc(a['id'])} {_sgn(x['hi'])}; "
               f"home field is worth {_num(pm['home_points'])} points. Choose any two of the {len(teams)} rated FBS teams and a site to see the same for them.")
    cols = [("Team", "l"), ("Conference", "l"), ("Power rating", ""), ("Efficiency part", ""), ("Elo part", ""), ("Rank", "")]
    rows = [[team(t), esc(t["conf"]), _sgn(t["power"]), _sgn(t["epa"]), _sgn(t["elo"]), f"{t['rank']} of {len(teams)}"]
            for t in sorted((a, b), key=lambda t: t["rank"])]
    return Static(summary, _through("cfb", meta["season"]), cols, rows, asof_label="From the ratings through the games of")


PAGES = {"nfl/tools/team-efficiency.html": nfl_efficiency, "nfl/tools/matchup.html": nfl_matchup,
         "cfb/tools/team-ratings.html": cfb_ratings, "cfb/tools/matchup.html": cfb_matchup}
