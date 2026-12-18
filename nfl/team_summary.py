"""Summary and static tables for the NFL team pages (PLAN-seo S2 standard, BACKLOG SEO-2b).

Built by rule from site/data/nfl for the view a team page opens on: the current season through its last
week, opponent-adjusted, garbage time removed, all plays. The interactive page (site/nfl/teams/_team.qmd)
draws over the static block. tests/test_team_pages.py checks every number in a summary is in the page's
tables. Ranking, splits, and the game log are shared with CFB (football/common/pages.py).
"""
from __future__ import annotations

from football.common.pages import League, game_log, ordinal, ordn, pick, signed, split_fact, splits, tiles

__all__ = ["League", "ordinal", "page_description", "page_title", "static_block", "summary"]

TITLE_MAX = 60 - len(" – Sparvi")     # site/build/seo.py checks the full <title>
DESC = (120, 155)


def page_title(name: str, season: int, L: League | None = None, team: str | None = None) -> str:
    """The page's <title>, without the site's suffix: the team, the season, then what the page shows: its offense and
    defense ranks when it has played (TEAM-RANK-TITLES, Dec 2026: the searches are "<team> offense ranking"). The first
    option that fits; every option keeps the team and the season."""
    ro = rd = None
    if L is not None and team is not None and L.val(team, "off_epa_adj") is not None and L.val(team, "def_epa_adj") is not None:
        ro, _ = L.field_rank(team, "off_epa_adj")
        rd, _ = L.field_rank(team, "def_epa_adj", True)
    ranked = [] if ro is None or rd is None else [f"{name} {season}: offense {ordinal(ro)}, defense {ordinal(rd)}"]
    options = [*ranked, f"{name} {season}: efficiency and EPA by week", f"{name} {season} efficiency, EPA by week",
               f"{name} {season}: EPA by week", f"{name} {season}"]
    return next(o for o in options if len(o) <= TITLE_MAX)


def page_description(L: League, team: str, season: int, first: int) -> str:
    """The meta description: the record and the two ranks the page's tiles show, then what else is on the page.
    Before a team's first game of the season it describes the page instead."""
    T = L.teams[team]
    name = T["name"]
    plain = (f"{name} ({T['division']}) offense and defense in EPA per play and success rate, week by week, with pass and run "
             f"splits and results, {first}–{season}.")
    if L.val(team, "off_epa_adj") is None or L.val(team, "def_epa_adj") is None:
        return plain
    ro, n = L.field_rank(team, "off_epa_adj")
    rd, _ = L.field_rank(team, "def_epa_adj", True)
    now = f"{name} through week {L.week} of {season}: {L.record(team)}, {ordinal(ro)} of {n} on offense and {ordinal(rd)} on defense in "
    options = [f"{now}opponent-adjusted EPA per play. Every week since {first}, with pass and run splits.",
               f"{now}opponent-adjusted EPA per play. Week by week, with splits.",
               f"{now}opponent-adjusted EPA per play. Week by week.", f"{now}opponent-adjusted EPA per play.",
               f"{now}EPA per play, opponent-adjusted, week by week.", f"{now}EPA per play.", plain]
    return next((o for o in options if DESC[0] <= len(o) <= DESC[1]), plain)


def summary(L: League, team: str, season: int) -> str:
    T = L.teams[team]
    name = T["name"]
    o, d, net = L.val(team, "off_epa_adj"), L.val(team, "def_epa_adj"), L.net(team)
    if o is None or d is None:
        return f"The {name} have no {season} games in the data yet."
    ro, n = L.field_rank(team, "off_epa_adj")
    rd, _ = L.field_rank(team, "def_epa_adj", True)
    s = [pick(f"{team}base", [f"Through week {L.week} of {season}, the {name} are {L.record(team)}.",
                              f"The {name} are {L.record(team)} through week {L.week} of {season}."]),
         f"Opponent-adjusted, the offense ranks {ordinal(ro)} of {n} in EPA per play ({signed(o)}) "
         f"and the defense {ordinal(rd)} ({signed(d)} allowed)."]
    # One more fact, by rule: the division's best or worst net EPA, else a pass/run split in the top or bottom 3.
    nets = sorted((t for t, x in L.teams.items() if x["division"] == T["division"] and L.net(t) is not None),
                  key=lambda t: -L.net(t))
    if len(nets) > 1 and team in (nets[0], nets[-1]):
        s.append(f"The team's net EPA per play ({signed(net)}) is the {'best' if team == nets[0] else 'worst'} in the {T['division']}.")
    elif fact := split_fact(L, team):
        s.append(fact)
    return " ".join(s)


def static_block(L: League, team: str, season: int, team_href) -> str:
    """Tiles, splits, and the game log as plain HTML: what a crawler or a reader without JavaScript sees."""
    rn, n = L.rank(team, L.net)
    ro, _ = L.field_rank(team, "off_epa_adj")
    rd, _ = L.field_rank(team, "def_epa_adj", True)
    return "\n".join([
        f"<h3>{season} through week {L.week}</h3>",
        tiles([("Record", L.record(team)), (f"Offense EPA/play · {ordn(ro)} of {n}", signed(L.val(team, "off_epa_adj"))),
               (f"Defense EPA/play · {ordn(rd)} of {n} (allowed)", signed(L.val(team, "def_epa_adj"))),
               (f"Net EPA/play · {ordn(rn)} of {n}", signed(L.net(team)))]),
        splits(L, team),
        game_log(L, team, team_href, lambda t: t["id"])])
