"""Summary and static tables for the CFB team pages (PLAN-seo S2 standard, BACKLOG SEO-2b).

Built by rule from site/data/cfb for the view a team page opens on: the team's latest FBS season through its
last week, opponent-adjusted, garbage time removed, all plays. The interactive page
(site/cfb/teams/_team.qmd) draws over the static block. tests/test_team_pages.py checks every number in a
summary is in the page's tables. Ranking, splits, and the game log are shared with the NFL
(football/common/pages.py).
"""
from __future__ import annotations

import html

from football.common.pages import League, game_log, ordinal, ordn, signed, split_fact, splits, tiles

__all__ = ["League", "page_description", "page_title", "power_rank", "power_str", "static_block", "summary"]

TITLE_MAX = 60 - len(" – Sparvi")     # site/build/seo.py checks the full <title>
DESC = (120, 155)


def fit(options: list[str], lo: int, hi: int, what: str) -> str:
    for s in options:
        if lo <= len(s) <= hi:
            return s
    raise ValueError(f"no {what} fits {lo}-{hi} characters: {options}")


def page_title(name: str, season: int, L: League | None = None, tid: str | None = None) -> str:
    """The page's <title>, without the site's suffix: the team, the season its page opens on (a former FBS team's
    last FBS season), then the answer the page gives: its record and power rank, as the tiles print them (GSC-2,
    Dec 2026), or with no rating what the page shows. The first option that fits; every option keeps the team and
    season. A program with a portal page keeps this title on its team page (PORTAL-PROGRAM): the portal's own page
    answers the portal search."""
    rated = []
    if L is not None and tid is not None and L.val(tid, "power") is not None:
        rank, rec = power_rank(L, tid), L.record(tid)
        rated = [f"{name} football {season}: {rec}, {rank} in power rating", f"{name} football {season}: {rec}, {rank} of {power_n(L)}",
                 f"{name} football {season}: {rec}, {rank}", f"{name} {season}: {rec}, {rank}"]
    return fit([*rated, f"{name} football {season}: power rating by week", f"{name} football {season}: power rating",
                f"{name} {season}: power rating by week", f"{name} football {season}", f"{name} {season}"],
               1, TITLE_MAX, f"title for {name}")


def power_str(x: float | None) -> str:
    """Power rating in points, with a true minus sign (as the page and preview images print it)."""
    return "—" if x is None else f"{x:+.1f}".replace("-", "−")


def power_n(L: League) -> int:
    return sum(L.val(t, "power") is not None for t in L.series)


def power_rank(L: League, tid: str, short: bool = False) -> str:
    """The team's power rank as the pages print it. The rank comes from the unrounded rating (adjusted.py), so two
    teams showing the same rounded rating can hold different ranks; teams whose ratings are exactly equal share one,
    marked "tied for 5th" (short: "T-5th"), the same way the ratings tool marks it."""
    rank = L.val(tid, "rank")
    if rank is None:
        return "—"
    tied = sum(L.val(t, "rank") == rank for t in L.series) > 1
    return ("T-" if short else "tied for ") * tied + ordinal(rank)


def summary(L: League, t: dict, season: int, current_season: int, last_listed: int) -> tuple[str, dict]:
    """One paragraph from the team's latest season, plus the numbers the preview image uses."""
    tid = t["id"]
    record = L.record(tid)
    n = power_n(L)
    power, rank, ap = L.val(tid, "power"), L.val(tid, "rank"), L.val(tid, "ap")
    current = season == current_season
    when = (f"Through week {L.week} of {season}," if current
            else f"In {season}" + ("" if season == last_listed else ", its last FBS season,"))
    s = f"{when} {t['name']} {'is' if current else 'went'} {record}."
    if power is not None:
        s += f" {'Its' if current else 'Its final'} power rating, {power_str(power)} points against an average FBS team, " \
             f"{'ranks' if current else 'ranked'} {power_rank(L, tid)} of {n}"
        s += (f"; the AP poll {'has' if current else 'had'} it {ordinal(ap)}." if ap else
              f"; {'it is' if current else 'it was'} unranked in the AP poll.")
        # One more fact, by rule: best or worst power rating in its conference this season, else a top/bottom-3 split.
        conf = sorted((x for x, tt in L.teams.items() if tt["conf"] == t["conf"] and L.val(x, "power") is not None
                       and season in tt["seasons"]), key=lambda x: -L.val(x, "power"))
        if current and len(conf) > 1 and tid in (conf[0], conf[-1]):
            s += f" That is the {'highest' if tid == conf[0] else 'lowest'} power rating in the {t['conf']}."
        elif fact := split_fact(L, tid):
            s += " " + fact
        ro, n_o = L.field_rank(tid, "off_epa_adj")
        rd, _ = L.field_rank(tid, "def_epa_adj", True)
        if ro is not None and rd is not None:
            s += (f" Adjusted for opponents, its offense {'ranks' if current else 'ranked'} {ordinal(ro)} of {n_o} "
                  f"and its defense {ordinal(rd)}.")
    return s, {"record": record, "power": power, "rank": rank, "rank_str": power_rank(L, tid, short=True), "n": n, "week": L.week, "current": current}


def bowl_line(doc: dict | None, t: dict, link) -> str:
    """CFB-BOWL: the team's bowl this season, and what bowl winners and losers did the next season. `doc` is
    bowl_carry.json, absent until the first export after it shipped; a team with no bowl played yet (or a playoff bye,
    whose first game is nobody's bowl) gets nothing. `link(name)` is an opponent's link, or its name without a page."""
    row = next((r for r in (doc or {}).get("now", {}).get("teams", []) if r["team"] == t["id"]), None)
    if row is None:
        return ""
    fit, s = doc["fit"], doc["seasons"]
    mine, other = ("winners", "losers") if row["won"] else ("losers", "winners")
    return (f'<p class="team-form">{html.escape(t["name"])} {"won" if row["won"] else "lost"} its bowl {row["pf"]}–{row["pa"]} against {link(row["opp"])}. '
            f'After the {s["first"]} to {s["fit_last"]} seasons, bowl {mine} won {100 * fit[mine]["wp_next"]:.1f}% of their regular-season games the next season '
            f'and bowl {other} {100 * fit[other]["wp_next"]:.1f}%. <a href="/cfb/bowl-wins/">Does a bowl win carry into next season?</a></p>')


def page_description(L: League, t: dict, season: int, first: int, current_season: int, last_listed: int) -> str:
    """The meta description: the record, power rating and rank the page's tiles show for the season it opens on, then
    what else is on the page. A team with no rating yet gets a description of the page instead."""
    name, conf, tid = t["name"], t["conf"], t["id"]
    span = f"{first}–{season}" if first != season else str(first)
    plain = [
        f"{name} ({conf}) college football power rating and opponent-adjusted offense and defense, week by week, with AP and CFP ranks and every game, {span}.",
        f"{name} ({conf}) power rating and opponent-adjusted offense and defense, week by week, with AP and CFP ranks and every game, {span}.",
        f"{name} power rating and opponent-adjusted offense and defense, week by week, with AP and CFP ranks and every game, {span}.",
        f"{name} football: power rating, adjusted offense and defense, AP and CFP ranks, and every game result by season, {span}."]
    power = L.val(tid, "power")
    if power is None:
        return fit(plain, *DESC, f"description for {name}")
    current = season == current_season
    when = (f"through week {L.week} of {season}" if current
            else f"in {season}" + ("" if season == last_listed else ", its last FBS season"))
    rating = f"{'power rating' if current else 'final power rating'} {power_str(power)}, {power_rank(L, tid)} of {power_n(L)} FBS teams"
    ro, _ = L.field_rank(tid, "off_epa_adj")
    rd, _ = L.field_rank(tid, "def_epa_adj", True)
    # The searches "<team> offense ranking" and "<team> defense ranking" (TEAM-RANK-TITLES, Dec 2026): the two ranks the
    # tiles show come right after the power rank when they fit; the forms without them stay as the fallback.
    sides = [] if ro is None or rd is None else [f" Offense {ordinal(ro)}, defense {ordinal(rd)}."]
    now = [f"{name} ({conf}) {when}: {L.record(tid)}, {rating}.", f"{name} {when}: {L.record(tid)}, {rating}."]
    now = [a + s for a in now for s in sides] + now
    tails = [f" Offense, defense, AP and CFP ranks and every game by week, {span}.", " Offense, defense, polls and every game by week.",
             " Week by week, with every game.", " Week by week.", ""]
    return fit([a + b for a in now for b in tails] + plain, *DESC, f"description for {name}")


def static_block(L: League, t: dict, season: int, current: bool, team_href) -> str:
    """Tiles, splits, and the game log as plain HTML: what a crawler or a reader without JavaScript sees."""
    tid = t["id"]
    ro, n = L.field_rank(tid, "off_epa_adj")
    rd, _ = L.field_rank(tid, "def_epa_adj", True)
    ap, cfp = L.val(tid, "ap"), L.val(tid, "cfp")
    return "\n".join([
        f"<h3>{season} {'through week ' + str(L.week) if current else 'final'}</h3>",
        tiles([("Record", L.record(tid)), (f"Power rating · {power_rank(L, tid, short=True)} of {power_n(L)}", power_str(L.val(tid, "power"))),
               ("AP / CFP rank · latest polls", f"{ap or 'NR'} / {cfp or 'NR'}"),
               (f"Offense EPA/play · {ordn(ro)} of {n}", signed(L.val(tid, "off_epa_adj"))),
               (f"Defense EPA/play · {ordn(rd)} of {n} (allowed)", signed(L.val(tid, "def_epa_adj")))]),
        splits(L, tid),
        game_log(L, tid, team_href, lambda o: o["name"])])
