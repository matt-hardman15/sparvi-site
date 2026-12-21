"""REV-18c (football/common/pages.py `season_in_games`): the paragraph a football team page says about its own games."""
from football.common.pages import FORM_MIN, League, season_in_games


def game(week, opp, res, pf, pa, off, dfn, plays=60):
    return {"week": week, "opp": opp, "home": True, "res": res, "pf": pf, "pa": pa, "off_ng_epa": off, "def_ng_epa": dfn,
            "off_ng_plays": plays, "def_ng_plays": plays}


def league(games):
    wk = {"weeks": list(range(1, 11)), "teams": [{"id": "A", "series": {"no_gt": {}}}]}
    return League(wk, {"teams": {"A": games}}, [{"id": "A", "name": "Alpha"}, {"id": "B", "name": "Beta <U>", "slug": "beta"}])


HREF = lambda t: f"/x/{t['slug']}/"  # noqa: E731
NAME = lambda t: t["name"]  # noqa: E731


def test_best_and_worst_game_and_the_last_four_per_play():
    g = [game(w, "B", "W", 30, 10, 0.1, 0.0) for w in range(1, 5)] + [game(5, "Gamma", "L", 3, 20, -0.2, 0.3)] \
        + [game(6, "B", "W", 40, 7, 0.5, -0.4), game(7, "B", "W", 21, 20, 0.2, 0.1, plays=30), game(8, "B", "T", 20, 20, 0.0, 0.1, plays=90)]
    assert len(g) == FORM_MIN
    p = season_in_games(league(g), "A", HREF, NAME, article="the ")
    assert p.startswith('<p class="team-form">By net EPA per play in a single game, its best was the week 6 win against the '
                        '<a href="/x/beta/">Beta &lt;U&gt;</a> (40–7, +0.900) and its worst the week 5 loss to the Gamma (3–20, -0.500).')
    # the last four, weighted by plays: offense (-0.2*60 + 0.5*60 + 0.2*30 + 0*90) / 240 = +0.100; defense (0.3*60 - 0.4*60 + 0.1*30 + 0.1*90) / 240 = +0.025
    assert "Over its last four games the offense has gained +0.100 EPA per play and the defense has allowed +0.025, against +0.100 and 0.000 in the 4 before." in p
    assert "Four games is a small sample. Single games are raw, not adjusted for opponents.</p>" in p
    past = season_in_games(league(g), "A", HREF, NAME, current=False)
    assert "its best was the week 6 win against <a" in past and "Over its last" not in past        # a finished season: no form


def test_too_few_games_say_nothing_and_seven_give_no_form():
    g = [game(w, "B", "W", 30, 10, 0.1, 0.0) for w in range(1, 8)]
    assert season_in_games(league(g[:3]), "A", HREF, NAME) == ""
    assert season_in_games(league(g + [{"week": 8, "opp": "B", "res": None}]), "A", HREF, NAME).count("Over its last") == 0
    assert season_in_games(league([]), "A", HREF, NAME) == season_in_games(league(g), "Z", HREF, NAME) == ""
