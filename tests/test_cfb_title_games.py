"""cfb/title_loss/games.py: this season's conference championship games are found from the schedule (synthetic data)."""
import pandas as pd

from cfb.title_loss.games import FULL_WEEK, by_schedule

CONFS = [f"Conf {i}" for i in range(9)]


def game(i, week, home_conf, away_conf, neutral=False, day=1, season_type="regular"):
    return {"id": i, "week": week, "seasonType": season_type, "startDate": f"2026-12-{day:02d}T20:00:00.000Z",
            "neutralSite": neutral, "homeTeam": f"H{i}", "awayTeam": f"A{i}", "homeConference": home_conf,
            "awayConference": away_conf}


def schedule(title_games=True):
    rows = [game(1000 * w + i, w, CONFS[i % 9], CONFS[i % 9]) for w in (12, 13) for i in range(FULL_WEEK + 5)]
    rows += [game(13900, 13, CONFS[0], CONFS[1]), game(13901, 13, "FBS Independents", None)]
    if title_games:
        rows += [game(14000 + i, 14, c, c, neutral=i < 5, day=5) for i, c in enumerate(CONFS)]
        rows += [game(14100, 14, CONFS[5], CONFS[5], day=6),        # a postponed game, later than its conference's title game
                 game(14101, 14, CONFS[0], CONFS[0], day=4),        # a postponed game, earlier and not at a neutral site
                 game(14102, 14, "FBS Independents", "Pioneer")]
    rows += [game(15000, 15, CONFS[2], CONFS[2], neutral=True, day=12),   # two conference members' non-conference rivalry game
             game(20000, 1, CONFS[3], CONFS[3], season_type="postseason")]
    return pd.DataFrame(rows)


def test_one_game_a_conference_in_the_week_after_the_last_full_week():
    t = by_schedule(schedule())
    assert set(t["week"]) == {14} and sorted(t["homeConference"]) == CONFS
    # the neutral-site game beats a postponed one; with no neutral site, the later game does
    assert set(t["id"]) == {14000, 14001, 14002, 14003, 14004, 14100, 14006, 14007, 14008}


def test_empty_until_the_title_games_are_scheduled():
    assert by_schedule(schedule(title_games=False)).empty         # the lone later game is not a title week
    early = schedule(title_games=False)
    assert by_schedule(early[early["week"] < 12]).empty           # no full week at all
