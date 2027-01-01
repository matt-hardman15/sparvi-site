"""NFL-PLAYOFFS: the field and its games from the schedule (nfl/playoffs.py), the standing test on the file
(plausibility/nfl.py `playoff_problems`) and the page and team sections written from it (site/build/nfl_playoffs.py)."""
import copy
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from nfl import playoffs as P
from plausibility.nfl import playoff_problems

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))
import nfl_playoffs as npo  # noqa: E402

TEAMS = json.loads((ROOT / "site/data/nfl/teams.json").read_text(encoding="utf-8"))
MU = json.loads((ROOT / "site/data/nfl/matchup.json").read_text(encoding="utf-8"))
SEASON = MU["season"]
WEEK = json.loads((ROOT / f"site/data/nfl/team_week_{SEASON}.json").read_text(encoding="utf-8"))


def _sched(rounds: int = 1, played: int = 0) -> pd.DataFrame:
    """A season in which each conference's teams, in id order, win 16, 15, ... games; the first seven make the field,
    the first has the bye, and the home team wins every playoff game played. `rounds`: playoff rounds listed;
    `played`: how many of the listed playoff games have a score."""
    rows, n = [], 0

    def game(kind, week, day, home, away, hs=None, as_=None):
        nonlocal n
        n += 1
        rows.append({"game_id": f"{SEASON}_{week:02d}_{away}_{home}_{n}", "season": SEASON, "game_type": kind, "week": week, "gameday": day,
                     "home_team": home, "away_team": away, "home_score": hs, "away_score": as_})

    seeds = {}
    for conf in ("AFC", "NFC"):
        ids = sorted(t["id"] for t in TEAMS if t["conf"] == conf)
        seeds[conf] = ids[:7]
        for i, t in enumerate(ids):
            for k in range(17):                                   # 17 games against a filler opponent outside the league
                win = k < 16 - i
                game("REG", k + 1, f"{SEASON}-09-{k + 1:02d}", t, "XXX", 24 if win else 10, 10 if win else 24)
    post = []
    for s in seeds.values():
        post += [("WC", 19, f"{SEASON + 1}-01-09", s[1], s[6]), ("WC", 19, f"{SEASON + 1}-01-09", s[2], s[5]), ("WC", 19, f"{SEASON + 1}-01-10", s[3], s[4])]
    if rounds > 1:
        for s in seeds.values():
            post += [("DIV", 20, f"{SEASON + 1}-01-16", s[0], s[3]), ("DIV", 20, f"{SEASON + 1}-01-17", s[1], s[2])]
    if rounds > 2:
        post += [("CON", 21, f"{SEASON + 1}-01-24", s[0], s[1]) for s in seeds.values()]
    if rounds > 3:
        post.append(("SB", 22, f"{SEASON + 1}-02-07", seeds["AFC"][0], seeds["NFC"][0]))
    for i, (kind, week, day, home, away) in enumerate(post):
        game(kind, week, day, home, away, *((27, 20) if i < played else (None, None)))
    df = pd.DataFrame(rows)
    return df[df["away_team"].ne("XXX") | df["game_type"].eq("REG")].assign(home_score=lambda d: d["home_score"].astype("float"), away_score=lambda d: d["away_score"].astype("float"))


def test_no_page_until_the_schedule_lists_a_playoff_game():
    s = _sched()
    assert P.document(s[s["game_type"] == "REG"], MU, TEAMS, WEEK) is None


def test_the_field_is_the_wild_card_teams_and_each_conference_top_seed():
    d = P.document(_sched(), MU, TEAMS, WEEK)
    afc = sorted(t["id"] for t in TEAMS if t["conf"] == "AFC")
    nfc = sorted(t["id"] for t in TEAMS if t["conf"] == "NFC")
    assert {t["id"] for t in d["teams"]} == set(afc[:7]) | set(nfc[:7])
    assert {t["id"] for t in d["teams"] if t["bye"]} == {afc[0], nfc[0]} and d["rounds"] == ["WC"] and d["champion"] is None
    top = next(t for t in d["teams"] if t["id"] == afc[0])
    assert (top["w"], top["l"], top["t"]) == (16, 1, 0) and top["out"] is None
    assert [t["rank"] for t in d["teams"]] == sorted(t["rank"] for t in d["teams"])                       # best rating first
    last = len(WEEK["weeks"]) - 1                                                                       # offense and defense: the team page's measure
    allowed = {t["id"]: t["series"]["no_gt"]["def_epa_adj"][last] for t in WEEK["teams"]}
    assert top["def_rank"] == 1 + sum(v < allowed[top["id"]] for v in allowed.values())
    g = d["games"][0]
    want = MU["line"]["home_points"] + MU["line"]["points_per_net"] * (next(t["net"] for t in MU["teams"] if t["id"] == g["home"])
                                                                       - next(t["net"] for t in MU["teams"] if t["id"] == g["away"]))
    assert not g["played"] and g["margin"] == pytest.approx(want, abs=0.051) and g["lo80"] < g["margin"] < g["hi80"] and "home_points" not in g


def test_two_idle_teams_level_on_record_leave_the_bye_unknown():
    s = _sched()
    afc = sorted(t["id"] for t in TEAMS if t["conf"] == "AFC")
    s.loc[(s["home_team"] == afc[7]) & (s["game_type"] == "REG"), ["home_score", "away_score"]] = [24.0, 10.0]      # the eighth team wins 17
    s.loc[(s["home_team"] == afc[0]) & (s["game_type"] == "REG"), ["home_score", "away_score"]] = [24.0, 10.0]      # and so does the top seed
    with pytest.raises(ValueError, match="bye is not known"):
        P.document(s, MU, TEAMS, WEEK)


def test_a_played_game_is_its_result_and_puts_the_loser_out():
    d = P.document(_sched(rounds=4, played=13), MU, TEAMS, WEEK)
    afc = sorted(t["id"] for t in TEAMS if t["conf"] == "AFC")
    assert d["rounds"] == ["WC", "DIV", "CON", "SB"] and all(g["played"] and "margin" not in g for g in d["games"]) and d["champion"] == afc[0]
    outs = {t["id"]: t["out"] for t in d["teams"]}
    assert outs[afc[6]] == "WC" and outs[afc[3]] == "DIV" and outs[afc[1]] == "CON" and outs[afc[0]] is None
    assert d["games"][-1]["site"] == "n" and sum(o is None for o in outs.values()) == 1
    half = P.document(_sched(rounds=2, played=6), MU, TEAMS, WEEK)
    assert sum(g["played"] for g in half["games"]) == 6 and sum(not g["played"] for g in half["games"]) == 4
    assert sum(t["out"] is None for t in half["teams"]) == 8 and not any(t["bye"] and t["out"] for t in half["teams"])


def test_the_standing_test_passes_the_file_and_fails_doctored_copies():
    for kw in ({}, {"rounds": 2, "played": 6}, {"rounds": 4, "played": 13}):
        assert playoff_problems(P.document(_sched(**kw), MU, TEAMS, WEEK), MU, TEAMS, WEEK) == []
    good = P.document(_sched(rounds=2, played=6), MU, TEAMS, WEEK)

    def bad(change) -> bool:
        d = copy.deepcopy(good)
        change(d)
        return bool(playoff_problems(d, MU, TEAMS, WEEK))

    todo = next(i for i, g in enumerate(good["games"]) if not g["played"])
    assert bad(lambda d: d["teams"].pop())                                                       # thirteen teams
    assert bad(lambda d: d["games"][todo].update(margin=d["games"][todo]["margin"] + 3))         # not the matchup tool's margin
    assert bad(lambda d: d["games"][todo].update(home_points=20, away_points=17))                # a forecast and a result
    assert bad(lambda d: d["games"][0].update(home_points=20, away_points=20))                   # a level playoff game
    assert bad(lambda d: next(t for t in d["teams"] if t["out"]).update(out=None))               # a loser still in
    assert bad(lambda d: d["games"][todo].update(site="n"))                                      # a neutral divisional game
    assert bad(lambda d: d.update(champion=d["teams"][0]["id"]))                                 # a champion before the Super Bowl
    assert bad(lambda d: d["teams"][0].update(rank=d["teams"][0]["rank"] + 1))                   # a rank the matchup tool does not show
    assert bad(lambda d: d["teams"][0].update(def_rank=d["teams"][0]["def_rank"] % 32 + 1))       # a defense rank its team page does not show


def _data(tmp_path, doc, season=SEASON) -> Path:
    (tmp_path / "playoffs.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "teams.json").write_text(json.dumps(TEAMS), encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps({"season": season}), encoding="utf-8")
    return tmp_path


def test_the_page_lists_the_field_and_says_each_game(tmp_path):
    (tmp_path / "teams.json").write_text(json.dumps(TEAMS), encoding="utf-8")
    assert npo.build(tmp_path) == [] and npo.sections(tmp_path) == {}                            # no file, no page
    doc = P.document(_sched(rounds=2, played=6), MU, TEAMS, WEEK)
    page, = npo.build(_data(tmp_path, doc))
    assert page["path"] == "nfl/playoffs" and len(page["title"]) <= 51 and 120 <= len(page["desc"]) <= 155
    body = page["body"]
    assert body.count('href="/nfl/teams/') >= 14 + 2 * 10 and "8 teams are still in the NFL playoffs" in body
    assert body.index("Divisional round") < body.index("Wild-card round")                        # the round being played comes first
    assert len(re.findall(r"<td[^>]*>[A-Za-z0-9 ]+ 27, [A-Za-z0-9 ]+ 20</td>", body)) == 6 and len(re.findall(r"\(−?\+?[\d.]+ to \+[\d.]+", body)) == 4
    assert body.count("<th class=l>Result</th>") == 1 and body.count("<th class=l>Win chance</th>") == 1      # each round shows only the columns it fills
    assert "80% range" in body and len(re.findall(r"<td[^>]*>[A-Za-z0-9 ]+ \d+%</td>", body)) == 4
    assert "Lost in the wild-card round" in body and "Still in" in body and "odds" not in body.lower()
    by_id = {t["id"]: t for t in TEAMS}
    secs = npo.sections(tmp_path)
    assert set(secs) == {by_id[t["id"]]["slug"] for t in doc["teams"]}
    loser = next(t for t in doc["teams"] if t["out"] == "WC")
    assert "in the wild-card round, 27–20" in secs[by_id[loser["id"]]["slug"]] and "Next, in" not in secs[by_id[loser["id"]]["slug"]]
    alive = next(t for t in doc["teams"] if not t["out"])
    assert "Next, in the divisional round:" in secs[by_id[alive["id"]]["slug"]] and 'href="/nfl/playoffs/"' in secs[by_id[alive["id"]]["slug"]]


def test_byes_the_champion_and_a_new_season(tmp_path):
    first = P.document(_sched(), MU, TEAMS, WEEK)
    page, = npo.build(_data(tmp_path, first))
    assert page["body"].count("First-round bye") == 2 and "14 teams are still in" in page["body"]
    bye = next(t for t in first["teams"] if t["bye"])
    assert "top seed they sit out the wild-card round" in npo.sections(tmp_path)[next(t["slug"] for t in TEAMS if t["id"] == bye["id"])]
    done = P.document(_sched(rounds=4, played=13), MU, TEAMS, WEEK)
    page, = npo.build(_data(tmp_path, done))
    assert "won the Super Bowl after the" in page["body"] and "Won the Super Bowl" in page["body"] and not re.search(r"\d%</td>", page["body"])
    assert npo.sections(_data(tmp_path, done, season=SEASON + 1)) == {} and len(npo.build(tmp_path)) == 1        # next season: the page stays, team pages drop it


def test_a_level_game_is_said_to_be_level_and_the_home_team_named():
    g = {"round": "DIV", "date": "2027-01-16", "home": "DEN", "away": "BUF", "site": "a", "played": False, "margin": -0.0, "lo80": -17.0, "hi80": 17.0, "p_home": 0.5}
    teams = {t["id"]: t for t in TEAMS}
    row = npo.game_row(g, teams)
    assert row[3] == "Level (−17.0 to +17.0 for the Broncos)" and row[4] == "Broncos 50%" and "−0.0" not in "".join(row)
    assert "expect the two level" in npo.game_text(g, teams) and "by 0.0" not in npo.game_text(g, teams)
    away = npo.game_row(g | {"margin": -3.0, "lo80": -20.0, "hi80": 14.0, "p_home": 0.41}, teams)
    assert away[3] == "Bills by 3.0 (−14.0 to +20.0)" and away[4] == "Bills 59%"
    final = npo.game_row(g | {"round": "SB", "site": "n"}, teams)
    assert " vs. " in final[1]


def test_the_hub_gets_a_card_before_its_first_tool_card():
    page = {"path": "nfl/playoffs", "h1": "NFL playoffs, 2026 season"}
    hub = '<div class="cards">\n<a class="card-link" href="../nfl/tools/team-efficiency.html"><h3>Team efficiency</h3></a>\n</div>'
    out = npo.hub_card(hub, page)
    assert out.count('class="card-link"') == 2 and out.index('href="/nfl/playoffs/"') < out.index("team-efficiency.html")
    assert "NFL playoffs, 2026 season</h3>" in out
    with pytest.raises(SystemExit):
        npo.hub_card("<div></div>", page)
