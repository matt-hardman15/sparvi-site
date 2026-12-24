"""The basketball plausibility suite passes on the committed ratings and fails on doctored copies (each test can fail)."""
from __future__ import annotations

import json
import shutil

import pytest

from plausibility import cbb as suite_cbb
from plausibility.common import Suite
from sparvi.config import ROOT

DATA = ROOT / "site" / "data" / "cbb"


def run(root, tmp):
    s = Suite("cbb", root)
    suite_cbb.run(s)
    ok = s.finish(write=False, status_dir=tmp / "status")
    return ok, {r["name"]: r for r in s.results}


@pytest.fixture()
def root(tmp_path):
    d = tmp_path / "root" / "site" / "data" / "cbb"
    d.mkdir(parents=True)
    for f in DATA.glob("*.json"):
        shutil.copy(f, d / f.name)
    return tmp_path / "root"


def edit(root, name, fn):
    p = root / "site" / "data" / "cbb" / f"{name}.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    fn(obj)
    p.write_text(json.dumps(obj), encoding="utf-8")


def failed(results):
    return [n for n, r in results.items() if r["ok"] is False]


def test_committed_ratings_pass(tmp_path):
    ok, results = run(ROOT, tmp_path)
    assert ok, failed(results)
    # The races are not run until the daily export has written races.json (CBB-CONF-RACE); every other test runs.
    assert len(results) >= 10 and all(r["ok"] is True or (n in suite_cbb.RACE_NAMES and r["ok"] is None) for n, r in results.items())


def test_ratings_that_do_not_add_up_or_rank_fail(root, tmp_path):
    def bump(d):
        d["teams"][0]["net"] -= 30          # the top team: no longer offense plus defense, and ranked above better teams
        d["teams"].append(dict(d["teams"][1]))
    edit(root, "ratings", bump)
    ok, results = run(root, tmp_path)
    f = failed(results)
    assert not ok and "Net rating is offense plus defense" in f and "Rank follows the net rating" in f and "One row per Division I team" in f


def test_team_pages_that_disagree_with_the_ratings_fail(root, tmp_path):
    def break_games(d):
        k = next(k for k, v in d["teams"].items() if sum(g[4] == "final" for g in v) >= 2)
        final = [g for g in d["teams"][k] if g[4] == "final"]
        final[0][5], final[0][6] = final[0][6], final[0][5]        # a win becomes a loss: no longer the published record
        final[1][5] = 400                                          # not a basketball score
        final[1][1] = -5                                           # an opponent with no page
    edit(root, "team_games", break_games)
    edit(root, "ratings", lambda d: d["teams"][3].update(slug=d["teams"][2]["slug"]))
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("Every team has its own page address", "Every team's record is the results listed on its page",
                 "Every final score is a basketball score (10 to 180 points a side)", "Every linked opponent is a team with a page"):
        assert name in f, name
    assert not ok


def test_unshrunk_or_shifted_ratings_and_bad_league_terms_fail(root, tmp_path):
    def blow_up(d):
        for t in d["teams"]:
            t["off"], t["def"] = round(t["off"] * 4 + 10, 1), round(t["def"] * 4 + 10, 1)
            t["net"] = round(t["off"] + t["def"], 1)
            t["tempo"] = 95.0
            t["games"] = t["w"] + t["l"] + 3
    edit(root, "ratings", blow_up)
    edit(root, "meta", lambda m: m.update(home_court_points=9.5, model={"state": "blocked"}, matchup={**m["matchup"], "margin_sd": 40}))
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("The average Division I team's net rating is near zero", "Net ratings spread like team strength does (4 to 25 points per 100 possessions)",
                 "No team is implausibly far from average", "Every team's tempo is between 55 and 82 possessions",
                 "No team has more rated games than games played", "Home court is worth between 1 and 6 points",
                 "The model's version and state are published",
                 "The league terms are basketball-sized (efficiency 90 to 120, tempo 60 to 76, margin spread 7 to 16)"):
        assert name in f, name
    assert not ok


def test_three_point_numbers_that_cannot_be_true_fail(root, tmp_path):
    def doctor(d):
        t = d["teams"]
        d["league"] = 0.45                                       # not a league three-point rate, and not the teams' average
        t[0]["rank"] += 7                                        # not the rating page's rank
        t[1]["own"], t[1]["opp_att"] = 0.71, 60.0                # not basketball
        t[2]["own_exp"] = t[2]["own"] + 0.05                     # expected rate beyond the rate so far
        t[3]["fade_own"] = -t[3]["fade_own"] - 2                 # the wrong sign: no longer follows from the rates
        t[4]["fade"] = 21.0                                      # more than threes can be worth, and out of order
        d["history"]["kept"]["opp"]["check"] = 0.9               # opponents' shooting carrying over more than a team's own
        d["history"]["rows"] = d["history"]["rows"][:200]
        d["history"]["margin_slope"]["fit"] = 0.4                # luck helping a team beat its forecast
    edit(root, "three_point", doctor)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("Each team's net-rating rank is the ratings page's", "The league makes about a third of its threes (29% to 38%)", "Teams' own rates average to the league rate",
                 "Every team's rates and attempts are basketball-sized",
                 "Each expected rate is between the league rate and the rate so far, inside its range",
                 "Points a game follow from the rates and attempts shown", "No team has more than 16 points a game from three-point luck",
                 "Teams are listed from most helped to most hurt",
                 "A team keeps part of its own gap and less of its opponents' (both between 0 and 60%)",
                 "The past seasons' chart has a point per team-season, in percentage points",
                 "Shooting luck in a team's results lowered its margin against forecast in past seasons"):
        assert name in f, name
    assert not ok


def test_lines_that_cannot_be_true_fail(root, tmp_path):
    ids = [t["id"] for t in json.loads((DATA / "ratings.json").read_text(encoding="utf-8"))["teams"]]
    def doctor(d):
        d["as_of"] = "2026-01-02"                                     # a file from another morning
        d["games"] = [{"id": 1, "day": "2026-01-02", "home_id": ids[0], "away_id": ids[1], "neutral": False, "book": "Draft Kings",
                       "spread": -95.0, "total": 140.0}]               # not a basketball spread
    edit(root, "lines", doctor)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("Each line is basketball-sized, for a coming game between two rated teams, once",
                 "The lines are from the same morning as the ratings"):
        assert name in f, name
    assert not ok


def test_three_point_figures_shifted_for_every_team_fail(root, tmp_path):
    def shift(d):
        d["teams"].append(dict(d["teams"][0]))                   # a team twice
        d["through"] = "2026-01-01"                              # long before the ratings' date
        for t in d["teams"]:
            t["fade"] = round(t["fade"] + 2, 2)
            t["fade_own"] = round(t["fade_own"] + 2, 2)
    edit(root, "three_point", shift)
    ok, results = run(root, tmp_path)
    f = failed(results)
    assert not ok and "Across teams the points a game average near zero" in f and "One row per rated team" in f
    assert "The three-point file is as recent as the ratings (within three days)" in f
    assert results["Each team's net-rating rank is the ratings page's"]["ok"] is None      # files from different mornings: not compared


def test_todays_games_that_cannot_be_true_fail(root, tmp_path):
    """A day with no games (Dec 24 2026 was the first) or no resolved ones has nothing of that kind to doctor: the test
    then checks what the file does have. The date check holds on any day."""
    had = {}

    def doctor(d):
        d["day"] = "2026-01-02"                                         # a file from another morning
        had["games"], had["last"] = len(d["games"]) >= 2, bool(d["last"])
        if had["games"]:
            d["games"][0]["lo80"] = d["games"][0]["margin"] + 1        # a range that misses its own forecast
            d["games"][1]["p_home"] = 1 - d["games"][1]["p_home"] if d["games"][1]["margin"] != 0 else 0.9
        if had["last"]:
            d["last"][0]["actual"] = 140
    edit(root, "today", doctor)
    ok, results = run(root, tmp_path)
    f = failed(results)
    names = ["Today's games are from the same morning as the ratings"]
    names += ["Each game's range holds its forecast, and the chance favors the same team"] if had["games"] else []
    names += ["Every resolved game has a basketball score"] if had["last"] else []
    for name in names:
        assert name in f, name
    assert not ok


def test_tempo_numbers_that_cannot_be_true_fail(root, tmp_path):
    def doctor(d):
        d["fit"]["spread"][2]["sd"] = 22.0                       # not a basketball miss, and outside its interval
        d["fit"]["spread"] = d["fit"]["spread"][::-1]            # fastest first
        d["check"]["bands"][1]["fast"]["rate"] = 0.75            # an underdog winning three in four, outside its interval
        d["check"]["bands"][4]["slow"]["rate"] = 0.6             # further behind, winning more
        d["check"]["slow_poss"], d["check"]["fast_poss"] = 72.0, 64.0
        d["rule"]["b"] = 1.8
        d["curves"][0]["rule"][0] = 0.7
        d["fit"]["slow_minus_fast"] = 0.3
    edit(root, "tempo", doctor)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("Five fifths and five gap bands in each part, slowest first",
                 "The spread of results is basketball-sized (9 to 14 points at 55 to 80 possessions), inside its interval",
                 "Every underdog win rate is a rate under 60%, inside its interval, from at least 100 games",
                 "Underdogs win less often the further behind they are", "Slow games are slower than fast ones",
                 "The rule's spread is near the fixed one at the reference pace, and grows with pace (power 0 to 1)",
                 "Each band's curves give the underdog a chance under 50% at every pace",
                 "The slow-against-fast difference is a few points at most, inside its interval"):
        assert name in f, name
    assert not ok


def test_an_ap_poll_that_is_not_a_top_25_or_is_joined_to_the_wrong_teams_fails(root, tmp_path):
    def shuffle(d):                               # the ranks given to the bottom of Division I
        ranked = [t["ap"] for t in d["teams"] if t.get("ap") is not None]
        for t in d["teams"]:
            t["ap"] = None
        for t, k in zip(d["teams"][-len(ranked):], ranked, strict=True):
            t["ap"] = k
    edit(root, "ratings", shuffle)
    ok, results = run(root, tmp_path)
    assert not ok and "Most AP-ranked teams are in the rating's top 75" in failed(results)

    def half(d):                                  # twelve teams, two of them No. 1, dated next month
        seen = 0
        for t in d["teams"]:
            if t.get("ap") is not None:
                seen += 1
                t["ap"] = 1 if seen <= 2 else t["ap"] if seen <= 12 else None
        d["ap_date"] = "2027-01-15"
    edit(root, "ratings", half)
    f = failed(run(root, tmp_path)[1])
    assert "The AP poll is a Top 25 (23 to 27 ranked teams, ranks 1 to 25, a single No. 1)" in f
    assert "The AP poll's date is not after the ratings' date by more than two days" in f

    def undated(d):
        d["ap_date"] = None
    edit(root, "ratings", undated)
    assert "No AP rank is shown without a poll date" in failed(run(root, tmp_path)[1])


def test_a_forecast_record_that_does_not_add_up_fails(root, tmp_path):
    """CBB-PAGES-2: each test of the live record fails on a doctored copy."""
    def break_record(d):
        a = d["slices"][0]
        d["slices"][1]["games"] += 3                         # a month with games the total does not have
        d["slices"][1]["mae"] += 4                           # ... and an average the overall record is not the average of
        a["edge_prior"]["est"] = a["edge_prior"]["hi"] + 1   # a comparison outside its own range, and not the difference shown
        a["p_fav"] = 0.4                                     # a favorite with less than an even chance
        d["calibration"][0]["predicted"] = 0.95              # a 50-60% group holding 95% chances
        d["by_day"][-1]["to_date"]["mae"] += 1               # the running record ends somewhere else
        d["market"]["mae_line"] = 3.0                        # no closing line misses by three points
    edit(root, "graded", break_record)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("Every graded game is counted once in each breakdown", "The months and the game types each average to the overall record",
                 "Each comparison is the difference of the two averages shown, inside its range",
                 "Shares are shares, a favorite has at least an even chance, and no forecast is perfect",
                 "Each group of favorites holds chances from its own band", "The running record ends at the overall record, on the last graded day",
                 "The closing line's average is over graded games only, and is a line's (7 to 12 points)"):
        assert name in f, name
    assert not ok


def test_a_forecast_record_too_good_too_wide_or_stale_fails(root, tmp_path):
    def too_good(d):
        a = d["slices"][0]
        a["games"] = d["games"] = max(a["games"], 100)
        a["mae"], a["inside80"] = 4.0, 0.99                  # a leak's error, and ranges that never miss
        d["through"] = "2026-01-01"                          # nothing graded for most of a year
    edit(root, "graded", too_good)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("The forecast's average miss is basketball-sized (6.5 to 13 points)", "The 80% range holds between 65% and 92% of results",
                 "The record is graded up to within a week of the ratings"):
        assert name in f, name
    assert not ok


def test_a_short_record_is_not_judged_on_its_size(root, tmp_path):
    def short(d):
        for s in d["slices"]:
            if s["key"] == "all":
                s["games"] = 60
    edit(root, "graded", short)
    _, results = run(root, tmp_path)
    assert results["The forecast's average miss is basketball-sized (6.5 to 13 points)"]["ok"] is None


def test_the_players_check_passes_a_real_looking_file_and_fails_each_doctored_one():
    """CBB-ROSTER: plausibility.cbb.player_problems on made-up players."""
    F = suite_cbb.PLAYER_FIELDS

    def player(**kw) -> list:
        base = {"id": 1, "name": "Al Ace", "pos": "G", "g": 6, "gs": 6, "min": 190, "pts": 96, "reb": 20, "ast": 30, "stl": 6, "blk": 1, "tov": 12,
                "fgm": 34, "fga": 70, "tpm": 10, "tpa": 30, "ftm": 18, "fta": 22}
        return [{**base, **kw}[k] for k in F]
    team = [player(), *(player(id=k, name=f"P{k}", min=150 - k, pts=60, fgm=22, fga=50, tpm=6, tpa=20, ftm=10, fta=12) for k in range(2, 6))]
    rows = [{"id": 7, "team": "Alpha"}]
    games = {"7": [["2026-11-10", None, "Beta", "H", "final", 70, 60]] * 6}                    # 420 points; the players have 336
    doc = lambda ps: {"fields": F, "teams": {"7": ps}}                                          # noqa: E731
    assert suite_cbb.player_problems(doc(team), rows, games) == ([], 5)
    swap = lambda **kw: [player(**kw), *team[1:]]                                               # noqa: E731
    doctored = {
        "more starts than games": swap(gs=7), "more makes than tries": swap(fgm=71, pts=170), "more threes than shots": swap(tpa=71),
        "fifty minutes a game": swap(min=300), "fifty points a game": swap(pts=300, fgm=136, fga=140),
        "ninety points in his one game": swap(g=1, gs=1, min=40, pts=90, fgm=40, fga=45, tpm=10, tpa=12, ftm=0, fta=0),
        "points that are not the makes added up, for every player": [[*x[:6], x[6] + 1, *x[7:]] for x in team],
        "no name": swap(name=""), "no game": swap(g=0, gs=0), "a negative count": swap(tov=-1), "one player twice": [team[0], team[0], *team[1:]],
        "fewest minutes first": team[::-1], "four players after six games": team[:4], "a team not rated": None,
        "players with more points than the team scored": [player(pts=206, fgm=89, fga=150), *team[1:]],
        "players with a small part of the team's points": [player(pts=6, fgm=3, fga=20, tpm=0, tpa=0, ftm=0, fta=0),
                                                           *(player(id=k, name=f"P{k}", min=150 - k, pts=6, fgm=3, fga=20, tpm=0, tpa=0, ftm=0, fta=0) for k in range(2, 6))],
    }
    for what, ps in doctored.items():
        d = {"fields": F, "teams": {"8": team}} if ps is None else doc(ps)
        assert suite_cbb.player_problems(d, rows, games)[0], what
    assert suite_cbb.player_problems({"fields": F[:-1], "teams": {}}, rows, games)[0]            # another file's fields
    # The source has a few lines whose points are not the makes added up: one such player is not a failure, and neither
    # is a 44-point first game (per-game bounds are a season's, from the fifth game).
    assert suite_cbb.player_problems(doc(swap(pts=97)), rows, games) == ([], 5)
    debut = player(id=9, name="New Man", g=1, gs=1, min=38, pts=44, fgm=15, fga=22, tpm=6, tpa=9, ftm=8, fta=9)
    assert suite_cbb.player_problems(doc([*team, debut]), rows, games) == ([], 6)


def test_home_court_numbers_that_cannot_be_true_fail(root, tmp_path):
    def doctor(d):
        d["seasons"][0]["edge"] = 7.5                            # not a home edge, outside its interval, far from the league's
        d["kinds"][2]["edge"], d["kinds"][2]["ci90"] = 2.0, [1.5, 2.5]      # an edge on a neutral floor
        d["crowds"][0]["crowd"] = 60000
        d["conferences"] = d["conferences"][::-1]
        d["teams"][3]["raw"] = 25.0
        d["teams"][5]["edge"] = d["league"] - 1.0                # past the league's edge from a measured value above it
        d["teams"][0], d["teams"][1] = d["teams"][1], d["teams"][0]
    edit(root, "home_court", doctor)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("Every split's home edge is half a point to six, inside its interval, from at least 200 games",
                 "The league's edge is about three points and every season is near it",
                 "The listed home team has no edge on a neutral floor",
                 "Crowd bands run from the smallest crowd to the largest, each a crowd a college arena holds",
                 "Conferences are listed once each, largest edge first",
                 "Every listed team has a page, enough games, and an edge a building could have",
                 "A best estimate sits between the measured edge and the league's",
                 "Teams are listed by best estimate, largest first"):
        assert name in f, name
    assert not ok


def test_tournament_history_that_cannot_be_true_fails(root, tmp_path):
    def doctor(d):
        d["bands"][0]["sweet16"] = d["bands"][0]["teams"] + 1          # more teams reached the Sweet 16 than were in the band
        d["bands"][1]["lo"] += 1                                       # a gap between bands
        d["bands"][0]["mean_wins"], d["bands"][-1]["mean_wins"] = 0.1, 2.0
        d["higher_rated_won"] = d["rated_games"] - 2                   # the higher-rated team almost never losing
    edit(root, "tournament_history", doctor)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in ("Each past bracket's rounds add up (64, 32, 16, 4 and 1 a tournament)",
                 "Rank bands start at 1 without gaps, and no band goes further than it started",
                 "The best-rated band wins more tournament games than the lowest",
                 "The higher-rated team and the better seed each win 55% to 85% of bracket games"):
        assert name in f, name
    assert not ok


def races_file(root, on=None):
    """A races.json written the way the export writes it, from the copied ratings: each conference's first team takes
    the title outright, with games left."""
    r = json.loads((root / "site" / "data" / "cbb" / "ratings.json").read_text(encoding="utf-8"))
    confs = {}
    for t in r["teams"]:
        confs.setdefault(t["conf"], []).append(str(t["id"]))
    doc = {"season": r["season"], "on": on or r["through"], "sims": 5000,
           "model": {"model": "cbb_conf_race", "version": "1.0.0", "label": "x", "state": "experimental"},
           "conferences": {c: {"left": 10, "played": 2, "chance": {k: (1.0 if i == 0 else 0.0) for i, k in enumerate(ids)}}
                           for c, ids in confs.items()}}
    (root / "site" / "data" / "cbb" / "races.json").write_text(json.dumps(doc), encoding="utf-8")


def test_races_pass_when_sound_and_fail_when_doctored(root, tmp_path):
    races_file(root)
    ok, results = run(root, tmp_path)
    assert all(results[n]["ok"] is True for n in suite_cbb.RACE_NAMES), [n for n in suite_cbb.RACE_NAMES if results[n]["ok"] is not True]

    def doctor(d):
        d["on"] = "2026-01-02"                                     # another morning
        d["model"]["state"] = ""                                   # no state
        first, second = list(d["conferences"])[:2]
        a = d["conferences"][first]
        k = next(iter(a["chance"]))
        a["chance"][k] = 1.4                                       # a chance above one, and the conference adds past one
        b = d["conferences"][second]
        b["chance"][next(iter(a["chance"]))] = 0.0                 # a team of another conference
        b["left"] = 0
        ks = list(b["chance"])
        b["chance"][ks[0]], b["chance"][ks[1]] = 0.7, 0.3          # a finished race split unequally
    edit(root, "races", doctor)
    ok, results = run(root, tmp_path)
    f = failed(results)
    for name in suite_cbb.RACE_NAMES:
        assert name in f, name
    assert not ok


def test_races_not_run_without_the_file(root, tmp_path):
    (root / "site" / "data" / "cbb" / "races.json").unlink(missing_ok=True)      # published since Dec 19 2026
    ok, results = run(root, tmp_path)
    assert all(results[n]["ok"] is None for n in suite_cbb.RACE_NAMES)
