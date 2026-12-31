"""The bowl analysis (CFB-BOWL) on synthetic seasons: a team's bowl is its first postseason game and each game counts
with both teams or not at all; when a bowl result is only the better team winning, the gap is there and the adjusted
gap is not; when the result itself moves next season, the adjusted gap finds it. Then the export on the committed
results: its claims hold, a claim that stops holding is refused, this season's table is read from the games, and the
standing test fails on a doctored copy."""
import copy

import numpy as np
import pandas as pd
import pytest

import plausibility.cfb as pc
from cfb.bowl_carry import analysis as A
from cfb.bowl_carry import export as E
from sparvi.io import StaleProse


def _game(i, season, kind, date, home, away, hp, ap, he=1500.0, ae=1500.0, hc="fbs", ac="fbs"):
    return {"id": i, "season": season, "seasonType": kind, "startDate": date, "homeTeam": home, "awayTeam": away, "homePoints": hp, "awayPoints": ap,
            "homeClassification": hc, "awayClassification": ac, "homePregameElo": he, "awayPregameElo": ae}


def _seasons() -> pd.DataFrame:
    """Four teams over two seasons: A and B win most games, C and D lose most; A beats C and D beats B in bowls; A then
    plays a second postseason game, which is not its bowl."""
    rows, i = [], 0
    for season in (2020, 2021):
        for week in range(10):
            for home, away, hp, ap in (("A", "C", 30, 10), ("B", "D", 28, 14)) if week % 2 else (("A", "D", 24, 20), ("B", "C", 21, 17)):
                i += 1
                rows.append(_game(i, season, "regular", f"{season}-09-{week + 1:02d}", home, away, hp, ap))
    rows += [_game(900, 2020, "postseason", "2020-12-20", "A", "C", 35, 14, 1700, 1400), _game(901, 2020, "postseason", "2020-12-21", "D", "B", 27, 24, 1380, 1690),
             _game(902, 2020, "postseason", "2021-01-01", "A", "D", 31, 30, 1710, 1400), _game(903, 2020, "postseason", "2020-12-22", "E", "F", 20, 3, hc="fcs", ac="fcs")]
    return pd.DataFrame(rows)


def test_a_bowl_is_the_first_postseason_game_and_counts_with_both_teams():
    t = A.team_rows(_seasons()).set_index("team")
    assert sorted(t.index) == ["A", "B", "C", "D"] and (t["season"] == 2020).all()
    assert (t.loc["A", "id"], t.loc["A", "won"], t.loc["A", "m"], t.loc["A", "elo"]) == (900, 1.0, 21, 1700)
    assert (t.loc["D", "id"], t.loc["D", "won"], t.loc["B", "won"]) == (901, 1.0, 0.0)             # D's bowl is the first of its two
    assert t.loc["A", "wp"] == 1.0 and t.loc["C", "wp"] == 0.0 and t.loc["A", "wp_next"] == 1.0 and t.loc["A", "games"] == 10


def _rows(effect: float, games: int = 400, seed: int = 5) -> pd.DataFrame:
    """Team rows as analysis.team_rows gives them. The stronger team wins the bowl more often; next season follows
    strength, falls back toward average, and moves by `effect` for the bowl's winner."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        s = rng.normal(0, 1, 2)
        first = rng.random() < 1 / (1 + np.exp(-(s[0] - s[1])))
        for k in (0, 1):
            won = float(first == (k == 0))
            rows.append({"season": 2014 + g % 8, "id": g, "team": f"T{g}-{k}", "won": won, "m": (14 if won else -14) + rng.normal(0, 3),
                         "elo": 1600 + 120 * s[k] + rng.normal(0, 15), "games": 12, "games_next": 12,
                         "wp": float(np.clip(0.67 + 0.12 * s[k] + rng.normal(0, 0.06), 0, 1)),
                         "wp_next": float(np.clip(0.58 + 0.08 * s[k] + effect * won + rng.normal(0, 0.12), 0, 1))})
    return pd.DataFrame(rows)


def test_the_better_team_winning_makes_a_gap_and_no_adjusted_gap():
    d = A.describe(_rows(effect=0.0), boot=200)
    assert d["games"] == 400 and d["teams"] == 800 and d["gap"]["est"] > 0.02 and d["before_gap"]["est"] > 0 and d["elo_gap"] > 20
    assert d["adjusted"]["ci90"][0] < 0 < d["adjusted"]["ci90"][1] and abs(d["adjusted"]["est"]) < 0.02
    assert d["fade"]["ci90"][1] < 0 and d["gap"]["ci90"][0] < d["gap"]["est"] < d["gap"]["ci90"][1]


def test_a_real_effect_of_the_result_is_found():
    d = A.describe(_rows(effect=0.06), boot=200)
    assert d["adjusted"]["ci90"][0] > 0.02 and abs(d["adjusted"]["est"] - 0.06) < 0.025 and d["margin"]["est"] > 0


def test_points_name_nobody_and_the_same_rows_give_the_same_answer():
    t = _rows(effect=0.0, games=40)
    assert A.points(t) == A.points(t.sample(frac=1, random_state=2)) and all(len(p) == 4 for p in A.points(t))
    assert A.describe(t, boot=40) == A.describe(t, boot=40)


def _now() -> pd.DataFrame:
    g = _seasons()
    return g[g["season"] == 2020].assign(seasonType=lambda d: d["seasonType"])


def test_this_seasons_table_is_each_teams_first_bowl_with_its_record():
    now = E.this_season(_now(), 2020)
    by = {t["team"]: t for t in now["teams"]}
    assert sorted(by) == ["A", "B", "C", "D"] and now["season"] == 2020
    assert by["A"] == {"team": "A", "opp": "C", "pf": 35, "pa": 14, "won": True, "date": "2020-12-20", "w": 10, "l": 0}
    assert (by["D"]["opp"], by["D"]["won"], by["D"]["w"], by["D"]["l"]) == ("B", True, 0, 10)
    bye = pd.concat([_now(), pd.DataFrame([_game(950, 2020, "regular", "2020-09-01", "G", "X", 40, 0, ac="fcs"),
                                           _game(951, 2020, "postseason", "2021-01-02", "G", "C", 28, 21)])], ignore_index=True)
    assert "G" not in {t["team"] for t in E.this_season(bye, 2020)["teams"]}        # its first game was C's second: nobody's bowl
    unplayed = _now().assign(homePoints=lambda d: d["homePoints"].where(d["seasonType"] == "regular"))
    assert E.this_season(unplayed, 2020)["teams"] == []


def test_the_export_holds_its_claims_and_refuses_one_that_stopped_holding(monkeypatch):
    doc = E.document(_now(), 2020)
    N = E.numbers(doc)
    assert N["bc_first"] == "2014" and N["bc_now_teams"] == "4" and all(isinstance(v, str) and v for v in N.values()) and all(k.startswith("bc_") for k in N)
    res = E.results()
    for change, match in ((lambda r: r["fit"]["gap"].update(ci90=[-0.01, 0.05]), "clear of chance"),
                          (lambda r: r["fit"]["adjusted"].update(est=0.06), "better team"),
                          (lambda r: r["check"]["fade"].update(ci90=[-0.05, -0.01]), "fall back"),
                          (lambda r: r["fit"]["adjusted"].update(est=0.01), "third of a win")):
        bad = copy.deepcopy(res)
        change(bad)
        monkeypatch.setattr(E, "results", lambda bad=bad: bad)
        with pytest.raises(StaleProse, match=match):
            E.numbers(E.document(_now(), 2020))


def test_the_standing_test_passes_the_file_and_fails_a_doctored_copy():
    doc = E.document(_now(), 2020)
    teams = ["A", "B", "C", "D"]
    assert pc.bowl_problems(doc, teams) == []
    for change in (lambda d: d["points"][0].__setitem__(2, 1.3),
                   lambda d: d["fit"]["gap"].update(est=0.09),
                   lambda d: d["points"].pop(),
                   lambda d: d["by_season"][0].update(games=d["by_season"][0]["games"] + 1),
                   lambda d: d["now"]["teams"][0].update(won=not d["now"]["teams"][0]["won"]),
                   lambda d: d["now"]["teams"].append(dict(d["now"]["teams"][0]))):
        bad = copy.deepcopy(doc)
        change(bad)
        assert pc.bowl_problems(bad, teams), "a doctored copy passed"
    assert pc.bowl_problems(doc, ["A", "B", "C"])


def test_a_team_page_says_its_bowl_and_what_bowls_have_meant():
    """The team-page line: the result, then winners' and losers' next seasons with the team's own side first."""
    from cfb.team_summary import bowl_line
    side = lambda v: {"wp_next": v}  # noqa: E731
    doc = {"seasons": {"first": 2014, "fit_last": 2023}, "fit": {"winners": side(0.624), "losers": side(0.581)},
           "now": {"season": 2026, "teams": [{"team": "A", "opp": "B", "pf": 31, "pa": 24, "won": True}, {"team": "B", "opp": "A", "pf": 24, "pa": 31, "won": False}]}}
    link = lambda name: f"<a>{name}</a>"  # noqa: E731
    a = bowl_line(doc, {"id": "A", "name": "A & M"}, link)
    assert a.startswith('<p class="team-form">A &amp; M won its bowl 31–24 against <a>B</a>. After the 2014 to 2023 seasons, bowl winners won 62.4%')
    assert "and bowl losers 58.1%" in a and 'href="/cfb/bowl-wins/"' in a
    b = bowl_line(doc, {"id": "B", "name": "B"}, link)
    assert "B lost its bowl 24–31 against <a>A</a>" in b and "bowl losers won 58.1%" in b and "and bowl winners 62.4%" in b
    assert bowl_line(doc, {"id": "C", "name": "C"}, link) == "" and bowl_line(None, {"id": "A", "name": "A"}, link) == ""
