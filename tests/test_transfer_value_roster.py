"""The roster study (TV-4) on a made-up league: where a player came from, the shares of work, and the fitted relations."""
import copy
import json

import numpy as np
import pandas as pd

import plausibility.cfb as pc
from cfb.transfer_value import roster as R
from cfb.transfer_value import roster_export as E
from sparvi.config import ROOT


def _rosters(rows):
    d = pd.DataFrame(rows, columns=["season", "id", "team", "position"])
    return d.assign(group=d["position"].map(R.GROUP).fillna("other"), recruitIds=None)


ROWS = [(2020, "a", "X", "QB"), (2021, "a", "X", "QB"),                     # recruited, back
        (2021, "b", "X", "QB"),                                             # new
        (2019, "c", "Y", "RB"), (2020, "c", "X", "RB"), (2021, "c", "X", "RB"),   # transfer, back
        (2020, "d", "Y", "WR"), (2021, "d", "X", "WR"),                     # transfer, new
        (2020, "e", "X", "LB"), (2021, "e", "Y", "LB")]
WORK = pd.DataFrame([(2020, "X", "a", "passes", 300), (2020, "X", "z", "passes", 100), (2020, "X", "c", "carries", 50), (2020, "X", "z", "carries", 50),
                     (2020, "X", "e", "tackles", 80), (2020, "Y", "d", "catches", 30), (2020, "Y", "q", "catches", 70), (2020, "X", "z", "catches", 10),
                     (2021, "X", "a", "passes", 30), (2021, "X", "b", "passes", 10), (2021, "X", "c", "carries", 5), (2021, "X", "d", "catches", 5), (2021, "X", "b", "tackles", 5)],
                    columns=["season", "team", "id", "unit", "n"])


def test_where_each_player_came_from():
    s = R.sources(_rosters(ROWS), 2021).set_index("id")["source"].to_dict()
    assert s == {"a": "recruited_back", "b": "recruited_new", "c": "transfer_back", "d": "transfer_new", "e": "transfer_new"}


def test_shares_of_work_add_to_one():
    w = R.work_by_source(R.sources(_rosters(ROWS), 2021), WORK, 2021).set_index("source")
    assert w.loc["recruited_back", "passes"] == 0.75 and w.loc["transfer_back", "carries"] == 1 and w.loc["recruited_new", "tackles"] == 1
    assert np.allclose(w[[*R.UNITS, "overall"]].sum(), 1)


def test_kept_counts_players_still_here_and_added_counts_what_newcomers_did_elsewhere():
    k = R.kept_added(_rosters(ROWS), WORK, 2021).set_index("team")
    assert k.loc["X", "kept_passes"] == 0.75 and k.loc["X", "kept_carries"] == 0.5 and k.loc["X", "kept_tackles"] == 0
    assert np.isclose(k.loc["X", "added_catches"], 0.3) and k.loc["X", "added_passes"] == 0
    assert k.loc["X", "kept_QB"] == 1                                       # the room's own work: z is on no roster, so in no room


def test_the_relations_find_what_was_planted():
    rng, rows = np.random.default_rng(3), []
    for s in (2024, 2025):
        for t in range(120):
            p, a, b = rng.normal(0, 8), rng.normal(), rng.normal()
            rows.append({"season": s, "team": f"T{t}", "prev": p, "kept_overall": a, "added_overall": b, "power": 0.6 * p + 3 * a + rng.normal(0, 3)})
    d = R.standard(pd.DataFrame(rows), ["kept_overall", "added_overall"])
    g = R.given_last(d, ["kept_overall", "added_overall"])
    assert 2.4 < g["kept_overall"]["points"]["est"] < 3.6 and g["added_overall"]["points"]["ci90"][0] < 0 < g["added_overall"]["points"]["ci90"][1]
    assert R.lead(d, "kept_overall", "added_overall")["ci90"][0] > 1.5
    f = R.forecast(d)
    assert f["kept_cuts"]["ci90"][0] > 0 and f["team_seasons"] == 120


def test_rooms_fill_missing_players_with_the_floor():
    r = _rosters([(2021, "a", "X", "QB"), (2021, "b", "X", "RB")])
    x = R.rooms(r, pd.Series({"a": 0.97}), 2021).set_index("team").loc["X"]
    assert np.isclose(x["room_QB"], (0.97 + R.UNRATED) / 2) and np.isclose(x["room_OL"], R.UNRATED)


def test_no_2026_player_result_is_read():
    assert max(R.WORK_SEASONS) == 2025 and max(R.SHARE_SEASONS) == 2025 and max(R.CHECK) - 1 == 2025


def test_the_published_file_matches_the_results_and_doctored_copies_fail():
    res = json.loads(R.OUT.read_text(encoding="utf-8"))
    d = json.loads((ROOT / pc.ROSTER_FILE).read_text(encoding="utf-8"))
    ids = [t["id"] for t in json.loads((ROOT / "site/data/cfb/teams.json").read_text(encoding="utf-8"))]
    assert d == json.loads(json.dumps(E.document(res))) and E.numbers(res)
    assert pc.transfer_roster_problems(d, ids) == []
    navy = next(i for i, t in enumerate(d["teams"]) if t["team"] == "Navy")
    doctored = {
        "a team twice": lambda x: x["teams"].append(copy.deepcopy(x["teams"][0])),
        "a team that does not exist": lambda x: x["teams"][0].update(team="Nowhere State"),
        "shares that do not add to one": lambda x: x["teams"][0].update(recruited_back=0.9),
        "units that disagree with the total": lambda x: x["teams"][0].update(tackles=0.1),
        "ranks out of order": lambda x: x["teams"][0].update(power=-5),
        "an academy with transfers": lambda x: x["teams"][navy].update(transfer_back=0, transfer_new=0.3, recruited_back=0.6, recruited_new=0.1, passes=0.3, carries=0.3, catches=0.3, tackles=0.3),
        "a season without transfers": lambda x: x["by_season"]["2025"]["fbs"]["overall"].update(transfer_new=0, transfer_back=0, recruited_back=0.9, recruited_new=0.1),
        "work kept worth ten points": lambda x: x["kept"]["fbs"]["all"]["kept"].update(points=10, ci90=[9, 11]),
        "seasons that do not add up": lambda x: x["kept"]["fbs"]["fit"].update(team_seasons=1),
        "an estimate outside its interval": lambda x: x["rooms"]["fbs"]["QB"].update(est=0.4),
        "money over 100%": lambda x: x["money"].update(TE=24.0),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(d)
        change(x)
        assert pc.transfer_roster_problems(x, ids), what
