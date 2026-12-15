"""The roster study (TV-4) on a made-up league: where a player came from, the shares of work, and the fitted relations."""
import numpy as np
import pandas as pd

from cfb.transfer_value import roster as R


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
