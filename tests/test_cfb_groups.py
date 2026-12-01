"""CFBM-1b: feature groups "who" and "src" on made-up rows: the eligibility arithmetic, what a decision date can and
cannot see (portal entries, the draft), and invariance to later data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_cfb_store import TEAMS, _ctx, _league

from cfb.research import store
from cfb.research.groups import who as W
from ingest import snapshot as S
from ingest.common.snapshots import Table


@pytest.fixture
def first_2022(monkeypatch):
    monkeypatch.setattr(store, "first_season", lambda: 2022)


def _name(pid: str) -> str:
    """A first name of letters only (the portal link ignores digits and punctuation)."""
    return "".join("abcdefghij"[int(c)] for c in pid).capitalize()


def _more(d, tables: dict, seasons, seed: int = 0) -> dict:
    """Names on the rosters (the portal is linked by name), recruiting classes, portal windows, the draft, the
    source's season tables and the division of every program."""
    rng = np.random.default_rng(seed + 5)
    out = dict(tables)

    def add(name, df, key, rule):
        f = d / f"{name}.parquet"
        df.to_parquet(f, index=False)
        out[name] = ("cfb", Table(name, f, key, rule))

    for s in seasons:
        f = d / f"players_roster_{s}.parquet"
        r = pd.read_parquet(f)
        r = r.assign(firstName=r["id"].map(_name), lastName="Lastname", height=70.0 + r["id"].str[-1].astype(float), weight=200.0, recruitIds=None)
        r.to_parquet(f, index=False)
        ids = r["id"].tolist()
        add(f"players_recruits_{s}", pd.DataFrame({"id": [f"r{s}{i}" for i in ids], "athleteId": ids, "year": float(s), "ranking": np.arange(len(ids)) + 1.0,
                                                   "rating": np.linspace(0.99, 0.8, len(ids)), "stars": 3.0, "position": "WR", "stateProvince": "TX",
                                                   "height": 72.0, "weight": 185.0, "committedTo": r["team"].tolist()}),
            ("id",), S._by(pd.Timestamp(s, 2, 15)))
        add(f"extra_all_teams_{s}", pd.DataFrame({"school": list(TEAMS), "classification": "fbs"}), ("school",), S._by(pd.Timestamp(s, 9, 1)))
        add(f"players_stats_{s}", pd.DataFrame({"playerId": ids, "team": r["team"], "category": "rushing", "statType": "YDS",
                                                "stat": rng.integers(0, 900, len(ids)).astype(float)}),
            ("playerId", "team", "category", "statType"), S._by(pd.Timestamp(s + 1, 1, 31)))
        add(f"players_usage_{s}", pd.DataFrame({"id": ids, "team": r["team"], "usage_all": rng.uniform(0, 0.3, len(ids))}), ("id", "team"),
            S._by(pd.Timestamp(s + 1, 1, 31)))
        add(f"extra_draft_{s}", pd.DataFrame({"collegeAthleteId": [ids[0]], "overall": [12.0], "round": [1.0], "draftYear": [float(s + 1)]}),
            ("draftYear", "overall"), S._by(pd.Timestamp(s + 1, 5, 1)))
        # The window into season s+1: one entry in December, one in the spring window.
        add(f"players_portal_{s + 1}", pd.DataFrame({"season": s + 1, "firstName": [_name(ids[1]), _name(ids[2])], "lastName": "Lastname", "position": "WR",
                                                     "origin": [r["team"].iloc[1], r["team"].iloc[2]], "destination": ["Bravo", None],
                                                     "transferDate": [f"{s}-12-10T05:00:00.000Z", f"{s + 1}-04-16T05:00:00.000Z"],
                                                     "rating": [0.9, None], "stars": [4.0, 3.0], "eligibility": ["Immediate", "Withdrawn"]}),
            ("firstName", "lastName", "origin", "transferDate"), S._portal_available)
    return out


def _groups(tables, t, decision, poison=None):
    ctx = _ctx(tables, poison)
    ctx.decision = decision
    return store.build(t, ctx, groups=["who", "src"])


def test_eligibility_follows_each_seasons_rule():
    r = pd.DataFrame({"player_id": ["a"] * 4 + ["b"] * 2 + ["c"], "season": [2019, 2020, 2021, 2022, 2016, 2017, 2019]})
    games = {s: pd.DataFrame({"games_played": gp, "games_box_coverage": cov}, index=pd.Index(ids, name="player_id"))
             for s, ids, gp, cov in ((2016, ["b"], [1.0], [1.0]), (2019, ["a", "c"], [12.0, 1.0], [1.0, 0.2]), (2020, ["a"], [8.0], [1.0]),
                                     (2021, ["a"], [3.0], [1.0]), (2022, ["a"], [10.0], [1.0]))}
    e = W._eligibility(r, games, 2023)
    # a: 2019 counts, 2020 counted for nobody, 2021 is a redshirt (three games under the four-game rule), 2022 counts.
    assert e.loc["a", ["elig_used", "redshirt_seasons", "free_season", "elig_left", "clock_left", "seasons_left"]].tolist() == [2, 1, 1, 2, 2, 2]
    # b: before the four-game rule one game used the season; 2017, with no game, did not.
    assert e.loc["b", ["elig_used", "redshirt_seasons", "elig_left", "clock_left", "seasons_left", "exhausted"]].tolist() == [1, 1, 3, 0, 0, 1]
    # c: box scores cover a fifth of his team's schedule, so one appearance is taken as a season used, and flagged.
    assert e.loc["c", ["elig_used", "elig_uncertain"]].tolist() == [1, 1]


def test_a_decision_date_sees_only_what_was_public(tmp_path, first_2022):
    tables = _more(tmp_path, _league(tmp_path, (2022, 2023)), (2022, 2023))
    feb, may = _groups(tables, 2024, "02-01"), _groups(tables, 2024, "05-01")
    dec, spring = "11", "12"                              # Alpha's back and first receiver: December and April entries
    assert feb.loc[dec, "who_portal_in"] == 1 and feb.loc[spring, "who_portal_in"] == 0
    assert may.loc[spring, ["who_portal_in", "who_portal_spring"]].tolist() == [1, 1]
    assert may.loc[dec, "who_portal_day"] == 9 and may.loc[dec, "who_portal_prior_entries"] == 1
    assert "who_drafted" not in feb.columns                      # the draft is in late April
    assert may.loc["10", ["who_drafted", "who_draft_overall"]].tolist() == [1, 12] and may["who_drafted"].sum() == 1
    assert not [c for c in may.columns if "destination" in c or "withdraw" in c.lower() or "eligibility" in c]


def test_recruiting_size_and_path(tmp_path, first_2022):
    x = _groups(_more(tmp_path, _league(tmp_path, (2022, 2023)), (2022, 2023)), 2024, "05-01")
    assert (x["who_rec_class_ago"] == 2).all() and (x["who_rec_none"] == 0).all() and (x["who_rec_weight_gain"] == 15).all()
    assert x.loc["10", "who_rec_ranking"] == 1 and x.loc["10", "who_rec_pos_rank"] == 1
    assert (x["who_roster_seasons"] == 2).all() and (x["who_seasons_at_team"] == 2).all() and (x["who_moves"] == 0).all()
    assert (x["who_level"] == 3).all() and set(x["who_tier"]) == {1.0, 2.0}
    # Height against his position that season: the two receivers on a team differ by an inch, one above and one below.
    assert x.loc["12", "who_height_z"] == -x.loc["13", "who_height_z"] < 0 and x.loc["12", "who_height"] == 72
    assert "src_stats_rushing_yds_l1" in x.columns and "src_usage_all_trend" in x.columns


def test_who_and_src_do_not_change_when_later_data_does(tmp_path, first_2022):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    clean = _more(a, _league(a, (2022, 2023)), (2022, 2023))
    later = _more(b, {**_league(b, (2022, 2023)), **_league(b, (2024,), seed=99)}, (2022, 2023, 2024))

    def scramble(df, avail, as_of):
        df = df.copy()
        late = (avail > as_of).to_numpy()
        for c in df.select_dtypes("number").columns:
            df[c] = df[c].astype("float64")
            df.loc[late, c] = -9999.0
        return df

    x, y = _groups(clean, 2024, "05-01"), _groups(later, 2024, "05-01", poison=scramble)
    pd.testing.assert_frame_equal(x, y)
