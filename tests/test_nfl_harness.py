"""A5-port (nfl/team_efficiency/harness.py): the NFL rating's module for the backtest harness. Made-up seasons, served
by a stand-in for the harness's loader; the plays rule against the dbt model is in tests/test_football.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from test_nfl_develop import league

from backtest.splits import season_folds
from nfl.team_efficiency import develop as D
from nfl.team_efficiency import harness as H
from sparvi.config import ROOT

CARD = yaml.safe_load((ROOT / "models/nfl/team_efficiency/card.yml").read_text(encoding="utf-8"))


class Served:
    """Tables as the loader serves them: the same frames whatever the date (the made-up seasons are all finished)."""
    def __init__(self, pbp: pd.DataFrame, sched: pd.DataFrame):
        self.pbp, self.sched, self.asked = pbp, sched, []

    def load(self, table: str, as_of, columns=None) -> pd.DataFrame:
        self.asked.append((table, pd.Timestamp(as_of)))
        df = self.sched if table == "schedules" else self.pbp[self.pbp["season"] == int(table.removeprefix("pbp_"))]
        return df[columns].copy() if columns else df.copy()


def as_source(plays: pd.DataFrame, games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The made-up league in the source's shape: play-by-play rows and a schedule."""
    g = games.set_index("game_id")
    p = pd.DataFrame({"season": plays["season"], "week": plays["week"], "game_id": plays["game_id"], "play_id": np.arange(len(plays)),
                      "season_type": "REG", "posteam": plays["offense"], "defteam": plays["defense"],
                      "home_team": plays["game_id"].map(g["home_team"]), "away_team": plays["game_id"].map(g["away_team"]),
                      "home_score": plays["game_id"].map(g["margin"]) + 60.0, "away_score": 60.0,
                      "qtr": np.where(plays["is_garbage"], 4, 1), "wp": np.where(plays["is_garbage"], 0.97, 0.5), "epa": plays["epa"],
                      "pass": plays["is_pass"].astype(float), "rush": (~plays["is_pass"]).astype(float),
                      "two_point_attempt": 0.0, "qb_kneel": 0.0, "qb_spike": 0.0})
    s = pd.DataFrame({"game_id": games["game_id"], "location": np.where(np.arange(len(games)) % 9 == 0, "Neutral", "Home"),
                      "spread_line": games["margin"] * 0.5})
    return p, s


@pytest.fixture(scope="module")
def made():
    plays, games = league(range(2020, 2026))
    pbp, sched = as_source(plays, games)
    games = games.assign(home_site=(games["game_id"].map(sched.set_index("game_id")["location"]) != "Neutral").astype(int))
    fold = season_folds(2025, 2025, None, "+1:02-01", 0, "09-01", "+1:02-01", 2020)[0]
    return plays, games, pbp, sched, fold


def scored(pbp, sched, fold, **kw):
    L = Served(pbp, sched)
    pred = H.predict(H.fit(L, fold, **kw), L, fold)
    return pred.merge(H.outcome(L, fold), on="entity_id"), L


def test_the_rows_are_read_as_the_source_gives_them():
    plays, games = league(range(2024, 2026))
    pbp, sched = as_source(plays, games)
    extra = pbp.head(6).assign(play_id=-1 - np.arange(6), two_point_attempt=[1, 0, 0, 0, 0, 0], qb_kneel=[0, 1, 0, 0, 0, 0],
                               qb_spike=[0, 0, 1, 0, 0, 0], epa=[0.1, 0.1, 0.1, np.nan, 0.1, 0.1], posteam=["T0"] * 4 + [None, "T0"],
                               **{"pass": [1, 1, 1, 1, 1, 0], "rush": [0, 0, 0, 0, 0, 0]})
    got = H.plays_of(pd.concat([pbp, extra], ignore_index=True))
    assert len(got) == len(pbp) and not (got["play_id"] < 0).any()        # a two-point try, a kneel, a spike, no EPA, no offense, no play
    assert got["is_garbage"].sum() == int(plays["is_garbage"].sum()) and got["is_pass"].sum() == int(plays["is_pass"].sum())
    g = H.games_of(pbp, sched)
    assert len(g) == len(games) and g["home_site"].sum() == int((sched["location"] != "Neutral").sum())
    assert g.set_index("game_id")["margin"].to_dict() == games.set_index("game_id")["margin"].to_dict()


def test_a_fold_is_the_development_modules_forecast_at_the_published_penalties(made):
    plays, games, pbp, sched, fold = made
    lam, lam_s = H.penalties()
    df, L = scored(pbp, sched, fold)
    dev = D.run(plays, games, {"lambda": lam, "lambda_schedule": list(lam_s)}, lams=[lam], first=2025,
                schedule_grid=[lam_s[0]], pair_grid=[lam_s])["published_penalties"]["folds"][0]
    assert dev["season"] == 2025 and len(df) == dev["games"] == 16
    for mine, theirs in (("point", "ridge"), ("home", "home"), ("raw", "raw"), ("adjusted", "adjusted")):
        assert float((df["y"] - df[mine]).abs().mean()) == pytest.approx(dev["mae"][theirs], abs=1e-4)
    # The dates are the fold's: training tables as of train_until, the test season's as of the decision date.
    asked = {(t, d) for t, d in L.asked}
    assert ("pbp_2024", fold.train_until) in asked and ("pbp_2025", fold.decision_date) in asked and ("pbp_2025", fold.train_until) not in asked
    assert set(df["week_block"]) == {202504, 202505, 202506, 202507} and df["line"].notna().all()
    sec = H.secondary(df)
    assert sec["closing_line_benchmark"]["games"] == 16 and sum(v["games"] for v in sec["by_part_of_season"].values()) == 16


def test_a_game_is_forecast_from_earlier_weeks_only(made):
    plays, games, pbp, sched, fold = made
    df, _ = scored(pbp, sched, fold)
    # Every play and result of the test season from week 6 on replaced: forecasts for weeks 4 to 6 stay as they were.
    late = (pbp["season"] == 2025) & (pbp["week"] >= 6)
    p2 = pbp.copy()
    p2.loc[late, "epa"] = -p2.loc[late, "epa"] * 3
    p2.loc[late, "home_score"] = 0.0
    df2, _ = scored(p2, sched, fold)
    a, b = df.set_index("entity_id"), df2.set_index("entity_id")
    early = a.index[a["week"] <= 6]
    assert np.array_equal(a.loc[early, "point"].to_numpy(), b.loc[early, "point"].to_numpy())
    assert not np.array_equal(a.loc[a["week"] == 7, "point"].to_numpy(), b.loc[a.index[a["week"] == 7], "point"].to_numpy())
    # Training margins shuffled (the leakage test's hook): the line is another one, and the same one for the same seed.
    df3, _ = scored(pbp, sched, fold, permute_seed=1)
    df4, _ = scored(pbp, sched, fold, permute_seed=1)
    assert not np.allclose(df3["point"], df["point"]) and np.array_equal(df3["point"].to_numpy(), df4["point"].to_numpy())


def test_the_registered_block_is_in_the_card_and_does_not_run_before_the_season_is_over():
    spec = CARD["backtest_registered"]
    s = spec["splits"]
    fold = season_folds(s["first_test"], s["last_test"], s.get("train_window"), s["decision"], s["predictor_lag"], s["train_until"],
                        s["resolve"], s["first_train"])[0]
    assert fold.test_season == 2026 and fold.train_seasons == tuple(range(2016, 2026))
    assert fold.train_until == pd.Timestamp("2026-09-01") and fold.decision_date == fold.resolve_after == pd.Timestamp("2027-02-01")
    assert spec["primary_metric"] == "mae" and spec["block"] == "week_block" and spec["null_baseline"] == "home"
    assert spec["pass_gate"] == {"beats_baseline": ["home"], "min_skill": 0.0, "ci_excludes_zero": True}
    assert set(spec["baselines"]) == {"home", "raw", "adjusted"} and (ROOT / spec["module"]).exists()
    # While the test season is being played the weekly backtest must not score part of it: the block is under its own
    # key until the last regular-season game is final. Once moved to `backtest`, it is the same block.
    if "backtest" in CARD:
        assert pd.Timestamp.now() >= pd.Timestamp(spec["activates_on"])
        assert {k: v for k, v in CARD["backtest"].items() if k in spec} == {k: v for k, v in spec.items() if k in CARD["backtest"]}
