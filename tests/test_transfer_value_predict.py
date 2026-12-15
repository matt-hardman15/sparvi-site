"""The prediction study (TV-3) on made-up players: it finds a signal that adds to the ranking, finds nothing where the
signal only repeats the ranking, and refuses predictions that do not reproduce the search on record."""
import json

import numpy as np
import pandas as pd
import pytest

from cfb.transfer_value import fit_pred as F
from cfb.transfer_value import predict as P


def _made(adds: float, seed=1, n=70) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The return follows the ranking, plus `adds` times a part of the projection the ranking does not hold."""
    rng, rows, fit = np.random.default_rng(seed), [], []
    for t in (2022, 2023, 2024, 2025):
        for g in ("QB", "RB", "WR", "TE"):
            for i in range(n):
                z, own = rng.normal(size=2)
                vor = 3 * z + adds * own + rng.normal(0, 2)
                rows.append({"transfer_season": t, "prev_id": f"{g}{i}", "group": g, "rating": 0.85 + 0.02 * z, "vor": vor, "won_role": vor > 2})
                if t > 2022:
                    fit.append({"season": t, "entity": f"{g}{i}", "y": 0.2 + 0.02 * vor, "share_before": rng.random(), "fit": 0.2 + 0.05 * z + 0.05 * own})
    return pd.DataFrame(rows), pd.DataFrame(fit)


def test_a_signal_that_adds_to_the_ranking_is_found_and_one_that_repeats_it_is_not():
    d = P.frame(*_made(3.0))
    assert len(d) == 3 * 4 * 70
    got = P.correlation(d, "vor", "fit", partial=True, boot=200)
    assert got["ci90"][0] > 0.5 and P.edge(d, "vor", "fit", "last_share", boot=200)["ci90"][0] > 0.4
    assert P.halves(d, "fit", boot=200)["all"]["gap"]["ci90"][0] > 1
    empty = P.frame(*_made(0.0))
    assert P.correlation(empty, "vor", "fit", boot=200)["est"] > 0.4                              # alone it looks useful
    none = P.correlation(empty, "vor", "fit", partial=True, boot=200)
    assert none["ci90"][0] < 0.03 and abs(none["est"]) < 0.08                                     # and it is only the ranking


def test_halves_compare_players_of_the_same_position_season_and_ranking():
    d = P.frame(*_made(0.0))
    d["vor"] = d["group"].map({"QB": 100.0, "RB": 10.0, "WR": 1.0, "TE": 0.0})                    # only the position matters
    h = P.halves(d, "fit", boot=50)
    assert all(h[g]["gap"]["est"] == 0 for g in ("QB", "RB", "WR", "TE")) and abs(h["all"]["gap"]["est"]) < 3


def test_unrated_players_rank_below_rated_ones():
    rows, fit = _made(0.0)
    rows.loc[300:400, "rating"] = None
    d = P.frame(rows, fit)
    assert d["rating0"].min() == -1 and d["rating0"].notna().all()


def test_predictions_must_reproduce_the_record():
    rec = json.loads(F.RECORD.read_text(encoding="utf-8"))["summary"]
    assert F.TRIALS == rec["trials"] and F.SEED == rec["seed"] and F.LAST == 2025 and max(P.SEASONS) == 2025
    assert F.reproduced(rec, rec)
    assert not F.reproduced({**rec, "rows": rec["rows"] - 1}, rec)
    assert not F.reproduced({**rec, "by_season": {**rec["by_season"], "2025": rec["by_season"]["2025"] + 0.02}}, rec)


@pytest.mark.skipif(not P.OUT.exists(), reason="the study has not been run")
def test_the_committed_result_holds_aggregates_only():
    r = json.loads(P.OUT.read_text(encoding="utf-8"))
    assert max(r["seasons"]) == 2025 and len(json.dumps(r)) < 20_000 and "player" not in json.dumps(r)
