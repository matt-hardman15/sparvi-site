"""CFBM-G (Matt's gate decisions of Nov 30 2026): the rank-correlation metric, the candidate rule, and the three
cards' blocks as amended. Made-up rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from backtest import metrics, runner
from sparvi.config import ROOT

CARDS = {n: yaml.safe_load((ROOT / "models" / "cfb" / n / "card.yml").read_text(encoding="utf-8"))["backtest"]
         for n in ("system_fit", "player_projection", "player_profile")}


def test_rank_correlation_matches_the_textbook_one_with_ties():
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 6, 200).astype(float), rng.normal(size=200)
    assert metrics.score("spearman_r", x, y) == pytest.approx(stats.spearmanr(x, y).statistic, abs=1e-12)
    assert metrics.score("spearman_r", x, x ** 3) == pytest.approx(1.0)           # only the order counts
    assert metrics.higher_is_better("spearman_r") and "spearman_r" in metrics.CORRELATIONS


def test_a_paired_edge_in_rank_correlation_has_the_right_sign_and_interval():
    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    df = pd.DataFrame({"y": y, "good": y + rng.normal(scale=0.5, size=400), "weak": y + rng.normal(scale=3.0, size=400),
                       "player": np.arange(400) // 2})
    p = metrics.paired_bootstrap(df, "spearman_r", "good", "weak", "y", "player", n=300, seed=7)
    assert p["est"] > 0 and p["ci90"][0] > 0 and p["blocks"] == 200


def test_a_candidate_block_must_name_the_champion():
    strict = {"candidate_must_beat_champion": True, "candidate": "2.0.0", "baselines": ["carry", "champion"],
              "pass_gate": {"beats_baseline": ["carry", "champion"], "ci_excludes_zero": True}}
    runner.check_candidate(strict)
    runner.check_candidate({k: v for k, v in strict.items() if k != "candidate"} | {"baselines": ["carry"]})      # no candidate: no rule
    for broken in ({**strict, "baselines": ["carry"]},
                   {**strict, "pass_gate": {"beats_baseline": ["carry"], "ci_excludes_zero": True}},
                   {**strict, "pass_gate": {"beats_baseline": "champion"}}):
        with pytest.raises(ValueError, match="G-CAND"):
            runner.check_candidate(broken)


def test_the_three_player_cards_carry_the_candidate_rule():
    for name, b in CARDS.items():
        assert b["candidate_must_beat_champion"] is True and "G-CAND" in b["candidate_rule"], name
        assert "candidate" not in b, f"{name}: no candidate is registered before the freeze is decided with Matt"


def test_the_fit_gate_is_rank_correlation_against_four_baselines():
    b = CARDS["system_fit"]
    assert b["primary_metric"] == "spearman_r"
    want = ["transfer_rating", "raw_production", "profile_only", "share_before"]
    assert b["baselines"] == want and b["pass_gate"]["beats_baseline"] == want and b["pass_gate"]["ci_excludes_zero"] is True
    assert b["amended"].startswith("2026-11-30") and "G-FIT" in b["amended"]
    assert (b["splits"]["first_test"], b["splits"]["last_test"]) == (2021, 2024)        # the registered windows, unchanged
    assert b["preregistered_at"] == "2026-11-15"


def test_the_other_two_gates_are_unchanged():
    prof = CARDS["player_profile"]                    # G-PROFILE-NEXT (Matt, Dec 1 2026): next season, every player
    assert prof["primary_metric"] == "spearman_r" and prof["pass_gate"]["beats_baseline"] == ["last_season", "three_season"]
    assert prof["baselines"] == ["last_season", "three_season"] and prof["segment"] == "move"
    assert prof["pass_gate"]["ci_excludes_zero"] is True and "each_segment" not in prof["pass_gate"]
    assert "G-PROFILE-NEXT" in prof["amended"] and "G-PROFILE;" in prof["amended"]
    assert prof["within"] == ["fold", "feature"] and "G-PROFILE-WITHIN" in prof["amended"]      # Matt, Dec 1 2026: inside a component
    p = CARDS["player_projection"]
    assert p["primary_metric"] == "pearson_r" and p["pass_gate"].get("each_segment") and "amended" not in p


def test_recall_at_10_is_still_reported_by_the_fit_module():
    mod = runner.load_module(CARDS["system_fit"]["module"])
    df = pd.DataFrame({"success2": [True, True, False, False], "point": [0.9, 0.2, 0.4, 0.1],
                       "transfer_rating": [3.0, 4.0, 3.0, 2.0], "raw_production": [900.0, 0.0, 400.0, 10.0],
                       "profile_only": [1.0, -1.0, 0.5, 0.0], "share_before": [0.5, 0.0, 0.2, 0.0],
                       "fit_credit": [1.0, 0.5, 0.0, 0.0], "transfer_rating_credit": [0.5, 0.5, 1.0, 0.0],
                       "raw_production_credit": [1.0, 0.0, 1.0, 0.0], "profile_only_credit": [1.0, 0.0, 1.0, 0.0],
                       "random_credit": [0.1] * 4, "fit_credit25": [1.0, 1.0, 1.0, 0.0], "random_credit25": [0.25] * 4})
    s = mod.secondary(df)
    assert s["signees"] == 4 and s["successes"] == 2
    assert s["recall_at_10"] == {"fit": 0.75, "transfer_rating": 0.5, "raw_production": 0.5, "profile_only": 0.5, "random": 0.1}
    assert s["recall_at_25"]["fit"] == 1.0 and s["auc_two_year_success"]["fit"] == 0.75


def test_the_profiles_wider_test_takes_its_games_from_the_plays():
    from cfb.profile.validate import AllGames

    class Inner:
        def load(self, table, as_of, columns=None):
            return {"plays_2023": pd.DataFrame({"gameId": [1, 1, 2, 9]}), "players_roster_2023": pd.DataFrame({"id": ["a"]})}[table]

    L = AllGames(Inner())
    assert sorted(L.load("games_2023", "2024-02-01", columns=["id"])["id"]) == [1, 2, 9]      # 9: a game the games table lacks
    assert L.load("players_roster_2023", "2024-02-01")["id"].tolist() == ["a"]


def test_the_three_season_baseline_weighs_seasons_by_their_opportunities(monkeypatch):
    """G-PROFILE-NEXT: seasons count by opportunities times 5, 4, 3, plus the feature's minimum at the feature's mean."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("profile_bt", ROOT / "models" / "cfb" / "player_profile" / "backtest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_minimums", lambda: {"f": 10.0})
    last = pd.DataFrame({"player_id": ["a", "b"], "feature": "f", "n": [40.0, 10.0], "raw": [2.0, 0.0]})
    prev = pd.DataFrame({"player_id": ["a", "c"], "feature": "f", "n": [20.0, 50.0], "raw": [1.0, 9.0]})
    got = mod.three_season([last, prev, prev.iloc[0:0]])
    mean = 1.0                                                                   # of the latest season's raw values
    assert got.iloc[0] == pytest.approx((10 * mean + 5 * 40 * 2.0 + 4 * 20 * 1.0) / (10 + 5 * 40 + 4 * 20))
    assert got.iloc[1] == pytest.approx((10 * mean + 5 * 10 * 0.0) / (10 + 5 * 10))      # no earlier season: pulled to the mean
    assert mod.three_season([last]).iloc[0] == pytest.approx((10 * mean + 5 * 40 * 2.0) / (10 + 5 * 40))


def test_a_metric_taken_within_cells_ignores_which_cell_runs_higher():
    """G-PROFILE-WITHIN: inside a component a prediction is paid for telling players apart, and nothing for knowing
    that one component runs higher than another."""
    rng = np.random.default_rng(0)
    parts = []
    for fold in (2024, 2025):
        for feature, shift in (("a", 0.0), ("b", 1.5), ("c", -1.0)):
            n = 400
            skill = rng.normal(size=n)
            parts.append(pd.DataFrame({"fold": fold, "feature": feature, "entity_id": [f"{feature}{i}" for i in range(n)], "player": [f"p{i}" for i in range(n)],
                                       "y": shift + skill + rng.normal(0, 1, n), "point": skill, "knows_cells": shift + 0.0 * skill,
                                       "last_season": skill + rng.normal(0, 1.5, n)}))
    df = pd.concat(parts, ignore_index=True)
    df["knows_cells"] += 1e-9 * rng.normal(size=len(df))
    within = ["fold", "feature"]
    assert metrics.score(  "spearman_r", df["knows_cells"], df["y"]) > 0.4                      # pooled: paid for the cells alone
    assert abs(metrics.score_in(df, "spearman_r", "knows_cells", "y", within)) < 0.05           # within: worth nothing
    assert metrics.score_in(df, "spearman_r", "point", "y", within) == pytest.approx(0.69, abs=0.03)
    assert metrics.score_in(df, "spearman_r", "point", "y", None) == metrics.score("spearman_r", df["point"], df["y"])
    small = df[df["feature"] == "a"].head(10)
    assert np.isnan(metrics.score_in(small, "spearman_r", "point", "y", within))                # too few rows in every cell
    spec = {"primary_metric": "spearman_r", "block": "player", "baselines": ["last_season", "knows_cells"], "bootstrap": 60, "seed": 7,
            "within": within}
    ev = runner.evaluate(df, spec)
    assert ev["within"] == within and ev["point"] == pytest.approx(metrics.score_in(df, "spearman_r", "point", "y", within))
    assert ev["pooled"]["knows_cells"] > 0.4 and abs(ev["baselines"]["knows_cells"]["value"]) < 0.05
    edge = ev["baselines"]["last_season"]["paired"]
    assert edge["est"] > 0.15 and edge["ci90"][0] > 0
    assert set(ev["by_fold"]) == {2024, 2025}
    pooled = runner.evaluate(df, {k: v for k, v in spec.items() if k != "within"})
    assert "within" not in pooled and pooled["point"] == pytest.approx(metrics.score("spearman_r", df["point"], df["y"]))


def test_vault_candidates_are_registered_with_a_strict_gate_and_nothing_is_open():
    """CFBM-V (Matt, Dec 2 2026): the four procedures frozen for the 2026 vault. Each names its search of record, its
    rehearsal and a strict gate over every baseline it lists; the vault has not been read; the projection's own
    registered test is not amended by its two component tests."""
    import json

    import yaml
    want = {"player_profile": ["search_profile_v1"], "system_fit": ["search_fit_v1"], "player_projection": ["search_share_v1", "search_stay_v1"]}
    for model, names in want.items():
        block = yaml.safe_load((ROOT / f"models/cfb/{model}/card.yml").read_text(encoding="utf-8"))["backtest"]
        vault = block["vault"]
        assert vault["seasons"] == [2026] and [c["name"] for c in vault["candidates"]] == names
        for c in vault["candidates"]:
            gate = c["pass_gate"]
            assert gate["beats_baseline"] == c["baselines"] and gate["ci_excludes_zero"] is True and gate["min_skill"] == 0.0
            assert c["chosen"] == "Matt, 2026-12-02" and c["space"] == "v1" and c["seed"] == 1
            # Amended 2026-12-03 (Matt): the first score reads the regular season. The entry keeps what it said before.
            assert "read as of December 3, 2026" in c["outcome_window"] and "December 7 or 8, 2026" in c["outcome_window"]
            assert "January 25, 2027" in c["outcome_window"] and c["amended"].startswith("2026-12-03 (Matt)")
            assert "No 2026 outcome had been read" in c["amended"] and "early_reading.md" in c["amended"]
            d = c["development"]
            search = json.loads((ROOT / d["search_of_record"]).read_text(encoding="utf-8"))["summary"]
            assert (search["trials"], search["seed"], search["space"]) == (c["trials"], c["seed"], c["space"])
            assert round(search["selected_within"], 4) == d["selected_within"]
            reh = json.loads((ROOT / d["rehearsal"]["record"]).read_text(encoding="utf-8"))
            assert reh["rehearsal"]["within"] == d["rehearsal"]["within"] and reh["sealed_rows"] == d["rehearsal"]["sealed_rows_ready"]
            # Opened or not, the two go together: a hash in the block before any access is counted.
            assert vault["accesses"] == 0 or isinstance(c["frozen"], dict) and len(c["frozen"]["sha256"]) == 64
    fit = yaml.safe_load((ROOT / "models/cfb/system_fit/card.yml").read_text(encoding="utf-8"))["backtest"]
    assert fit["vault"]["candidates"][0]["baselines"] == [*fit["baselines"], "champion"] and fit["primary_metric"] == "spearman_r"
    proj = yaml.safe_load((ROOT / "models/cfb/player_projection/card.yml").read_text(encoding="utf-8"))["backtest"]
    assert "amended" not in proj and proj["pass_gate"]["beats_baseline"] == ["carry", "share_only"]

