"""The refit's own rules (CFBM-V, after VAULT-1), on made-up files: no outcome of any real season is read here."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cfb.research import refit as R
from cfb.research import search as S
from cfb.research import store, targets
from cfb.research import vault as V
from cfb.research.loader import SEAL, ResearchLoader, VaultSealed
from ingest.common.snapshots import LocalStore


def _result(passed: dict, as_of="2026-12-03") -> bytes:
    return json.dumps({"opening": {"season": 2026, "which": "first", "as_of": as_of, "code": "abc", "run": "1"},
                       "candidates": {k: ({"run": False, "passed": False} if v is None else {"passed": v}) for k, v in passed.items()}}).encode()


def test_nothing_is_refitted_without_a_stored_pass(tmp_path):
    day = pd.Timestamp("2026-12-03")
    with pytest.raises(R.Refused, match="no bucket"):
        R.cleared(None, "share", 2026, day)
    bucket = LocalStore(tmp_path / "b")
    with pytest.raises(R.Refused, match="no opening result"):
        R.cleared(bucket, "share", 2026, day)                             # the season is still sealed
    bucket.put_new(V.RESULT.format(season=2026, which="first"), _result({"share": True, "stay": False, "fit": None}))
    assert R.cleared(bucket, "share", 2026, day) == {"as_of": "2026-12-03", "code": "abc", "run": "1"}
    assert R.cleared(bucket, "share", 2026, pd.Timestamp("2026-12-09"))["as_of"] == "2026-12-03"       # later data is allowed
    for name in ("stay", "fit", "profile"):                              # not passed, not run, not in the result
        with pytest.raises(R.Refused, match="did not pass"):
            R.cleared(bucket, name, 2026, day)
    with pytest.raises(R.Refused, match="that day or later"):
        R.cleared(bucket, "share", 2026, pd.Timestamp("2026-12-02"))
    with pytest.raises(R.Refused, match="no opening result"):
        R.cleared(bucket, "share", 2027, day)                             # one season's opening clears that season only


def test_the_refit_stops_at_the_gate_before_it_reads_anything(tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("the season was read before the gate")
    monkeypatch.setattr(R, "roll", never)
    with pytest.raises(R.Refused):
        R.run("share", pd.Timestamp("2026-12-03"), 40, 1, LocalStore(tmp_path / "b"))


def test_a_rehearsal_cannot_be_dated_past_the_seal(monkeypatch):
    monkeypatch.setattr(R, "roll", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    with pytest.raises(R.Refused, match="on or before the seal"):
        R.rehearse("share", SEAL + pd.Timedelta(days=1), 40, 1, None)


def test_a_rehearsal_reads_the_sealed_season_without_the_research_pull(monkeypatch):
    """The frozen files were made before the research pull held anything of the sealed season; two of its tables for
    that season are dated before May 1, so a rehearsal that read them would not rebuild the files."""
    seen = {}

    class Stop(Exception):
        pass

    def roll(name, last, as_of, n_trials, seed, log=print, loader=None):
        seen["loader"], seen["last"] = loader, last
        raise Stop
    monkeypatch.setattr(R, "roll", roll)
    with pytest.raises(Stop):
        R.rehearse("fit", pd.Timestamp("2026-05-01"), 40, 1, None)
    hidden = seen["loader"]
    assert isinstance(hidden, V.WithoutResearchPull) and hidden.season == targets.VAULT == seen["last"] + 1
    assert hidden._hidden(f"extra_recruit_teams_{targets.VAULT}") and not hidden._hidden(f"extra_recruit_teams_{targets.VAULT - 1}")
    assert not hidden._hidden(f"recruits_{targets.VAULT}")                  # only the research pull's tables


@pytest.mark.parametrize("weighted", [False, True])
def test_the_ridge_solve_that_holds_less_memory_gives_the_same_bits(weighted):
    """The one-line form the registered trials were run with, against search.ridge_beta: every bit of every coefficient."""
    rng = np.random.default_rng(5)
    A = rng.normal(size=(400, 37))
    A[:, 3] = 0.0
    A[:, 4] = -0.0                                             # a negative zero in the products
    A[rng.random(A.shape) < 0.2] *= -1e-3
    w = 0.5 ** (rng.integers(0, 6, 400) / 2.0) if weighted else np.ones(400)
    r, alpha = rng.normal(size=400), 3.0
    Aw = A * w[:, None]
    was = np.linalg.solve(A.T @ Aw + alpha * np.eye(A.shape[1]), Aw.T @ r)
    held = [A.copy()]
    now = S.ridge_beta(held, w, r, alpha)
    assert held == [] and was.tobytes() == now.tobytes()


def test_a_loader_crosses_into_the_feature_process_with_its_settings():
    """The first rehearsal with a loader of its own stopped here: the table definitions hold functions that cannot be
    pickled (run 47182394517)."""
    import pickle

    from cfb.research import serve
    hidden = V.WithoutResearchPull()
    hidden.season, hidden.seal = 2026, pd.Timestamp("2026-05-01")
    back = pickle.loads(pickle.dumps(hidden))
    assert type(back) is V.WithoutResearchPull and back.season == 2026 and back.seal == pd.Timestamp("2026-05-01")
    assert back._hidden("extra_recruit_teams_2026") and set(back.tables) == set(hidden.tables)
    blank = serve.NoDestinations()
    blank.window = 2025
    back = pickle.loads(pickle.dumps(blank))
    assert type(back) is serve.NoDestinations and back.window == 2025 and back.seal == SEAL
    plain = pickle.loads(pickle.dumps(ResearchLoader()))
    assert type(plain) is ResearchLoader and plain.seal == SEAL and plain.source == "raw"


def test_the_rolled_context_decides_today_and_reads_the_last_season_early(monkeypatch):
    monkeypatch.setattr(R, "seed_cache", lambda *a, **k: 0)                # no real cache is copied by a test
    plain = store.Ctx()
    assert plain.as_of(2027) == pd.Timestamp("2027-05-01") and plain.today is None
    with R.rolled(2025, pd.Timestamp("2025-12-03")) as ctx:               # the rehearsal's context
        assert not ctx.vault_open and ctx.loader.seal == pd.Timestamp("2025-12-03")
        assert ctx.as_of(2026) == pd.Timestamp("2025-12-03")              # not May 1, 2026
        assert ctx.as_of(2025) == pd.Timestamp("2025-05-01")              # an earlier decision date is its own
        assert store.block_date(2025) == pd.Timestamp("2025-12-03") and store.block_date(2024) == pd.Timestamp("2025-02-01")
        assert ctx.cache_dir != store.CACHE
        with pytest.raises(VaultSealed):
            ctx.loader.load("plays_2025", "2025-12-04")
        with pytest.raises(targets.VaultOutcome):
            targets.outcomes(ctx, targets.VAULT)                          # a rehearsal never opens the sealed season
    assert store.EARLY_BLOCK == {} and ResearchLoader().seal == SEAL
    with R.rolled(2026, pd.Timestamp("2026-12-03")) as ctx:
        assert ctx.vault_open and ctx.as_of(2027) == pd.Timestamp("2026-12-03")
    assert store.EARLY_BLOCK == {}


def test_only_finished_seasons_blocks_are_copied(tmp_path):
    src, dst = tmp_path / "blocks", tmp_path / "opened"
    src.mkdir()
    for name in ("role_2024_abc.parquet", "role_2025_abc.parquet", "own_prof_2023_d1.parquet", "notes.parquet"):
        (src / name).write_bytes(b"x")
    assert R.seed_cache(dst, 2025, source=src) == 2
    assert sorted(f.name for f in dst.iterdir()) == ["own_prof_2023_d1.parquet", "role_2024_abc.parquet"]
    assert R.seed_cache(dst, 2025, source=src) == 0 and R.seed_cache(None, 2025, source=src) == 0


def test_a_rolled_run_is_compared_with_the_frozen_file_in_aggregate():
    rng = np.random.default_rng(0)
    frozen = pd.DataFrame({"entity": [str(i) for i in range(200)], "segment": ["QB", "WR"] * 100, "base": 0.0, "prediction": rng.normal(size=200)})
    sha = S.sha256(S.frozen_bytes(frozen))
    same = R.compared(frozen.sample(frac=1, random_state=1), frozen, sha, [3, 1, 2], [1, 2, 3])
    assert same["same_bytes"] and same["same_trials"] and same["largest_difference"] == 0 and same["rank_correlation"] == 1
    moved = frozen.iloc[:150].assign(prediction=lambda d: d["prediction"] + rng.normal(scale=0.1, size=150))
    c = R.compared(moved, frozen, sha, [1, 2, 9], [1, 2, 3])
    assert not c["same_bytes"] and not c["same_trials"] and c["rows_in_both"] == 150 and c["frozen_rows"] == 200
    assert 0.9 < c["rank_correlation"] < 1 and 0 < c["median_difference"] < c["largest_difference"]
    assert set(c) == {"rows", "frozen_rows", "rows_in_both", "same_bytes", "largest_difference", "median_difference", "rank_correlation",
                      "rank_correlation_within_segment_mean", "selected", "frozen_selected", "same_trials"}      # no row leaves


def test_the_share_back_model_is_cleared_by_its_own_test_and_not_by_the_opening(tmp_path):
    day = pd.Timestamp("2026-12-03")
    bucket = LocalStore(tmp_path / "b")
    bucket.put_new(V.RESULT.format(season=2026, which="first"), _result({"share": True}))
    with pytest.raises(R.Refused, match="share_back_first"):
        R.cleared(bucket, "share_back", 2026, day)                        # the opening's pass of `share` does not clear it
    own = {"opening": {"season": 2026, "which": "share_back_first", "as_of": "2026-12-03", "code": "def", "run": "2"}, "share_back": {"passed": False}}
    bucket.put_new(V.RESULT.format(season=2026, which="share_back_first"), json.dumps(own).encode())
    with pytest.raises(R.Refused, match="did not pass"):
        R.cleared(bucket, "share_back", 2026, day)
    b2 = LocalStore(tmp_path / "c")
    b2.put_new(V.RESULT.format(season=2026, which="share_back_first"), json.dumps({**own, "share_back": {"passed": True}}).encode())
    assert R.cleared(b2, "share_back", 2026, day) == {"as_of": "2026-12-03", "code": "def", "run": "2"}
    with pytest.raises(R.Refused, match="that day or later"):
        R.cleared(b2, "share_back", 2026, pd.Timestamp("2026-12-02"))
    assert R.registered("share_back")["problem"] == "share_back"


def test_the_share_back_problem_is_the_one_its_test_froze():
    from cfb.research import matrix_problems as MP
    from cfb.research import share_back as SB
    n = 300
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"season": rng.choice([2022, 2023, 2024], n), "segment": rng.choice(["QB", "RB", "WR", "TE"], n), "entity": [f"p{i}" for i in range(n)],
                      "on_team_last_season": rng.choice([0.0, 1.0], n, p=[0.1, 0.9]), "y_stay": rng.choice([0.0, 1.0, np.nan], n),
                      "who_portal_in": rng.choice([0.0, 1.0, np.nan], n), "y_share": rng.random(n), "share_l1": rng.random(n), "share_l2": rng.random(n),
                      "share_l3": rng.random(n), "share_three": rng.random(n), "m_last": 1.0, "m_dst": 0.0})
    a, b = MP.share_back(d), SB.problem(d)
    assert a.name == b.name == "share_back" and a.rows.equals(b.rows) and a.baselines == b.baselines and a.groups == b.groups
    kept = MP.MEMBER["share_back"](d)
    assert kept.tolist() == ((d["on_team_last_season"] == 1) & (d["who_portal_in"].fillna(0) == 0)).tolist()
