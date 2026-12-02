"""CFBM-V: a freeze is the search's own procedure on a season with no outcome, and its file is stored once."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from cfb.research import freeze as F
from cfb.research import search as S
from ingest.common.snapshots import LocalStore

SEASONS = range(2018, 2026)


def _rows(n=150, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for t in SEASONS:
        for seg in ("a", "b"):
            last, other = rng.normal(size=n), rng.normal(size=n)
            parts.append(pd.DataFrame({"season": t, "entity": [f"{seg}{i}" for i in range(n)], "segment": seg, "last": last, "other": other,
                                       "y": 0.5 * last + 0.3 * other + rng.normal(0, 1, n), "continues": last}))
    return pd.concat(parts, ignore_index=True)


def _problem(rows, last=2025):
    return S.Problem("toy", rows[rows["season"] <= last].reset_index(drop=True), {"core": ["last"], "more": ["other"]}, ["continues"],
                     test_seasons=tuple(t for t in (2022, 2023, 2024, 2025) if t <= last), first_train=2018, rank_by="within")


def test_a_freeze_is_the_searchs_prediction_for_that_season_and_reads_no_outcome():
    rows = _rows()
    full = _problem(rows)
    searched = S.run(full, 8, 1)
    blind = rows[rows["season"] == 2025].drop(columns=["y"]).reset_index(drop=True)
    fz = S.freeze(_problem(rows, 2024), blind, 8, 1)
    assert fz["summary"]["selected"] == searched["summary"]["selected"]["2025"] and fz["summary"]["ranked_on"] == [2023, 2024]
    want = searched["_predictions"][rows.index[rows["season"] == 2025]].to_numpy()
    assert np.allclose(fz["_predictions"]["prediction"].to_numpy(), want)
    # The outcomes of the frozen season cannot matter: there are none in the rows, and a frame that has one is refused.
    with pytest.raises(ValueError, match="carry outcomes"):
        S.freeze(_problem(rows, 2024), rows[rows["season"] == 2025], 8, 1)
    for bad, word in ((blind.assign(season=2024), "one season after"), (blind.drop(columns=["other"]), "lack columns"),
                      (pd.concat([blind, blind.head(1)]), "twice")):
        with pytest.raises(ValueError, match=word):
            S.freeze(_problem(rows, 2024), bad, 8, 1)
    # Changing every outcome of the frozen season in the full table changes nothing that was frozen.
    other = rows.copy()
    other.loc[other["season"] == 2025, "y"] = 99.0
    again = S.freeze(_problem(other, 2024), blind, 8, 1)
    assert S.frozen_bytes(again["_predictions"]) == S.frozen_bytes(fz["_predictions"])


def test_the_file_of_record_has_one_form_and_is_stored_once(tmp_path):
    rows = _rows(n=60)
    blind = rows[rows["season"] == 2025].drop(columns=["y"]).reset_index(drop=True)
    fz = S.freeze(_problem(rows, 2024), blind, 4, 1)["_predictions"]
    data = S.frozen_bytes(fz)
    assert S.frozen_bytes(fz.sample(frac=1.0, random_state=3)) == data and data.startswith(b"entity,segment,continues,prediction\n")
    store = LocalStore(tmp_path / "bucket")
    rec = F.keep("toy", data, store, private=tmp_path / "private", log=lambda s: None)
    assert rec["sha256"] == S.sha256(data) and store.get(rec["object"]) == data and rec["object"] == f"vault/cfbm/toy/{rec['sha256']}.csv"
    assert F.keep("toy", data, store, private=tmp_path / "private", log=lambda s: None) == rec          # frozen again: the same record
    assert [p.name for p in (tmp_path / "private").iterdir()] == [f"toy_{rec['sha256'][:16]}.csv"]
    assert F.keep("toy", data, None, private=tmp_path / "private", log=lambda s: None)["object"] is None


def test_the_rehearsal_scores_the_last_finished_season_and_stops_on_other_rows(tmp_path):
    rows = _rows()
    p = _problem(rows)
    blind25 = rows[rows["season"] == 2025].drop(columns=["y"]).reset_index(drop=True)
    vault = blind25.assign(season=2026)
    res = F.run("toy", p, blind25, vault, 8, 1, LocalStore(tmp_path / "b"), private=tmp_path / "p", log=lambda s: None)
    searched = S.run(p, 8, 1)["summary"]
    assert res["rehearsal"]["within"] == searched["by_season"]["2025"] and res["rehearsal"]["season"] == 2025
    assert res["rehearsal"]["baselines"]["continues"]["within"] == pytest.approx(S.within(rows[rows["season"] == 2025], rows.loc[rows["season"] == 2025, "last"].to_numpy()), abs=1e-4)
    f = res["freeze"]
    assert f["season"] == 2026 and f["ranked_on"] == [2024, 2025] and f["trained_on"] == [2018, 2025] and f["rows"] == len(vault)
    assert len(res["sha256"]) == 64 and "_predictions" not in res and not any(isinstance(v, pd.DataFrame) for v in res.values())
    # The rehearsal alone: the same rehearsal, the sealed rows checked, nothing predicted for them and nothing stored.
    only = F.rehearsal_only("toy", p, blind25, vault, 8, 1, log=lambda s: None)
    assert only["rehearsal"] == res["rehearsal"] and only["sealed_rows"] == len(vault) and only["sealed_season"] == 2026
    assert "sha256" not in only and "freeze" not in only and sorted(x.name for x in (tmp_path / "p").iterdir()) == [f"toy_{res['sha256'][:16]}.csv"]
    with pytest.raises(ValueError, match="carry outcomes"):
        F.rehearsal_only("toy", p, blind25, vault.assign(y=1.0), 8, 1, log=lambda s: None)
    # Rows that are not the problem's rows for the season: fewer, or (where they must match exactly) more.
    with pytest.raises(F.RehearsalFailed, match="missing"):
        F.rehearse(p, blind25.iloc[5:], 4, 1, exact_rows=True)
    extra = pd.concat([blind25, blind25.head(3).assign(entity=["z1", "z2", "z3"])], ignore_index=True)
    with pytest.raises(F.RehearsalFailed, match="extra"):
        F.rehearse(p, extra, 4, 1, exact_rows=True)
    F.rehearse(p, extra, 4, 1, exact_rows=False)                                  # the profile's case: frozen rows contain the scored ones
    with pytest.raises(F.RehearsalFailed, match="inputs of season 2025 differ"):
        F.rehearse(p, blind25.assign(other=blind25["other"] + 1e-3), 4, 1, exact_rows=True)
    with pytest.raises(F.RehearsalFailed, match="baseline"):
        F.rehearse(p, blind25.assign(continues=0.0), 4, 1, exact_rows=True)
    assert dataclasses.is_dataclass(p)


def test_an_input_no_player_of_the_season_has_is_all_missing_for_it():
    """A season built alone has no column for such an input (the share, fit and stay rehearsals stopped on that, Dec 2
    2026). It is added all-missing, and the rehearsal requires that to be what the problem holds."""
    rows = _rows()
    rows["rare"] = np.where(rows["season"] < 2025, rows["other"] * 0.5, np.nan)
    p = S.Problem("toy", rows, {"core": ["last"], "more": ["other"], "thin": ["rare"]}, ["continues"], test_seasons=(2022, 2023, 2024, 2025),
                  first_train=2018, rank_by="within")
    blind25 = rows[rows["season"] == 2025].drop(columns=["y", "rare"]).reset_index(drop=True)
    reh = F.rehearse(p, blind25, 6, 1, exact_rows=True)
    assert reh["inputs_absent_from_the_season"] == 1 and reh["inputs_compared"] == 3
    assert reh["within"] == S.run(p, 6, 1)["summary"]["by_season"]["2025"]
    # Absent from the season's build but present in the problem's rows for it: not all-missing, so the rehearsal stops.
    q = dataclasses.replace(p, rows=rows.assign(rare=rows["other"] * 0.5))
    with pytest.raises(F.RehearsalFailed, match="differ"):
        F.rehearse(q, blind25, 6, 1, exact_rows=True)
    with pytest.raises(ValueError, match="lack columns"):
        F.rehearsal_only("toy", p, blind25, blind25.assign(season=2026).drop(columns=["continues"]), 6, 1, log=lambda s: None)

