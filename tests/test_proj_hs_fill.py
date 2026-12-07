"""PROJ-HS-FILL: a recruiting rating under the floor is missing, and a missing rating gets one fill in every table."""
import json

import numpy as np
import pandas as pd

from cfb.proj import diagnose as DG
from cfb.proj import pit
from cfb.proj import shares as S


def _rows(hs, **more):
    n = len(hs)
    return pd.DataFrame({"last_share": 0.2, "exp": 2, "status": "returner", "log_stay": -0.2, "dlvl": 0.0, "hs": hs, "eff": np.nan,
                         "pos": "QB", "season": 2025, "team": "A", "group": "QB", **more}, index=range(n))


def test_a_rating_under_the_floor_is_read_as_missing(monkeypatch):
    src = pd.DataFrame({"athleteId": ["1", "2", "3", None], "year": [2023.0] * 4, "rating": [0.07, 0.70, 0.95, 0.09]})
    monkeypatch.setattr(pit.M, "recruits", lambda L, last, as_of: src)
    r = pit._recruits(None, 2025, None)
    assert r["rating"].isna().tolist() == [True, False, False, True] and src["rating"].notna().all()     # the source is not edited
    assert r["rating"].min() == 0.70


def test_a_missing_rating_gets_the_same_fill_in_the_training_and_the_predicted_rows():
    train, pred = _rows([0.70, 0.90, np.nan], hs_fill=0.70), _rows([0.82, 0.95, np.nan], hs_fill=0.70)
    a, b = S.design(train), S.design(pred)
    assert a["hs"].iloc[2] == b["hs"].iloc[2] == 0.70 and a["no_hs"].iloc[2] == b["no_hs"].iloc[2] == 1.0
    # Without the column a table falls back to its own lowest rating: what made the two differ before 2.0.2.
    assert S.design(pred.drop(columns="hs_fill"))["hs"].iloc[2] == 0.82


def test_the_projection_sets_one_fill_from_its_training_rows():
    src = (pit.__file__ and open(pit.__file__, encoding="utf-8").read())
    assert 'hs_fill = float(ctr["hs"].min())' in src and 'ctr["hs_fill"], cte["hs_fill"] = hs_fill, hs_fill' in src
    assert "hs_fill=hs_fill)" in src and 'cte["hs"].min()' not in src


def test_on_the_registered_folds_the_fix_gives_what_the_diagnosis_expected():
    """The record of the folds run with the fix (a runner's): reading low ratings as missing changes nothing more, the
    2025 fold beats last season's yards at every position, and the folds the bad rating was in no row of are as before."""
    fixed = json.loads(DG.OUT_FIXED.read_text(encoding="utf-8"))
    before = json.loads(DG.OUT.read_text(encoding="utf-8"))
    assert fixed["run"] and fixed["run"] != before["run"]
    for g in DG.POSITIONS:
        by, chk = fixed["positions"][g]["by_season"], fixed["check"]["positions"][g]
        for s in by:
            assert abs(by[s]["r"]["point"] - chk[s]["r"]["point"]) < 1e-9, (g, s)
        for s in ("2021", "2022", "2023"):
            assert abs(by[s]["r"]["point"] - before["positions"][g]["by_season"][s]["r"]["point"]) < 0.01, (g, s)
        assert by["2025"]["edge"]["carry"]["interval_90"][0] > 0, g
        assert abs(by["2025"]["r"]["point"] - before["check"]["positions"][g]["2025"]["r"]["point"]) < 0.02, g
        no = fixed["by_rating"][g]["2025"]["without"]
        assert no["share_mean_projected"] < 2 * no["share_mean_actual"], g


def test_the_rebuilt_yards_still_beat_the_fixed_projection_on_the_development_seasons():
    """The development comparison run again after the fix (a runner's; the same script and trials, kept under its own
    name because the registered test cites the first record): the rebuilt yards are the same in every figure, the
    projection they are compared with is better, and the edge over it is smaller and still clear of zero."""
    from sparvi.config import ROOT
    out = ROOT / "cfb" / "proj" / "output"
    was = json.loads((out / "development_rebuilt.json").read_text(encoding="utf-8"))["of_record"]
    now_file = json.loads((out / "development_rebuilt_fixed_1x.json").read_text(encoding="utf-8"))
    now = now_file["of_record"]
    assert now_file["run"] and now_file["trials"] == 40 and now["rows"] == was["rows"]
    for k in ("within", "mae", "bias"):
        assert now[k]["rebuilt_ypt"] == was[k]["rebuilt_ypt"] and now[k]["carry"] == was[k]["carry"]
    assert now["edge"]["carry"] == was["edge"]["carry"]
    assert now["within"]["point"] > was["within"]["point"] + 0.05
    assert 0 < now["edge"]["point"]["interval_90"][0] and now["edge"]["point"]["point"] < was["edge"]["point"]["point"]
    for s in now["by_season"].values():
        assert s["edge"]["point"]["interval_90"][0] > 0
