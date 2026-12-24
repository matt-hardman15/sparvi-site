"""The shape-change analysis's detail (baseball/shape_stability/analysis.py `detail`, REV-22): groups are the script's own
thresholds and pitch classes, a group under the minimum gets no persistence, and an interval contains its estimate."""
import sys

import numpy as np
import pandas as pd

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "baseball" / "shape_stability"))
import analysis as A  # noqa: E402


def frame() -> pd.DataFrame:
    """Twelve fastballs that lost 2 mph and got half back, twelve sliders that lost 2 and kept it all, twelve changeups
    that gained 2 and kept it all, across two season pairs; vertical movement changes only on the sliders (kept in full)."""
    rows = []
    for i in range(36):
        pt = ("FF", "SL", "CH")[i % 3]
        chg = 2.0 if pt == "CH" else -2.0
        kept = chg * (0.5 if pt == "FF" else 1.0) + (0.01 if i % 2 else -0.01)
        rows.append({"pitcher": i, "pitch_type": pt, "pair": "2024->2025" if i < 18 else "2025->2026",
                     "velo_chg": chg, "velo_kept": kept, "ivb_chg": 3.0 if pt == "SL" else 0.2, "ivb_kept": 3.0 if pt == "SL" else 0.0,
                     "hb_chg": 0.1, "hb_kept": 0.0})
    return pd.DataFrame(rows)


def test_groups_follow_the_thresholds_and_classes():
    d = A.detail(frame())
    v = d["velo_classes"]
    assert (v["fastball_loss"]["n"], v["non_fastball_loss"]["n"], v["non_fastball_gain"]["n"], v["fastball_gain"]["n"]) == (12, 12, 12, 0)
    assert abs(v["fastball_loss"]["persistence"] - 0.5) < 0.01 and abs(v["non_fastball_loss"]["persistence"] - 1.0) < 0.01
    lo, hi = v["fastball_loss"]["persistence_ci90"]
    assert lo <= v["fastball_loss"]["persistence"] <= hi and hi - lo < 0.02
    assert v["fastball_loss"]["mean_change"] == -2.0 and abs(v["fastball_loss"]["mean_kept"] + 1.0) < 0.011
    assert v["fastball_gain"] == {"n": 0, "mean_change": None, "mean_kept": None, "persistence": None, "persistence_ci90": None}
    assert d["fastballs"] == {"n": 12, "big_velo_loss": 12, "big_velo_gain": 0}
    assert d["share_big"]["velo"] == 1.0 and abs(d["share_big"]["ivb"] - 1 / 3) < 1e-9 and d["share_big"]["hb"] == 0.0


def test_a_group_under_the_minimum_has_no_persistence():
    d = A.detail(frame())
    pair = d["by_pair"]["2024->2025"]
    assert pair["velo_loss"]["n"] == 12 and pair["velo_loss"]["persistence"] is not None            # six fastballs and six sliders
    assert pair["fastball_velo_loss"]["n"] == 6 < A.MIN_GROUP and pair["fastball_velo_loss"]["persistence"] is None
    assert pair["fastball_velo_loss"]["mean_change"] == -2.0
    m = d["movement_by_class"]["ivb"]
    assert m["breaking"]["n"] == 12 and abs(m["breaking"]["persistence"] - 1.0) < 1e-9 and m["fastball"]["n"] == 0 and m["offspeed"]["n"] == 0
    assert set(d["by_pair"]) == {"2024->2025", "2025->2026"}


def test_the_interval_is_the_seeded_one():
    f = frame()
    s = f[f["pitch_type"] == "FF"]
    assert A.interval(s, "velo") == A.interval(s, "velo")
    rng = np.random.default_rng(A.BOOT_SEED)
    first = s.sample(len(s), replace=True, random_state=rng.integers(1e9))
    assert 0.49 < A.slope_of(first, "velo") < 0.51
