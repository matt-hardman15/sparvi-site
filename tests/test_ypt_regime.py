"""PROJ-YPT-REGIME (cfb/proj/ypt_regime.py): the variants of a receiver's yards per target, on made-up player-seasons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.proj import rebuilt as R
from cfb.proj import ypt_regime as Y


def seasons(recorded: dict[int, float], seed: int = 3) -> pd.DataFrame:
    """Player-seasons of wide receivers and tight ends; `recorded` scales a season's yards per target (a season whose
    source names the receiver on fewer incompletions has fewer targets for the same yards)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, f in recorded.items():
        for i in range(120):
            pos = "WR" if i < 90 else "TE"
            n = int(rng.integers(5, 90))
            skill = 1 + 0.15 * np.sin(i)
            rows.append({"season": s, "player_id": str(i), "pos": pos, "n": n, "level": int(i % 3),
                         "yards": float(n * 8.0 * skill * f * rng.uniform(0.8, 1.2)), "team": f"T{i % 20}"})
    p = pd.DataFrame(rows)
    return p.assign(rate=p["yards"] / p["n"])


def rows_for(p: pd.DataFrame, t: int) -> pd.DataFrame:
    r = p[p["season"] == t - 1][["player_id", "pos", "level"]].rename(columns={"level": "level_t"}).assign(season=t)
    return R._with_history(r, p[p["season"] < t]).reset_index(drop=True)


def test_pooled_is_the_record():
    p = seasons({2014: 1.0, 2015: 1.0, 2016: 1.3, 2017: 1.3, 2018: 1.0})
    d = rows_for(p, 2019)
    past = p[p["season"] < 2019]
    for g in R.REC:
        m = (d["pos"] == g).to_numpy()
        assert np.allclose(Y.rate(d[m], past, 100, g, "pooled"), R._ypt(d[m], past, 100))


def test_the_mean_follows_the_last_seasons_recording():
    p = seasons({2014: 1.3, 2015: 1.3, 2016: 1.3, 2017: 1.0, 2018: 1.0})
    sm = Y.season_means(p)
    past = p[p["season"] < 2019]
    d = rows_for(p, 2019).assign(n1=1.0, n2=0.0, y1=8.0, y2=0.0)               # one target each: nearly the mean alone
    wr = d[d["pos"] == "WR"]
    pooled, last1 = Y.rate(wr, past, 100, "WR", "pooled"), Y.rate(wr, past, 100, "WR", "last1")
    assert np.all(pooled > last1)                                                # the pooled mean carries the older seasons
    assert abs(Y._two(past[past["pos"] == "WR"], 2019) - (sm[("WR", 2018)] + sm[("WR", 2017)]) / 2) < 0.3


def test_scaled_does_not_see_a_change_of_recording():
    """A season recorded differently scales every rate in it: the scaled variant's rate, in units of the last season's
    mean, is the same whether or not the earlier seasons were recorded another way."""
    same = seasons({2014: 1.0, 2015: 1.0, 2016: 1.0, 2017: 1.0, 2018: 1.0})
    changed = seasons({2014: 1.4, 2015: 1.4, 2016: 1.4, 2017: 1.4, 2018: 1.0})
    for g in R.REC:
        a = rows_for(same, 2019)
        b = rows_for(changed, 2019)
        m = (a["pos"] == g).to_numpy()
        ra = Y.rate(a[m], same[same["season"] < 2019], 100, g, "scaled") / Y.season_means(same)[(g, 2018)]
        rb = Y.rate(b[m], changed[changed["season"] < 2019], 100, g, "scaled") / Y.season_means(changed)[(g, 2018)]
        assert np.allclose(ra, rb, rtol=0.03)
        # The pooled rate moves with the older seasons' recording.
        pa = Y.rate(a[m], same[same["season"] < 2019], 100, g, "pooled") / Y.season_means(same)[(g, 2018)]
        pb = Y.rate(b[m], changed[changed["season"] < 2019], 100, g, "pooled") / Y.season_means(changed)[(g, 2018)]
        assert np.mean(pb) > np.mean(pa) * 1.05


def test_nothing_after_2025_is_read():
    assert Y.LAST_SEASON == 2025 and max(Y.CONSISTENT + Y.BREAK) == 2025 and set(Y.VARIANTS) >= {"pooled", "scaled"}


def test_the_joint_share_factor_reads_only_seasons_before_the_fold():
    from cfb.proj import pit
    tpp = {s: 0.83 for s in range(pit.FIRST_INPUT, 2021)} | {2021: 0.74, 2022: 0.72, 2023: 0.71, 2024: 0.64, 2025: 0.89}
    f23 = Y.share_factor(tpp, 2023)
    assert abs(f23 - 0.72 / np.mean([tpp[s] for s in range(pit.TRAIN_FIRST, 2023)])) < 1e-12 and f23 < 1
    assert Y.share_factor(tpp | {2023: 9.0, 2024: 9.0, 2025: 9.0}, 2023) == f23        # later seasons are never read
    assert Y.share_factor(tpp, 2026) > 1                                                # back to full recording: lifted


def test_the_level_factor_reads_only_seasons_before_the_fold():
    lab = pd.DataFrame({"season": [2021] * 4 + [2022] * 4 + [2023] * 2 + [2024] * 2,
                        "segment": ["WR", "WR", "TE", "TE"] * 2 + ["WR", "TE"] * 2,
                        "y": [0.10, 0.20, 0.05, 0.15, 0.06, 0.10, 0.02, 0.06, 0.5, 0.5, 0.9, 0.9]})
    c = Y.share_level(lab, 2023, "WR")
    assert abs(c - 0.08 / np.mean([0.10, 0.20, 0.06, 0.10])) < 1e-12 and c < 1        # 2022's entrants over 2021-22's rows
    assert Y.share_level(lab.assign(y=np.where(lab["season"] >= 2023, 9.0, lab["y"])), 2023, "WR") == c   # later seasons unread
    assert abs(Y.share_level(lab, 2023, "TE") - 0.04 / 0.07) < 1e-12


def _play_lab(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in (2021, 2022, 2023, 2024):
        for i in range(n):
            g = "WR" if i % 3 else "TE"
            l1 = float(rng.choice([0.0, rng.uniform(0.01, 0.2)]))
            rows.append({"season": s, "segment": g, "entity": f"{s}-{i}", "share_l1": l1, "dst_class_change": float(rng.integers(-1, 2)),
                         "who_elig_left": float(rng.integers(1, 4)), "dst_room_trn_norm_share": float(rng.uniform(0, 0.3)),
                         "y": float(rng.uniform(0.02, 0.2)) if (l1 > 0 or rng.uniform() < 0.3) else 0.0})
    return pd.DataFrame(rows)


def test_the_calibration_rows_read_only_seasons_before_the_fold():
    lab = _play_lab()
    pred = pd.Series(0.05, index=lab.index)
    late = pred.where(lab["season"] < 2023, 9.0)                  # any prediction from the fold on would show
    cal = Y.calibration_rows(lab, [pred, late], [0, 1], 2023)
    assert set(cal["season"]) == {2022} and np.allclose(cal["fit_share"], 0.05)
    assert set(Y.calibration_rows(lab, [pred], [0], 2025)["season"]) == {2022, 2023, 2024}


def test_the_play_model_learns_that_a_player_who_played_last_season_plays():
    lab = _play_lab(300)
    cal = Y.calibration_rows(lab, [pd.Series(0.06, index=lab.index)], [0], 2024)
    m = Y.play_model(cal)
    assert m["coef"]["played"] > 0
    x = cal.head(2).assign(share_l1=[0.0, 0.15])
    p0, p1 = Y.play_prob(m, x)
    assert p1 > p0
    assert set(m["a"]) == {"WR", "TE"} and all(v > 0 for v in m["c"].values())


def test_play_runs_on_receiver_rows_that_already_carry_share_l1(monkeypatch):
    lab = _play_lab(120)
    rng = np.random.default_rng(1)
    pred = pd.Series(rng.uniform(0.02, 0.12, len(lab)), index=lab.index)
    monkeypatch.setitem(Y._search, "preds", [pred])
    monkeypatch.setitem(Y._search, "chosen", {2023: [0], 2024: [0]})
    x = lab[lab["season"].isin([2023, 2024])]
    recv = pd.DataFrame({"season": x["season"], "player": x["entity"], "position": x["segment"], "fit_share": pred[x.index],
                         "share_actual": x["y"], "share_l1": x["share_l1"], "dropbacks": 400.0,
                         "ypt_pooled": 8.0, "actual": x["y"] * 400 * 8.0}).reset_index(drop=True)
    monkeypatch.setattr(Y, "assembled", lambda d, v, seed: {"consistent": {}, "break": {}})
    monkeypatch.setattr(Y, "verdict", lambda a, v: {})
    monkeypatch.setattr(Y, "_paired", lambda *a, **k: {})
    out = Y.play(recv, lab)
    assert set(out["models"]) == {"2023", "2024"} and out["calibration"]["2024"]["WR"]["rows"] > 0


def test_the_2027_receivers_test_is_registered_apart_from_the_2026_vault():
    """Matt, Dec 11 2026: the chance-of-playing term is frozen for the 2027 season. Its entry names the code as merged,
    the rule the development runs were held to and their record, and leaves the 2026 vault's entries alone."""
    import json

    import yaml

    from sparvi.config import ROOT
    block = yaml.safe_load((ROOT / "models/cfb/player_projection/card.yml").read_text(encoding="utf-8"))["backtest"]
    (e,) = block["test_2027"]
    assert e["name"] == "rebuilt_yards_play_v1" and e["decided_by"].startswith("Matt, 2026-12-11")
    assert "7403bb49" in e["procedure"] and "frozen_file" not in e and e["baselines"] == ["champion", "last_season"]
    assert "below zero" in e["pass_gate"]["rule"] and "not lower" in e["pass_gate"]["rule"]
    rec = json.loads((ROOT / e["development"]["record"]).read_text(encoding="utf-8"))["play"]["assembled"]["consistent"]
    assert rec["play"]["edge_mae"]["point"] == e["development"]["edge_mae"] and rec["play"]["within"] == e["development"]["within"]
    assert [round(v, 2) for v in rec["play"]["edge_mae"]["interval_90"]] == e["development"]["ci90_mae"]
    assert [c["name"] for c in block["vault"]["after_opening"]] == ["rebuilt_yards_v1"]
