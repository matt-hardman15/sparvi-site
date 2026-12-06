"""CFBM-0: the Phase 0 analysis helpers (cfb/research). The analysis itself runs on private rows; these check its arithmetic."""
import numpy as np
import pandas as pd
import pytest
import yaml

from cfb.research import phase0_analysis as A
from cfb.research import phase0_report as R
from sparvi.config import ROOT


def test_bootstrap_standard_error_matches_the_textbook_value():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"player": np.arange(400), "x": rng.normal(0, 2, 400)})
    b = A._boot(d, lambda s: float(s["x"].mean()), "player", n=600)
    assert b["blocks"] == 400 and b["n"] == 400
    assert b["se"] == pytest.approx(2 / np.sqrt(400), rel=0.15)
    assert b["ci90"][0] < b["est"] < b["ci90"][1]


def test_bootstrap_resamples_players_not_rows():
    """Ten identical rows a player carry one player's information: the standard error must not shrink with them."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 200)
    one = pd.DataFrame({"player": np.arange(200), "x": x})
    ten = pd.DataFrame({"player": np.repeat(np.arange(200), 10), "x": np.repeat(x, 10)})
    a, b = (A._boot(d, lambda s: float(s["x"].mean()), "player", n=600)["se"] for d in (one, ten))
    assert b == pytest.approx(a, rel=0.15)


def test_detectable_edges_scale_with_the_standard_error_and_the_sample():
    d = A.detectable(0.02)
    assert d["edge_for_80pct_power"] == pytest.approx((A.Z_ALPHA + A.Z_POWER) * 0.02, abs=1e-4)
    assert d["ci90_half_width"] == pytest.approx(A.Z_ALPHA * 0.02, abs=1e-4)
    half = A.detectable(0.02, scale=2.0)          # a quarter of the players: twice the standard error
    assert half["edge_for_80pct_power"] == pytest.approx(2 * d["edge_for_80pct_power"], abs=1e-3)
    best = d["best_of_k_null_edges"]
    assert 0 < best["10"] < best["100"] < best["1000"] < best["10000"]
    assert best["1000"] > d["ci90_half_width"]    # a thousand null trials beat a 90% interval's edge


def test_expected_maximum_of_null_trials():
    assert A._expected_max(1) == pytest.approx(0.0, abs=0.05)
    assert A._expected_max(100) == pytest.approx(2.51, abs=0.06)       # E[max of 100 standard normals]


def test_endpoint_inventory_is_complete_and_consistent():
    e = yaml.safe_load((ROOT / "cfb" / "research" / "endpoints.yml").read_text(encoding="utf-8"))
    paths = [x["path"] for x in e["pulled"]] + [x["path"] for x in e["not_pulled"]]
    assert sorted(p for p in set(paths) if paths.count(p) > 1) == ["/lines"]   # pulled, and listed again as never a feature
    for x in e["not_pulled"]:
        assert x["status"] in ("proposed", "later", "no"), x["path"]
        assert {"cost", "calls", "fields", "unlocks"} <= set(x), x["path"]
    assert e["monthly_quota"] == 5000


def test_report_formatters():
    assert R.f(0.14802, 3) == "0.148" and R.f(-0.0033, 3, True) == "-0.003" and R.f(None) == "n/a"
    assert R.pct(0.2538) == "25%" and R.pct(0.0044, 1) == "0.4%" and R.n(26646) == "26,646"
    t = R.table(["a", "b"], [[1, 2]])
    assert t.splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |"]


def test_the_reading_report_is_the_source_file_laid_out(tmp_path, monkeypatch):
    """CFBM-R: the committed report is what the script writes from literature.yml, every list item names sources that
    have a row, and nothing known only from an abstract or a press piece carries a grade of evidence."""
    from cfb.research import literature_report as LR
    d = LR.load()
    assert all(s["strength"] == "none" for s in d["sources"] if s["read"] in ("abstract", "secondary"))
    assert all(s.get("read_note") for s in d["sources"] if s["read"] == "part")          # in part says which part
    assert all(x["sources"] for sec in ("supported", "doubtful", "unanswerable") for x in d[sec])
    committed = LR.DOC.read_text(encoding="utf-8")
    monkeypatch.setattr(LR, "DOC", tmp_path / "literature.md")
    monkeypatch.setattr(LR, "ROOT", tmp_path)
    LR.main()
    assert (tmp_path / "literature.md").read_text(encoding="utf-8") == committed


def test_the_register_of_new_signals_keeps_its_rules():
    """CFBM-N: every entry has a name, a football reason, the models it is for, an exact definition, its own columns
    and the date it was written; what prompted it is a row of the reading; and an entry, once written, is not edited."""
    import subprocess

    import yaml

    from cfb.research import novel
    entries = novel.load()
    c = novel.counts(entries)
    assert c["entries"] == len(entries) >= 10 and c["examined"] <= c["entries"] and c["columns"] >= c["entries"]
    # What the register says was examined is what the committed examination holds, and its report is the result laid out.
    import json

    from cfb.research import novel_exam
    res = json.loads(novel_exam.OUT.read_text(encoding="utf-8"))
    assert {t["entry"] for t in res["tries"]} == {e["name"] for e in entries if e.get("examined")}
    assert res["tries_made"] == sum(1 for t in res["tries"] if "edge" in t) and not set(res["dev_seasons"]) & {2026, 2027}
    assert novel_exam.DOC.read_text(encoding="utf-8") == novel_exam.report(res)
    read = {s["key"] for s in yaml.safe_load((ROOT / "cfb" / "research" / "literature.yml").read_text(encoding="utf-8"))["sources"]}
    assert all(set(e["prompted_by"]) <= read for e in entries)

    text = novel.REGISTER.read_text(encoding="utf-8")
    assert novel.unchanged_since(text, text) == []
    first = entries[0]["name"]
    edited = text.replace(entries[0]["definition"].split()[0], "Changed", 1)
    assert novel.unchanged_since(text, edited) == [first]                              # an edit is seen
    # Recording that an entry was examined is the one change allowed to it.
    undone = text.replace("    examined: 2026-12-01\n", "", 1)
    assert novel.unchanged_since(undone, text) == [] and novel.unchanged_since(text, undone) == []
    assert novel.counts(novel.load(undone))["examined"] == c["examined"] - 1
    for bad in (text.replace(f"- name: {entries[1]['name']}", f"- name: {first}", 1),       # a name twice
                text.replace("    models: [fit, projection]", "    models: [fit, luck]", 1)):
        with pytest.raises(ValueError):
            novel.load(bad)

    # Against main, where git has it (a shallow CI checkout may not): nothing already registered there has changed.
    got = subprocess.run(["git", "show", "origin/main:cfb/research/novel_signals.yml"], cwd=ROOT, capture_output=True)
    if got.returncode == 0:
        assert novel.unchanged_since(got.stdout.decode("utf-8"), text) == []

