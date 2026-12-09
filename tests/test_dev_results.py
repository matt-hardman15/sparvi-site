"""DEV-CI: a development run's result files survive the trip through a job log, and nothing else can ride along."""
import io
import json
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import dev_results  # noqa: E402


def test_result_files_round_trip_through_a_log(tmp_path, monkeypatch):
    monkeypatch.setattr(dev_results, "ROOT", tmp_path)
    out = tmp_path / "baseball" / "pitch_quality" / "output"
    out.mkdir(parents=True)
    import random
    rnd = random.Random(0)
    big = {"setups": {f"s{i}": {"points": rnd.random(), "note": "é"} for i in range(2000)}}    # several log lines long
    (out / "development_location_stability.json").write_text(json.dumps(big, indent=1), encoding="utf-8")
    (out / "development.json").write_text("{}\n", encoding="utf-8")
    buf = io.StringIO()
    assert dev_results.emit([str(out / "development_location_stability.json"), str(out / "development.json")], buf) == 0
    lines = buf.getvalue().splitlines()
    assert len(lines) > 3 and all(len(x) < 3200 for x in lines)
    # A job log puts a job name and a timestamp before each line and other output around them.
    log = "\n".join(["develop\tRun\t2026-11-23T00:00:00.0000000Z starting"] +
                    [f"develop\tResults\t2026-11-23T00:00:0{i % 10}.0000000Z {x}" for i, x in enumerate(lines)] + ["done"])
    got = dev_results.parse(log)
    assert set(got) == {"baseball/pitch_quality/output/development_location_stability.json", "baseball/pitch_quality/output/development.json"}
    assert json.loads(got["baseball/pitch_quality/output/development_location_stability.json"]) == big
    with pytest.raises(ValueError, match="pieces"):
        dev_results.parse("\n".join(log.splitlines()[:3]))


def test_only_development_result_files_are_carried(tmp_path, monkeypatch):
    monkeypatch.setattr(dev_results, "ROOT", tmp_path)
    for rel in ("data/raw/statcast_mlb_2025.parquet", "baseball/pitch_quality/output/dev_cache/x.json", "baseball/pitch_quality/train.py",
                "data/raw/cfb/research/features/features_2026.parquet", "data/raw/cfb/research/blocks/prof_2025_abc.parquet",
                "cfb/research/store.py", "review/cfb-models/sub/x.md", "cfb/research/output/sub/x.json"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x", encoding="utf-8")
        assert dev_results.emit([str(f)], io.StringIO()) == 1
    with pytest.raises(ValueError, match="not a development result"):
        dev_results.parse("DEV-RESULT sparvi/config.py 1/1 eJwDAAAAAAE=")


def test_the_cfb_research_aggregates_are_carried(tmp_path, monkeypatch):
    """dev-cfb: the feature catalog and the report written from it, the two files a pull request commits."""
    monkeypatch.setattr(dev_results, "ROOT", tmp_path)
    files = {"cfb/research/output/features.json": json.dumps({"names": [f"own_x_{i}" for i in range(3000)]}), "review/cfb-models/features.md": "# Report\n"}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8", newline="\n")
    buf = io.StringIO()
    assert dev_results.emit([str(tmp_path / rel) for rel in files], buf) == 0
    got = dev_results.parse(buf.getvalue())
    assert {k: v.decode("utf-8") for k, v in got.items()} == files



def test_an_nfl_development_result_is_carried_and_its_workflow_lets_nothing_else_out(tmp_path, monkeypatch):
    """dev-nfl (A5-port): the aggregate development file only; run by hand, read-only, no artifact."""
    monkeypatch.setattr(dev_results, "ROOT", tmp_path)
    f = tmp_path / "nfl/team_efficiency/output/development.json"
    f.parent.mkdir(parents=True)
    f.write_text('{"games": 1}', encoding="utf-8")
    buf = io.StringIO()
    assert dev_results.emit([str(f)], buf) == 0
    assert dev_results.parse(buf.getvalue()) == {"nfl/team_efficiency/output/development.json": b'{"games": 1}'}
    for rel in ("nfl/team_efficiency/output/adjusted_team_week.csv", "nfl/fourth/output/decisions_2025.parquet", "data/raw/nfl/pbp_2025.parquet"):
        g = tmp_path / rel
        g.parent.mkdir(parents=True, exist_ok=True)
        g.write_text("x", encoding="utf-8")
        assert dev_results.emit([str(g)], io.StringIO()) == 1
    text = (ROOT / ".github/workflows/dev-nfl.yml").read_text(encoding="utf-8")
    assert "upload-artifact" not in text and "contents: read" in text and "schedule:" not in text and "git push" not in text
    # The plays table is built without the season the registered test will score.
    assert 'TEST_SEASON: "2026"' in text and "nfl_season: $((TEST_SEASON - 1))" in text
