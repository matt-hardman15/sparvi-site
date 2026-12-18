"""HAB-4: the writers' page files are Sparvi's own ratings, one row a team, the same bytes on every run."""
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))
import writers  # noqa: E402

DATA = ROOT / "site" / "data"


def _read(out: Path, sport: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO((out / writers.DIR / writers.FILES[sport]).read_text(encoding="utf-8"))))


def test_one_row_a_team_and_the_same_bytes_twice(tmp_path):
    made = writers.write(DATA, tmp_path / "a")
    writers.write(DATA, tmp_path / "b")
    for sport, name in writers.FILES.items():
        assert sport in made
        assert (tmp_path / "a" / writers.DIR / name).read_bytes() == (tmp_path / "b" / writers.DIR / name).read_bytes()
    cbb = json.loads((DATA / "cbb" / "ratings.json").read_text(encoding="utf-8"))
    rows = _read(tmp_path / "a", "cbb")
    assert len(rows) == len(cbb["teams"]) and {r["through"] for r in rows} == {cbb["through"]}
    assert [int(r["rank"]) for r in rows] == sorted(int(r["rank"]) for r in rows)
    nfl = _read(tmp_path / "a", "nfl")
    assert len(nfl) == 32 and [float(r["net_adj_epa_per_play"]) for r in nfl] == sorted((float(r["net_adj_epa_per_play"]) for r in nfl), reverse=True)
    for r in nfl:
        assert abs(float(r["offense_adj_epa_per_play"]) - float(r["defense_adj_epa_per_play_allowed"]) - float(r["net_adj_epa_per_play"])) < 1e-3
    cfb = _read(tmp_path / "a", "cfb")
    assert len(cfb) >= 130 and cfb[0]["rank"] == "1"


def test_only_ratings_never_raw_data(tmp_path):
    """Sources' terms: the files carry derived ratings and counts of games, no play, score or box-score column."""
    writers.write(DATA, tmp_path)
    banned = ("score", "points", "yards", "play_id", "opponent", "pf", "pa")
    for sport in writers.FILES:
        head = _read(tmp_path, sport)[0].keys()
        assert not [h for h in head if any(b == h or h.startswith(b + "_") for b in banned)], head


def test_a_sport_without_data_writes_nothing(tmp_path):
    assert writers.write(tmp_path / "empty", tmp_path / "out") == {}
    assert not (tmp_path / "out" / writers.DIR).exists()
