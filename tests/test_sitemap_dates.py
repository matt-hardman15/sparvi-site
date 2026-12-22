"""SITEMAP-DATES: a portal player page's sitemap date is the day his status last changed, not the day the board's files
were last committed (which is every day, for every page)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "build"))
import cfb_players as cp  # noqa: E402


def commit(repo: Path, day: str, players: list[dict], hour: int = 12) -> None:
    f = repo / "site" / "data" / "cfb" / "portal" / "players_2027.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"as_of": day, "players": players}), encoding="utf-8")
    when = f"{day}T{hour:02d}:00:00+00:00"
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "TZ": "UTC"}
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=env)
    subprocess.run(["git", "commit", "-q", "-m", day], cwd=repo, check=True, env=env)


def player(i: str, **status) -> dict:
    return {"id": i, "name": i, "from": "A", "st": "portal", "dest": None, "entered": "2026-12-01", "ann": None, **status}


def test_a_page_is_dated_by_the_day_its_status_last_changed(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    commit(tmp_path, "2026-12-01", [player("1"), player("2", st="announced", entered=None)])
    commit(tmp_path, "2026-12-02", [player("1", val=5), player("2", st="announced", entered=None)], hour=9)      # a number moved: not a change of status
    commit(tmp_path, "2026-12-02", [player("1", val=5), player("2", entered="2026-12-02")], hour=20)              # 2 entered the portal
    commit(tmp_path, "2026-12-03", [player("1", val=6), player("2", entered="2026-12-02"), player("3")])          # 3 is new
    commit(tmp_path, "2026-12-04", [player("1", dest="B"), player("2", entered="2026-12-02"), player("3")])       # 1 committed
    commit(tmp_path, "2026-12-05", [player("1", dest="B"), player("2", entered="2026-12-02"), player("3", val=1)])
    data = tmp_path / "site" / "data" / "cfb"
    got = cp.status_dates(data, [("players", 2027, i) for i in "123"] + [("players", 2027, "9")])
    assert got == {("players", 2027, "1"): "2026-12-04", ("players", 2027, "2"): "2026-12-02", ("players", 2027, "3"): "2026-12-03"}


def test_a_status_that_came_back_is_dated_from_its_return(tmp_path):
    """Going back stops at the first day that differs: an earlier day with the same status does not count."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    commit(tmp_path, "2026-12-01", [player("1")])
    commit(tmp_path, "2026-12-02", [player("1", dest="B")])
    commit(tmp_path, "2026-12-03", [player("1")])
    assert cp.status_dates(tmp_path / "site" / "data" / "cfb", [("players", 2027, "1")]) == {("players", 2027, "1"): "2026-12-03"}


def test_without_history_there_is_no_date(tmp_path):
    """Outside a checkout the builder keeps the date it had (the files' last commit)."""
    f = tmp_path / "portal" / "players_2027.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"players": [player("1")]}), encoding="utf-8")
    assert cp.status_dates(tmp_path, [("players", 2027, "1")]) == {}
