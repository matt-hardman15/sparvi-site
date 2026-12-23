"""What each FBS program has lost to the portal so far (PORTAL-WINDOW-ARTICLE): the file and the sentences follow the
programs file, by rule; the finding's comparison follows the data's direction; the article is filled or says it has nothing."""
from __future__ import annotations

import json
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_losses as L  # noqa: E402

DATA = ROOT / "site" / "data" / "cfb"


def write(tmp, programs, as_of="2026-12-18", window=2027):
    (tmp / "portal").mkdir(parents=True, exist_ok=True)
    (tmp / "portal" / "index.json").write_text(json.dumps({"windows": [{"window": window, "players": 3}]}), encoding="utf-8")
    (tmp / "portal" / f"programs_{window}.json").write_text(json.dumps({"programs": programs}), encoding="utf-8")
    (tmp / "portal" / f"board_{window}.json").write_text(json.dumps({"as_of": as_of, "players": []}), encoding="utf-8")
    (tmp / "teams.json").write_text(json.dumps([{"id": p["team"], "slug": p["team"].lower().replace(" ", "-")} for p in programs]),
                                    encoding="utf-8")


def prog(team, conf, qb=0.0, rb=0.0, wr=0.0, te=0.0):
    return {"team": team, "conf": conf, "open_portal": {"QB": qb, "RB": rb, "WR": wr, "TE": te}}


PROGRAMS = [prog("Alpha", "SEC", qb=0.9), prog("Beta", "Big Ten"), prog("Notre Dame", "FBS Independents", rb=0.2),
            prog("Gamma", "Sun Belt", qb=0.6, rb=0.4, wr=0.3, te=0.1), prog("Delta", "Mid-American", qb=0.55, rb=0.1, wr=0.2, te=0.05),
            prog("Epsilon", "Conference USA", wr=0.1)]


def test_the_file_and_sentences_follow_the_programs(tmp_path):
    write(tmp_path, PROGRAMS)
    d = L.document(tmp_path)
    by = {r["team"]: r for r in d["programs"]}
    assert by["Notre Dame"]["level"] == "Power" and by["Alpha"]["level"] == "Power" and by["Gamma"]["level"] == "G5"
    assert d["levels"]["Power"] == {"n": 3, "any": 2, "qb_lost": 1, "mean": {"QB": 0.3, "RB": 0.067, "WR": 0.0, "TE": 0.0}}
    assert d["levels"]["G5"]["qb_lost"] == 2 and d["levels"]["G5"]["any"] == 3
    f = L.finding(d)
    assert "As of December 18, 2026, 5 of 6 FBS programs have lost part of last season" in f and "3 have lost quarterbacks" in f
    assert "On average, Group of Five programs have lost more at every position: 2 of 3 have lost their quarterback, against 1 of 3" in f
    lv = L.levels_html(d)
    assert lv.startswith('<p><a href="/cfb/portal/gamma/">Gamma</a> has lost the most') and "60% of its dropbacks" in lv
    assert "Power-conference programs</strong> (3)" in lv and "30% of last season's dropbacks" in lv


def test_positions_rooms_and_conferences_follow_the_programs(tmp_path):
    """REV-22: the three written sections. Quarterback is called the largest kind of loss only when the file says so."""
    league = PROGRAMS + [prog(f"Sun {i}", "Sun Belt", qb=0.8 if i < 2 else 0.0, rb=0.5 if i == 0 else 0.0) for i in range(3)] \
        + [prog(f"Sec {i}", "SEC", wr=0.1) for i in range(3)]
    write(tmp_path, league)
    d = L.document(tmp_path)
    assert d["positions"]["QB"] == {"any": 5, "half": 5, "median": 0.8} and d["positions"]["TE"]["half"] == 0
    assert [c["conf"] for c in d["conferences"]] == ["Sun Belt", "SEC"], "only conferences with four or more programs, most lost first"
    assert d["conferences"][0]["n"] == 4 and d["conferences"][0]["qb_lost"] == 3 and d["conferences"][0]["mean"]["QB"] == 0.55
    pos = L.positions_html(d)
    assert pos.startswith("<p>A loss at quarterback is the largest kind. 5 programs have lost at least half of last season&#x27;s dropbacks, "
                          "against 1 that have lost half of their carries, 0 half of their wide receiver targets and 0 half of their tight end targets.")
    assert "<strong>Quarterbacks:</strong> 5 programs have lost some of their dropbacks; half of those have lost 80% or more." in pos
    conf = L.confs_html(d)
    assert "Sun Belt programs have lost the most on average across the four positions, and SEC programs the least: 3 of 4 Sun Belt programs have lost their quarterback, against 1 of 4 SEC programs." in conf
    assert conf.count("<tr><td class=l>") == 2 and "<td class=l>Sun Belt</td><td>4</td><td>55%</td>" in conf and "Mid-American" not in conf
    rooms = L.rooms_html(d)
    assert rooms.startswith("<p>1 program has lost at least half of last season's work at two or more of the four positions: "
                            '<a href="/cfb/portal/sun-0/">Sun 0</a> (80% of its dropbacks, 50% of its carries).</p>')
    assert "<p>2 of 12 programs have lost nothing at these four positions so far.</p>" in rooms
    # the direction is the file's: more programs lost half at running back, so quarterback is not called the largest
    write(tmp_path, [prog("A", "SEC", rb=0.6), prog("B", "SEC", rb=0.7, qb=0.9), prog("C", "Sun Belt")])
    d = L.document(tmp_path)
    assert "largest kind" not in L.positions_html(d) and L.positions_html(d).startswith("<p>1 program has lost at least half")
    assert d["conferences"] == [] and L.confs_html(d) == ""
    assert L.rooms_html(d).startswith('<p>1 program has lost') and "1 of 3 programs have lost nothing" in L.rooms_html(d)
    write(tmp_path, [prog("A", "SEC", rb=0.6)])
    assert L.rooms_html(L.document(tmp_path)).startswith("<p>No program has lost at least half")


def test_the_comparison_follows_the_data(tmp_path):
    flipped = [prog("Alpha", "SEC", qb=0.9, rb=0.5, wr=0.5, te=0.5), prog("Gamma", "Sun Belt", qb=0.1, rb=0.1, wr=0.1, te=0.1)]
    write(tmp_path, flipped)
    assert "On average, Power-conference programs have lost more at every position" in L.finding(L.document(tmp_path))
    mixed = [prog("Alpha", "SEC", qb=0.9), prog("Gamma", "Sun Belt", wr=0.3)]
    write(tmp_path, mixed)
    f = L.finding(L.document(tmp_path))
    assert "more at every position" not in f and "0 of 1 Group of Five programs have lost their quarterback, against 1 of 1" in f


def test_the_article_is_filled_or_says_it_has_nothing(tmp_path):
    page = "<main>" + "<h2>x</h2>".join(L.SLOTS.values()) + "</main>"
    write(tmp_path, PROGRAMS)
    out = L.fill(page, L.document(tmp_path))
    assert '<div id="pl-finding"><p>As of' in out and '<div id="pl-levels"><p><a href' in out
    assert '<div id="pl-positions"><p>' in out and '<div id="pl-rooms"><p>' in out and '<div id="pl-confs">' in out
    assert not any(s in L.fill(page, None) for s in L.SLOTS.values()), "with no window, no slot is left empty on the page"
    assert L.document(tmp_path / "none") is None
    assert "No program has a player" in L.fill(page, None) and L.SLOTS["levels"] not in L.fill(page, None)
    with pytest.raises(SystemExit):
        L.fill("<main></main>", L.document(tmp_path))


@pytest.mark.skipif(not (DATA / "portal" / "index.json").exists(), reason="no published portal files")
def test_the_published_files_make_the_article():
    d = L.document(DATA)
    assert d and len(d["programs"]) >= 120 and set(d["levels"]) == {"Power", "G5"}
    assert all(0 <= r[k] <= 1.0001 for r in d["programs"] for k in L.POS)
    assert L.finding(d).startswith("<p>As of ")
    assert len(d["conferences"]) >= 8 and all(c["n"] >= L.MIN_CONF for c in d["conferences"])
    assert sum(c["n"] for c in d["conferences"]) <= len(d["programs"]) and all(0 <= p["half"] <= p["any"] for p in d["positions"].values())
    assert "<table" in L.confs_html(d) and L.rooms_html(d).startswith("<p>") and L.positions_html(d).startswith("<p>")
