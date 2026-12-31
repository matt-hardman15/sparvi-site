"""HAB-8: the day's chart images for posting (site/build/post_kit.py), on a copy of the committed basketball data with a
title race and a close game added."""
import json
import shutil
import struct
import sys

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import post_kit as pk  # noqa: E402

DATA = ROOT / "site" / "data" / "cbb"


def data_with_everything(tmp_path):
    d = tmp_path / "cbb"
    shutil.copytree(DATA, d)
    ratings = json.loads((d / "ratings.json").read_text(encoding="utf-8"))
    acc = [t for t in ratings["teams"] if t["conf"] == "ACC"]
    chance = {str(t["id"]): 0.0 for t in acc}
    chance[str(acc[0]["id"])], chance[str(acc[1]["id"])], chance[str(acc[2]["id"])] = 0.41, 0.38, 0.21
    (d / "races.json").write_text(json.dumps({"season": ratings["season"], "on": ratings["through"], "sims": 5000,
                                              "model": {"state": "experimental"},
                                              "conferences": {"ACC": {"left": 140, "played": 10, "chance": chance}}}), encoding="utf-8")
    today = json.loads((d / "today.json").read_text(encoding="utf-8"))
    top = [t for t in ratings["teams"] if t["rank"] <= 100]
    # A day with no games (Dec 24 2026 was the first) has no game to copy the other fields from.
    base = today["games"][0] if today["games"] else {"tip": f"{today['day']}T19:00", "type": "non-conference", "total": 141.0}
    today["games"] = [{**base, "id": 1, "home_id": top[3]["id"], "away_id": top[8]["id"], "home": top[3]["team"],
                       "away": top[8]["team"], "home_slug": top[3].get("slug"), "away_slug": top[8].get("slug"),
                       "neutral": False, "margin": 1.6, "lo80": -12.0, "hi80": 15.2, "p_home": 0.55}]
    (d / "today.json").write_text(json.dumps(today), encoding="utf-8")
    return d


def size(png):
    return struct.unpack(">II", png.read_bytes()[16:24])


def test_each_candidate_writes_a_post_sized_for_x(tmp_path):
    made = pk.build(data_with_everything(tmp_path), tmp_path / "posts")
    assert {"bubble", "game", "race"} <= {d.name for d in made} <= {"bubble", "game", "race", "newyear", "schedule"}
    made = sorted(made, key=lambda d: d.name != "race")       # the race first: read below
    for d in made:
        post = (d / "post.txt").read_text(encoding="utf-8").strip()
        assert 0 < len(post) <= 280 and "http" not in post and "odds" not in post.lower()
        assert size(d / "image.png") == (1200, 675) and (d / "alt.txt").read_text(encoding="utf-8").strip()
        reply = (d / "reply.txt").read_text(encoding="utf-8")
        assert reply.startswith("x: https://sparvi.io/") and "utm_source=x" in reply
    race = (tmp_path / "posts" / made[0].parent.name / "race" / "post.txt").read_text(encoding="utf-8")
    assert "41%" in race and "38%" in race and "140 conference games left" in race


def test_no_close_game_no_post(tmp_path):
    d = data_with_everything(tmp_path)
    today = json.loads((d / "today.json").read_text(encoding="utf-8"))
    today["games"][0]["p_home"] = 0.8
    (d / "today.json").write_text(json.dumps(today), encoding="utf-8")
    assert pk.game(d) is None


def nonconf(d, frozen=False):
    ratings = json.loads((d / "ratings.json").read_text(encoding="utf-8"))
    acc = [t for t in ratings["teams"] if t["conf"] == "ACC"][:8]
    gaps = [6.0, 5.0, 4.0, 3.0, -3.0, -4.0, -5.0, -7.0]
    rows = [{"slug": t["slug"], "team": t["team"], "conf": "ACC", "w": 10 - i, "l": 2 + i, "net": 1.0, "of": 18,
             "rec_rank": 2 + i if g > 0 else 12 + i, "rate_rank": int(2 + i + g) if g > 0 else int(12 + i + g), "gap": g}
            for i, (t, g) in enumerate(zip(acc, gaps, strict=True))]
    (d / "nonconf.json").write_text(json.dumps({"gap": 3, "fit_label": "2021–22 to 2024–25",
                                                "now": {"through": ratings["through"], "frozen": frozen, "teams": rows}}), encoding="utf-8")
    return rows


def test_the_newyear_post_names_the_teams_furthest_apart_and_stops_when_the_table_is_kept(tmp_path, monkeypatch):
    d = data_with_everything(tmp_path)
    rows = nonconf(d)
    monkeypatch.setattr(pk, "_has_page", lambda rel: True)
    c = pk.newyear(d)
    a, z = rows[0], rows[-1]
    assert c["post"].startswith(f"A record says little before conference play. {a['team']} is 10–2 and 2nd of 18 in the ACC by record, 8th by rating.")
    assert f"{z['team']} is 19th of 18"[:len(z['team']) + 8] in c["post"] and len(c["post"]) <= 280 and c["path"] == "/cbb/nonconference-record/"
    assert all(r["team"] in c["alt"] for r in rows) and len(c["title"]) <= pk.TITLE_MAX
    made = pk.build(d, tmp_path / "posts")
    assert "newyear" in [m.name for m in made] and size(next(m for m in made if m.name == "newyear") / "image.png") == (1200, 675)
    nonconf(d, frozen=True)
    assert pk.newyear(d) is None
    nonconf(d)
    monkeypatch.setattr(pk, "_has_page", lambda rel: False)
    assert pk.newyear(d) is None                           # the page is not in the site yet: nothing to link


def test_the_schedule_post_reads_the_pages_own_rows(tmp_path):
    import pytest
    cs = pytest.importorskip("cbb_schedule")                 # CBB-SOS: its builder ships in its own pull request
    d = data_with_everything(tmp_path)
    c = pk.schedule(d)
    ranked = sorted((r for r in cs.load(d)["rows"] if r["rank"]), key=lambda r: r["rank"])
    assert ranked[0]["team"] in c["post"] and len(c["post"]) <= 280 and c["path"] == f"/{cs.PATH}/"
    assert all(r["team"] in c["alt"] for r in ranked[:5] + ranked[-5:]) and len(c["title"]) <= pk.TITLE_MAX
    assert pk._fits("x" * 300, "y" * 280, "z") == "y" * 280 and pk._fits("x" * 300, "w" * 290) == "w" * 290
