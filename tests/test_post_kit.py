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
    today["games"] = [{**today["games"][0], "id": 1, "home_id": top[3]["id"], "away_id": top[8]["id"], "home": top[3]["team"],
                       "away": top[8]["team"], "neutral": False, "margin": 1.6, "lo80": -12.0, "hi80": 15.2, "p_home": 0.55}]
    (d / "today.json").write_text(json.dumps(today), encoding="utf-8")
    return d


def size(png):
    return struct.unpack(">II", png.read_bytes()[16:24])


def test_each_candidate_writes_a_post_sized_for_x_and_bluesky(tmp_path):
    made = pk.build(data_with_everything(tmp_path), tmp_path / "posts")
    assert sorted(d.name for d in made) == ["bubble", "game", "race"]
    for d in made:
        post = (d / "post.txt").read_text(encoding="utf-8").strip()
        assert 0 < len(post) <= 280 and "http" not in post and "odds" not in post.lower()
        assert size(d / "image.png") == (1200, 675) and (d / "alt.txt").read_text(encoding="utf-8").strip()
        reply = (d / "reply.txt").read_text(encoding="utf-8")
        assert "utm_source=x" in reply and "utm_source=bluesky" in reply
    race = (tmp_path / "posts" / made[0].parent.name / "race" / "post.txt").read_text(encoding="utf-8")
    assert "41%" in race and "38%" in race and "140 conference games left" in race


def test_no_close_game_no_post(tmp_path):
    d = data_with_everything(tmp_path)
    today = json.loads((d / "today.json").read_text(encoding="utf-8"))
    today["games"][0]["p_home"] = 0.8
    (d / "today.json").write_text(json.dumps(today), encoding="utf-8")
    assert pk.game(d) is None
