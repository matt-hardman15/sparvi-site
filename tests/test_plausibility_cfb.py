"""The college football plausibility suite (plausibility/cfb.py): it passes on the committed site data, and each test
fails when the thing it guards is broken in a doctored copy."""
import json

import pytest

import plausibility.cfb as pc
from plausibility.common import Suite
from sparvi.config import ROOT, cfb

SEASON = cfb().season
FILES = ["site/data/cfb", "site/data/status", "site/_generated/cfb.yml", "cfb/adjusted_ratings/output/metrics.json"]


def results(root=ROOT) -> dict[str, dict]:
    s = Suite("cfb", root)
    pc.run(s)
    return {r["name"]: r for r in s.results}


@pytest.fixture()
def root(tmp_path):
    """A copy-on-write view of the files the suite reads: links to the real ones until a test rewrites one."""
    for rel in FILES:
        src, dst = ROOT / rel, tmp_path / rel
        if src.is_dir():
            for f in src.rglob("*"):
                if f.is_file():
                    (tmp_path / f.relative_to(ROOT)).parent.mkdir(parents=True, exist_ok=True)
                    (tmp_path / f.relative_to(ROOT)).symlink_to(f)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)
    return tmp_path


def edit(root, rel, fn):
    p = root / rel
    d = json.loads(p.read_text(encoding="utf-8"))
    fn(d)
    p.unlink()
    p.write_text(json.dumps(d), encoding="utf-8")


def failed(root) -> set[str]:
    return {n for n, r in results(root).items() if r["ok"] is False}


def test_committed_data_passes():
    res = results()
    bad = {n: r["detail"] for n, r in res.items() if r["ok"] is False}
    assert not bad, bad
    assert len(res) >= 18 and {r["tool"] for r in res.values()} == {pc.RATINGS, pc.GAMES, pc.PBP, pc.PORTAL, pc.MU, pc.DRAFT, pc.PRICE, pc.ROSTER, pc.PLAYOFF, pc.BOWL, "Transfer class article"}


def test_view_matches_the_real_files(root):
    assert not failed(root)


WEEK = f"site/data/cfb/team_week_{SEASON}.json"


def test_rank_out_of_order_fails(root):
    def f(d):
        a, b = d["teams"][0]["series"]["no_gt"]["rank"], d["teams"][1]["series"]["no_gt"]["rank"]
        a[-1], b[-1] = b[-1], a[-1]
    edit(root, WEEK, f)
    assert "power ranks follow the power rating (ranked on the unrounded value; ties share a rank)" in failed(root)


def test_skipped_rank_fails(root):
    def f(d):
        for t in d["teams"]:
            r = t["series"]["no_gt"]["rank"]
            if r[-1] is not None and r[-1] >= 10:
                r[-1] += 1
    edit(root, WEEK, f)
    assert "power ranks follow the power rating (ranked on the unrounded value; ties share a rank)" in failed(root)


def test_uncentered_power_fails(root):
    def f(d):
        for t in d["teams"]:
            p = t["series"]["no_gt"]["power"]
            p[-1] = None if p[-1] is None else p[-1] + 3
    edit(root, WEEK, f)
    assert "power rating is centered on the average FBS team every week" in failed(root)


def test_parts_that_do_not_sum_fail(root):
    def f(d):
        d["fields"] += ["pw_epa", "pw_elo"]
        for t in d["teams"]:
            s = t["series"]["no_gt"]
            s["pw_epa"] = [None if v is None else round(v / 2, 1) for v in s["power"]]
            s["pw_elo"] = [None if v is None else round(v / 2, 1) + 1 for v in s["power"]]
    edit(root, WEEK, f)
    assert "power rating equals its EPA part plus its Elo part" in failed(root)


def test_wrong_or_missing_weights_fail(root):
    edit(root, "site/data/cfb/meta.json", lambda d: d["power_model"].update(points_per_elo=0.05))
    assert "published blend weights are the fitted ones" in failed(root)
    edit(root, "site/data/cfb/meta.json", lambda d: d.pop("power_model"))
    assert "blend weights are published and positive" in failed(root)


def test_an_epa_part_that_is_not_the_efficiency_rating_fails(root):
    """Since the Nov 20 2026 refresh the files carry the two parts themselves (before it the check derived them from
    the published weights, so wrong weights tripped it). A part that still sums to the rating but runs against the
    efficiency rating must fail."""
    def f(d):
        for t in d["teams"]:
            for s in t["series"].values():
                if "pw_epa" in s:
                    epa = [None if v is None else -v for v in s["pw_epa"]]
                    s["pw_elo"] = [None if p is None or e is None else round(p - e, 1) for p, e in zip(s["power"], epa, strict=True)]
                    s["pw_epa"] = epa
    edit(root, WEEK, f)
    bad = failed(root)
    assert "the EPA part of the power rating is the efficiency rating" in bad
    assert "power rating equals its EPA part plus its Elo part" not in bad


def test_trivial_and_oversized_adjustment_fail(root):
    name = "opponent adjustment of offense EPA/play has a non-trivial, bounded size"

    def flat(d):                 # adjusted = raw: no adjustment at all
        for t in d["teams"]:
            s = t["series"]["no_gt"]
            s["off_epa_adj"] = list(s["off_epa"])
    edit(root, WEEK, flat)
    assert name in failed(root)

    def wild(d):                 # an adjustment larger than the thing it adjusts
        for i, t in enumerate(d["teams"]):
            s = t["series"]["no_gt"]
            s["off_epa_adj"] = [None if v is None else v + (0.5 if i % 2 else -0.5) for v in s["off_epa"]]
    edit(root, WEEK, wild)
    assert name in failed(root)


def test_game_in_one_log_only_fails(root):
    def f(d):
        team = next(t for t, rows in d["teams"].items() if rows and rows[0]["opp"] in d["teams"])
        d["teams"][team][0]["opp"] = next(t for t in d["teams"] if t not in (team, d["teams"][team][0]["opp"]))
    edit(root, f"site/data/cfb/team_games_{SEASON}.json", f)
    assert "every FBS-vs-FBS game is in both teams' logs with the same score" in failed(root)


def test_undecided_and_unrepaired_games_fail(root):
    rel = "site/data/status/cfb_pbp_integrity.json"
    edit(root, rel, lambda d: d["games"].pop())
    assert "every score-gap game has a documented decision" in failed(root)
    edit(root, rel, lambda d: d.update(built=True))           # after a build, nothing may still be pending
    assert "every score-gap game has a documented decision" in failed(root)

    def keep_swapped(d):
        for g in d["games"]:
            if g["class"] == "swapped":
                g["decision"] = "keep"
    edit(root, rel, keep_swapped)
    assert "no game with home and away exchanged is used as it came" in failed(root)


def test_portal_window_problems_fail(root):
    # An empty window that does not say when it opens. The newest window is emptied here, so the test does not depend
    # on whether the committed board has entrants yet (it had none until Nov 30 2026, and the test then had nothing to doctor).
    newest = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"][0]["window"]
    edit(root, f"site/data/cfb/portal/board_{newest}.json", lambda d: d.update(players=[], entrants=0))
    edit(root, "site/data/cfb/portal/index.json", lambda d: (d["windows"][0].update(players=0, announced=0), d["windows"][0].pop("opens", None)))
    assert "a window with no entrants is labeled with when it opens" in failed(root)
    edit(root, "site/data/cfb/portal/index.json", lambda d: d["windows"][-1].update(players=d["windows"][-1]["players"] + 1))
    assert "entrant counts match the boards, and shares and percentiles are in range" in failed(root)


def test_player_record_problems_fail(root):
    """CFB-PLAYER-PAGES: the records behind the player pages."""
    wins = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"]
    win = next(w["window"] for w in wins if (root / f"site/data/cfb/portal/players_{w['window']}.json").exists())
    rel = f"site/data/cfb/portal/players_{win}.json"
    assert not {n for n in failed(root) if "player" in n and "record" in n}
    # A player whose page has moved since an older window's records were written (the source changed his name): that
    # window still passes, on a path that is his and redirects; the newest window must carry his current path.
    have = sorted(w["window"] for w in wins if (root / f"site/data/cfb/portal/players_{w['window']}.json").exists())
    reg = "site/data/cfb/player_urls.json"
    first = {t: json.loads((root / f"site/data/cfb/portal/players_{t}.json").read_text(encoding="utf-8"))["players"][0]["id"] for t in have}
    if len(have) > 1:
        edit(root, reg, lambda d: d[first[have[0]]].append("a-new-name-1"))
        assert "player records match the board and the page registry" not in failed(root)
    edit(root, reg, lambda d: d[first[have[-1]]].append("a-new-name-2"))
    assert "player records match the board and the page registry" in failed(root)
    edit(root, reg, lambda d: d[first[have[-1]]].pop())
    edit(root, rel, lambda d: d["players"][0].update(url="somebody-else-1"))
    assert "player records match the board and the page registry" in failed(root)
    edit(root, rel, lambda d: d["players"].pop())
    assert "player records match the board and the page registry" in failed(root)

    def own(d):
        p = next(x for x in d["players"] if x["best"])
        p["best"][0][0] = p["from"]
    edit(root, rel, own)
    assert "no player has the program he is leaving among his landing spots" in failed(root)

    def line(d):
        p = next(x for x in d["players"] if any(s.get("pass") for s in x["seasons"]))
        next(s for s in p["seasons"] if s.get("pass"))["pass"].update(cmp=900, att=400)
    edit(root, rel, line)
    assert "player season lines are in order and within what a season can hold" in failed(root)


def test_similar_player_level_problems_fail(root):
    """BOARD-READ: a similar player's level is one of the three, and a board that states levels states every one."""
    name = "every similar player's level is Power, G5 or FCS, none is left out, and none is below the entrant's own level"
    wins = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"]
    win = next(w["window"] for w in wins if w["players"])
    rel = f"site/data/cfb/portal/board_{win}.json"
    assert name not in failed(root)

    def both(d):
        a, b = [s for p in d["players"] for s in p["sim"] if s.get("team")][:2]
        a["lvl"], b["lvl"] = "Power", "NFL"
    edit(root, rel, both)
    assert name in failed(root)

    def one(d):
        a, b = [s for p in d["players"] for s in p["sim"] if s.get("team")][:2]
        a["lvl"] = "Power"
        b.pop("lvl", None)
    edit(root, rel, one)
    assert name in failed(root)

    def below(d):                                   # the 2026 board is under the rule: a Power entrant with an FCS season
        p = next(x for x in d["players"] if x["lvl"] == "Power" and x["sim"])
        p["sim"][0]["lvl"] = "FCS"
    edit(root, "site/data/cfb/portal/board_2026.json", below)
    assert name in failed(root)


def test_seasons_left_problems_fail(root):
    """BOARD-EXPORT: the estimate follows from seasons in college, and a window before the rule has none."""
    name = "seasons left is the eligibility clock minus seasons in college, only in windows under the rule"
    wins = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"]
    assert name not in failed(root)
    new = next(w["window"] for w in wins if w["window"] >= 2027 and w["players"])

    def more(d):
        d["players"][0]["left"] += 1
    edit(root, f"site/data/cfb/portal/board_{new}.json", more)
    assert name in failed(root)
    edit(root, f"site/data/cfb/portal/board_{new}.json", lambda d: d["players"][0].update(left=d["players"][0]["left"] - 1))
    assert name not in failed(root)
    edit(root, f"site/data/cfb/portal/board_{new}.json", lambda d: d["players"][-1].pop("left"))
    assert name in failed(root)
    edit(root, f"site/data/cfb/portal/board_{new}.json", lambda d: d["players"][-1].update(left=max(0, 5 - d["players"][-1]["exp"])))
    edit(root, "site/data/cfb/portal/board_2026.json", lambda d: d["players"][0].update(left=2))   # before the rule
    assert name in failed(root)
    edit(root, "site/data/cfb/portal/board_2026.json", lambda d: d["players"][0].pop("left"))
    assert name not in failed(root)
    # BOARD-ELIG: a count marked as confirmed by hand must be the hand-kept table's; nothing else may leave the estimate.
    edit(root, f"site/data/cfb/portal/board_{new}.json", lambda d: d["players"][0].update(left=0, left_by="hand", id="no-such-player"))
    assert name in failed(root)


def test_value_index_problems_fail(root):
    """BOARD-VALUE: an index needs a stated scale, a player over the backup minimum, a range that holds it, and a total
    over seasons left that adds up. The committed board may not carry the index yet, so one is written into the copy."""
    name = "the value index is on a stated scale, inside its range, and its total over seasons left adds up"
    rel = "site/data/cfb/portal/board_2027.json"
    assert name not in failed(root)

    def good(d):
        d["value"] = {"ref": {"QB": 2700, "RB": 900, "WR": 650, "TE": 400}, "seasons": [2024, 2025], "starters": {}, "model": "A", "version": "1.0.0", "discount": 0.5}
        for p in d["players"]:
            for k in ("val", "val_lo", "val_hi", "val_all"):
                p.pop(k, None)
        p = next(x for x in d["players"] if x["floor"] and x["left"] == 2)
        p.update(val=80, val_lo=40, val_hi=130, val_all=120)
    edit(root, rel, good)
    assert name not in failed(root)
    pick = lambda d: next(x for x in d["players"] if "val" in x)  # noqa: E731
    for doctor in (lambda d: pick(d).update(val_hi=70), lambda d: pick(d).update(val_all=200), lambda d: pick(d).update(floor=False),
                   lambda d: pick(d).update(val=900, val_hi=950, val_all=1350), lambda d: d.pop("value"), lambda d: d["value"]["ref"].update(RB=0)):
        edit(root, rel, good)
        edit(root, rel, doctor)
        assert name in failed(root)


def test_announced_player_problems_fail(root):
    name = "announced players have a date, no filing and no destination, and the counts agree"
    assert name not in failed(root)
    win = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"][-1]["window"]
    rel = f"site/data/cfb/portal/board_{win}.json"

    def announce(d, **kw):                      # one player of a finished window marked as only announced
        d["players"][0].update({"st": "announced", "ann": d["as_of"], "entered": None, "dest": None} | kw)
    edit(root, rel, announce)
    assert name in failed(root), "the index and the board's count don't know about him"
    edit(root, rel, lambda d: d.update(announced=1))
    edit(root, "site/data/cfb/portal/index.json", lambda d: d["windows"][-1].update(announced=1))
    assert name in failed(root), "a finished window still has an announced player"


def test_stray_team_in_the_plays_fails(root, tmp_path, monkeypatch):
    """Build only: a play crediting a team that isn't in its game."""
    import duckdb
    import pandas as pd
    raw = root / "data" / "raw" / "cfb"
    raw.mkdir(parents=True)
    pd.DataFrame({"id": [1], "homeTeam": ["Alpha"], "awayTeam": ["Bravo"]}).to_parquet(raw / "games_2026.parquet")
    db = tmp_path / "f.duckdb"
    con = duckdb.connect(str(db))
    con.sql("create table stg_cfb_plays as select * from (values (1, 'a', 'Alpha', 'Bravo'), (1, 'b', 'Bravo', 'Alpha')) t(game_id, play_id, offense, defense)")
    con.close()
    monkeypatch.setenv("FOOTBALL_DB_PATH", str(db))
    name = "no team's offense or defense is credited in a game it didn't play"
    assert results(root)[name]["ok"] is True
    con = duckdb.connect(str(db))
    con.sql("insert into stg_cfb_plays values (1, 'c', 'Zulu', 'Alpha')")
    con.close()
    assert name in failed(root)


def test_served_fit_list_problems_fail(root):
    """CFBM-PUBLISH: a board ranked by projected share carries a share inside its range for every listed player, in
    order, and says how the range has held; a board that does not say so carries none."""
    name = "a fit list ranked by projected share gives each player a share inside its range, in order, and says how the range has held"
    wins = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"]
    win = next(w["window"] for w in wins if w["players"])
    board, progs = f"site/data/cfb/portal/board_{win}.json", f"site/data/cfb/portal/programs_{win}.json"
    assert name not in failed(root)                          # the published board, as it is

    # Start from a board made by the earlier model, whatever is published: since Dec 5 2026 the newest window's board
    # is a served one, with a description and shares of its own.
    def bare(d):
        d.get("numbers", {}).pop("served_from", None)
        for g in d["programs"]:
            for k in ("fit", "fit_floor"):
                for lst in g.get(k, {}).values():
                    for x in lst:
                        del x[3:]
    edit(root, board, lambda d: d.pop("fit", None))
    edit(root, progs, bare)
    assert name not in failed(root)

    def shares(d, order=True, inside=True):                 # every list given shares that fall down the list
        for g in d["programs"]:
            for k in ("fit", "fit_floor"):
                for lst in g.get(k, {}).values():
                    for i, x in enumerate(lst):
                        sh = round(0.5 - 0.01 * (i if order else -i), 3)
                        x[3:] = [sh, round(sh - 0.1, 3), round(sh + (0.1 if inside else -0.05), 3)]
    described = {"kind": "share", "unscored": 0, "range_level": 0.8, "range_rows": 3000, "range_seasons": [2023, 2024, 2025], "range_held": 0.79}
    edit(root, progs, shares)
    assert name in failed(root)                              # shares on a board that does not describe them
    edit(root, board, lambda d: d.update(fit=dict(described)))
    assert name not in failed(root)                          # described and coherent
    edit(root, progs, lambda d: shares(d, order=False))
    assert name in failed(root)                              # not in order
    edit(root, progs, lambda d: shares(d, inside=False))
    assert name in failed(root)                              # the range does not hold the share
    edit(root, progs, shares)
    edit(root, board, lambda d: d["fit"].update(range_held=0.4))
    assert name in failed(root)                              # a range that held far less often than its level
    edit(root, board, lambda d: d.pop("fit"))
    edit(root, progs, lambda d: ([x.__delitem__(slice(3, None)) for g in d["programs"] for k in ("fit", "fit_floor") for lst in g.get(k, {}).values() for x in lst],
                                 d["numbers"].update(served_from=win)))
    assert name in failed(root)                              # a window from the first served one on, without a share


def test_rebuilt_yards_that_disagree_with_the_fit_list_fail(root):
    """CFBM-PUBLISH (2): a board made by projection 2.0.0 or later says its yards are rebuilt from the fit model's
    share and how the range has held, and a player on both of a program's lists has one share and one projection."""
    name = "yards rebuilt from the fit model's share carry that share, and the board says how their range has held"
    wins = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"]
    win = next(w["window"] for w in wins if w["players"])
    board, progs = f"site/data/cfb/portal/board_{win}.json", f"site/data/cfb/portal/programs_{win}.json"
    assert name not in failed(root)                          # the published boards, as they are
    described = {"kind": "rebuilt", "unprojected": 0, "range_level": 0.8, "range_rows": 900, "range_seasons": [2023, 2024, 2025], "range_held": 0.78}
    fit = {"kind": "share", "unscored": 0, "range_level": 0.8, "range_rows": 3000, "range_seasons": [2023, 2024, 2025], "range_held": 0.79}

    def agree(d, share=0.0, yards=0):                        # every list coherent: the fit list takes the projection list's numbers
        for g in d["programs"]:
            for pos, lst in g.get("proj", {}).items():
                by = {x[0]: x for x in lst}
                for k in ("fit", "fit_floor"):
                    for y in g.get(k, {}).get(pos, []):
                        x = by.get(y[0])
                        y[2:] = [None if x is None else x[1], 0.2 if x is None else x[4], 0.1, 0.3]
                        if x is not None and (share or yards):
                            y[3], y[2] = round(x[4] + share, 3), x[1] + yards
                            share = yards = 0
    edit(root, board, lambda d: (d.pop("proj", None), d.update(proj_model="CFB player projection v2.0.0", fit=dict(fit))))
    assert name in failed(root)                              # made by 2.0.0, and silent about its yards
    edit(root, board, lambda d: d.update(proj=dict(described)))
    edit(root, progs, agree)
    assert name not in failed(root)                          # described, and the two lists agree
    edit(root, progs, lambda d: agree(d, share=0.05))
    assert name in failed(root)                              # one player's share differs between the lists
    edit(root, progs, lambda d: agree(d, yards=40))
    assert name in failed(root)                              # one player's yards differ
    edit(root, progs, agree)
    edit(root, board, lambda d: d["proj"].update(range_held=0.4))
    assert name in failed(root)                              # a range that held far less often than its level
    edit(root, board, lambda d: (d["proj"].update(range_held=0.78), d.pop("fit")))
    assert name in failed(root)                              # rebuilt yards on a board whose fit list is not a share


def test_projection_outside_its_range_fails(root):
    """PROJ-RANGE: on a board made by projection 1.2.4 or later, a listed projection is inside its range."""
    name = "a listed yards projection sits inside its own range"
    wins = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"]
    win = next(w["window"] for w in wins if w["players"])
    board, progs = f"site/data/cfb/portal/board_{win}.json", f"site/data/cfb/portal/programs_{win}.json"
    assert name not in failed(root)                          # the published boards, as they are

    def rows(d, top=None, low=None):                         # every list coherent, then one row doctored
        first = None
        for g in d["programs"]:
            for lst in g.get("proj", {}).values():
                for x in lst:
                    x[2], x[3] = min(x[2], x[1]), max(x[3], x[1])
                    first = first or x
        if top is not None:
            first[3] = first[1] + top
        if low is not None:
            first[2] = low
    edit(root, board, lambda d: d.update(proj_model="CFB player projection v1.2.4"))
    edit(root, progs, rows)
    assert name not in failed(root)
    edit(root, progs, lambda d: rows(d, top=-1))
    assert name in failed(root)                              # the range's top under the projection
    edit(root, progs, lambda d: rows(d, low=-5))
    assert name in failed(root)                              # a range that goes below zero
    edit(root, board, lambda d: d.update(proj_model="CFB player projection v1.2.3"))
    assert name not in failed(root)                          # a board from before the rule is not judged by it


def test_defender_listing_problems_fail(root):
    """BOARD-DEFENSE: the listing is counts a season can hold, consistent with each other, in name order, with no grade."""
    name = "defenders are a listing: one row a player by group and name, with season counts a season can hold and no rank"
    rel = "site/data/cfb/portal/defense_2027.json"
    if not (root / rel).exists():
        pytest.skip("no window lists defenders")
    assert name not in failed(root)
    fresh = json.loads((root / rel).read_text(encoding="utf-8"))

    def doctored(change):
        (root / rel).unlink()
        d = json.loads(json.dumps(fresh))
        change(d)
        (root / rel).write_text(json.dumps(d), encoding="utf-8")
        return name in failed(root)
    with_line = next(i for i, r in enumerate(fresh["players"]) if r.get("tkl") and r.get("solo") is not None)
    assert doctored(lambda d: d["players"][with_line].update(solo=d["players"][with_line]["tkl"] + 5))      # more solo tackles than tackles
    assert doctored(lambda d: d["players"][with_line].update(sack=40.0, tfl=45.0))                           # a season nobody has had
    # PORTAL-SACK-TFL: the source has a few lines with more sacks than tackles for loss; a listing full of them is a column read as another
    assert not doctored(lambda d: d["players"][with_line].update(sack=0.5, tfl=0.0))
    assert doctored(lambda d: [r.update(sack=r["tfl"] + 1.0) for r in d["players"] if r.get("tfl") is not None])
    assert doctored(lambda d: d["players"].reverse())                                                        # not by group and name
    assert doctored(lambda d: d["players"][0].update(rank=1))                                                # a grade
    assert doctored(lambda d: next(r for r in d["players"] if r["lvl"] == "FCS").update(g=2))                # an FCS team's partial schedule as a divisor
    assert doctored(lambda d: d["players"].pop())                                                            # the index's count no longer holds
    # DEF-ANNOUNCED: a made-up announced player passes; the ways his row can be wrong do not.
    free = next(i for i, r in enumerate(fresh["players"]) if not r.get("dest"))

    def announce(d, **kw):
        r = d["players"][free]
        r.update(st="announced", ann=d["as_of"], entered=None)
        r.update(kw)
        d["announced"] = sum(1 for x in d["players"] if x.get("st") == "announced")
    assert not doctored(announce)
    assert doctored(lambda d: announce(d, entered="2026-12-01"))                         # announced, with a filing date
    assert doctored(lambda d: announce(d, dest="Rice"))                                  # announced, with a destination
    assert doctored(lambda d: announce(d, ann="2031-01-01"))                             # announced after the file's date
    assert doctored(lambda d: (announce(d), d.update(announced=0)))                      # the file's count does not hold
    assert doctored(lambda d: d["players"][free].update(st="rumored"))                   # a status the listing does not have
    assert doctored(lambda d: d["players"][free].update(ann="2026-12-01"))               # a portal entry with an announcement date


def test_defender_page_and_opening_problems_fail(root):
    """DEF-PAGES: rooms, page paths, shares one player can hold, season lines that add up, openings between nothing and everything."""
    name = "a defender's page fields and a program's defensive openings hold together: rooms, paths, shares one player can hold, season lines that add up"
    rel = "site/data/cfb/portal/defense_2027.json"
    if not (root / rel).exists() or "programs" not in json.loads((root / rel).read_text(encoding="utf-8")):
        pytest.skip("no window has defenders' pages yet")
    assert name not in failed(root)
    fresh = json.loads((root / rel).read_text(encoding="utf-8"))

    def doctored(change):
        (root / rel).unlink()
        d = json.loads(json.dumps(fresh))
        change(d)
        (root / rel).write_text(json.dumps(d), encoding="utf-8")
        return name in failed(root)
    i = next(k for k, r in enumerate(fresh["players"]) if r.get("tsh") is not None and r["seasons"])
    fcs = next(k for k, r in enumerate(fresh["players"]) if r["lvl"] == "FCS")
    assert doctored(lambda d: d["players"][i].update(tsh=0.9))                                  # nine tenths of a team's tackles
    assert doctored(lambda d: d["players"][fcs].update(tsh=0.1))                                # a share from an FCS team's two or three games
    assert doctored(lambda d: d["players"][i].update(room="XX"))                                # not his group's room
    assert doctored(lambda d: d["players"][i].update(url="someone-else-1"))                     # not the registry's path
    assert doctored(lambda d: d["players"][i]["seasons"][-1].update(tkl=d["players"][i]["seasons"][-1]["tkl"] + 30))   # the line and the row disagree
    assert doctored(lambda d: d["players"][i]["seasons"].append({**d["players"][i]["seasons"][-1], "season": 2027}))    # a season not yet played
    assert doctored(lambda d: d["players"][i].pop("seasons"))                                   # no lines for his page
    assert doctored(lambda d: next(iter(d["programs"][0]["open"].values())).update(tkl=1.4))    # more than everything leaving
    assert doctored(lambda d: next(iter(d["programs"][0]["open"].values())).update(tkl_p=0.99, tkl=0.2))   # the portal's part above the whole
    assert doctored(lambda d: next(iter(d["programs"][0]["open"].values())).update(tkl_d=0.1))              # a draft part and nobody declared
    assert doctored(lambda d: d["programs"][0].update(declared=[["A Name", next(iter(d["programs"][0]["open"])), 0.1, None]]))   # declared, and no part
    assert doctored(lambda d: d["numbers"].update(declared=3))                                                 # a count the programs do not hold
    assert doctored(lambda d: d["programs"].append(d["programs"][0]))                           # a program twice
    assert doctored(lambda d: d.update(programs=d["programs"][:20]))                            # most programs missing


def _with_profile(d: dict) -> int:
    """Put a made-up profile on a defenders' file (the committed one may be from before DEF-PROFILE): the first FBS
    linebacker with a line gets a regular's profile, the next player one under the minimums. Returns the first's index."""
    i = next(k for k, r in enumerate(d["players"]) if r["grp"] == "LB" and r["lvl"] != "FCS" and (r.get("tkl") or 0) >= 20)
    j = next(k for k, r in enumerate(d["players"]) if k != i)
    r = d["players"][i]
    for x in d["players"]:
        x.pop("prof", None)

    def part(k, n, ct, adj, pct=None):
        return {"k": k, "n": n, "ct": ct, "raw": round(100 * ct / n, 2), "adj": adj,
                **({} if pct is None else {"shr": max(adj, 0.3), "pct": pct, "lp": max(1, pct - 7)})}
    tkl = float(min(r["tkl"], 20))
    r["prof"] = {"pos": "LB", "plays": 700, "g": 11, "reg": True, "dab": 3.1, "tab": 12.0, "lvl": r["lvl"],
                 "c": [part("tkl", 700, tkl, round(100 * tkl / 700, 2), 55), part("tfl", 700, 0.0, 0.0, 12), part("hav", 700, 0.0, 0.0, 9),
                       part("sack", 330, 0.0, 0.0, 20), part("hur", 330, 0.0, 0.0), part("pd", 300, 0.0, 0.0), part("int", 300, 0.0, 0.0)],
                 "sim": [{"id": "x1", "name": "Some One", "team": "Alpha", "season": 2025, "lvl": "Power"}]}
    d["players"][j]["prof"] = {"pos": "S", "plays": 120, "g": 3, "reg": False}
    d["profile"] = {"model": "CFB defender profile v1.1.0", "state": "experimental", "reason": "its registered test was not passed", "season": d["window"] - 1,
                    "games_through": f"{d['window'] - 1}-11-29", "min_plays": 300, "min_games": 6, "front_cut": 270,
                    "positions": ["EDGE", "IDL", "LB", "CB", "S", "DB"],
                    "graded": {"EDGE": ["tkl", "tfl", "hav", "sack"], "IDL": ["tkl", "tfl", "hav", "sack"], "LB": ["tkl", "tfl", "hav", "sack"],
                               "CB": ["tkl", "hav", "pd"], "S": ["tkl", "tfl", "hav"], "DB": ["tkl", "tfl", "hav", "pd"]},
                    "regulars": {"EDGE": 900, "IDL": 1000, "LB": 1400, "CB": 450, "S": 600, "DB": 1200},
                    "level_regulars": {f"LB|{r['lvl']}": 480}, "min_level_pool": 30,
                    "n_similar": 3, "similar_seasons": [d["window"] - 3, d["window"] - 1], "with_profile": 1, "under_minimum": 1}
    return i


def test_defender_profile_problems_fail(root):
    """DEF-PROFILE: who has a profile, rates that are his counts over the plays, percentiles only where graded, value
    and similar seasons the method can produce, and the model's standing stated."""
    name = "a defender's profile holds together: who has one, rates that are his counts over the plays, percentiles only where graded, and the model's standing stated"
    rel = "site/data/cfb/portal/defense_2027.json"
    if not (root / rel).exists():
        pytest.skip("no window lists defenders")
    assert name not in failed(root)                              # the committed file, with or without a profile
    fresh = json.loads((root / rel).read_text(encoding="utf-8"))
    i = _with_profile(fresh)

    def doctored(change):
        (root / rel).unlink()
        d = json.loads(json.dumps(fresh))
        change(d)
        (root / rel).write_text(json.dumps(d), encoding="utf-8")
        return name in failed(root)
    prof = lambda d: d["players"][i]["prof"]                     # noqa: E731
    assert not doctored(lambda d: None)                          # the made-up profile itself passes
    assert doctored(lambda d: d.pop("profile"))                  # profiles and nothing that says what they are
    assert doctored(lambda d: d["profile"].update(reason=None))  # experimental with no reason
    assert doctored(lambda d: d["profile"].update(season=d["window"]))                   # a season not yet played
    assert doctored(lambda d: d["profile"]["graded"]["LB"].append("hur"))                # hurries graded
    assert doctored(lambda d: prof(d).update(plays=250))                                 # under the minimum and still graded
    assert doctored(lambda d: prof(d)["c"][0].update(raw=prof(d)["c"][0]["raw"] / 100))  # a rate left as a fraction
    assert doctored(lambda d: prof(d)["c"][0].update(adj=prof(d)["c"][0]["raw"] * 3))    # an adjustment past the engine's limit
    assert doctored(lambda d: prof(d)["c"][0].update(ct=d["players"][i]["tkl"] + 9, raw=round(100 * (d["players"][i]["tkl"] + 9) / 700, 2),
                                                     adj=round(100 * (d["players"][i]["tkl"] + 9) / 700, 2)))       # more tackles than his season
    assert doctored(lambda d: prof(d)["c"][4].update(shr=0.5, pct=70))                   # a percentile for hurries
    assert doctored(lambda d: prof(d)["c"][1].pop("pct"))                                # a graded part with none
    assert doctored(lambda d: prof(d)["c"][3].update(n=900))                             # more dropbacks than plays
    assert doctored(lambda d: prof(d).update(dab=400.0))                                 # a rate times plays, a hundred times over
    assert doctored(lambda d: prof(d).update(pos="EDGE"))                                # tackles above a backup for a non-linebacker
    assert doctored(lambda d: prof(d)["sim"][0].update(id=d["players"][i]["id"]))        # similar to himself
    assert doctored(lambda d: prof(d)["sim"][0].update(lvl="FCS"))                       # a season below his level
    assert doctored(lambda d: next(r for r in d["players"] if r.get("prof") and not r["prof"]["reg"])["prof"].update(dab=1.0))   # under the minimums, with a value
    assert doctored(lambda d: d["profile"].update(with_profile=5))                       # the file's count does not hold
    # The percentile within his level (1.2.0).
    assert doctored(lambda d: prof(d)["c"][0].update(lp=0))                              # outside 1 to 99
    assert doctored(lambda d: prof(d)["c"][4].update(lp=50))                             # for hurries, which have no percentile
    assert doctored(lambda d: prof(d)["c"][1].pop("lp"))                                 # on some graded parts and not others
    assert doctored(lambda d: d["profile"].pop("level_regulars"))                        # from a group the file does not describe
    assert doctored(lambda d: d["profile"].update(level_regulars={f"LB|{prof(d)['lvl']}": 12}))      # a group under the minimum
    assert doctored(lambda d: d["profile"].update(level_regulars={f"LB|{prof(d)['lvl']}": 5000}))    # more than the position has
    assert doctored(lambda d: prof(d).pop("lvl"))                                        # ranked within a level the record does not name
    assert not doctored(lambda d: ([x.pop("lp") for x in prof(d)["c"] if "lp" in x], prof(d).pop("lvl")))   # none at all is a file a small group gives


def test_defender_need_list_problems_fail(root):
    """DEF-NEED: a room's order holds the players with a profile there, each once, most production above a backup
    first; every program names an FBS level; need lists never come without a profile."""
    from cfb.portal import defense_need as DN
    name = "a program's need lists for defenders follow the stated rule: who is on a room's list, in what order, and against which level"
    rel = "site/data/cfb/portal/defense_2027.json"
    if not (root / rel).exists() or not json.loads((root / rel).read_text(encoding="utf-8")).get("profile"):
        pytest.skip("no window has defenders' profiles")
    assert name not in failed(root)                              # the committed file, with or without need lists
    fresh = json.loads((root / rel).read_text(encoding="utf-8"))
    fresh["need"] = DN.head(fresh["players"])                    # the rule's own output on the committed players
    for x in fresh["programs"]:
        x.setdefault("lvl", "Power")
    lb = fresh["need"]["order"]["LB"]
    assert len(lb) >= 3

    def doctored(change):
        (root / rel).unlink()
        d = json.loads(json.dumps(fresh))
        change(d)
        (root / rel).write_text(json.dumps(d), encoding="utf-8")
        return name in failed(root)
    by = lambda d: {r["id"]: r for r in d["players"]}            # noqa: E731
    assert not doctored(lambda d: None)                          # the rule's own lists pass
    assert doctored(lambda d: d["need"]["order"]["LB"].reverse())                        # least production first
    assert doctored(lambda d: d["need"]["order"]["LB"].pop())                            # a player with a profile left off
    assert doctored(lambda d: d["need"]["order"]["LB"].append(d["need"]["order"]["LB"][0]))          # listed twice
    assert doctored(lambda d: d["need"]["order"]["DL"].append(d["need"]["order"]["LB"][0]))          # a linebacker in the front's list
    assert doctored(lambda d: d["need"]["order"]["LB"].append(next(r["id"] for r in d["players"] if not (r.get("prof") or {}).get("reg"))))   # no profile
    assert doctored(lambda d: by(d)[d["need"]["order"]["LB"][-1]]["prof"].update(tab=999.0))         # the last has made the most
    assert doctored(lambda d: d["need"]["by"].update(LB="dab"))                          # ordered by something the rule does not name
    assert doctored(lambda d: d["programs"][0].update(lvl="FCS"))                        # a program below FBS
    assert doctored(lambda d: d["programs"][0].pop("lvl"))                               # a program with no level to compare with
    assert doctored(lambda d: d.pop("profile") and [r.pop("prof", None) for r in d["players"]])      # lists and nothing to order them by


def test_profile_forecast_problems_fail(root):
    """CFBM-PUBLISH 3: a projected percentile is inside its range, only beside a last-season percentile, and only on a
    board that describes the forecast and how its range has held."""
    name = "a projected percentile sits inside its range, on a board that says how the range has held"
    wins = json.loads((root / "site/data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"]
    win = next(w["window"] for w in wins if (root / f"site/data/cfb/portal/players_{w['window']}.json").exists() and w["players"])
    board, recs = f"site/data/cfb/portal/board_{win}.json", f"site/data/cfb/portal/players_{win}.json"
    assert name not in failed(root)                          # the published records, as they are
    # Start from records with no forecast, whatever is published (since Dec 5 2026 they carry one).
    edit(root, board, lambda d: d.pop("profile", None))
    edit(root, recs, lambda d: [c.pop(k, None) for r in d["players"] for c in r.get("profile", []) for k in ("proj", "proj_lo", "proj_hi")])
    assert name not in failed(root)
    described = {"model": "CFB player profile v2.0.0", "state": "experimental", "reason": "x", "range_level": 0.8, "range_rows": 9000,
                 "range_seasons": [2022, 2025], "range_held": 0.78}

    def give(d, lo=30, mid=60, hi=85):                       # one forecast, on the first component that has a percentile
        c = next(c for r in d["players"] for c in r["profile"] if c.get("pct") is not None)
        c.update(proj=mid, proj_lo=lo, proj_hi=hi)
    edit(root, recs, give)
    assert name in failed(root)                              # a forecast on a board that does not describe one
    edit(root, board, lambda d: d.update(profile=dict(described)))
    assert name not in failed(root)
    edit(root, recs, lambda d: give(d, lo=70))
    assert name in failed(root)                              # outside its own range
    edit(root, recs, lambda d: give(d))
    edit(root, board, lambda d: d["profile"].update(range_held=0.3))
    assert name in failed(root)                              # a range that held far less often than its level
    edit(root, board, lambda d: d["profile"].update(range_held=0.78))
    edit(root, recs, lambda d: [c.pop(k, None) for r in d["players"] for c in r["profile"] for k in ("proj", "proj_lo", "proj_hi")])
    assert name in failed(root)                              # described, and nobody carries one


def test_a_registered_player_without_a_page_fails(root):
    """GSC-1: a registered player with no page from the board, no kept page and no exclusion fails, and so does a kept
    record that still carries a portal part."""
    rel = "site/data/cfb/portal/departed.json"
    assert pc.KEPT not in failed(root)
    edit(root, rel, lambda d: d["excluded"].pop(next(iter(d["excluded"]))))
    assert pc.KEPT in failed(root)
    edit(root, rel, lambda d: d["excluded"].update({"5089314": {"to": "cfb/teams/iowa", "why": "x"}, "5301244": {"to": "cfb/players", "why": "x"}}))
    assert pc.KEPT not in failed(root)
    edit(root, rel, lambda d: d["players"].append({"id": "1", "kind": "off", "window": 2027, "as_of": "2026-12-01", "status": "not_listed",
                                                   "date": "2026-12-01", "record": {"best": [["Iowa", 100]], "profile": []}}))
    assert pc.KEPT in failed(root)


def test_poll_seasons_that_are_not_believable_fail():
    """REV-22: the poll comparison's season table. The committed result passes; a doctored one names what is wrong."""
    src = json.loads((ROOT / "cfb" / "adjusted_ratings" / "output" / "polls.json").read_text(encoding="utf-8"))
    doc = {"seasons": src["seasons"], "by_season": [dict(r) for r in src["by_season"]]}
    assert pc.poll_season_problems(doc, src["n_games"]) == []

    def doctored(change, n=src["n_games"]):
        d = json.loads(json.dumps(doc))
        change(d)
        return pc.poll_season_problems(d, n)
    assert "not consecutive" in doctored(lambda d: d["by_season"].pop(3))[0]                     # a season missing
    assert doctored(lambda d: d["by_season"][0].update(power_right=0.45))                        # worse than a coin
    assert doctored(lambda d: d["by_season"][0].update(n=40))                                    # a season of forty games
    assert doctored(lambda d: d["by_season"][0].update(n_disagree=90))                           # half a season in dispute
    assert doctored(lambda d: d["by_season"][0].update(power_right_when_disagree=None))          # disagreements and no share
    assert "the article says" in doctored(lambda d: None, n=src["n_games"] + 1)[0]               # the seasons and the prose apart
