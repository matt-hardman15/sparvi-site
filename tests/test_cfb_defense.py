"""The defenders' profile engine (DEF-PROFILE) on synthetic seasons: never real data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cfb.defense import develop as D
from cfb.defense import engine as G
from cfb.defense import publish as PB

TEAMS = [f"T{i:02d}" for i in range(16)]
S = G.Settings(ridge={k: 100.0 for k in G.COMPONENTS})


def season(seed: int = 0, offense_effect: dict[str, float] | None = None, moved: dict[str, str] | None = None,
           skill: dict[str, float] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Game rows as engine.games() reads them before adjustment, and a roster. Each team plays every other once; a team
    has six defenders (two edges by label, a 250 lb and a 300 lb "DL", a linebacker, a "DB"). A defender's tackles for
    loss follow his own skill times the offense's effect."""
    rng = np.random.default_rng(seed)
    offense_effect, moved, skill = offense_effect or {}, moved or {}, skill or {}
    rows, ros, gid = [], [], 0
    spots = [("DE", 250), ("DE", 245), ("DL", 250), ("DL", 300), ("LB", 230), ("DB", 195)]
    for t in TEAMS:
        for j, (p, w) in enumerate(spots):
            ros.append({"pid": f"{t}-{j}", "position": p, "weight": float(w)})
    for a in TEAMS:
        for b in TEAMS:
            if a >= b:
                continue
            gid += 1
            for d, o in ((a, b), (b, a)):
                plays = int(rng.integers(60, 80))
                for j in range(6):
                    pid = f"{d}-{j}"
                    team = moved.get(pid, d)
                    if team != d:
                        continue
                    lam = plays * skill.get(pid, 0.02) * offense_effect.get(o, 1.0)
                    tfl = float(rng.poisson(lam))
                    rows.append({"pid": pid, "gameId": gid, "team": d, "offense": o, "home": a, "startDate": f"2020-09-{1 + gid % 28:02d}",
                                 "plays": plays, "dropbacks": plays // 2, "attempts": plays // 2 - 2, "tkl": float(rng.poisson(4)), "solo": 1.0,
                                 "tfl": tfl, "sack": float(rng.poisson(0.3)), "hur": float(rng.poisson(0.5)), "pd": float(rng.poisson(0.3)),
                                 "int": float(rng.poisson(0.05))})
    x = pd.DataFrame(rows)
    x["hav"] = x["tfl"] + x["pd"] + x["int"]
    return x, pd.DataFrame(ros).set_index("pid")


def adjusted(x: pd.DataFrame, settings: G.Settings = S) -> pd.DataFrame:
    """engine.games()'s adjustment, on rows already joined."""
    x = x.copy()
    cells = x.groupby(["gameId", "team", "offense", "home"], as_index=False)[[*G.COMPONENTS, "plays", "dropbacks", "attempts"]].agg(
        {**{k: "sum" for k in G.COMPONENTS}, "plays": "first", "dropbacks": "first", "attempts": "first"})
    for k, opp in G.COMPONENTS.items():
        fit = G.team_fit(cells, k, opp, settings.ridge[k], settings.stadium.get(k))
        x[f"a_{k}"] = x[k].to_numpy(float) * G.ratio(fit, x)
    return x


def test_a_lineman_is_edge_or_interior_by_label_then_weight():
    pos = pd.Series(["DE", "EDGE", "DT", "NT", "DL", "DL", "DL", "LB", "CB", "S", "DB", "QB"])
    w = pd.Series([300.0, 240, 250, 320, 269, 270, np.nan, 230, 190, 200, 195, 215])
    assert G.position(pos, w).tolist()[:6] == ["EDGE", "EDGE", "IDL", "IDL", "EDGE", "IDL"]
    assert pd.isna(G.position(pos, w)[6]) and pd.isna(G.position(pos, w)[11])
    assert G.position(pos, w).tolist()[7:11] == ["LB", "CB", "S", "DB"]


def test_the_team_fit_finds_an_offense_that_gives_up_more_and_the_adjustment_takes_it_out():
    eff = {"T00": 2.0, "T01": 0.5}
    x, _ = season(1, offense_effect=eff)
    cells = x.groupby(["gameId", "team", "offense", "home"], as_index=False).agg(tfl=("tfl", "sum"), plays=("plays", "first"))
    fit = G.team_fit(cells, "tfl", "plays", 100.0)
    others = np.mean([v for t, v in fit["offense"].items() if t not in eff])
    assert fit["offense"]["T00"] > others + 0.03 and fit["offense"]["T01"] < others - 0.01
    a = adjusted(x)
    vs = a[a["offense"] == "T00"]
    assert vs["a_tfl"].sum() < 0.8 * vs["tfl"].sum()                      # counts against the generous offense come down
    assert a.loc[a["offense"] == "T01", "a_tfl"].sum() > a.loc[a["offense"] == "T01", "tfl"].sum()
    assert a["a_tfl"].sum() == pytest.approx(a["tfl"].sum(), rel=0.05)      # and the season's total barely moves
    assert (a["a_tfl"] <= G.RATIO[1] * a["tfl"] + 1e-9).all() and (a["a_tfl"] >= G.RATIO[0] * a["tfl"] - 1e-9).all()


def test_a_stadium_that_counts_more_hurries_is_taken_out_only_with_the_term():
    x, _ = season(2)
    x.loc[x["home"] == "T03", "hur"] *= 4
    plain = adjusted(x)
    with_term = adjusted(x, G.Settings(ridge=S.ridge, stadium={"hur": 100.0}))
    there = (x["home"] == "T03").to_numpy()
    assert with_term.loc[there, "a_hur"].sum() < 0.75 * plain.loc[there, "a_hur"].sum()


def test_the_season_table_shrinks_thin_records_and_grades_only_registered_components_of_regulars():
    x, ros = season(3, skill={"T00-0": 0.06})
    x = x[~((x["pid"] == "T05-0") & (x["gameId"] % 4 != 0))]             # one edge appears in a quarter of his team's games
    t = G.table(adjusted(x), ros, {}, 2020, S)
    assert set(t["pos"]) == {"EDGE", "IDL", "LB", "DB"} and set(t["level"]) == {"FCS"}
    tfl = t[t["component"] == "tfl"].set_index("pid")
    assert not tfl.loc["T05-0", "regular"] and np.isnan(tfl.loc["T05-0", "pct"])
    assert tfl.loc["T05-0", "reliability"] < tfl.loc["T05-1", "reliability"]
    assert tfl.loc["T00-0", "pct"] == 100.0 and tfl.loc["T00-0", "shrunk"] < tfl.loc["T00-0", "adj"]
    assert t.loc[t["component"] == "int", "pct"].isna().all()               # never graded
    assert t.loc[(t["component"] == "pd") & (t["pos"] == "EDGE"), "pct"].isna().all()
    assert t.loc[(t["component"] == "pd") & (t["pos"] == "DB") & t["regular"], "pct"].notna().all()
    assert t.loc[t["component"] == "hur", "pct"].isna().all()               # hurries only where the settings say
    hur = G.table(adjusted(x), ros, {}, 2020, G.Settings(ridge=S.ridge, hurries=("EDGE",)))
    assert set(hur.loc[(hur["component"] == "hur") & hur["pct"].notna(), "pos"]) == {"EDGE"}
    assert tfl.loc["T00-2", "pos"] == "EDGE" and tfl.loc["T00-3", "pos"] == "IDL"


def test_the_test_rows_are_regulars_who_changed_teams():
    x0, ros = season(4)
    x1, _ = season(5)
    x1.loc[x1["pid"] == "T00-0", "team"] = "T09"                            # he played for another team the next season
    prev, cur = G.table(adjusted(x0), ros, {}, 2020, S), G.table(adjusted(x1), ros, {}, 2021, S)
    m = G.movers(prev, cur, S)
    assert set(m["player"]) == {"T00-0"} and set(m["component"]) == set(G.GRADED["EDGE"]) and (m["fold"] == 2021).all()
    row = m.set_index("component").loc["tfl"]
    was = prev[(prev["pid"] == "T00-0") & (prev["component"] == "tfl")].iloc[0]
    assert row["point"] == was["shrunk"] and row["last_season"] == was["raw"]
    every = G.movers(prev, cur, S, every=True)
    assert every["player"].nunique() == len(ros) and int(every["mover"].sum()) == len(m)
    assert every.groupby(["component", "position"])["y"].mean().abs().max() < 1e-9


def test_development_refuses_the_test_and_the_clean_season():
    for s in (2025, 2026, 2027):
        with pytest.raises(ValueError):
            D.as_of(s)
    assert D.as_of(2024) == pd.Timestamp(2025, 3, 1)


def test_after_adjustment_a_game_follows_the_offense_less():
    x, _ = season(6, offense_effect={"T00": 2.5, "T01": 2.0, "T02": 0.4, "T03": 0.5}, skill={f"{t}-0": 0.05 for t in TEAMS})
    raw, adj = G.tracks_offense(adjusted(x), "tfl", S)
    assert raw > 0.1 and abs(adj) < raw / 2


def test_the_cards_test_is_the_registered_one():
    """The card's backtest block is the registration's, word for word; only what the harness needs is added."""
    import yaml

    from sparvi.config import ROOT
    reg = yaml.safe_load((ROOT / "cfb/defense/registration.yml").read_text(encoding="utf-8"))
    card = yaml.safe_load((ROOT / "models/cfb/defender_profile/card.yml").read_text(encoding="utf-8"))
    r, c = reg["backtest"], card["backtest"]
    for k in ("target", "prediction", "rows", "primary_metric", "within", "metric_definition", "block", "bootstrap", "seed",
              "pass_gate", "test_fold", "reported_not_gated", "if_not_passed"):
        assert c[k] == r[k], k
    assert c["baselines"] == list(r["baselines"]) and c["baseline_definitions"] == r["baselines"]
    assert c["splits"]["first_test"] == c["splits"]["last_test"] == r["test_fold"] == reg["seasons"]["registered_test_outcome"]
    assert str(c["preregistered_at"]) == str(reg["registered"]) and card["name"] == reg["model"]
    assert reg["seasons"]["untouched"] not in range(c["splits"]["first_test"] - 1, c["splits"]["last_test"] + 1)
    graded = {k: tuple(v) for k, v in reg["graded"].items() if k in G.POSITIONS}
    assert graded == G.GRADED and G.load_settings().hurries == ()             # hurries: a count everywhere (amended)
    assert (G.MIN_PLAYS, G.MIN_GAMES, G.FRONT_CUT, G.FLOOR) == (300, 6, 270, 0.25)


def _profiles() -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """Two synthetic seasons' tables; T00's first edge is far above the rest behind the line."""
    out = {}
    for s, seed in ((2025, 7), (2026, 8)):
        x, ros = season(seed, skill={"T00-0": 0.06})
        out[s] = G.table(adjusted(x), ros, {}, s, S)
    return out, ros


def test_a_backup_is_a_regular_outside_his_teams_starters_and_sets_the_level_a_player_is_valued_against():
    profiles, _ = _profiles()
    b = PB.with_backups(profiles[2026], {"EDGE": 2, "IDL": 2, "LB": 2, "DB": 5})
    assert b.groupby(["team", "pos"])["backup"].sum().unstack().fillna(0).eq(pd.Series({"DB": 0, "EDGE": 1, "IDL": 0, "LB": 0})).all().all()
    edge = b[(b["team"] == "T03") & (b["pos"] == "EDGE")].set_index("pid")
    tk = profiles[2026][(profiles[2026]["component"] == "tkl")].set_index("pid")["count"]
    assert tk[edge.index[edge["backup"]][0]] == tk[edge.index].min()               # the one of three with the fewest tackles
    rep = PB.replacement(profiles, {"EDGE": 2, "IDL": 2, "LB": 2, "DB": 5})
    assert set(rep) == {("EDGE", "FCS")} and rep[("EDGE", "FCS")]["n"] == 32        # sixteen a season; no other room has thirty
    assert 0 < rep[("EDGE", "FCS")]["hav"] < rep[("EDGE", "FCS")]["tkl"]
    assert PB.replacement({2026: profiles[2026]}, {"EDGE": 2, "IDL": 2, "LB": 2, "DB": 5}) == {}     # sixteen is too few to set a level


def test_a_profile_record_has_every_part_and_a_percentile_only_where_graded():
    profiles, _ = _profiles()
    cur = profiles[2026]
    r = PB.record(cur[cur["pid"] == "T00-0"], S)
    assert r["pos"] == "EDGE" and r["reg"] and [c["k"] for c in r["c"]] == list(G.COMPONENTS)
    by = {c["k"]: c for c in r["c"]}
    assert {k for k, c in by.items() if "pct" in c} == set(G.GRADED["EDGE"]) and by["tfl"]["pct"] == 99 and "shr" not in by["hur"]
    assert by["tfl"]["raw"] == round(100 * by["tfl"]["ct"] / by["tfl"]["n"], 2) and by["tfl"]["shr"] < by["tfl"]["adj"]
    thin = cur[cur["pid"] == "T01-0"].assign(regular=False)
    assert PB.record(thin, S) == {"pos": "EDGE", "plays": int(thin["plays"].iloc[0]), "g": int(thin["games"].iloc[0]), "reg": False}


def test_similar_seasons_are_other_players_at_his_position_from_his_level_or_above():
    profiles, ros = _profiles()
    who = {s: pd.DataFrame({"name": [f"N {i}" for i in ros.index], "height": 74.0, "weight": ros["weight"]}, index=ros.index) for s in profiles}
    who[2025].loc["T02-0", "name"] = ""                                             # a season with no name on record is never offered
    profiles[2025].loc[profiles[2025]["team"] == "T05", "level"] = "Power"
    profiles[2026].loc[profiles[2026]["pid"] == "T04-1", "level"] = "G5"
    sim = PB.similar(profiles, who, 2027, {"T00-0", "T04-1", "T09-4"})
    assert set(sim) == {"T00-0", "T04-1", "T09-4"} and all(len(v) == PB.N_SIMILAR for v in sim.values())
    edges = {f"{t}-{j}" for t in TEAMS for j in (0, 1, 2)}
    assert all(x["id"] in edges and x["id"] != "T00-0" and x["name"] for x in sim["T00-0"])
    assert all(x["id"] != "T02-0" or x["season"] == 2026 for v in sim.values() for x in v)
    assert {x["lvl"] for x in sim["T04-1"]} <= {"G5", "Power"} and {x["season"] for x in sim["T04-1"]} == {2025}    # only T05's 2025 edges qualify
    assert all(x["id"].endswith("-4") for x in sim["T09-4"])


def test_the_page_says_experimental_only_while_the_card_does():
    """The defenders' list page states in fixed words that the profile did not pass its test; the reason and the numbers
    come from the card through the data file. If the card stops being experimental, that paragraph must be rewritten."""
    import yaml

    from sparvi.config import ROOT
    card = yaml.safe_load((ROOT / "models/cfb/defender_profile/card.yml").read_text(encoding="utf-8"))
    page = (ROOT / "site/cfb/tools/portal-defense.qmd").read_text(encoding="utf-8")
    assert ("**It is experimental.**" in page) == bool(card.get("experimental"))
    assert "cfb/defense/publish.py" in card["code"]


def test_a_machine_without_the_box_scores_keeps_the_published_file_and_the_daily_job_stops(tmp_path, monkeypatch, capsys):
    """The defenders' file is never written back without its profile: where the per-game tables are missing, the
    published file is returned as it is; the daily job (SPARVI_REQUIRE_SCORED=1) fails instead."""
    import json
    from types import SimpleNamespace

    from cfb.portal import defense_open as DO
    L = SimpleNamespace(tables={"plays_2026": None})                       # plays, and no box-score lines
    assert not PB.available(L, 2027)
    assert PB.available(SimpleNamespace(tables={f"{n}_{s}": None for s in range(2027 - PB.VALUE_SEASONS, 2027) for n in ("plays", "extra_box_players")}), 2027)
    (tmp_path / "portal").mkdir()
    old = {"window": 2027, "as_of": "2026-12-06", "profile": {"model": "CFB defender profile v1.1.0"}, "players": [{"id": "1", "prof": {"pos": "LB"}}], "programs": []}
    (tmp_path / "portal" / "defense_2027.json").write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.delenv("SPARVI_REQUIRE_SCORED", raising=False)
    assert DO.document(L, 2027, "2026-12-07", left=lambda e: None, urls=tmp_path / "player_urls.json") == old
    assert "kept as published" in capsys.readouterr().out
    monkeypatch.setenv("SPARVI_REQUIRE_SCORED", "1")
    with pytest.raises(RuntimeError, match="box-score tables"):
        DO.document(L, 2027, "2026-12-07", left=lambda e: None, urls=tmp_path / "player_urls.json")


def test_the_through_date_is_the_us_day_of_the_last_kickoff():
    """Kickoffs are stored in UTC: an evening game in the US is on the next day there, and the pages name the US day."""
    assert PB.through_day(pd.Series(["2026-11-28T17:00:00.000Z", "2026-12-06T03:00:00.000Z"])) == "2026-12-05"
    assert PB.through_day(pd.Series(["2026-12-05T17:00:00.000Z"])) == "2026-12-05"
    assert PB.through_day(pd.Series([], dtype="object")) is None and PB.through_day(pd.Series([None])) is None


def test_a_percentile_within_his_level_ranks_the_same_rate_among_fewer_players(monkeypatch):
    """1.2.0: among the regulars at his position who played at his level; the engine's percentile is not touched, and
    a group under the minimum gets none."""
    monkeypatch.setattr(PB, "MIN_LEVEL_POOL", 12)                                    # the synthetic season has 48 edge players
    profiles, _ = _profiles()
    cur = profiles[2026].copy()
    edges = sorted(cur.loc[cur["regular"] & (cur["pos"] == "EDGE"), "pid"].unique())
    assert len(edges) >= 2 * PB.MIN_LEVEL_POOL
    power = set(edges[::2][:PB.MIN_LEVEL_POOL])
    cur.loc[cur["pid"].isin(power), "level"] = "Power"
    within, pools = PB.level_percentiles(cur)
    assert pools[("EDGE", "Power")] == PB.MIN_LEVEL_POOL and pools[("EDGE", "FCS")] == len(edges) - PB.MIN_LEVEL_POOL
    assert set(within) >= power and all(set(within[p]) == set(G.GRADED["EDGE"]) for p in power)
    q = cur[cur["pid"].isin(power) & (cur["component"] == "tfl")].set_index("pid")
    want = q["shrunk"].rank(pct=True) * 100                                          # the engine's ranking, inside the group
    assert all(abs(within[p]["tfl"] - want[p]) < 1e-9 for p in power)
    top = q["shrunk"].idxmax()
    assert within[top]["tfl"] == 100.0 and q.loc[top, "pct"] <= 100.0
    r = PB.record(cur[cur["pid"] == top], S, within[top])
    by = {c["k"]: c for c in r["c"]}
    assert r["lvl"] == "Power" and by["tfl"]["lp"] == 99 and {k for k, c in by.items() if "lp" in c} == set(G.GRADED["EDGE"])
    assert "lvl" not in PB.record(cur[cur["pid"] == top], S) and "lp" not in PB.record(cur[cur["pid"] == top], S)["c"][0]
    few = cur.copy()
    few.loc[few["pid"].isin(list(power)[:3]), "level"] = "G5"                        # three players are not a group
    w2, p2 = PB.level_percentiles(few)
    assert ("EDGE", "G5") not in p2 and not any(p in w2 for p in list(power)[:3])


def test_the_card_says_who_the_test_covered():
    """The registered test held players from FBS programs (cfb/defense/output/proj_phase0.json: the seasons before 2026
    hold almost no regulars from below FBS). The card's reason, which every page prints, has to say so while that holds."""
    import json

    import yaml

    from sparvi.config import ROOT
    rows = json.loads((ROOT / "cfb/defense/output/proj_phase0.json").read_text(encoding="utf-8"))["rows"]
    most = max(r["regulars_by_level"].get("FCS", 0) for r in rows.values())
    card = yaml.safe_load((ROOT / "models/cfb/defender_profile/card.yml").read_text(encoding="utf-8"))
    assert most < 30 and "nothing here has been checked for players from below FBS" in " ".join(card["experimental"].split())
    assert "has not been checked for them at all" in (ROOT / "site/cfb/tools/portal-defense.qmd").read_text(encoding="utf-8")
