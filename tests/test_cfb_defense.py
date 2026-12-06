"""The defenders' profile engine (DEF-PROFILE) on synthetic seasons: never real data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cfb.defense import develop as D
from cfb.defense import engine as G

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
