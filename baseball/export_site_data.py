"""Export aggregated, display-ready data for the website.

Only aggregates leave this script: pitcher-season and pitch-type summaries, player
report rows, and per-game averages. No pitch-level data is published.

Writes:
  site/data/baseball/*.json        tables and results the pages' explorers read
  site/_generated/baseball.yml     every number quoted in article prose, as
                                   {{< meta baseball.<key> >}}; see NUMBERS below

Run after pitch_quality/train.py, pitch_quality/robustness.py,
shape_stability/analysis.py, `dbt build` in pd_pipeline/, two_week_signal/analysis.py, and
aaa_translation/analysis.py.
"""
import json
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from backtest.gate import require_passing
from baseball.rule5 import draft_results as r5draft
from sparvi.config import ROOT, baseball, section
from sparvi.io import tail_dates, write_json, write_numbers, write_records
from sparvi.player_archive import archive, path_for
from sparvi.urls import update_registry

CFG = baseball()
SEASON, PREV = CFG.season, CFG.prev
# Publish gate (PLAN-backtest §6): each model's output ships only with a passing backtest for this
# exact version, or with its card's `experimental` flag (the pages then say so next to the version).
MODEL_STATUS = {m: require_passing(m) for m in ("stuff_plus", "location_plus", "pitching_plus", "aaa_translation")}
HERE = Path(__file__).resolve().parent
OUT = ROOT / "site" / "data" / "baseball"
PQ = HERE / "pitch_quality" / "output"
SS = HERE / "shape_stability" / "output"
TW = HERE / "two_week_signal" / "output"
FS = HERE / "farm_systems" / "output"
DB = HERE / "pd_pipeline" / "pd.duckdb"


def first_last(name: str) -> str:
    """Savant uses 'Last, First'; display as 'First Last'."""
    if isinstance(name, str) and ", " in name:
        last, first = name.split(", ", 1)
        return f"{first} {last}"
    return name


def read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def floats(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_float_dtype(df[c])]


con = duckdb.connect(str(DB), read_only=True)

# ---- Pitcher roles ----------------------------------------------------------
# Role thresholds live in dbt_project.yml (dim_pitcher_role uses them); read them from there so the
# glossary can't drift from the model.
DBT_VARS = yaml.safe_load((HERE / "pd_pipeline" / "dbt_project.yml").read_text(encoding="utf-8"))["vars"]
ROLE_RULES = {k: DBT_VARS[k] for k in ("role_sp_min_share", "role_sp_min_starts", "role_rp_max_share")}
# Default pitch minimums for "qualified" pitchers on the leaderboard and explorer, by level and role.
# Swing pitchers get the reliever minimum so spot starters aren't dropped. Pages read these from meta.json.
QUALIFIERS = {"MLB": {"SP": 500, "RP": 250, "Swing": 250}, "AAA": {"SP": 300, "RP": 150, "Swing": 150}}
roles = con.sql(f"""
    select pitcher_id as id, level, role, games as g, starts as gs
    from dim_pitcher_role where season = {SEASON}
""").df()

# ---- Stuff+ ---------------------------------------------------------------
p = pd.concat([pd.read_csv(PQ / f"pitcher_season_{lvl}_{SEASON}.csv").assign(level=lvl.upper()) for lvl in ["mlb", "aaa"]])
p["name"] = p["name"].map(first_last)
p = p.rename(columns={"pitcher": "id"}).merge(roles, on=["id", "level"], how="left")
GRADES = ["stuff_plus", "loc_plus", "pitching_plus"]  # Stuff+, Location+, Pitching+ (pitch_quality/train.py)
cols = ["id", "name", "team", "level", "throws", "role", "g", "gs", "pitches", *GRADES, "rv_plus"]
write_records(OUT / "stuff_pitchers.json", p[cols].sort_values(["level", "id"]),
              required=cols, not_null=["id", "name", "level", "role"], min_rows=500, digits=dict.fromkeys([*GRADES, "rv_plus"], 1))

t = pd.concat([pd.read_csv(PQ / f"pitch_type_{lvl}_{SEASON}.csv").query("n >= 30").assign(level=lvl.upper())
               for lvl in ["mlb", "aaa"]])
t["name"] = t["player_name"].map(first_last)
t = t.rename(columns={"pitcher": "id", "pitch_type": "pt"}).merge(roles[["id", "level", "role"]], on=["id", "level"], how="left")
cols = ["id", "name", "team", "level", "role", "pt", "group", "n", "velo", "ivb", "hb", *GRADES]
write_records(OUT / "stuff_pitches.json", t[cols].sort_values(["level", "id", "pt"]),
              required=cols, not_null=["id", "name", "pt", "role"], min_rows=1000,
              digits={"velo": 1, "ivb": 1, "hb": 1} | dict.fromkeys(GRADES, 1))

yy = pd.read_csv(PQ / "yoy_pairs.csv")
yy["name"] = yy["name_prev"].map(first_last)
cols = ["id", "name", "team", "xrv100_prev", "rv100_prev", "rv100_cur"]
write_records(OUT / "stuff_yoy.json", yy.rename(columns={"pitcher": "id", "team_cur": "team"})[cols],
              required=cols, not_null=cols[3:], min_rows=100, digits={c: 3 for c in cols[3:]})

imp = pd.read_csv(PQ / "importance.csv")
write_records(OUT / "stuff_importance.json", imp, required=["group", "feature", "gain"], min_rows=12, digits={"gain": 4})

# ---- Shape persistence -----------------------------------------------------
sc = pd.read_csv(SS / "pitch_type_changes.csv")
sc["name"] = sc["player_name"].map(first_last)
cols = ["pitcher", "name", "pitch_type", "pair"]
for m in ["velo", "ivb", "hb"]:
    cols += [f"{m}1", f"{m}2", f"{m}_next", f"{m}_chg", f"{m}_kept"]
shape = sc[cols].rename(columns={"pitcher": "id", "pitch_type": "pt"})
write_records(OUT / "shape_changes.json", shape, required=list(shape.columns), not_null=["id", "name", "pt", "pair"],
              min_rows=500, digits={c: 2 for c in floats(shape)})

# ---- Triple-A player reports (dbt marts) ----------------------------------
PCT_H = ["xwoba", "ev90", "hard_hit_pct", "chase_pct", "zone_swing_pct", "zone_contact_pct", "whiff_pct", "k_pct", "bb_pct"]
h = con.sql("select * from fct_hitter_report order by player_id").df().drop(columns=["last_game"])
write_records(OUT / "aaa_hitters.json", h, min_rows=300, not_null=["player_id", "team"], digits={c: 4 for c in floats(h)},
              required=["player_id", "name", "team", "age", "pa", "recent_pa", "recent_chase_pct", "recent_whiff_pct",
                        "recent_hard_hit_pct", "recent_xwoba", "chase_delta", "whiff_delta", "hard_hit_delta"]
              + PCT_H + [f"{c}_pctl" for c in PCT_H])

PCT_P = ["k_pct", "bb_pct", "csw_pct", "whiff_pct", "chase_pct", "hard_hit_pct", "xwoba"]
pr = con.sql("select * from fct_pitcher_report order by player_id").df().drop(columns=["last_game"])
write_records(OUT / "aaa_pitchers.json", pr, min_rows=300, not_null=["player_id", "team", "role"], digits={c: 4 for c in floats(pr)},
              required=["player_id", "name", "team", "age", "role", "games", "games_started", "pitches", "bf", "fb_velo",
                        "fb_velo_delta"] + PCT_P + [f"{c}_pctl" for c in PCT_P])

ars = con.sql("select * from fct_pitcher_arsenal order by player_id, pitch_type").df()
# Arsenal and per-game velocity only feed the per-player files (no page reads them as league tables).
ars_records = write_records(None, ars, min_rows=500, not_null=["player_id", "pitch_type"], digits={c: 3 for c in floats(ars)},
              required=["player_id", "pitch_type", "pitches", "usage_pct", "velo", "ivb", "hb", "whiff_pct", "stuff_plus",
                        "recent_pitches", "velo_delta", "ivb_delta"])

g = con.sql("""
    select pitcher_id as id, strftime(game_date, '%Y-%m-%d') as d, pitch_type as pt, pitches as n,
           round(velo, 1) as velo
    from int_pitcher_games
    qualify row_number() over (partition by pitcher_id, game_pk order by pitches desc, pitch_type) = 1
    order by id, d
""").df()
fb_records = write_records(None, g, required=["id", "d", "pt", "n", "velo"], not_null=["id", "d"], min_rows=1000)

fl = con.sql("select * exclude (as_of_date) from rpt_flags order by player_id, role").df()
write_records(OUT / "aaa_flags.json", fl, min_rows=0, not_null=["player_id"],
              required=["player_id", "name", "team", "role", "flag_discipline", "flag_contact"])

# ---- Rule 5 board -------------------------------------------------------------
# Triple-A players estimated to be Rule 5 eligible and unprotected (baseball/rule5/analysis.py).
R5 = HERE / "rule5" / "output"
R5_STATUSES = ["Eligible", "Likely eligible", "Unknown"]
elig = pd.read_csv(R5 / "eligibility.csv")
r5res = read_json(R5 / "results.json")
aff = pd.read_csv(R5 / "aaa_affiliates.csv")
team_org = dict(zip(aff["team"], aff["org"], strict=True))
board_ids = elig[elig["status"].isin(R5_STATUSES)]
if board_ids["on_40man"].any():
    raise SystemExit("Rule 5 board: a player on a 40-man roster passed the eligibility filter")
e5 = board_ids[["player_id", "org", "status", "reason"]].rename(columns={"org": "cur_org"})

best = (t[(t["level"] == "AAA") & (t["n"] >= 50)].sort_values(["id", "stuff_plus"], ascending=[True, False])
        .drop_duplicates("id")[["id", "pt", "stuff_plus"]].rename(columns={"id": "player_id", "pt": "best_pt",
                                                                             "stuff_plus": "best_pt_stuff"}))
aaa_stuff = p[p["level"] == "AAA"][["id", *GRADES]].rename(columns={"id": "player_id"})
mlb_g = roles[roles["level"] == "MLB"][["id", "g"]].rename(columns={"id": "player_id", "g": "mlb_g"})


def with_org(df: pd.DataFrame) -> pd.DataFrame:
    # Current org from the roster snapshot; else the parent org of his 2026 Triple-A club.
    df["org"] = df["cur_org"].fillna(df["team"].map(team_org))
    return df.drop(columns=["cur_org"])


r5p = with_org(pr.merge(e5, on="player_id").merge(aaa_stuff, on="player_id", how="left")
               .merge(best, on="player_id", how="left").merge(mlb_g, on="player_id", how="left"))
r5p["k_bb_pct"] = r5p["k_pct"] - r5p["bb_pct"]
r5p["mlb_g"] = r5p["mlb_g"].fillna(0).astype(int)
# The draft's selections (baseball/rule5/draft_results.py): the club that took him, if one did. `org` stays the club
# that left him unprotected, because the board is the pool as it stood before the draft.
R5_PICKS = r5draft.load()
R5_DRAFT = ["drafted_by", "drafted_phase"]
r5p = r5draft.marks(r5p, R5_PICKS)
cols = ["player_id", "name", "org", "team", "age", "role", "games", "games_started", "pitches", "bf", *GRADES,
        "k_pct", "bb_pct", "k_bb_pct", "csw_pct", "fb_velo", "best_pt", "best_pt_stuff", "mlb_g", "status", "reason", *R5_DRAFT]
write_records(OUT / "rule5_pitchers.json", r5p[cols].sort_values("player_id"), required=cols,
              not_null=["player_id", "name", "status", "reason", "role"], min_rows=50,
              digits=dict.fromkeys(GRADES, 1) | {"best_pt_stuff": 1, "k_pct": 4, "bb_pct": 4, "k_bb_pct": 4, "csw_pct": 4, "fb_velo": 1})

R5_HIT = ["chase_pct", "zone_contact_pct", "ev90", "hard_hit_pct"]
# Triple-A season line, positions, and fielding (Stats API season totals, aggregated in rule5/analysis.py).
R5_LINE = ["avg", "obp", "slg", "hr", "sb", "cs", "positions", "n_positions", "pos_group", "def_pos", "def_g", "def_inn",
           "def_e", "def_fpct", "c_sb", "c_cs", "c_cs_pct", "c_pb"]
hs = pd.read_csv(R5 / "hitter_stats.csv")
r5h = with_org(h.merge(e5, on="player_id").merge(hs[["player_id", *R5_LINE]], on="player_id", how="left"))
r5h = r5draft.marks(r5h, R5_PICKS)
cols = (["player_id", "name", "org", "team", "age", "position", "pa", "xwoba", "k_pct", "bb_pct"] + R5_HIT
        + [f"{c}_pctl" for c in R5_HIT] + R5_LINE + ["status", "reason", *R5_DRAFT])
write_records(OUT / "rule5_hitters.json", r5h[cols].sort_values("player_id"), required=cols,
              not_null=["player_id", "name", "status", "reason", "pos_group"], min_rows=50,
              digits={"xwoba": 3, "k_pct": 4, "bb_pct": 4, "chase_pct": 4, "zone_contact_pct": 4, "ev90": 1, "hard_hit_pct": 4,
                      "avg": 3, "obp": 3, "slg": 3, "def_inn": 1, "def_fpct": 3, "c_cs_pct": 3})

# ---- Snapshots: weekly values for the date slider ------------------------------------
# League files are columnar to stay small:
#   {dates, fields, players: [{id, name, series: {std|last30: {field: [one value per date]}}}]}
# Per-player files (players/{id}.json) carry everything a player page needs, so a page loads one
# small file instead of every league table.
P_FIELDS = {"team": None, "role": None, "games": 0, "starts": 0, "pitches": 0, "bf": 0, "qualified": "bool",
            "stuff_plus": 1, "loc_plus": 1, "pitching_plus": 1, "rv_plus": 1, "k_pct": 3, "bb_pct": 3, "csw_pct": 3, "whiff_pct": 3, "chase_pct": 3,
            "hard_hit_pct": 3, "xwoba": 3, "fb_velo": 1}
P_PCTL = {f"{m}_pctl": 0 for m in ["k_pct", "bb_pct", "csw_pct", "whiff_pct", "chase_pct", "hard_hit_pct", "xwoba"]}
H_FIELDS = {"team": None, "pa": 0, "qualified": "bool", "chase_pct": 3, "zone_swing_pct": 3, "zone_contact_pct": 3,
            "whiff_pct": 3, "k_pct": 3, "bb_pct": 3, "hard_hit_pct": 3, "ev90": 1, "xwoba": 3}
H_PCTL = {f"{m}_pctl": 0 for m in ["chase_pct", "zone_swing_pct", "zone_contact_pct", "whiff_pct", "k_pct", "bb_pct",
                                    "hard_hit_pct", "ev90", "xwoba"]}
PT_FIELDS = {"pitches": 0, "usage_pct": 3, "velo": 1, "ivb": 1, "hb": 1, "spin": 0, "whiff_pct": 3,
             "stuff_plus": 1, "loc_plus": 1, "pitching_plus": 1}
PT_KEEP = ["pitches", "velo", "ivb", "hb", "stuff_plus", "loc_plus", "pitching_plus"]  # what the leaderboard shows


def _clean(v):
    if v is None or pd.isna(v):  # None, NaN, pd.NA, NaT
        return None
    return v.item() if hasattr(v, "item") else v


def columnar(df: pd.DataFrame, keys: list[str], fields: dict, by_window: bool = True):
    """(dates, {key tuple: {window: {field: [..]}}}) with values rounded per `fields`."""
    df = df.assign(d=df["snapshot_date"].astype(str))
    dates = sorted(df["d"].unique())
    idx = keys + (["window_name"] if by_window else [])
    out: dict = {}
    for f, dg in fields.items():
        col = df[f]
        if dg == "bool":
            col = col.astype("Int64")
        elif isinstance(dg, int):
            col = col.round(dg) if dg else col.round(0).astype("Int64")
        piv = df.assign(v=col).pivot(index=idx, columns="d", values="v").reindex(columns=dates)
        for k, row in zip(piv.index, piv.itertuples(index=False), strict=True):
            k = k if isinstance(k, tuple) else (k,)
            node = out.setdefault(k[:len(keys)], {})
            if by_window:
                node = node.setdefault(k[-1], {})
            node[f] = [_clean(v) for v in row]
    return dates, out


snap_p = con.sql("select * from fct_pitcher_snapshots order by level, pitcher_id, window_name, snapshot_date").df()
snap_h = con.sql("select * from fct_hitter_snapshots where level = 'AAA' order by batter_id, window_name, snapshot_date").df()
snap_pt = con.sql("select * from fct_pitch_type_snapshots order by level, pitcher_id, pitch_type, snapshot_date").df()

names: dict[int, str] = {}
for df_, idc in [(p, "id"), (t, "id"), (h, "player_id"), (pr, "player_id")]:
    names.update(dict(zip(df_[idc], df_["name"], strict=True)))
group_of = {k: _clean(g) for k, g in zip(zip(snap_pt["pitcher_id"], snap_pt["pitch_type"], strict=True),
                                         snap_pt["pitch_group"], strict=True)}  # None for ungraded types (EP, FA)

# Each league file is split by window: snapshots_X.json (season to date, what pages load first) and
# snapshots_X_last30.json (fetched only when someone switches to the trailing window). Fields that
# don't change by date (handedness, age, final-14-day changes) ride along as `static`, so the tools
# don't need to download the season-level tables as well.
def write_league(stem: str, level: str, dates: list, fields: dict, ser: dict, statics: dict, keep: list,
                 latest: bool = False) -> list[dict]:
    """Write the league file(s) with only the `keep` fields the tools show; return full series for player files.
    `latest` also writes <stem>_latest.json, the season-to-date file cut to its last two dates: what the default
    view's table needs, so it can paint before the full season arrives (PERF-2)."""
    players = [{"id": int(k[0]), "name": names.get(k[0], str(k[0])), "static": statics.get(int(k[0]), {}), "series": v}
               for k, v in sorted(ser.items())]
    for win, suffix in [("std", ""), ("last30", "_last30")]:
        league = {"level": level, "window": win, "dates": dates, "fields": keep,
                  "players": [{**pl, "series": {win: {f: pl["series"][win][f] for f in keep}}}
                              for pl in players if win in pl["series"]]}
        write_json(OUT / f"{stem}{suffix}.json", league)
        if latest and win == "std":
            write_json(OUT / f"{stem}_latest.json", tail_dates(league))
    print(f"{stem}.json(+_last30) {len(players):>7,} players x {len(dates)} dates")
    return players


static_p = {lvl: {int(r["id"]): {"throws": r["throws"]} for r in json.loads((OUT / "stuff_pitchers.json").read_text(encoding="utf-8"))
                  if r["level"] == lvl} for lvl in ["MLB", "AAA"]}
for r in json.loads((OUT / "aaa_pitchers.json").read_text(encoding="utf-8")):
    static_p["AAA"].setdefault(int(r["player_id"]), {}).update({"age": r["age"], "throws": r.get("throws"), "fb_velo_delta": r["fb_velo_delta"]})
static_h = {int(r["player_id"]): {"age": r["age"], "position": r.get("position"), "chase_delta": r["chase_delta"]}
            for r in json.loads((OUT / "aaa_hitters.json").read_text(encoding="utf-8"))}

timelines: dict[int, dict] = {}  # id -> level -> {...}, reused for the player files
for lvl in ["MLB", "AAA"]:
    fields = P_FIELDS | (P_PCTL if lvl == "AAA" else {})
    dates, ser = columnar(snap_p[snap_p["level"] == lvl], ["pitcher_id"], fields)
    # The leaderboard reads the grades file (both levels); the Triple-A explorer reads the pitchers file,
    # which leaves the grades out to stay small (it is the largest page; see tests/test_perf.py).
    base = ["team", "role", "games", "starts", "pitches", "bf", "qualified"]
    players = write_league(f"snapshots_grades_{lvl.lower()}", lvl, dates, fields, ser, static_p[lvl], base + GRADES + ["rv_plus"],
                           latest=True)
    if lvl == "AAA":
        write_league("snapshots_pitchers_aaa", lvl, dates, fields, ser, static_p[lvl], base + [
            "k_pct", "bb_pct", "csw_pct", "whiff_pct", "hard_hit_pct", "xwoba", "fb_velo",
            "k_pct_pctl", "bb_pct_pctl", "csw_pct_pctl", "whiff_pct_pctl", "hard_hit_pct_pctl", "xwoba_pctl"])
    for pl in players:
        timelines.setdefault(pl["id"], {}).setdefault(lvl, {"dates": dates})["pitcher"] = pl["series"]

    pdates, pser = columnar(snap_pt[snap_pt["level"] == lvl], ["pitcher_id", "pitch_type"], PT_FIELDS, by_window=False)
    rows = [{"id": int(k[0]), "pt": k[1], "group": group_of.get(k), "name": names.get(k[0], str(k[0])), "series": v}
            for k, v in sorted(pser.items())]
    write_json(OUT / f"snapshots_pitches_{lvl.lower()}.json", {"level": lvl, "dates": pdates, "fields": PT_KEEP, "pitches": [
        {**r, "series": {f: r["series"][f] for f in PT_KEEP}} for r in rows]})
    print(f"snapshots_pitches_{lvl.lower()}.json  {len(rows):>7,} pitch types")
    for r in rows:
        timelines.setdefault(r["id"], {}).setdefault(lvl, {"dates": pdates}).setdefault("pitch_types", []).append(
            {"pt": r["pt"], "group": r["group"], "series": r["series"]})

hfields = H_FIELDS | H_PCTL
dates, ser = columnar(snap_h, ["batter_id"], hfields)
players = write_league("snapshots_hitters_aaa", "AAA", dates, hfields, ser, static_h,
                       ["team", "pa", "qualified"] + [c for m in ["xwoba", "ev90", "hard_hit_pct", "chase_pct", "zone_contact_pct",
                                                                  "k_pct", "bb_pct"] for c in (m, m + "_pctl")])
for pl in players:
    timelines.setdefault(pl["id"], {}).setdefault("AAA", {"dates": dates})["hitter"] = pl["series"]

# Per-player files. Season-level rows are read back from the league JSON just written, so a player
# page and the league tools show identical values.
def by_id(file: str, key: str) -> dict:
    out: dict = {}
    for r in json.loads((OUT / file).read_text(encoding="utf-8")):
        out.setdefault(r[key], []).append(r)
    return out


season_rows = {f: by_id(f"{f}.json", k) for f, k in [("aaa_hitters", "player_id"), ("aaa_pitchers", "player_id"),
                                                       ("aaa_flags", "player_id"), ("stuff_pitchers", "id"),
                                                       ("stuff_pitches", "id")]}
for f, key, recs in [("aaa_arsenal", "player_id", ars_records), ("aaa_fb_velo_by_game", "id", fb_records)]:
    season_rows[f] = {}
    for r in recs:
        season_rows[f].setdefault(r[key], []).append(r)
PLAYERS = OUT / "players"
if PLAYERS.exists():
    for old in PLAYERS.glob("*.json"):
        old.unlink()
ids = sorted(set(season_rows["aaa_hitters"]) | set(season_rows["aaa_pitchers"]) | set(season_rows["stuff_pitchers"]))
for pid in ids:
    one = lambda f, pid=pid: (season_rows[f].get(pid) or [None])[0]  # noqa: E731
    write_json(PLAYERS / f"{pid}.json", {
        "id": pid, "name": names.get(pid, str(pid)), "season": SEASON,
        "hitter_aaa": one("aaa_hitters"), "pitcher_aaa": one("aaa_pitchers"),
        "stuff": season_rows["stuff_pitchers"].get(pid, []), "pitches": season_rows["stuff_pitches"].get(pid, []),
        "arsenal_aaa": season_rows["aaa_arsenal"].get(pid, []), "fb_games": season_rows["aaa_fb_velo_by_game"].get(pid, []),
        "flags": season_rows["aaa_flags"].get(pid, []), "timeline": timelines.get(pid, {}),
    })
write_json(OUT / "players_index.json", ids)
# Every page path each player has had (PLAN-seo S2): only grows, so old URLs keep redirecting.
write_json(OUT / "player_urls.json", update_registry(OUT / "player_urls.json", {pid: names.get(pid, str(pid)) for pid in ids}))
# This season's final numbers per player, so pages survive the rollover (sparvi/player_archive.py).
write_json(path_for(OUT, SEASON), archive([json.loads((PLAYERS / f"{pid}.json").read_text(encoding="utf-8")) for pid in ids]))
sizes = sorted(f.stat().st_size for f in PLAYERS.glob("*.json"))
print(f"players/*.json {len(sizes):>14,} files, median {sizes[len(sizes) // 2] / 1024:.0f} KB, "
      f"max {sizes[-1] / 1024:.0f} KB, total {sum(sizes) / 1e6:.1f} MB")

metrics, robust, locm = read_json(PQ / "metrics.json"), read_json(PQ / "robustness.json"), read_json(PQ / "metrics_location.json")
shape_res, tw = read_json(SS / "results.json"), read_json(TW / "results.json")
strip = lambda d: {k: v for k, v in d.items() if k != "provenance"}  # noqa: E731  (provenance stays in the repo, not on the site)
as_of = str(con.sql("select max(last_game) from fct_hitter_report").fetchone()[0])
meta = {
    "season": SEASON,
    "as_of": as_of,
    "trend_days": 14,
    "min_pa_qualified": 150,
    "min_bf_qualified": 150,
    "role_rules": ROLE_RULES,
    "qualifiers": QUALIFIERS,
    "stuff_metrics": strip(metrics),
    "stuff_robustness": strip(robust),
    "location_metrics": locm,
    "shape_results": strip(shape_res),
    "rule5": {"snapshot_date": r5res["snapshot_date"], "statuses": R5_STATUSES, "versatile_g": r5res["versatile_g"],
              "draft": r5draft.summary(R5_PICKS, r5p, r5h),
              **section("baseball", "rule5")},
    # Snapshot calendars, for the date slider and for prorating pitch minimums at earlier dates.
    "snapshots": {lvl: {"dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in g["snapshot_date"]], "team_games": g["team_games"].tolist(),
                        "team_games_last": g["team_games_last"].tolist(), "full_season_games": DBT_VARS["full_season_games"][lvl]}
                  for lvl, g in con.sql("select * from int_snapshot_dates order by level, snapshot_date").df().groupby("level")},
    "last_days": DBT_VARS["last_days"],
    "scale_reference": read_json(PQ / "scale_reference.json"),
}
write_json(OUT / "meta.json", meta, indent=1)

# ---- Two-week signal --------------------------------------------------------
write_json(OUT / "two_week_results.json", strip(tw))
for side, keys in [("hitter", ["chase_pct", "whiff_pct", "hard_hit_pct", "xwoba"]),
                   ("pitcher", ["fb_velo", "whiff_pct", "bb_pct", "xwoba"])]:
    d = pd.read_csv(TW / f"{side}_pairs.csv")  # already sorted by two_week_signal/analysis.py
    keep = [c for k in keys for c in (k, f"{k}_next")]
    write_records(OUT / f"two_week_{side}_pairs.json", d[keep], required=keep, min_rows=500, digits={c: 4 for c in keep})

# ---- Farm systems (farm_systems/analysis.py) -----------------------------------
# Org scores (shrunk, with intervals and n), each included player's half-season change, and the
# current season's weekly last-30-days grades for those pitchers (the drill-down's date slider).
farm = read_json(FS / "results.json")
FARM_METRICS = list(farm["metrics"])
write_json(OUT / "farm_results.json", strip(farm))
fo = pd.read_csv(FS / "org_scores.csv")
cols = ["metric", "season", "org", "club", "club_name", "n", "raw", "score", "lo", "hi", "promoted"]
write_records(OUT / "farm_orgs.json", fo[cols], required=cols, not_null=cols, min_rows=300,
              digits={"raw": 3, "score": 3, "lo": 3, "hi": 3})
fp = pd.read_csv(FS / "player_changes.csv")
fp["name"] = fp["name"].fillna(fp["player_id"].astype(str))
fcols = ["season", "side", "player_id", "name", "org", "role", "promoted", "n1", "n2"] + [
    f"{m}{s}" for m in FARM_METRICS for s in ("1", "2", "_adj")]
write_records(OUT / "farm_players.json", fp[fcols], required=fcols, not_null=["season", "side", "player_id", "org"],
              min_rows=500, digits={c: 4 if c.startswith(("chase", "zone")) and c[-1] in "12" else 2
                                    for c in fcols if c[-1] in "12" or c.endswith("_adj")})
staff_ids = fp[(fp["side"] == "pitchers") & (fp["season"] == SEASON)]["player_id"].astype(int).tolist()
STAFF_FIELDS = ["stuff_plus", "pitching_plus", "fb_velo"]
ss = con.sql(f"""
    select pitcher_id, snapshot_date, {", ".join(STAFF_FIELDS)} from fct_pitcher_snapshots
    where level = 'AAA' and season = {SEASON} and window_name = 'last30'
      and pitcher_id in ({",".join(map(str, staff_ids))})
    order by pitcher_id, snapshot_date
""").df()
staff_dates = sorted(ss["snapshot_date"].unique())
ss["i"] = ss["snapshot_date"].map({d: k for k, d in enumerate(staff_dates)})
staff = []
for pid, g in ss.groupby("pitcher_id"):
    s = {}
    for f in STAFF_FIELDS:
        v = [None] * len(staff_dates)
        for k, x in zip(g["i"], g[f], strict=True):
            v[k] = None if pd.isna(x) else round(float(x), 1)
        s[f] = v
    staff.append({"id": int(pid), "s": s})
if len(staff) < 0.9 * len(staff_ids):
    raise SystemExit(f"farm_staff: weekly grades for only {len(staff)} of {len(staff_ids)} pitchers")
write_json(OUT / "farm_staff.json", {"season": SEASON, "window": "last30", "fields": STAFF_FIELDS,
                                     "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in staff_dates],
                                     "players": staff})

# ---- Triple-A -> MLB translation (baseball/aaa_translation) ----------------------
# translation_results.json  carryover, level adjustments, outcome correlations, CV, per-metric fits
# translation_fits.json     just the per-metric lines and bands: the Triple-A explorer and player pages
#                           translate whatever line is on screen with them
# translation_pairs_{hitter,pitcher}.json  the cohort's season lines (aggregates) behind the article's scatter
TR_DIR = HERE / "aaa_translation" / "output"
TR = read_json(TR_DIR / "results.json")
TR_METRICS = {"hitter": list(TR["hitter"]["fits"]), "pitcher": list(TR["pitcher"]["fits"])}


def rounded(o, d: int = 4):
    if isinstance(o, float):
        return round(o, d)
    if isinstance(o, dict):
        return {k: rounded(v, d) for k, v in o.items()}
    if isinstance(o, list):
        return [rounded(v, d) for v in o]
    return o


write_json(OUT / "translation_results.json", rounded(strip(TR), 6))  # 6: tables re-round to match the prose
# The small-sample line (M5-EB, 2.0.0): constants fitted by hand in aaa_translation/small_sample.py (the refresh has no
# history seasons) and applied by the pages to lines with 50-149 PA/BF. Only what the formula needs is published.
SMALL = read_json(HERE / "aaa_translation" / "small_sample.json")
SMALL_KEYS = ("mean", "k", "talent", "intercept", "slope", "base")
if not (SMALL["max_pa"] + 1 == TR["min_aaa"] and SMALL["min_pa"] < SMALL["max_pa"]):
    raise ValueError("small_sample.json: the small-sample line must stop where the published line starts")
small = {"min_pa": SMALL["min_pa"], "max_pa": SMALL["max_pa"], "z80": SMALL["z80"],
         **{s: {m: {k: c[k] for k in SMALL_KEYS} for m, c in SMALL[s].items()} for s in ("hitter", "pitcher")}}
write_json(OUT / "translation_fits.json", {**rounded({"min_aaa": TR["min_aaa"], "band_pct": TR["band_pct"],
                                                      **{s: TR[s]["fits"] for s in ("hitter", "pitcher")}}, 5),
                                           "small": rounded(small, 8)})
trp = pd.read_csv(TR_DIR / "pairs.csv")  # sorted by aaa_translation/analysis.py
trp = trp.rename(columns={"player_id": "id"})
trp["name"] = trp["name"].fillna(trp["id"].astype(str))
for side, ms in TR_METRICS.items():
    cols = [f"{m}_{lv}" for m in ms for lv in ("aaa", "mlb")]
    keep = ["cohort", "id", "name", "season_mlb", "team_mlb", "pa_aaa", "pa_mlb", "w", *cols] + (["role"] if side == "pitcher" else [])
    write_records(OUT / f"translation_pairs_{side}.json", trp.loc[trp["side"] == side, keep], required=keep,
                  not_null=["cohort", "id", "name"], min_rows=50,
                  digits={c: (1 if c.split("_")[0] in ("ev90", "stuff", "loc", "pitching", "rv") else 4) for c in cols})

# ---- Prose numbers ----------------------------------------------------------
# Every number an article states comes from here, formatted the way the prose prints it.
# Never hand-type a number into an article; add it here instead.
MINUS = "−"


def r2(x: float) -> str:
    """Correlation-style number, 2 decimals, typographic minus."""
    return f"{x:.2f}".replace("-", MINUS)


def signed2(x: float) -> str:
    return ("+" if x >= 0 else MINUS) + f"{abs(x):.2f}"


def pct0(x: float) -> str:
    return f"{100 * x:.0f}"


def span(years: list[int]) -> str:
    return f"{years[0]}–{years[-1]}" if len(years) > 1 else str(years[0])


def millions(n: int) -> str:
    return f"{n / 1e6:.1f}M"


class StaleProse(AssertionError):
    """The data no longer supports a sentence in an article. Rewrite the sentence."""


N = {
    "season": SEASON, "season_prev": PREV, "season_prev2": PREV - 1,
    "mlb_span": span(CFG.mlb_seasons), "aaa_span": span(CFG.aaa_seasons),
    "train_span": span(CFG.train_seasons), "as_of": as_of,
}

# Stuff+ article. The headline YoY test is the fully out-of-sample one (robustness.py).
N |= {
    "stuff_yoy_r_stuff": r2(robust["r_stuff_prev_to_rv_cur"]),
    "stuff_yoy_r_results": r2(robust["r_rv_prev_to_rv_cur"]),
    "stuff_yoy_n": f"{robust['n']:,}",
    "stuff_yoy_train_season": robust["train_season"],
    "stuff_gap_lo": signed2(robust["gap_ci90"][0]),
    "stuff_gap_hi": signed2(robust["gap_ci90"][1]),
    "stuff_min_pitches": metrics["min_pitches"],
    "stuff_aaa_min_pitches": metrics["aaa_min_pitches"],
    "stuff_aaa_n": f"{metrics['aaa_to_mlb_n']:,}",
    "stuff_aaa_r_stuff": r2(metrics["aaa_to_mlb_r_stuff"]),
    "stuff_aaa_r_results": r2(metrics["aaa_to_mlb_r_actual"]),
    "stuff_aaa_mean": f"{metrics['aaa_mean_stuff_plus_qualified']:.0f}",
    "stuff_holdout_r2": f"{metrics['holdout_pitch_r2']:.4f}",
    "stuff_split_half_stuff": r2(metrics["split_half_r_stuff"]),
    "stuff_split_half_rv": r2(metrics["split_half_r_actual_rv"]),
    "stuff_pitches_mlb": millions(metrics["n_pitches_mlb"]),
    "stuff_pitches_aaa": millions(metrics["n_pitches_aaa"]),
}
# The finding says Stuff+ predicted next season at least as well as results did; the certainty sentence
# below says whether the edge is distinguishable from zero.
if not robust["r_stuff_prev_to_rv_cur"] > robust["r_rv_prev_to_rv_cur"]:
    raise StaleProse("Stuff+ article says last season's Stuff+ predicted this season's run value at least as well as results.")
# ...and that its clearer advantage is stability (split-half reliability).
if not metrics["split_half_r_stuff"] > metrics["split_half_r_actual_rv"] + 0.3:
    raise StaleProse("Stuff+ article says Stuff+ settles almost immediately while a season of results is mostly noise.")
# How sure: worded from the interval itself. Its low end sits near zero, and tiny platform differences in
# the model (Windows vs the Linux runner) can move it across zero, so the sentence follows the number.
lo = robust["gap_ci90"][0]
N["stuff_gap_sentence"] = (
    "The whole interval is above zero, so Stuff+ is reliably the better predictor, though the margin is modest."
    if lo >= 0.05 else
    "The interval sits just above zero, so Stuff+ is better, but the true margin could be close to nothing."
    if lo > 0 else
    "The interval includes zero, so this sample can't rule out that the two predict equally well: Stuff+ comes "
    "out ahead, but not by a margin the data can confirm.")
# The finding box says how sure, in one line, from the same interval.
N["stuff_finding_certainty"] = (
    "Stuff+ came out ahead, and the edge held up across resamples, though it's modest."
    if lo > 0 else
    f"Stuff+ came out ahead in this sample, but not by enough to call it the better forecaster: across resamples "
    f"of these pitchers the gap ranged from {signed2(robust['gap_ci90'][0])} to {signed2(robust['gap_ci90'][1])}.")
if not 0 < metrics["aaa_mean_stuff_plus_qualified"] < 100:
    raise StaleProse("Stuff+ article says the average qualified Triple-A pitcher grades below an MLB average of 100.")
FEATURE_WORDS = {"velo": "velocity", "ivb": "induced vertical break", "hb": "horizontal break", "spin": "spin rate",
                 "spin_axis": "spin axis", "extension": "extension", "rel_z": "release height", "rel_x": "release side",
                 "arm_angle": "arm angle", "velo_diff": "the velocity gap from the pitcher's fastball",
                 "ivb_diff": "the IVB gap from the pitcher's fastball", "hb_diff": "the horizontal-break gap from the pitcher's fastball"}
rank = imp.groupby("feature")["gain"].mean().sort_values(ascending=False)
top = [FEATURE_WORDS[f] for f in rank.index[:4]]
N["stuff_top_features"] = f"{top[0]}, {top[1]}, {top[2]}, and {top[3]}"
N["stuff_least_feature"] = FEATURE_WORDS[rank.index[-1]]
by_group = imp.pivot(index="feature", columns="group", values="gain")
diffs = by_group.loc[["velo_diff", "ivb_diff", "hb_diff"]].sum()
# How much the fastball-gap features carry in each non-fastball model, worded from the shares. A gap of
# under 2 points counts as "about the same": the breaking-ball share sits within a fraction of a point of
# the fastball model's and flips between the Windows and Linux builds.
GAP_MARGIN = 0.02
pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
parts = [f"for {name}, {'more' if diffs[g] - diffs['fastball'] >= GAP_MARGIN else 'less' if diffs['fastball'] - diffs[g] >= GAP_MARGIN else 'about the same'} ({pct(diffs[g])})"
         for g, name in [("offspeed", "offspeed pitches"), ("breaking", "breaking balls")]]
N["stuff_gap_mix"] = (f"The gaps from the fastball (velocity, ride, and run) carry {pct(diffs['fastball'])} of the "
                      f"fastball model's gain; {parts[0]}; {parts[1]}.")

# Stuff-or-command article (Location+ and Pitching+). Validation from robustness.py: the same fully
# out-of-sample year-over-year test as the Stuff+ article, run for every grade with one bootstrap.
YO, SH, AM = locm["yoy"], locm["split_half"], locm["aaa_to_mlb"]
KIND_WORDS = {"stuff": "Stuff+", "loc": "Location+", "pitching": "Pitching+", "results": "results"}


def ci_words(lo: float, hi: float) -> str:
    return f"{r2(lo)} to {r2(hi)}"


N |= {"loc_yoy_n": f"{YO['n']:,}", "loc_aaa_n": f"{AM['n']:,}", "loc_boot": f"{YO['bootstrap_samples']:,}",
      "loc_train_season": locm["seasons"]["train"],
      "loc_zone_top": f"{100 * locm['zone_share_of_height']['top']:.1f}%",
      "loc_zone_bottom": f"{100 * locm['zone_share_of_height']['bottom']:.1f}%",
      "loc_mean_mlb_cur": f"{metrics['mlb_mean_loc_plus_qualified']:.0f}",
      "loc_mean_aaa_cur": f"{metrics['aaa_mean_loc_plus_qualified']:.0f}",
      "pitching_mean_aaa_cur": f"{metrics['aaa_mean_pitching_plus_qualified']:.0f}",
      "loc_holdout_r2": f"{locm['holdout_pitch_r2']['loc']:.3f}",
      "loc_holdout_r2_pitching": f"{locm['holdout_pitch_r2']['pitching']:.3f}",
      "loc_holdout_r2_stuff": f"{locm['holdout_pitch_r2']['stuff']:.4f}"}
for k in ["stuff", "loc", "pitching", "results"]:
    v = YO["r_next_rv"][k]
    N |= {f"loc_split_{k}": r2(SH[k]), f"loc_next_{k}": r2(v["r"]), f"loc_next_{k}_ci": ci_words(*v["ci90"]),
          f"loc_self_{k}": r2(YO["r_self"][k]), f"loc_aaa_{k}": r2(AM[k])}
for g, v in YO["gaps"].items():
    N |= {f"loc_gap_{g}": signed2(v["est"]), f"loc_gap_{g}_ci": f"{signed2(v['ci90'][0])} to {signed2(v['ci90'][1])}"}

# Directional claims the article makes regardless of wording.
if not SH["results"] < SH["loc"] < SH["stuff"]:
    raise StaleProse("Stuff-or-command article: Location+ is more reliable within a season than results, less than Stuff+.")
if not YO["r_self"]["loc"] > YO["r_self"]["results"]:
    raise StaleProse("Stuff-or-command article: Location+ carries from one season to the next better than results do.")
if not YO["r_self"]["loc"] < YO["r_self"]["stuff"]:
    raise StaleProse("Stuff-or-command article: Location+ repeats from season to season less than Stuff+.")
if not YO["r_next_rv"]["loc"]["r"] < YO["r_next_rv"]["stuff"]["r"]:
    raise StaleProse("Stuff-or-command article: Stuff+ predicted next season better than Location+ (point estimates).")
# What Location+ was before 3.0.0 (a model on location and count alone), from that version's record.
LOC_V2 = read_json(HERE.parent / "models" / "baseball" / "location_plus" / "versions" / "2.0.0.json")["metrics"]
N["loc_v2_next"] = r2(LOC_V2["r_next_rv"])
if not abs(LOC_V2["r_next_rv"]) < 0.05 < YO["r_next_rv"]["loc"]["r"]:
    raise StaleProse("Stuff-or-command article: the earlier Location+ did not predict next season and this one does.")

# The rest is worded from the intervals, so a refresh (or the Linux vs Windows model builds) can't strand it.
lr, (llo, lhi) = YO["r_next_rv"]["loc"]["r"], YO["r_next_rv"]["loc"]["ci90"]
N["loc_next_sentence"] = (
    f"Location+ on its own predicted next season's run value at r = {r2(lr)}, with an interval ({ci_words(llo, lhi)}) "
    "that runs across zero: no detectable signal." if llo <= 0 <= lhi else
    f"Location+ on its own predicted next season's run value at r = {r2(lr)} ({ci_words(llo, lhi)}), "
    + ("a real but small signal." if llo > 0 else "in the wrong direction."))
ls_ = YO["gaps"]["loc_minus_stuff"]
N["loc_vs_stuff_sentence"] = (
    f"Stuff+ predicted it at r = {r2(YO['r_next_rv']['stuff']['r'])} and last season's results at "
    f"{r2(YO['r_next_rv']['results']['r'])}. The gap between Location+ and Stuff+ ({signed2(ls_['est'])}, interval "
    f"{signed2(ls_['ci90'][0])} to {signed2(ls_['ci90'][1])}) "
    + ("stays below zero, though its high end is close to it." if ls_["ci90"][1] < 0 else
       "includes zero, so the two can't be separated on this sample."))
pg = YO["gaps"]["pitching_minus_stuff"]
N["pitching_vs_stuff_sentence"] = (
    f"Pitching+, which adds location and count to the same stuff inputs, predicted it at r = {N['loc_next_pitching']}, "
    f"against {N['loc_next_stuff']} for Stuff+ alone. The difference ({signed2(pg['est'])}, interval "
    f"{N['loc_gap_pitching_minus_stuff_ci']}) is " + (
        "indistinguishable from zero: adding location did not improve the forecast." if pg["ci90"][0] <= 0 <= pg["ci90"][1] else
        "reliably above zero, so location adds a little to the forecast." if pg["ci90"][0] > 0 else
        "reliably below zero: adding location made the forecast worse."))
# The finding box, in one sentence about the forecast, from the same two intervals.
N["loc_finding_forecast"] = (
    "but it did almost nothing to predict next season's run value, and adding it to Stuff+ didn't improve the forecast"
    if llo <= 0 <= lhi and pg["ci90"][0] <= 0 <= pg["ci90"][1] else
    f"It predicted next season's run value on its own (r = {r2(lr)}), and adding it to Stuff+ improved the forecast"
    if pg["ci90"][0] > 0 else
    f"It predicted next season's run value on its own (r = {r2(lr)}, interval {ci_words(llo, lhi)}), but a forecast "
    "that already had Stuff+ didn't reliably improve when location was added" if llo > 0 else
    "but adding it to Stuff+ didn't improve the forecast")
N["loc_sowhat_forecast"] = (
    f"**Forecast with Stuff+.** Adding location (Pitching+) predicted next season no better ({N['loc_next_pitching']} "
    f"vs. {N['loc_next_stuff']}), so the bigger model adds nothing to a projection." if pg["ci90"][0] <= 0 <= pg["ci90"][1] else
    f"**Forecast with Pitching+.** Adding location predicted next season reliably better ({N['loc_next_pitching']} "
    f"vs. {N['loc_next_stuff']} for Stuff+ alone)." if pg["ci90"][0] > 0 else
    f"**Forecast with Stuff+.** Adding location (Pitching+) made the forecast worse ({N['loc_next_pitching']} "
    f"vs. {N['loc_next_stuff']}).")
pr_ = YO["gaps"]["pitching_minus_results"]
N["pitching_vs_results_sentence"] = (
    f"Pitching+ still beat last season's results ({N['loc_next_results']}), with an interval for the gap of "
    f"{N['loc_gap_pitching_minus_results_ci']}" + (" that stays above zero." if pr_["ci90"][0] > 0 else ", which includes zero."))
am = AM["loc"]
N["loc_aaa_sentence"] = (
    f"Triple-A Location+ said nothing about the same pitchers' MLB run value the next season (r = {r2(am)}, "
    f"n = {N['loc_aaa_n']})" if abs(am) < 0.1 else
    f"Triple-A Location+ tracked the same pitchers' MLB run value the next season at r = {r2(am)} (n = {N['loc_aaa_n']})")
if not AM["stuff"] > AM["loc"]:
    raise StaleProse("Stuff-or-command article: Triple-A Stuff+ carried to MLB better than Triple-A Location+.")

# Same-season picture among qualified MLB pitchers this season: who leads, and how the grades relate.
qm = p[(p["level"] == "MLB") & (p["pitches"] >= metrics["min_pitches"])]
cs = qm[["stuff_plus", "loc_plus", "pitching_plus", "rv_plus"]].corr()
N |= {"loc_q_mlb_n": f"{len(qm):,}", "loc_r_stuff_loc": r2(cs.loc["stuff_plus", "loc_plus"]),
      "loc_r_loc_rv": r2(cs.loc["loc_plus", "rv_plus"]), "loc_r_stuff_rv": r2(cs.loc["stuff_plus", "rv_plus"]),
      "loc_r_pitching_rv": r2(cs.loc["pitching_plus", "rv_plus"]),
      "loc_top_mlb": "; ".join(f"{d['name']} ({d['team']}, {d['loc_plus']:.0f})"
                               for _, d in qm.sort_values("loc_plus", ascending=False).head(5).iterrows()),
      "pitching_top_mlb": "; ".join(f"{d['name']} ({d['team']}, {d['pitching_plus']:.0f})"
                                    for _, d in qm.sort_values("pitching_plus", ascending=False).head(5).iterrows())}
if not abs(cs.loc["stuff_plus", "loc_plus"]) < 0.2:
    raise StaleProse("Stuff-or-command article: among qualified MLB pitchers, Stuff+ and Location+ are nearly unrelated.")
if not max(cs.loc["loc_plus", "rv_plus"], cs.loc["stuff_plus", "rv_plus"]) < cs.loc["pitching_plus", "rv_plus"]:
    raise StaleProse("Stuff-or-command article: within a season, Pitching+ tracks results better than either part.")
if not cs.loc["loc_plus", "rv_plus"] > 0:
    raise StaleProse("Stuff-or-command article: within a season, Location+ goes with better results.")
for k in ["loc", "pitching"]:
    if not metrics[f"aaa_mean_{k}_plus_qualified"] < min(100, metrics[f"mlb_mean_{k}_plus_qualified"]):
        raise StaleProse(f"Stuff-or-command article: qualified Triple-A pitchers average below big leaguers on {KIND_WORDS[k]}.")
if not SH["pitching"] > SH["results"]:
    raise StaleProse("Stuff-or-command article: every grade is more reliable within a season than results.")
# Triple-A paragraph: "stuff carried a little, location and results didn't".
if not (AM["stuff"] >= 0.1 and abs(AM["loc"]) < 0.1 and abs(AM["results"]) < 0.1):
    raise StaleProse("Stuff-or-command article: Triple-A Stuff+ carried to MLB a little; Location+ and results didn't.")

# Shape-changes article
M, V = shape_res["metrics"], shape_res["velo_by_pitch_class"]
move = [M[m][d]["persistence"] for m in ("ivb", "hb") for d in ("gain", "loss")]
drift = shape_res["baseline_offseason_drift_sd"]
move_drift = sorted([drift["ivb"], drift["hb"]])
N |= {
    "shape_n": f"{shape_res['n_pitch_types']:,}",
    "shape_pairs": " and ".join(p.replace("->", "→") for p in shape_res["pairs"]),
    "shape_move_lo": pct0(min(move)), "shape_move_hi": pct0(max(move)),
    "shape_velo_gain": pct0(M["velo"]["gain"]["persistence"]),
    "shape_velo_loss": pct0(M["velo"]["loss"]["persistence"]),
    "shape_fb_loss": pct0(V["fastball_loss"]["persistence"]),
    "shape_fb_loss_n": V["fastball_loss"]["n"],
    "shape_nonfb_loss": pct0(V["non_fastball_loss"]["persistence"]),
    "shape_league_velo": f"{sum(shape_res['league_mean_adjustments']['velo_chg'].values()) / len(shape_res['pairs']):.1f}",
    "shape_drift_velo": f"{drift['velo']:.1f}",
    "shape_drift_move": f"{move_drift[0]:.1f}–{move_drift[1]:.1f}",
    "shape_min_pitches": shape_res["min_pitches_per_half"],
    "shape_bootstrap": f"{shape_res['bootstrap_samples']:,}",
}
if not V["non_fastball_loss"]["persistence"] > V["fastball_loss"]["persistence"]:
    raise StaleProse("Shape article says velocity drops on non-fastballs hold more than fastball drops.")
if not M["velo"]["loss"]["persistence"] < min(move):
    raise StaleProse("Shape article says lost velocity holds less than movement changes.")

# Where the shape numbers can be leaned on (REV-22; shape_stability/analysis.py `detail`). Shares print without a percent
# sign, as the article's other shape numbers do; an interval prints as "19% to 61%".
SD = shape_res["detail"]
VC, BP, MC = SD["velo_classes"], SD["by_pair"], SD["movement_by_class"]
ci_pct = lambda c: f"{100 * c[0]:.0f}% to {100 * c[1]:.0f}%"  # noqa: E731
shape_pairs = sorted(BP)
_thin = [f"{p} {k}" for p in shape_pairs for k in ("velo_gain", "velo_loss", "fastball_velo_loss") if BP[p][k]["persistence"] is None] \
    + [f"{m} {c}" for m in ("ivb", "hb") for c in ("fastball", "breaking") if MC[m][c]["persistence"] is None] \
    + [k for k, g in VC.items() if g["persistence"] is None]
if _thin:
    raise StaleProse(f"Shape article cites a persistence for a group now under ten pitch types ({', '.join(_thin)}): rewrite that passage.")
N |= {
    "shape_fb_loss_ci": ci_pct(VC["fastball_loss"]["persistence_ci90"]), "shape_fb_gain_ci": ci_pct(VC["fastball_gain"]["persistence_ci90"]),
    "shape_fb_gain": pct0(VC["fastball_gain"]["persistence"]), "shape_fb_gain_n": VC["fastball_gain"]["n"],
    "shape_nonfb_loss_ci": ci_pct(VC["non_fastball_loss"]["persistence_ci90"]), "shape_nonfb_loss_n": VC["non_fastball_loss"]["n"],
    "shape_fb_loss_mph": f"{abs(VC['fastball_loss']['mean_change']):.1f}", "shape_fb_loss_kept_mph": f"{abs(VC['fastball_loss']['mean_kept']):.1f}",
    "shape_fb_n": f"{SD['fastballs']['n']:,}", "shape_fb_loss_share": f"{100 * SD['fastballs']['big_velo_loss'] / SD['fastballs']['n']:.0f}",
    "shape_big_velo_share": pct0(SD["share_big"]["velo"]), "shape_big_ivb_share": pct0(SD["share_big"]["ivb"]),
    "shape_big_hb_share": pct0(SD["share_big"]["hb"]),
    "shape_ivb_fb": pct0(MC["ivb"]["fastball"]["persistence"]), "shape_ivb_fb_ci": ci_pct(MC["ivb"]["fastball"]["persistence_ci90"]),
    "shape_ivb_fb_n": MC["ivb"]["fastball"]["n"],
    "shape_ivb_brk": pct0(MC["ivb"]["breaking"]["persistence"]), "shape_ivb_brk_ci": ci_pct(MC["ivb"]["breaking"]["persistence_ci90"]),
    "shape_ivb_brk_n": MC["ivb"]["breaking"]["n"],
    "shape_hb_fb": pct0(MC["hb"]["fastball"]["persistence"]), "shape_hb_fb_ci": ci_pct(MC["hb"]["fastball"]["persistence_ci90"]),
    "shape_hb_brk": pct0(MC["hb"]["breaking"]["persistence"]), "shape_hb_brk_ci": ci_pct(MC["hb"]["breaking"]["persistence_ci90"]),
}
for i, pair in enumerate(shape_pairs, 1):
    b = BP[pair]
    N |= {f"shape_pair{i}": pair.replace("->", "→"), f"shape_pair{i}_velo_gain": pct0(b["velo_gain"]["persistence"]),
          f"shape_pair{i}_velo_loss": pct0(b["velo_loss"]["persistence"]),
          f"shape_pair{i}_fb_loss": pct0(b["fastball_velo_loss"]["persistence"]), f"shape_pair{i}_fb_loss_n": b["fastball_velo_loss"]["n"]}
if len(shape_pairs) != 2:
    raise StaleProse("Shape article compares two season pairs by name; the config window has a different number. Rewrite that section.")
if not all(BP[p]["velo_loss"]["persistence"] < BP[p]["velo_gain"]["persistence"] for p in shape_pairs):
    raise StaleProse("Shape article says velocity losses held less than velocity gains in each season pair.")
if not all(BP[p]["fastball_velo_loss"]["persistence"] < BP[p]["velo_gain"]["persistence"] for p in shape_pairs):
    raise StaleProse("Shape article says lost fastball velocity held less than gained velocity in each season pair.")
if not VC["fastball_loss"]["persistence_ci90"][1] < VC["fastball_gain"]["persistence_ci90"][0]:
    raise StaleProse("Shape article says the interval for lost fastball velocity sits below the one for gained fastball velocity.")
if not VC["fastball_loss"]["persistence_ci90"][1] >= VC["non_fastball_loss"]["persistence_ci90"][0]:
    raise StaleProse("Shape article says the fastball and non-fastball loss intervals overlap (good news if they no longer do: rewrite it).")
if not MC["ivb"]["fastball"]["persistence_ci90"][1] < MC["ivb"]["breaking"]["persistence_ci90"][0]:
    raise StaleProse("Shape article says a change in fastball vertical movement holds less than one on a breaking ball (intervals apart).")
if not MC["hb"]["fastball"]["persistence_ci90"][1] >= MC["hb"]["breaking"]["persistence_ci90"][0]:
    raise StaleProse("Shape article says horizontal movement shows no such gap between fastballs and breaking balls (intervals overlap).")

# The two worked examples are pinned to a historical season pair. If that pair ages out of
# the config window, this fails and the paragraph needs new examples.
EXAMPLES = [("ex1", "Cole Ragans", "SL", "2024->2025", "held"), ("ex2", "Ryne Nelson", "SL", "2024->2025", "reverted")]
for key, name, pt, pair, story in EXAMPLES:
    row = sc[(sc["name"] == name) & (sc["pitch_type"] == pt) & (sc["pair"] == pair)]
    if len(row) != 1:
        raise StaleProse(f"Shape article example {name} {pt} {pair} is no longer in the data; pick a new example.")
    r = row.iloc[0]
    held = abs(r["velo_next"] - r["velo2"]) < abs(r["velo_next"] - r["velo1"])
    if held != (story == "held"):
        raise StaleProse(f"Shape article says {name}'s {pt} change {story}; the data disagrees.")
    N |= {f"shape_{key}_h1": f"{r['velo1']:.1f}", f"shape_{key}_h2": f"{r['velo2']:.1f}", f"shape_{key}_next": f"{r['velo_next']:.1f}"}

# Two-week article
H, P_ = tw["hitters"], tw["pitchers"]
pit_pairs = sorted({v["n_pairs"] for v in P_.values()})
N |= {
    "tw_seasons": " and ".join(map(str, tw["seasons"])),
    "tw_block_days": tw["block_days"], "tw_min": tw["min_pa_or_bf"],
    "tw_hit_chase": r2(H["chase_pct"]["r"]), "tw_hit_whiff": r2(H["whiff_pct"]["r"]),
    "tw_hit_xwoba": r2(H["xwoba"]["r"]), "tw_hit_woba": r2(H["woba"]["r"]), "tw_hit_hardhit": r2(H["hard_hit_pct"]["r"]),
    "tw_pit_velo": r2(P_["fb_velo"]["r"]), "tw_pit_k": r2(P_["k_pct"]["r"]), "tw_pit_bb": r2(P_["bb_pct"]["r"]),
    "tw_pit_whiff": r2(P_["whiff_pct"]["r"]),
    "tw_hit_pairs": f"{H['chase_pct']['n_pairs']:,}",
    "tw_pit_pairs": f"{pit_pairs[0]:,}" if len(pit_pairs) == 1 else f"{pit_pairs[0]:,}–{pit_pairs[-1]:,}",
}
if not min(H["chase_pct"]["r"], H["whiff_pct"]["r"]) > H["xwoba"]["r"] > H["woba"]["r"]:
    raise StaleProse("Two-week article ranks chase/whiff above xwOBA above wOBA for hitters.")
if not H["hard_hit_pct"]["r"] > H["xwoba"]["r"]:
    raise StaleProse("Two-week article says hard-hit rate is more stable than xwOBA.")

# Triple-A -> MLB translation article. Carryover = correlation of a Triple-A number with the same number
# in MLB; adjustment = weighted median change; both from the pooled cohort unless named.
TH, TP = TR["hitter"]["cohorts"], TR["pitcher"]["cohorts"]
THm, TPm = TH["pooled"]["metrics"], TP["pooled"]["metrics"]


def pts1(x: float) -> str:
    """Percentage points, signed, 1 decimal."""
    return ("+" if x >= 0 else MINUS) + f"{abs(100 * x):.1f}"


def woba3(x: float) -> str:
    """wOBA-scale change, signed, baseball style (".036")."""
    return ("+" if x >= 0 else MINUS) + f"{abs(x):.3f}".lstrip("0")


def num1(x: float) -> str:
    return ("+" if x >= 0 else MINUS) + f"{abs(x):.1f}"


TR_FMT = {"ev90": num1, "stuff_plus": num1, "loc_plus": num1, "pitching_plus": num1, "rv_plus": num1,
          "xwoba": woba3, "woba": woba3}
N |= {"tr_min_aaa": TR["min_aaa"], "tr_min_mlb": TR["min_mlb"], "tr_boot": f"{TR['bootstrap_samples']:,}",
      "tr_band": f"{TR['band_pct'][1] - TR['band_pct'][0]}%", "tr_cv_folds": TR["cv"]["folds"], "tr_cv_repeats": TR["cv"]["repeats"],
      "tr_season_aaa": TR["seasons"]["aaa_across"], "tr_season_mlb": TR["seasons"]["mlb_across"]}
for side, C in (("h", TH), ("p", TP)):
    for co in ("pooled", "across", "within"):
        N[f"tr_{side}_n_{co}"] = f"{C[co]['n']:,}"
    N[f"tr_{side}_players"] = f"{C['pooled']['players']:,}"
    for m, v in C["pooled"]["metrics"].items():
        N[f"tr_{side}_r_{m}"] = r2(v["carryover_r"])
        N[f"tr_{side}_r_{m}_ci"] = ci_words(*v["carryover_ci90"])
        N[f"tr_{side}_adj_{m}"] = TR_FMT.get(m, pts1)(v["adjustment"])
        N[f"tr_{side}_adj_{m}_ci"] = " to ".join(TR_FMT.get(m, pts1)(x) for x in v["adjustment_ci90"])
        N[f"tr_{side}_out_{m}"] = r2(v["r_with_mlb_outcome"])


# The small-sample line (50-149 PA/BF): what the method note says about it, from the committed constants.
def _half(c: dict, pa: float) -> float:
    r = pa / (pa + c["k"])
    return SMALL["z80"] * (c["base"] + c["slope"] ** 2 * c["talent"] * (1 - r)) ** 0.5


SH_K, SH_X, SH_C = SMALL["hitter"]["k_pct"], SMALL["hitter"]["xwoba"], SMALL["hitter"]["chase_pct"]
N |= {"tr_small_min": SMALL["min_pa"], "tr_small_max": SMALL["max_pa"],
      "tr_small_first_season": min(SMALL["seasons"]["aaa"]), "tr_small_through": SMALL["fitted_through"],
      "tr_small_h_pairs": f"{SH_K['pairs']:,}", "tr_small_p_pairs": f"{SMALL['pitcher']['k_pct']['pairs']:,}",
      "tr_small_h_under": f"{SH_K['pairs_under_150']:,}", "tr_small_p_under": f"{SMALL['pitcher']['k_pct']['pairs_under_150']:,}",
      "tr_small_k_chase": f"{SH_C['k']:.0f}", "tr_small_k_xwoba": f"{SH_X['k']:.0f}",
      "tr_small_band_k_lo": f"{100 * _half(SH_K, SMALL['min_pa']):.1f}", "tr_small_band_k_hi": f"{100 * _half(SH_K, SMALL['max_pa']):.1f}"}
if not SH_C["k"] < SH_X["k"]:
    raise StaleProse("Translation method note: chase rate settles in fewer plate appearances than xwOBA.")
if not _half(SH_K, SMALL["min_pa"]) > _half(SH_K, SMALL["max_pa"]):
    raise StaleProse("Translation method note: the small-sample range is wider at 50 PA than at 149.")
for r in ("SP", "RP"):
    N[f"tr_p_n_{r.lower()}"] = f"{TR['pitcher']['roles'][r]['n']:,}"
N["tr_p_n_swing"] = f"{TR['pitcher']['roles']['Swing_n']:,}"

# Which hitter numbers carry: the three named in the finding must each beat Triple-A wOBA outright
# (interval above wOBA's), and wOBA's own interval must include zero ("carried nothing").
CARRY_H = ["chase_pct", "whiff_pct", "ev90"]
if not all(THm[m]["carryover_ci90"][0] > THm["woba"]["carryover_ci90"][1] for m in CARRY_H):
    raise StaleProse("Translation article: chase, whiff, and EV90 carry to MLB reliably better than Triple-A wOBA.")
if not THm["woba"]["carryover_ci90"][0] <= 0 <= THm["woba"]["carryover_ci90"][1]:
    raise StaleProse("Translation article: Triple-A wOBA carried nothing to MLB wOBA.")
if not min(THm[m]["carryover_r"] for m in CARRY_H) >= 0.7:
    raise StaleProse("Translation article: chase, whiff, and EV90 carried 'almost intact' (r >= 0.7).")
if not THm["xwoba"]["carryover_r"] > THm["woba"]["carryover_r"]:
    raise StaleProse("Translation article: Triple-A xwOBA carried more than Triple-A wOBA.")
# Pitchers: Stuff+ carries best; strikeout rate partly; run value (RV+) nothing.
if not TPm["stuff_plus"]["carryover_r"] == max(v["carryover_r"] for v in TPm.values()):
    raise StaleProse("Translation article: Stuff+ is the pitcher number that carries best.")
if not TPm["stuff_plus"]["carryover_ci90"][0] > TPm["k_pct"]["carryover_ci90"][1]:
    raise StaleProse("Translation article: Stuff+ carries reliably better than strikeout rate.")
if not TPm["rv_plus"]["carryover_ci90"][0] <= 0 <= TPm["rv_plus"]["carryover_ci90"][1]:
    raise StaleProse("Translation article: Triple-A run value (RV+) carried nothing to MLB.")
# "Strikeout rate and hard-hit rate were close behind; walk rate less so. Triple-A xwOBA carried some."
if not (max(THm[m]["carryover_r"] for m in ("k_pct", "hard_hit_pct")) <= min(THm[m]["carryover_r"] for m in CARRY_H)
        and min(THm[m]["carryover_r"] for m in ("k_pct", "hard_hit_pct")) > THm["bb_pct"]["carryover_r"]):
    raise StaleProse("Translation article: hitters' K% and hard-hit rate carry just below chase/whiff/EV90 and above walk rate.")
if not THm["xwoba"]["carryover_ci90"][0] > 0:
    raise StaleProse("Translation article: Triple-A xwOBA carried some (interval above zero).")
# Pitchers: "strikeout, whiff, and walk rate carried partly; run value and xwOBA allowed didn't carry at all".
for m in ("k_pct", "whiff_pct", "bb_pct"):
    if not (0 < TPm[m]["carryover_ci90"][0] and TPm[m]["carryover_r"] < 0.7):
        raise StaleProse(f"Translation article: pitchers' {m} carried partly (above zero, below 0.7).")
if not TPm["xwoba"]["carryover_ci90"][0] <= 0 <= TPm["xwoba"]["carryover_ci90"][1]:
    raise StaleProse("Translation article: pitchers' Triple-A xwOBA allowed carried nothing.")
# "Starters and relievers show the same pattern": Stuff+ carries best and run value nothing, in each role.
for role in ("SP", "RP"):
    RM = TR["pitcher"]["roles"][role]["metrics"]
    if not (RM["stuff_plus"]["carryover_r"] == max(v["carryover_r"] for v in RM.values())
            and RM["rv_plus"]["carryover_ci90"][0] <= 0):
        raise StaleProse(f"Translation article: for {role}s too, Stuff+ carries best and run value doesn't carry.")
# Direction of the level shifts the so-what box names: hitters chase more, whiff more, strike out more,
# walk less, hit the ball less hard; pitchers strike out fewer. Each interval must exclude zero.
SHIFT = [("h", "chase_pct", 1), ("h", "whiff_pct", 1), ("h", "k_pct", 1), ("h", "bb_pct", -1), ("h", "ev90", -1),
         ("h", "hard_hit_pct", -1), ("p", "k_pct", -1), ("p", "whiff_pct", -1)]
for side, m, sign in SHIFT:
    v = (THm if side == "h" else TPm)[m]
    lo, hi = v["adjustment_ci90"]
    if not (lo > 0 if sign > 0 else hi < 0):
        raise StaleProse(f"Translation article: {side} {m} shifts {'up' if sign > 0 else 'down'} from Triple-A to MLB.")
    # Size only, for sentences that carry the direction in a verb ("walk rate fell 3.4 points").
    N[f"tr_{side}_adj_{m}_abs"] = TR_FMT.get(m, pts1)(abs(v["adjustment"])).lstrip("+")

# Pitchers' Stuff+ shift, across seasons vs within one: worded from the two intervals.
sa, sw = TP["across"]["metrics"]["stuff_plus"], TP["within"]["metrics"]["stuff_plus"]
N |= {"tr_p_adj_stuff_across": num1(sa["adjustment"]), "tr_p_adj_stuff_within": num1(sw["adjustment"]),
      "tr_p_adj_stuff_within_ci": " to ".join(num1(x) for x in sw["adjustment_ci90"])}
N["tr_stuff_shift_sentence"] = (
    f"Pitchers who moved up within a season kept about the same Stuff+ in MLB (a shift of {N['tr_p_adj_stuff_within']}, "
    f"interval {N['tr_p_adj_stuff_within_ci']}), while those compared a season apart graded "
    f"{num1(sa['adjustment']).lstrip('+')} points higher. That gap more likely reflects a year of development, and the fact that "
    "pitchers whose stuff improved were the ones who stayed in the majors, than anything about the majors themselves."
    if sw["adjustment_ci90"][0] <= 0 <= sw["adjustment_ci90"][1] and sa["adjustment_ci90"][0] > 0 else
    f"Stuff+ shifted {N['tr_p_adj_stuff_within']} for pitchers who moved up within a season and {N['tr_p_adj_stuff_across']} "
    "for those compared a season apart.")

# What predicts MLB production: cross-validated R², worded from the numbers.
MH, MP = TR["hitter"]["model"], TR["pitcher"]["model"]
SH_, SP_ = TR["hitter"]["model_single"], TR["pitcher"]["model_single"]
best_h = max(SH_, key=SH_.get)
TR_WORDS = {"chase_pct": "chase rate", "zone_swing_pct": "zone swing rate", "zone_contact_pct": "zone contact rate",
            "whiff_pct": "whiff rate", "k_pct": "strikeout rate", "bb_pct": "walk rate", "hard_hit_pct": "hard-hit rate",
            "ev90": "EV90", "xwoba": "xwOBA", "woba": "wOBA", "stuff_plus": "Stuff+", "loc_plus": "Location+",
            "pitching_plus": "Pitching+", "csw_pct": "CSW rate", "rv_plus": "run value (RV+)"}


def pct_r2(x: float) -> str:
    return f"{100 * x:.0f}%" if x >= 0.005 else "none"


N |= {"tr_h_cv_all": pct_r2(MH["all"]["r2"]), "tr_h_cv_results": f"{MH['results_only']['r2']:.3f}".replace("-", MINUS),
      "tr_h_cv_best": pct_r2(SH_[best_h]), "tr_h_cv_best_metric": TR_WORDS[best_h],
      "tr_p_cv_all": f"{MP['all']['r2']:.3f}".replace("-", MINUS), "tr_p_cv_best": f"{max(SP_.values()):.3f}".replace("-", MINUS),
      "tr_p_cv_best_metric": TR_WORDS[max(SP_, key=SP_.get)]}
N["tr_h_cv_sentence"] = (
    f"Triple-A {TR_WORDS[best_h]} alone explained about {N['tr_h_cv_best']} of the differences in MLB xwOBA, out of sample. "
    + (f"All ten Triple-A numbers together explained {N['tr_h_cv_all']}, no more than {TR_WORDS[best_h]} alone. "
       if MH["all"]["r2"] <= SH_[best_h] + 0.01 else f"All ten Triple-A numbers together explained {N['tr_h_cv_all']}. ")
    + ("Triple-A wOBA did worse than guessing the cohort average (cross-validated R² "
       f"{N['tr_h_cv_results']})." if MH["results_only"]["r2"] < 0 else
       f"Triple-A wOBA alone explained {pct_r2(MH['results_only']['r2'])}."))
N["tr_p_cv_sentence"] = (
    f"For pitchers, nothing did: the best single Triple-A number ({N['tr_p_cv_best_metric']}) reached a cross-validated R² of "
    f"{N['tr_p_cv_best']}, and all nine together {N['tr_p_cv_all']}, no better than predicting the cohort average for everyone."
    if max(SP_.values()) < 0.05 and MP["all"]["r2"] < 0.05 else
    f"For pitchers, the best single Triple-A number ({N['tr_p_cv_best_metric']}) reached a cross-validated R² of "
    f"{N['tr_p_cv_best']}, and all nine together {N['tr_p_cv_all']}.")
N["tr_finding_cv"] = (
    f"Even the best Triple-A number explained only about {N['tr_h_cv_best']} of a hitter's MLB xwOBA in his first "
    f"{TR['min_mlb']}+ PA, and nothing predicted a pitcher's MLB run value."
    if max(SP_.values()) < 0.05 and SH_[best_h] < 0.15 else
    f"The best Triple-A number explained about {N['tr_h_cv_best']} of a hitter's MLB xwOBA.")
if not SH_[best_h] > MH["results_only"]["r2"]:
    raise StaleProse("Translation article: the best Triple-A number beats Triple-A wOBA at predicting MLB xwOBA.")
# Band widths quoted in the projection section (80% of the cohort landed inside them).
FH = TR["hitter"]["fits"]
N |= {"tr_band_k": f"{100 * (FH['k_pct']['band'][1] - FH['k_pct']['band'][0]) / 2:.0f}",
      "tr_band_xwoba": f"{(FH['xwoba']['band'][1] - FH['xwoba']['band'][0]) / 2:.3f}".lstrip("0"),
      "tr_slope_xwoba": f"{FH['xwoba']['slope']:.2f}", "tr_slope_chase": f"{FH['chase_pct']['slope']:.2f}"}
if not FH["xwoba"]["slope"] < 0.5 < FH["chase_pct"]["slope"]:
    raise StaleProse("Translation article: xwOBA's translation is heavily regressed (slope < 0.5) while chase's isn't.")

# Pitcher roles and role-aware qualifiers (glossary)
if any(q["Swing"] != q["RP"] for q in QUALIFIERS.values()):
    raise StaleProse("Glossary says relievers and swingmen share a pitch minimum.")
N |= {
    "role_sp_min_share": f"{ROLE_RULES['role_sp_min_share']:.0%}",
    "role_sp_min_starts": ROLE_RULES["role_sp_min_starts"],
    "role_rp_max_share": f"{ROLE_RULES['role_rp_max_share']:.0%}",
    **{f"q_{lvl.lower()}_{r.lower()}": q for lvl, by_role in QUALIFIERS.items() for r, q in by_role.items()},
}

# Rule 5 board article
R5CAL = {k: date.fromisoformat(v) for k, v in section("baseball", "rule5").items()}
AP_MONTH = {1: "Jan.", 2: "Feb.", 3: "March", 4: "April", 5: "May", 6: "June", 7: "July", 8: "Aug.", 9: "Sept.",
            10: "Oct.", 11: "Nov.", 12: "Dec."}
nice = lambda d: f"{AP_MONTH[d.month]} {d.day}"  # noqa: E731  (AP style dates: Nov. 17, June 5)
snap = date.fromisoformat(r5res["snapshot_date"])
qp = r5p[r5p.apply(lambda d: d["pitches"] >= QUALIFIERS["AAA"][d["role"]], axis=1) & r5p["stuff_plus"].notna()]
top_p = qp.sort_values("stuff_plus", ascending=False).head(5)
qh = r5h[r5h["pa"] >= meta["min_pa_qualified"]].copy()
qh["composite"] = qh[[f"{c}_pctl" for c in R5_HIT]].mean(axis=1)
top_h = qh.sort_values("composite", ascending=False).head(5)
if len(top_p) < 5 or len(top_h) < 5:
    raise StaleProse("Rule 5 article names five pitchers and five hitters.")
val = r5res["validation"]
# The draft-day check: what was held, and whether the board had the players who were taken.
r5d = r5draft.summary(R5_PICKS, r5p, r5h)
r5d_known = elig.merge(R5_PICKS[["player_id"]], on="player_id")          # selected players the board's pool covers
r5d_missed = r5d_known[~r5d_known["status"].isin(R5_STATUSES)]
if r5d["date"] != section("baseball", "rule5")["draft_date"]:
    raise StaleProse("The Rule 5 pages describe the draft in sparvi.toml as held: record it with "
                     "baseball/rule5/draft_results.py after it happens, or reword the pages for a draft still to come.")
if r5d["mlb"] or not r5d["aaa"]:
    raise StaleProse("Rule 5 article says the MLB phase was not held and the minor-league phase was.")
if len(r5d_missed):
    raise StaleProse(f"Rule 5 pages call the board the pool as it stood before the draft, but {r5d_missed['name'].iloc[0]} "
                     "was drafted and the eligibility estimate had him off it: say so on the pages.")
taken = lambda d: f"; taken by {d['drafted_by']}" if isinstance(d["drafted_by"], str) else ""  # noqa: E731
if val["agreement"] < 0.8:
    raise StaleProse("Rule 5 method box says the eligibility estimate met the 80% validation target.")
N |= {
    "r5_snapshot": nice(snap), "r5_deadline": nice(R5CAL["protection_deadline"]), "r5_draft": nice(R5CAL["draft_date"]),
    "r5_cba": nice(R5CAL["cba_expires"]),
    "r5_snapshot_after_deadline": "after" if snap > R5CAL["protection_deadline"] else "before",
    "r5_n_pitchers": f"{len(r5p):,}", "r5_n_hitters": f"{len(r5h):,}",
    "r5_n_qual_pitchers": f"{len(qp):,}", "r5_n_qual_hitters": f"{len(qh):,}",
    "r5_n_stuff_100": f"{int((qp['stuff_plus'] >= 100).sum()):,}",
    "r5_top_pitchers": "; ".join(f"{d['name']} ({d['org']}, {d['role']}, Stuff+ {d['stuff_plus']:.0f}{taken(d)})" for _, d in top_p.iterrows()),
    "r5_top_hitters": "; ".join(f"{d['name']} ({d['org']}, {d['position']}, {d['pa']} PA{taken(d)})" for _, d in top_h.iterrows()),
    "r5_draft_n": f"{r5d['aaa'] + r5d['mlb']:,}", "r5_draft_n_known": f"{len(r5d_known):,}",
    "r5_draft_n_board": f"{r5d['board_pitchers'] + r5d['board_hitters']:,}",
    "r5_draft_n_board_p": f"{r5d['board_pitchers']:,}", "r5_draft_n_board_h": f"{r5d['board_hitters']:,}",
    "r5_n_mlb_time": f"{int((r5p['mlb_g'] > 0).sum()):,}",
    "r5_n_likely": f"{int((r5p['status'] == 'Likely eligible').sum() + (r5h['status'] == 'Likely eligible').sum()):,}",
    "r5_n_unknown": f"{int((r5p['status'] == 'Unknown').sum() + (r5h['status'] == 'Unknown').sum()):,}",
    "r5_val_n": val["n"], "r5_val_agree": val["agree"], "r5_val_pct": f"{val['agreement']:.0%}",
    "r5_val_n_pos": val["n_listed_eligible"], "r5_val_n_neg": val["n_listed_not_yet"],
    "r5_n_free_agents": f"{r5res['status_counts'].get('Free agent', 0):,}",
    "r5_n_catchers": f"{int((r5h['pos_group'] == 'C').sum()):,}",
    "r5_n_versatile": f"{int((r5h['n_positions'] >= 2).sum()):,}", "r5_versatile_g": str(r5res["versatile_g"]),
    # Before the deadline the article says the board is preliminary; after it, that the pool is final.
    "r5_prelim_note": (
        f"*Built from {nice(snap)} rosters, after the {nice(R5CAL['protection_deadline'])} protection deadline, "
        "so the eligible pool is set.*") if snap > R5CAL["protection_deadline"] else (
        f"**Preliminary:** built from {nice(snap)} rosters, before the {nice(R5CAL['protection_deadline'])} "
        "protection deadline. Some of these players will be added to 40-man rosters by then."),
    "min_pa_qualified": meta["min_pa_qualified"],
}

# Frozen Stuff+ scale (prior-season qualified MLB pitchers), quoted in the Stuff+ method and leaderboard.
SCALE = read_json(PQ / "scale_reference.json")
N |= {
    "scale_ref_season": SCALE["reference_season"], "scale_ref_n": f"{SCALE['stuff']['n']:,}",
    "scale_ref_min": SCALE["min_pitches"],
    "scale_ref_mean": f"{SCALE['stuff']['mean']:+.3f}".replace("-", MINUS),  # runs per 100 pitches
    "scale_ref_sd": f"{SCALE['stuff']['sd']:.3f}",
    "stuff_mlb_mean_cur": f"{metrics['mlb_mean_stuff_plus_qualified']:.1f}",
}
# Qualified-pool proration at the final Triple-A date (glossary).
aaa_cal = meta["snapshots"]["AAA"]
N |= {"aaa_final_team_games": f"{aaa_cal['team_games'][-1]:.0f}", "aaa_full_season_games": aaa_cal["full_season_games"],
      "aaa_final_qual": f"{max(DBT_VARS['min_qualified_floor'], round(meta['min_bf_qualified'] * min(1, aaa_cal['team_games'][-1] / aaa_cal['full_season_games']))):.0f}"}

# Farm-systems article. The headline is the year-to-year consistency of org scores, worded from the
# intervals so a refresh can't strand a sentence.
FM, FSD = farm["metrics"], farm["sides"]
y0, y1 = (str(y) for y in (farm["seasons"][0], farm["seasons"][-1]))
FKEY = {"stuff_plus": "stuff", "pitching_plus": "pitching", "fb_velo": "velo",
        "chase_pct": "chase", "zone_contact_pct": "zcon", "ev90": "ev90"}
FWORD = {"stuff_plus": "Stuff+", "pitching_plus": "Pitching+", "fb_velo": "fastball velocity",
         "chase_pct": "chase rate", "zone_contact_pct": "zone contact", "ev90": "EV90"}
N |= {"farm_y0": y0, "farm_y1": y1, "farm_min_pitches": farm["min_pitches"], "farm_min_pa": farm["min_pa"],
      "farm_rehab_pitches": farm["rehab_mlb_pitches"], "farm_rehab_pa": farm["rehab_mlb_pa"],
      "farm_boot": f"{farm['bootstrap_samples']:,}",
      "farm_n_orgs": FM["stuff_plus"]["consistency"]["n_orgs"],
      "farm_split_y0": nice(date.fromisoformat(farm["split_dates"][y0])),
      "farm_split_y1": nice(date.fromisoformat(farm["split_dates"][y1]))}
for side, s in (("p", "pitchers"), ("h", "hitters")):
    for y in (y0, y1):
        v = FSD[s][y]
        N |= {f"farm_n_{side}_{y}": f"{v['included']:,}", f"farm_prom_{side}_{y}": f"{v['promoted']:,}",
              f"farm_q1_{side}_{y}": f"{v['first_half_qualified']:,}"}
    N |= {f"farm_ex_multi_{side}": f"{sum(FSD[s][y]['excluded_multi_club'] for y in (y0, y1)):,}",
          f"farm_ex_mlb_{side}": f"{sum(FSD[s][y]['excluded_mlb_first'] for y in (y0, y1)):,}"}
for m, k in FKEY.items():
    c = FM[m]["consistency"]
    N |= {f"farm_r_{k}": r2(c["r"]), f"farm_r_{k}_ci": ci_words(*c["ci90"])}
    for y in (y0, y1):
        N[f"farm_rel_{k}_{y}"] = f"{100 * FM[m]['by_season'][y]['reliability']:.0f}%"
    if "consistency_with_promoted" in FM[m]:
        N[f"farm_sens_{k}"] = r2(FM[m]["consistency_with_promoted"]["r"])
lm = FSD["pitchers"]["league_mean_change"]
N |= {f"farm_league_velo_{y}": f"{lm['fb_velo'][y]:+.2f}".replace("-", MINUS) for y in (y0, y1)}
N |= {f"farm_league_stuff_{y}": f"{lm['stuff_plus'][y]:+.1f}".replace("-", MINUS) for y in (y0, y1)}

confirmed = [m for m in FKEY if FM[m]["consistency"]["ci90"][0] > 0]
best = max(FKEY, key=lambda m: FM[m]["consistency"]["r"])
bc = FM[best]["consistency"]
if not confirmed:
    N["farm_finding_sentence"] = (
        f"None of the six measures showed an org effect that repeated from {y0} to {y1} by more than chance: "
        f"every interval for the year-to-year correlation includes zero. {FWORD[best].capitalize()} came closest "
        f"(r = {r2(bc['r'])}, interval {ci_words(*bc['ci90'])}).")
else:
    N["farm_finding_sentence"] = (
        f"Of six measures, only {' and '.join(FWORD[m] for m in confirmed)} showed an org effect that repeated from "
        f"{y0} to {y1} by more than chance (" + "; ".join(
            f"{FWORD[m]} r = {r2(FM[m]['consistency']['r'])}, interval {ci_words(*FM[m]['consistency']['ci90'])}"
            for m in confirmed) + ").")
sc = FM["stuff_plus"]["consistency"]
N["farm_stuff_sowhat"] = (
    f"**Don't credit or blame a farm system for one season of Stuff+ gains.** An org's {y0} figure said "
    f"{'almost nothing' if abs(sc['r']) < 0.2 else 'little'} about its {y1} figure (r = {r2(sc['r'])}, "
    f"interval {ci_words(*sc['ci90'])})." if sc["ci90"][0] <= 0 else
    f"**One season of Stuff+ gains says something about a farm system.** An org's {y0} figure carried into {y1} "
    f"(r = {r2(sc['r'])}, interval {ci_words(*sc['ci90'])}), though the signal is modest.")
vc = FM["fb_velo"]["consistency"]
if best != "fb_velo":
    raise StaleProse("Farm-systems article says fastball velocity is the measure most consistent by org.")
N["farm_velo_sowhat"] = (
    f"**Velocity is the closest thing to an org trait, and it's still unconfirmed.** Org velocity gains repeated at "
    f"r = {r2(vc['r'])}, but the interval ({ci_words(*vc['ci90'])}) reaches zero. Worth a look at what the top orgs "
    "do, not a ranking to act on." if vc["ci90"][0] <= 0 else
    f"**Velocity is the one org trait that showed up.** Org velocity gains repeated at r = {r2(vc['r'])} "
    f"(interval {ci_words(*vc['ci90'])}), so how an org trains velocity is worth studying.")

# The concrete example: the top and bottom orgs on Stuff+ change in the current season, and where the
# top org ranked the year before.
fs = fo[(fo["metric"] == "stuff_plus")]
cur, prev = fs[fs["season"] == int(y1)].sort_values("score", ascending=False), fs[fs["season"] == int(y0)]
prev_rank = prev.sort_values("raw", ascending=False).reset_index(drop=True)
top, bot = cur.iloc[0], cur.iloc[-1]
rank_of = lambda org: int(prev_rank.index[prev_rank["org"] == org][0]) + 1  # noqa: E731


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


sgn = lambda x: f"{x:+.1f}".replace("-", MINUS)  # noqa: E731
N |= {"farm_top_stuff": f"{top['org']} ({sgn(top['score'])}, interval {sgn(top['lo'])} to {sgn(top['hi'])}, "
                        f"n = {top['n']})",
      "farm_bot_stuff": f"{bot['org']} ({sgn(bot['score'])}, interval {sgn(bot['lo'])} to {sgn(bot['hi'])}, "
                        f"n = {bot['n']})",
      "farm_top_stuff_org": top["org"], "farm_top_stuff_prev_rank": ordinal(rank_of(top["org"])),
      "farm_bot_stuff_org": bot["org"], "farm_bot_stuff_prev_rank": ordinal(rank_of(bot["org"])),
      "farm_top_bot_overlap": ("Even those two intervals overlap." if top["lo"] <= bot["hi"] else
                               f"Those two intervals don't overlap, so within {y1} the gap between them is more "
                               "than sampling noise.")}
N |= {f"farm_med_n_{s[0]}_{y}": f"{FM[m]['by_season'][y]['median_org_n']:.0f}"
      for s, m in (("pitchers", "stuff_plus"), ("hitters", "chase_pct")) for y in (y0, y1)}
rel = [FM[m]["by_season"][y]["reliability"] for m in FKEY for y in (y0, y1)]
N |= {"farm_rel_min": f"{100 * min(rel):.0f}%", "farm_rel_max": f"{100 * max(rel):.0f}%"}
if not max(rel) < 0.6:
    raise StaleProse("Farm-systems article says one season's org scores are mostly noise (signal share under 60%).")

# ---- Free-agent pitchers (baseball/free_agents; article site/baseball/free-agent-pitchers/) -------------
# Point grades come from the published MLB rows (stuff_pitchers.json, written above), so the article always matches
# the leaderboard and player pages; the analysis supplies the game-bootstrap interval widths and the history test.
FA = read_json(ROOT / "baseball" / "free_agents" / "output" / "results.json")
pub = {r["id"]: r for r in read_json(OUT / "stuff_pitchers.json") if r["level"] == "MLB"}
fa_rows = []
for x in FA["pitchers"]:
    pp = pub.get(x["id"])
    if pp is None:
        raise ValueError(f"free agent {x['name']} ({x['id']}) has no published MLB row")
    row = {k: x[k] for k in ("id", "name", "role", "g", "gs", "from_team", "to_team", "date_signed", "pitches")}
    for k in ("stuff", "loc", "pitching"):
        v = pp[f"{k}_plus"]
        row[f"{k}_plus"] = v
        row[f"{k}_lo"], row[f"{k}_hi"] = round(v + x[f"{k}_lo"] - x[f"{k}_plus"], 1), round(v + x[f"{k}_hi"] - x[f"{k}_plus"], 1)
    row["rv_plus"] = pp["rv_plus"]
    row["gap"] = round(pp["rv_plus"] - pp["pitching_plus"], 1)
    row["flag"] = "trailed" if row["gap"] <= -FA["history"]["gap"] else "ahead" if row["gap"] >= FA["history"]["gap"] else ""
    fa_rows.append(row)
write_json(OUT / "free_agents.json", {"season": FA["season"], "pulled_on": FA["pulled_on"], "min_pitches": FA["min_pitches"],
                                      "history": FA["history"], "pitchers": fa_rows})
H = FA["history"]
link = lambda r: f"[{r['name']}](/baseball/player.html?id={r['id']})"  # noqa: E731
trailed = sorted((r for r in fa_rows if r["flag"] == "trailed"), key=lambda r: r["gap"])
ahead = sorted((r for r in fa_rows if r["flag"] == "ahead"), key=lambda r: -r["gap"])
gapnote = lambda r: f"{link(r)} (Pitching+ {r['pitching_plus']:.0f}, RV+ {r['rv_plus']:.0f})"  # noqa: E731
by_stuff = sorted(fa_rows, key=lambda r: -r["stuff_plus"])
sp = sorted((r for r in fa_rows if r["role"] == "SP"), key=lambda r: -r["pitching_plus"])
sgn = lambda v: f"{v:+.1f}".replace("-", "−")  # noqa: E731
N.update({
    "fa_n": str(len(fa_rows)), "fa_min_pitches": str(FA["min_pitches"]), "fa_season": str(FA["season"]),
    "fa_n_signed": str(sum(1 for r in fa_rows if r["to_team"])), "fa_gap": str(H["gap"]),
    "fa_n_trailed": str(len(trailed)), "fa_n_ahead": str(len(ahead)),
    "fa_trailed_names": "; ".join(map(gapnote, trailed[:4])), "fa_ahead_names": "; ".join(map(gapnote, ahead[:4])),
    "fa_top_stuff": "; ".join(f"{link(r)} ({r['stuff_plus']:.0f}, interval {r['stuff_lo']:.0f} to {r['stuff_hi']:.0f})" for r in by_stuff[:3]),
    "fa_top_sp": f"{link(sp[0])} (Pitching+ {sp[0]['pitching_plus']:.0f}, interval {sp[0]['pitching_lo']:.0f} to {sp[0]['pitching_hi']:.0f})",
    "fa_n_sp": str(sum(r["role"] == "SP" for r in fa_rows)), "fa_n_rp": str(sum(r["role"] == "RP" for r in fa_rows)),
    "fa_h_n": str(H["n"]), "fa_h_prev": str(H["seasons"][0]), "fa_h_cur": str(H["seasons"][1]),
    "fa_h_trailed_n": str(H["trailed"]["n"]), "fa_h_trailed_change": sgn(H["trailed"]["change"]),
    "fa_h_trailed_ci": f"{sgn(H['trailed']['ci90'][0])} to {sgn(H['trailed']['ci90'][1])}",
    "fa_h_ahead_n": str(H["ahead"]["n"]), "fa_h_ahead_change": sgn(H["ahead"]["change"]),
    "fa_h_ahead_ci": f"{sgn(H['ahead']['ci90'][0])} to {sgn(H['ahead']['ci90'][1])}",
    "fa_h_close_change": sgn(H["close"]["change"]),
    "fa_h_coef_pitching": f"{H['coef_pitching']:.2f}", "fa_h_coef_results": f"{H['coef_results']:.2f}",
})
fa_day = date.fromisoformat(FA["pulled_on"])
N["fa_pulled"] = f"{fa_day:%B} {fa_day.day}, {fa_day.year}"
# Claims the free-agent article makes. If one stops holding, rewrite the sentence.
if not H["trailed"]["ci90"][0] > 0:
    raise StaleProse("Free-agent article: 'pitchers whose results trailed Pitching+ improved the next season' (interval above zero) no longer holds.")
if not H["ahead"]["ci90"][1] < 0:
    raise StaleProse("Free-agent article: 'pitchers whose results ran ahead of Pitching+ fell back the next season' (interval below zero) no longer holds.")
if not H["coef_pitching"] > H["coef_results"]:
    raise StaleProse("Free-agent article: 'last season's Pitching+ carried into the next season more than last season's results' no longer holds.")
if not (trailed and ahead and sp):
    raise StaleProse("Free-agent article: the lists of free agents whose results trailed or ran ahead (and the top starter) are empty.")

# ---- Free-agent hitters (baseball/free_agents/hitters.py; article site/baseball/free-agent-hitters/) -------------
# wOBA and xwOBA from the Statcast pitch files (the site publishes no MLB hitter lines, so there is nothing to match);
# hitters.py checked both against Baseball Savant's leaderboard. A hitter links to his player page only if he has one.
FAH = read_json(ROOT / "baseball" / "free_agents" / "output" / "hitters.json")
urls = read_json(OUT / "player_urls.json")
fah_rows = [{**{k: x[k] for k in ("id", "name", "position", "from_team", "to_team", "date_signed", "pa", "games", "woba", "xwoba",
                                  "xwoba_lo", "xwoba_hi", "gap", "gap_lo", "gap_hi")},
             "flag": x["flag"] or "", "page": str(x["id"]) in urls} for x in FAH["hitters"]]
write_json(OUT / "free_agent_hitters.json", {"season": FAH["season"], "pulled_on": FAH["pulled_on"], "min_pa": FAH["min_pa"],
                                             "league_gap": FAH["league_gap"][str(FAH["season"])], "gap": FAH["history"]["gap"],
                                             "hitters": fah_rows})
HH, G3 = FAH["history"], FAH["history"]["groups"]
pts = lambda v: f"{1000 * v:+.0f}".replace("-", "−")  # noqa: E731   thousandths of wOBA, signed
apts = lambda v: f"{abs(1000 * v):.0f}"  # noqa: E731                 thousandths, unsigned
pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
three = lambda v: f"{v:.3f}".lstrip("0")  # noqa: E731                 .338
hlink = lambda r: f"[{r['name']}](/baseball/player.html?id={r['id']})" if r["page"] else r["name"]  # noqa: E731
hnote = lambda r: f"{hlink(r)} ({three(r['woba'])} wOBA, {three(r['xwoba'])} xwOBA{'' if not r['to_team'] else ', since signed'})"  # noqa: E731
h_trailed = sorted((r for r in fah_rows if r["flag"] == "trailed"), key=lambda r: (r["to_team"] is not None, r["gap"]))
h_ahead = sorted((r for r in fah_rows if r["flag"] == "ahead"), key=lambda r: (r["to_team"] is not None, -r["gap"]))
h_best = [r for r in sorted(fah_rows, key=lambda r: -r["xwoba"]) if not r["to_team"]]
day = date.fromisoformat(FAH["pulled_on"])
sc = FAH["savant_check"]
N.update({
    "fah_n": str(len(fah_rows)), "fah_n_unsigned": str(sum(1 for r in fah_rows if not r["to_team"])),
    "fah_n_list": str(FAH["n_list_hitters"]), "fah_min_pa": str(FAH["min_pa"]), "fah_season": str(FAH["season"]),
    "fah_pulled": f"{day:%B} {day.day}, {day.year}", "fah_gap": apts(HH["gap"]),
    "fah_league_gap": pts(FAH["league_gap"][str(FAH["season"])]),
    "fah_n_trailed": str(len(h_trailed)), "fah_n_ahead": str(len(h_ahead)),
    "fah_trailed_names": "; ".join(map(hnote, h_trailed)), "fah_ahead_names": "; ".join(map(hnote, h_ahead)),
    "fah_best_unsigned": "; ".join(f"{hlink(r)} ({three(r['xwoba'])}, interval {three(r['xwoba_lo'])} to {three(r['xwoba_hi'])})" for r in h_best[:3]),
    "fah_h_pairs": f"{HH['pairs']:,}", "fah_h_hitters": str(HH["hitters"]),
    "fah_h_first": str(HH["first_season"]), "fah_h_last": str(HH["last_season"]),
    "fah_h_gap_sd": apts(HH["gap_sd"]),
    "fah_h_trailed_n": str(G3["trailed"]["n"]), "fah_h_trailed_gap": apts(G3["trailed"]["gap"]),
    "fah_h_trailed_change": pts(G3["trailed"]["change"]), "fah_h_trailed_gain": apts(G3["trailed"]["change"]),
    "fah_h_trailed_ci": f"{pts(G3['trailed']['change_ci90'][0])} to {pts(G3['trailed']['change_ci90'][1])}",
    "fah_h_trailed_rec": pct(G3["trailed"]["recovered"]),
    "fah_h_trailed_rec_ci": f"{pct(G3['trailed']['recovered_ci90'][0])} to {pct(G3['trailed']['recovered_ci90'][1])}",
    "fah_h_ahead_n": str(G3["ahead"]["n"]), "fah_h_ahead_gap": apts(G3["ahead"]["gap"]),
    "fah_h_ahead_change": pts(G3["ahead"]["change"]),
    "fah_h_ahead_ci": f"{pts(G3['ahead']['change_ci90'][0])} to {pts(G3['ahead']['change_ci90'][1])}",
    "fah_h_ahead_rec": pct(G3["ahead"]["recovered"]),
    "fah_h_ahead_rec_ci": f"{pct(G3['ahead']['recovered_ci90'][0])} to {pct(G3['ahead']['recovered_ci90'][1])}",
    "fah_h_close_n": f"{G3['close']['n']:,}", "fah_h_close_change": pts(G3["close"]["change"]),
    "fah_h_coef_woba": f"{HH['coef_woba']:.2f}",
    "fah_h_coef_woba_ci": f"{HH['coef_woba_ci90'][0]:.2f} to {HH['coef_woba_ci90'][1]:.2f}".replace("-", "−"),
    "fah_h_coef_xwoba": f"{HH['coef_xwoba']:.2f}",
    "fah_h_coef_xwoba_ci": f"{HH['coef_xwoba_ci90'][0]:.2f} to {HH['coef_xwoba_ci90'][1]:.2f}",
    "fah_sv_x_p95": three(max(c["xwoba_p95_abs"] for c in sc.values())),
    "fah_sv_w_corr": f"{min(c['woba_rank_corr'] for c in sc.values()):.3f}",
    "fah_sv_w_diff": f"{apts(min(c['woba_mean_diff'] for c in sc.values()))} to {apts(max(c['woba_mean_diff'] for c in sc.values()))}",
    "fah_sv_seasons": " and ".join(sorted(sc)),
})
# Claims the free-agent hitters article makes. If one stops holding, rewrite the sentence.
if not G3["trailed"]["change_ci90"][0] > 0:
    raise StaleProse("Free-agent hitters: 'hitters whose wOBA trailed their xwOBA gained the next season' (interval above zero) no longer holds.")
if not G3["ahead"]["change_ci90"][1] < 0:
    raise StaleProse("Free-agent hitters: 'hitters whose wOBA ran ahead of their xwOBA fell back' (interval below zero) no longer holds.")
if not G3["trailed"]["recovered_ci90"][0] > 0.5:
    raise StaleProse("Free-agent hitters: 'more than half of the gap came back' (interval above 50%) no longer holds.")
if not HH["coef_woba_ci90"][0] < 0 < HH["coef_woba_ci90"][1]:
    raise StaleProse("Free-agent hitters: 'last season's wOBA added nothing measurable once xwOBA was known' (interval spans zero) no longer holds.")
if not HH["coef_xwoba_ci90"][0] > HH["coef_woba_ci90"][1]:
    raise StaleProse("Free-agent hitters: 'xwOBA carried far more weight than wOBA' no longer holds.")
if not 0.4 <= HH["coef_xwoba"] <= 0.65:
    raise StaleProse("Free-agent hitters: 'next season sits about halfway between xwOBA and the league average' no longer holds.")
if not G3["trailed"]["recovered_ci90"][1] < 1:
    raise StaleProse("Free-agent hitters: 'the gap does not close fully for hitters who trailed' (interval below 100%) no longer holds.")
if not (h_trailed and h_ahead and h_best):
    raise StaleProse("Free-agent hitters: the lists of hitters whose results trailed or ran ahead (or the unsigned bats) are empty.")

# ---- Triple-A grades at altitude (baseball/altitude; article site/baseball/triple-a-altitude/) -----------
# The analysis runs by hand (it grades a Triple-A season twice) and supplies each pitcher's change; the adjusted grade
# shown is his published Stuff+ plus that change, so the article matches the board and the leaderboard.
from baseball.altitude import page_data as ALT  # noqa: E402

alt_data, alt_numbers = ALT.build(read_json(HERE / "altitude" / "output" / "results.json"), read_json(OUT / "stuff_pitchers.json"),
                                  read_json(OUT / "rule5_pitchers.json"),
                                  {r["club"]: r["club_name"] for r in read_json(OUT / "farm_orgs.json")})
write_json(OUT / "altitude.json", alt_data)
N.update(alt_numbers)

# Seed sensitivity of the bagged pitch-quality models (pitch_quality/stability.py, v2.0.0), for the method notes.
STAB = read_json(PQ / "stability.json")
N.update({"stab_n": str(STAB["n"]), "stab_min_pitches": str(STAB["min_pitches"]),
          "stab_stuff_mean": f"{STAB['stuff_plus']['mean_abs']:.1f}", "stab_stuff_max": f"{STAB['stuff_plus']['max']:.1f}",
          "stab_pitching_mean": f"{STAB['pitching_plus']['mean_abs']:.1f}", "stab_pitching_max": f"{STAB['pitching_plus']['max']:.1f}",
          "stab_loc_mean": f"{STAB['loc_plus']['mean_abs']:.1f}", "stab_loc_max": f"{STAB['loc_plus']['max']:.1f}"})
if not (STAB["stuff_plus"]["mean_abs"] < 1 and STAB["pitching_plus"]["mean_abs"] < 1):
    raise StaleProse("Stuff+/Pitching+ method notes: 'retraining with another seed moves a pitcher's grade by well under a point "
                     "on average' no longer holds.")
write_numbers("baseball", N, source="baseball/export_site_data.py")
