"""VAULT-1: the one reading of the sealed season (2026), and nothing else in the repository reads it.

    python -m cfb.research.vault --as-of 2026-12-03 --games-through 2026-11-28   # the opening: an Actions run on main
    python -m cfb.research.vault --as-of 2027-02-01 --games-through 2027-01-25 --rescore     # the registered second score
    python -m cfb.research.vault --as-of 2025-12-08 --rehearse                   # the same code on 2025, which is not sealed

What an opening does, in this order, and it stops at the first step that does not hold:

1. Reads the registered candidates from the three cards (`backtest.vault.candidates`). Every one must carry the sha256
   of its frozen predictions.
2. Fetches each frozen file from the private bucket and checks its hash. No outcome has been read yet.
   The games on file must reach `--games-through` (the last regular-season game, as amended on Dec 3 2026; the final for the rescore):
   a runner whose data stops short of it would spend the one opening on part of the season.
3. Writes the opening's record to the bucket, where an object is never overwritten: a second opening is refused. (The
   rescore after the final has its own record and needs the first to exist.)
4. Scores the published versions on the sealed season with their own registered tests: the card's module, fold 2026,
   outcomes as of the opening date, `backtest.runner`'s own evaluation and gate.
5. Scores each candidate against its registered gate from its frozen file:
   - profile and fit, under their cards: the frozen prediction takes the place of the published version's in the
     card's own rows, and the published version becomes a baseline (G-CAND). The share of the card's rows that have
     a frozen prediction is checked before anything is scored.
   - share and stay, the component tests: the research outcomes of the season, read through a loader whose seal is
     this opening's date.
6. Writes `cfb/research/output/vault_<season>_<first|final>.json`: aggregates only.

Read before the season is finished, a season's rows are served by the date each became public: games played by the
opening date, September rosters. Season-total tables the source dates at the season's end (box-score season lines) are
not served yet, so "was on a team" rests on rosters and play-by-play at the first score and on the full rule at the
rescore. The rehearsal measures what that changes on 2025.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import os
from contextlib import contextmanager

import numpy as np
import pandas as pd
import yaml

from cfb.research import search as S
from cfb.research import store, targets
from cfb.research.loader import ResearchLoader
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output"
SEASON = targets.VAULT
CARD = {"profile": "player_profile", "fit": "system_fit", "share": "player_projection", "stay": "player_projection"}
MODEL = {"profile": "cfb_player_profile", "fit": "cfb_system_fit", "projection": "cfb_player_projection"}
RECORD = "vault/cfbm/openings/{season}_{which}.json"
RESULT = "vault/cfbm/openings/{season}_{which}_result.json"        # the aggregate file of a finished opening, stored once
RESUME = "vault/cfbm/openings/{season}_{which}_resume_{n}.json"    # one per resumed attempt, with its reason
MIN_REASON = 20                                                    # characters: a resume says what happened
FIT_MIN_COVERAGE = 0.80            # registered in the fit candidate's entry (Dec 2 2026)
# A candidate judged under its card: the column of the card's rows that is the frozen file's segment, and the least
# share of the card's rows that must have a frozen prediction.
UNDER_CARD = {"profile": ("feature", 0.99), "fit": ("group", FIT_MIN_COVERAGE)}
COMPONENT = {"share": "y_share", "stay": "y_stay"}
YARDS_MIN_COVERAGE = 0.80          # registered in the yards entry (Dec 6 2026)
# The yards test's reading against the opening's, by the published projection's own test: the rows within 1% and the
# score within 0.005 (the same games read from a later pull can differ by a restated play; a different season cannot
# pass for the same one). The dated loader is what fixes the games; this is the check that it did.
SAME_READING = {"rows": 0.01, "point": 0.005}


class NotTheSameReading(RuntimeError):
    pass
BOOT, SEED = 2000, 7               # the cards' bootstrap and seed


class NotFrozen(RuntimeError):
    pass


class AlreadyOpened(RuntimeError):
    pass


# ---- 1 and 2: the registered candidates and their frozen files ---------------------------------------------------------
def registered(root=ROOT) -> dict[str, dict]:
    """problem -> its registered entry, from the cards. Every entry must name its frozen file."""
    out = {}
    for problem, card in CARD.items():
        block = yaml.safe_load((root / f"models/cfb/{card}/card.yml").read_text(encoding="utf-8"))["backtest"]
        entry = next((c for c in block["vault"].get("candidates", []) if c["problem"] == problem), None)
        if entry is None:
            raise NotFrozen(f"{problem}: no candidate is registered in models/cfb/{card}/card.yml")
        f = entry.get("frozen")
        if not isinstance(f, dict) or len(str(f.get("sha256", ""))) != 64 or not f.get("object"):
            raise NotFrozen(f"{problem}: the candidate has no frozen file in its block; nothing is opened before every candidate has one")
        out[problem] = entry
    return out


def frozen_file(entry: dict, bucket) -> pd.DataFrame:
    """A candidate's predictions, as stored: the bytes must hash to what its block registered."""
    f = entry["frozen"]
    data = bucket.get(f["object"])
    if data is None:
        raise NotFrozen(f"{entry['problem']}: {f['object']} is not in the bucket")
    if S.sha256(data) != f["sha256"]:
        raise NotFrozen(f"{entry['problem']}: {f['object']} does not hash to the sha256 registered in the card")
    return parsed(data, entry["problem"], f.get("rows"))


def parsed(data: bytes, problem: str, rows: int | None = None) -> pd.DataFrame:
    """A frozen file's bytes as the opening reads them: one prediction per entity and segment, none missing."""
    d = pd.read_csv(io.BytesIO(data), dtype={"entity": str, "segment": str})
    if d.duplicated(["entity", "segment"]).any() or d["prediction"].isna().any() or (rows is not None and len(d) != rows):
        raise NotFrozen(f"{problem}: the stored file is not the registered predictions (rows, duplicates or a missing value)")
    return d


def games_on_file(season: int, as_of: pd.Timestamp) -> dict:
    """How far the season's finished games on this machine run, by kickoff date (US Eastern), among games that kicked
    off before `as_of`. Schedule facts only: no score and no player is read."""
    g = pd.read_parquet(ROOT / "data" / "raw" / "cfb" / f"games_{season}.parquet", columns=["startDate", "completed"])
    when = pd.to_datetime(g["startDate"], utc=True)
    done = when[g["completed"].fillna(False).to_numpy(bool) & (when.dt.tz_localize(None) < pd.Timestamp(as_of)).to_numpy()]
    if done.empty:
        return {"completed_games": 0, "last": None}
    return {"completed_games": int(len(done)), "last": str(done.max().tz_convert("America/New_York").date())}


# ---- 3: the record --------------------------------------------------------------------------------------------------
def record_opening(bucket, season: int, which: str, as_of: pd.Timestamp, entries: dict[str, dict]) -> dict:
    """Write the opening's record, never over one that exists. `which` is "first" or "final"; the final needs the first."""
    key = RECORD.format(season=season, which=which)
    if which.endswith("final") and bucket.get(RECORD.format(season=season, which=which[:-5] + "first")) is None:
        raise AlreadyOpened(f"season {season} has no first opening on record; the rescore comes after it")
    rec = {"season": season, "which": which, "as_of": str(as_of.date()), "code": os.environ.get("GITHUB_SHA", ""),
           "run": os.environ.get("GITHUB_RUN_ID", ""), "frozen": {p: e["frozen"]["sha256"] for p, e in sorted(entries.items())}}
    from ingest.common.snapshots import SnapshotExists
    try:
        bucket.put_new(key, (json.dumps(rec, sort_keys=True) + "\n").encode("utf-8"))
    except SnapshotExists:
        done = bucket.get(RESULT.format(season=season, which=which)) is not None
        raise AlreadyOpened(f"{key} exists: season {season} has had its {which} opening, and it has exactly one"
                            + ("" if done else " (it has no result on record: an opening that died is resumed with --resume and a reason)")) from None
    return {**rec, "object": key}


def resume_opening(bucket, season: int, which: str, as_of: pd.Timestamp, entries: dict[str, dict], reason: str) -> dict:
    """An opening that was recorded and died before its result (a lost runner, an error in the scoring code) is run
    again under the same record (VAULT-RESUME, Matt, Dec 2 2026). Allowed only while no result is stored, with the same
    frozen files and the same date as the record; each resumed attempt is written to the bucket with its reason, its
    commit and its run, never over another, and travels in the result. The frozen files and the date fix the score,
    so a resumed opening reads what the first attempt would have; what the record cannot show is whether anyone saw a
    partial log first, which is why the reason is required and kept."""
    first = bucket.get(RECORD.format(season=season, which=which))
    if first is None:
        raise AlreadyOpened(f"season {season} has no {which} opening on record: there is nothing to resume")
    if bucket.get(RESULT.format(season=season, which=which)) is not None:
        raise AlreadyOpened(f"season {season}'s {which} opening has its result on record: it is read with --recover, not opened again")
    rec = json.loads(first)
    now = {p: e["frozen"]["sha256"] for p, e in sorted(entries.items())}
    if rec["frozen"] != now or rec["as_of"] != str(pd.Timestamp(as_of).date()):
        raise AlreadyOpened(f"the opening on record is for {rec['as_of']} and its own frozen files; a resume keeps both (asked: {pd.Timestamp(as_of).date()})")
    if len(reason.strip()) < MIN_REASON:
        raise AlreadyOpened(f"a resume states what happened to the first attempt, in at least {MIN_REASON} characters")
    from ingest.common.snapshots import SnapshotExists
    earlier, n = [], 1
    while (b := bucket.get(RESUME.format(season=season, which=which, n=n))) is not None:
        earlier.append(json.loads(b))
        n += 1
    att = {"n": n, "reason": reason.strip(), "code": os.environ.get("GITHUB_SHA", ""), "run": os.environ.get("GITHUB_RUN_ID", ""),
           "first_code": rec.get("code", ""), "first_run": rec.get("run", "")}
    try:
        bucket.put_new(RESUME.format(season=season, which=which, n=n), (json.dumps(att, sort_keys=True) + "\n").encode("utf-8"))
    except SnapshotExists:
        raise AlreadyOpened(f"resume {n} of season {season}'s {which} opening was recorded by another run just now") from None
    return {**rec, "object": RECORD.format(season=season, which=which), "resumed": [*earlier, att]}


def store_result(bucket, season: int, which: str, data: bytes) -> str:
    """The finished opening's aggregate file, stored once: from here the opening has its result and cannot be resumed.
    A runner lost after this point loses nothing (`--recover` writes the stored file out again)."""
    key = RESULT.format(season=season, which=which)
    bucket.put_new(key, data)
    if bucket.get(key) != data:
        raise RuntimeError(f"{key} did not read back as written")
    return key


# ---- 4: the published versions, by their own registered tests ------------------------------------------------------------
def champion(model: str, season: int, as_of: pd.Timestamp, loader=None) -> tuple[pd.DataFrame, dict, dict]:
    """(scored rows, the card's block, the timestamp audit) for the published version on `season`: the card's module on
    the one fold, outcomes as of `as_of`. Row-level: the caller keeps only what `evaluate` makes of it."""
    from backtest import runner
    from backtest.asof import Loader
    from backtest.splits import season_folds
    from sparvi import registry
    spec = registry.get(model).card["backtest"]
    s = spec["splits"]
    fold = season_folds(season, season, s.get("train_window"), s.get("decision", "03-01"), s.get("predictor_lag", 1), s.get("train_until"),
                        s.get("resolve"), s.get("first_train"))[0]
    fold = dataclasses.replace(fold, resolve_after=pd.Timestamp(as_of))
    mod = runner.load_module(spec["module"])
    loader = loader or Loader()
    pred, audit = runner.fold_predictions(mod, loader, fold)
    if model == MODEL["fit"]:
        df = pred.merge(fit_year_one(loader, season), on="entity_id", how="inner").assign(fold=season)
    else:
        df = runner.score_fold(mod, loader, fold, pred)
    return df, spec, {k: str(v) if isinstance(v, pd.Timestamp) else v for k, v in audit.items()}


def fit_year_one(loader, t: int) -> pd.DataFrame:
    """The fit card's registered outcome for window t, from season t alone: a signee's year-one share of the destination's
    work. The card's module reads it together with the two-year label, which needs season t + 1; on the sealed season
    there is no such season yet, and the primary metric uses year one only."""
    from cfb.fit import model as M
    lab = M.cohort_labels(loader, t, t, M.done(t))
    lab = lab[lab["prev_id"].notna()].copy()
    conf_t = M.season(loader, t, M.done(t))["conf"]
    lab = lab[lab["team_to"].isin(set(conf_t))]
    lab["entity_id"] = str(t) + "|" + lab["prev_id"].astype(str) + "|" + lab["team_to"]
    return pd.DataFrame({"entity_id": lab["entity_id"], "y": lab["share"].fillna(0.0).astype(float)}).drop_duplicates("entity_id")


def judged(df: pd.DataFrame, spec: dict) -> dict:
    from backtest import runner
    ev = runner.evaluate(df, spec)
    return {"evaluation": ev, "gate": runner.gate_all(ev, spec["pass_gate"])}


# ---- 5a: a candidate under its card ------------------------------------------------------------------------------------
def under_card(df: pd.DataFrame, spec: dict, entry: dict, frozen: pd.DataFrame, key: pd.Series, min_coverage: float) -> dict:
    """The candidate judged by the card's own test on the card's rows: `key` gives each scored row's key in the frozen
    file ("entity|segment"). The published version's prediction becomes the baseline `champion`. Coverage (the share
    of the card's rows that have a frozen prediction) is settled before any score is computed."""
    have = frozen.assign(_k=frozen["entity"] + "|" + frozen["segment"]).set_index("_k")["prediction"]
    cand = key.map(have)
    coverage = float(cand.notna().mean()) if len(df) else 0.0
    out = {"rows_in_the_cards_test": int(len(df)), "rows_with_a_frozen_prediction": int(cand.notna().sum()), "coverage": round(coverage, 4),
           "min_coverage": min_coverage}
    if coverage < min_coverage:
        return {**out, "run": False, "passed": False, "reason": f"coverage {coverage:.1%} is under {min_coverage:.0%}: reported as not run"}
    d = df[cand.notna().to_numpy()].assign(champion=lambda x: x["point"])
    d["point"] = cand[cand.notna()].to_numpy(float)
    gate = {k: v for k, v in entry["pass_gate"].items() if k in ("beats_baseline", "min_skill", "ci_excludes_zero", "each_segment")}
    spec2 = {**spec, "baselines": list(entry["baselines"]), "pass_gate": gate}
    res = judged(d.reset_index(drop=True), spec2)
    return {**out, "run": True, "passed": bool(res["gate"]["passed"]), **res}


# ---- 5b: the component tests ------------------------------------------------------------------------------------------
@contextmanager
def opened(season: int, as_of: pd.Timestamp, loader: ResearchLoader | None = None):
    """A research context that may read `season` as of `as_of`: the loader's seal is this date, the season's blocks are
    read as of it and kept apart from the finished seasons' cache, and the outcomes module accepts the season. Outside
    this block everything is sealed as before. `loader`: a research loader of the caller's (cfb/research/serve.py reads
    a window as it stood before any destination was known); its seal is set here like any other's."""
    loader = loader or ResearchLoader()
    loader.seal = pd.Timestamp(as_of)
    store.EARLY_BLOCK[season] = pd.Timestamp(as_of)
    cache = None if store.CACHE is None else store.CACHE.parent / f"{store.CACHE.name}_opened_{pd.Timestamp(as_of).date()}"
    try:
        yield store.Ctx(loader=loader, cache_dir=cache, vault_open=True)
    finally:
        store.EARLY_BLOCK.pop(season, None)


class WithoutResearchPull(ResearchLoader):
    """A season as the 2026 opening held it. The research pull (ingest/cfb/extra.py: box scores by game, FCS games and
    rosters, game-level and team-level tables) never requests a season while it is sealed, so on December 3, 2026 the
    runner held none of its tables for 2026. The rehearsals on 2025 held them for 2025, served by date. This loader
    hides them for one season, so a rehearsal can read that season as the opening read 2026."""
    season: int = 0

    def _hidden(self, table: str) -> bool:
        return table.startswith("extra_") and table.endswith(f"_{self.season}")

    def has(self, table: str) -> bool:
        return not self._hidden(table) and super().has(table)

    def load(self, table: str, as_of, columns: list[str] | None = None) -> pd.DataFrame:
        if self._hidden(table):
            raise KeyError(f"{table} is hidden: season {self.season} is read without the research pull's tables")
        return super().load(table, as_of, columns)


def outcomes_as_opened(season: int, as_of: pd.Timestamp) -> pd.DataFrame:
    """A finished season's outcomes read as of `as_of` without the research pull's tables for it: what the opening's
    code had for 2026. Its blocks are made without them too, in a cache of their own."""
    loader = WithoutResearchPull()
    loader.season = season
    with opened(season, as_of, loader) as ctx:
        ctx.vault_open = False                      # the season is not sealed: the ordinary rule serves it
        if ctx.cache_dir is not None:
            ctx.cache_dir = ctx.cache_dir.parent / f"{ctx.cache_dir.name}_without_research_pull"
        return targets.outcomes(ctx, season)


def component(entry: dict, frozen: pd.DataFrame, y: pd.Series, season: int) -> dict:
    """A component test: rank correlation within position group, the candidate against each registered baseline, players
    resampled. `y` is the outcome by player; a player with none is not scored."""
    rows = frozen.assign(y=frozen["entity"].map(y), season=season)
    rows = rows[rows["y"].notna()].reset_index(drop=True)
    if rows.empty:
        return {"rows_frozen": int(len(frozen)), "rows_scored": 0, "baselines": {}, "passed": False}
    f = rows["prediction"].to_numpy(float)
    rng = np.random.default_rng(SEED)
    out = {"rows_frozen": int(len(frozen)), "rows_scored": int(len(rows)), "within": round(S.within(rows, f), 4), "pooled": round(S.spearman(f, rows["y"].to_numpy(float)), 4),
           "baselines": {}}
    for b in entry["baselines"]:
        v = rows[b].to_numpy(float)
        out["baselines"][b] = {"within": round(S.within(rows, v), 4), "edge": S.paired(rows, f, v, rng, boot=BOOT, by="within")}
    out["passed"] = bool(len(rows)) and all(x["edge"]["ci90"][0] > 0 for x in out["baselines"].values())
    return out


def candidate_under_card(name: str, df: pd.DataFrame, spec: dict, entry: dict, frozen: pd.DataFrame) -> dict:
    """`under_card` with the problem's own key and minimum: the one way the opening and its dress rehearsal call it."""
    segment, least = UNDER_CARD[name]
    return under_card(df, spec, entry, frozen, df["player"].astype(str) + "|" + df[segment].astype(str), least)


# ---- 5c: rebuilt yards (CFBM-PUBLISH (2); registered Dec 6 2026, after the opening) -------------------------------------
def registered_yards(root=ROOT) -> dict:
    """The yards entry of the projection's card (`backtest.vault.after_opening`: registered after the opening, apart
    from the candidates frozen before it). It reads the fit candidate's frozen file and no other."""
    block = yaml.safe_load((root / "models/cfb/player_projection/card.yml").read_text(encoding="utf-8"))["backtest"]
    entry = next((c for c in block["vault"].get("after_opening", []) if c["problem"] == "yards"), None)
    if entry is None:
        raise NotFrozen("yards: no entry is registered in models/cfb/player_projection/card.yml")
    fit = registered(root)["fit"]["frozen"]
    if not isinstance(entry.get("frozen"), dict) or any(entry["frozen"].get(k) != fit[k] for k in ("sha256", "object", "rows")):
        raise NotFrozen("yards: the entry's frozen file is not the fit candidate's")
    return entry


def read_as_of(season: int, as_of: pd.Timestamp):
    """A backtest loader that serves `season`'s own tables no later than `as_of`. The published projection's outcome
    code reads a season as of the March after it (cfb/proj/pit.py `season`), which on a runner is every game on file:
    at the opening that was the regular season, because the runner held the December 2 pull. A later run through this
    loader reads the same games (a play is public from its game's date), whatever has been pulled since."""
    from backtest.asof import Loader
    cap, suffix = pd.Timestamp(as_of), f"_{season}"

    class ReadAsOf(Loader):
        def load(self, table: str, when, columns: list[str] | None = None) -> pd.DataFrame:
            return super().load(table, min(pd.Timestamp(when), cap) if table.endswith(suffix) else when, columns)
    return ReadAsOf()


def yards(season: int, as_of: pd.Timestamp, frozen: pd.DataFrame, min_coverage: float = YARDS_MIN_COVERAGE, log=print,
          published: dict | None = None) -> dict:
    """Projected yards rebuilt from the fit candidate's frozen share, against the published projection, on the
    published projection's own transfers of `season` (cfb/proj/rebuilt.py: the assembly the development runs used,
    the version of record). The published projection's registered fold supplies the rows, its own prediction, last
    season's yards, the program's projected plays and the player's projected rate, all as of its decision date; the
    frozen file supplies the share; the outcome is the season's yards read as of `as_of`. Coverage (the share of the
    published projection's transfers that are scored) is settled before any score is computed. Aggregates only.
    `published`: the rows and score an earlier reading of the season on record gave the published projection by its
    own registered test ({"rows", "point"}). This reading must give the same within SAME_READING, and no table of the
    season may be served past `as_of`, or NotTheSameReading is raised before anything of the candidate's is computed
    (on the sealed season the record then has no result, and the reading is resumed with a reason once it is put right)."""
    from cfb.proj import rebuilt as R
    L = read_as_of(season, as_of)
    df, spec, audit = champion(MODEL["projection"], season, as_of, loader=L)
    late = [s for s in L.served if s.table.endswith(f"_{season}") and s.max_available_at is not None and s.max_available_at > pd.Timestamp(as_of)]
    if late:
        raise NotTheSameReading(f"{late[0].table} was served with rows public after {pd.Timestamp(as_of).date()}")
    own = judged(df, spec)["evaluation"]
    same = {"rows": int(len(df)), "point": own["point"], "on_record": published}
    if published is not None and (abs(len(df) - int(published["rows"])) > SAME_READING["rows"] * int(published["rows"])
                                  or abs(float(own["point"]) - float(published["point"])) > SAME_READING["point"]):
        raise NotTheSameReading(f"the published projection scores {own['point']:.4f} on {len(df):,} rows in this reading and "
                                f"{published['point']:.4f} on {published['rows']:,} on record: nothing more is computed")
    df, terms = R.with_terms(L, df, season, audit["decision_date"], log=lambda s: None)
    dest = R.destinations([season])
    fs = pd.DataFrame({"season": season, "player": frozen["entity"].astype(str), "segment": frozen["segment"].astype(str),
                       "fit_share": np.clip(frozen["prediction"].to_numpy(float), 0.0, 1.0)})
    fs["destination"] = [dest.get((season, i)) for i in fs["player"]]
    a = R.assemble(df, fs)
    n = a["counts"]
    coverage = n["scored"] / n["published_transfers"] if n["published_transfers"] else 0.0
    out = {"version": R.REGISTERED, "rows_frozen": int(len(frozen)), "frozen_with_a_destination": int(fs["destination"].notna().sum()), "counts": n,
           "published_by_its_own_test": same,
           "coverage": round(coverage, 4), "min_coverage": min_coverage, "receiver_terms": terms, "timestamps": audit}
    if coverage < min_coverage:
        log(f"yards on {season}: coverage {coverage:.1%} is under {min_coverage:.0%}: NOT RUN")
        return {**out, "run": False, "passed": False, "reason": f"coverage {coverage:.1%} is under {min_coverage:.0%}: reported as not run"}
    d = a["whole"]
    res = R.compare(d, R.REGISTERED, ("point", "carry"))
    res["by_position"] = {str(k): R.compare(g, R.REGISTERED, ("point", "carry")) for k, g in d.groupby("position")}
    passed = bool(res["edge"]["point"]["interval_90"][0] > 0)
    log(f"yards on {season}: {n['scored']:,} of {n['published_transfers']:,} published transfers scored; rebuilt {res['within'][R.REGISTERED]}, "
        f"published {res['within']['point']}, last season's yards {res['within']['carry']}; gate {'passed' if passed else 'not passed'}")
    return {**out, "run": True, "passed": passed, **res}


# ---- 5d: the value index's clean test (BOARD-VALUE-TEST; registered Dec 7 2026, after the opening) -------------------------
VALUE_CARD = "models/cfb/player_value/card.yml"
VALUE_WINDOWS = (2022, 2023, 2024, 2025)      # the windows the weights were fitted on: the rehearsal rebuilds them
SAME_FIT = 0.005                               # the rehearsal's rank correlations against the fit on record


def weights_hash(weights: dict) -> str:
    """The identity of a set of weights, whatever the file's line endings."""
    return hashlib.sha256(json.dumps(weights, sort_keys=True).encode("utf-8")).hexdigest()


def registered_value(root=ROOT) -> dict:
    """The value index's entry (`clean_test` in its card: registered after the opening, apart from the candidates frozen
    before it). The weights it names are the ones in the fit file on record, fitted before the season was read."""
    entry = yaml.safe_load((root / VALUE_CARD).read_text(encoding="utf-8")).get("clean_test")
    if not isinstance(entry, dict) or entry.get("problem") != "value":
        raise NotFrozen(f"value: no entry is registered in {VALUE_CARD}")
    fit = json.loads((root / "cfb/portal/output/value_fit.json").read_text(encoding="utf-8"))
    frozen = entry.get("frozen") or {}
    if fit["version"] != frozen.get("version") or weights_hash(fit[f"weights_{entry['model']}"]) != frozen.get("sha256"):
        raise NotFrozen("value: the weights on file are not the ones the entry names")
    return entry


class OutcomeRead(RuntimeError):
    """A rehearsal asked for a table that holds the sealed season's results."""


def no_outcomes(season: int):
    """A backtest loader that refuses the plays and games of `season`: for building a window's rows as they stood on
    May 1 without any chance of reading what happened next."""
    from backtest.asof import Loader
    suffix = f"_{season}"

    class NoOutcomes(Loader):
        def load(self, table: str, when, columns: list[str] | None = None) -> pd.DataFrame:
            if table.endswith(suffix) and (table.startswith(("plays", "games")) or "play_players" in table):
                raise OutcomeRead(f"{table}: a rehearsal reads no result of season {season}")
            return super().load(table, when, columns)
    return NoOutcomes()


def _value_rows(L, t: int, outcome: bool) -> pd.DataFrame:
    from cfb.portal import value_rows as VR
    return VR.window(L, t, outcome=outcome)


def _value_inputs(d: pd.DataFrame, pred: np.ndarray) -> dict:
    return {"rows": int(len(d)), "by_position": {str(g): int(n) for g, n in d["pos"].value_counts().sort_index().items()},
            "moved_up": round(float((d["d1"] > 0).mean()), 4), "moved_down": round(float((d["d1"] < 0).mean()), 4),
            "with_a_season_before_last": round(float(d["has2"].mean()), 4),
            "prediction_mean": {str(g): round(float(pred[(d["pos"] == g).to_numpy()].mean()), 1) for g in sorted(d["pos"].unique())}}


def value(season: int, as_of: pd.Timestamp, entry: dict, log=print) -> dict:
    """The value index's registered test on `season`: the window's entrants who reached the backup minimum and landed
    at an FBS program, as of May 1 (cfb/portal/value_rows.py, the rows the weights were fitted on, one window on); the
    frozen weights' prediction against his yards that season, read as of `as_of`; the check, baseline, bootstrap and
    gate of cfb/portal/value_fit.py. Aggregates only."""
    from cfb.portal import value as V
    from cfb.portal import value_fit as VF
    L = read_as_of(season, as_of)
    d = _value_rows(L, season, True)
    late = [s for s in L.served if s.table.endswith(f"_{season}") and s.max_available_at is not None and s.max_available_at > pd.Timestamp(as_of)]
    if late:
        raise NotTheSameReading(f"{late[0].table} was served with rows public after {pd.Timestamp(as_of).date()}")
    fit = json.loads(V.FIT.read_text(encoding="utf-8"))
    m = entry["model"]
    pred = V.predict(d, fit[f"weights_{m}"], V.COLS[m])
    res = VF.check(d, {m: pred}, np.random.default_rng(VF.SEED))
    lo, hi = V.band(pred, d["pos"], fit["resid"])
    held = (d["actual"] >= lo) & (d["actual"] <= hi)
    passed = all(res[g][m]["passes"] for g in V.POSITIONS)
    log(f"value on {season}: {len(d):,} rows; " + "; ".join(f"{g} {res[g][m]['rho']} vs {res[g]['rho_last_yards']}" for g in V.POSITIONS)
        + f"; gate {'passed' if passed else 'not passed'}")
    return {"version": fit["version"], "model": m, "weights_sha256": weights_hash(fit[f"weights_{m}"]), "run": True, "passed": passed,
            "positions_passing": [g for g in V.POSITIONS if res[g][m]["passes"]], "check": res, "inputs": _value_inputs(d, pred),
            "outcome_zero": {str(g): round(float((x["actual"] == 0).mean()), 4) for g, x in d.groupby("pos")},
            "mean_outcome": {str(g): round(float(x["actual"].mean()), 1) for g, x in d.groupby("pos")},
            "mean_abs_miss": {str(g): round(float((x["actual"] - pred[x.index.to_numpy()]).abs().mean()), 1) for g, x in d.reset_index(drop=True).groupby("pos")},
            "coverage80": {str(g): round(float(held[(d["pos"] == g).to_numpy()].mean()), 3) for g in V.POSITIONS},
            "boot": VF.BOOT, "seed": VF.SEED}


def rehearse_value(season: int, log=print) -> dict:
    """The value test's code before its one reading. (1) The windows the weights were fitted on, rebuilt through the
    same row builder: the rows and the leave-one-window-out rank correlations must be the fit's on record. (2) The
    sealed window's rows as of May 1, with every table of its results refused: how many rows, and that a prediction
    comes out for each. Nothing of the sealed season's results is read."""
    from backtest.asof import Loader
    from cfb.portal import value as V
    from cfb.portal import value_fit as VF
    entry = registered_value()
    fit = json.loads(V.FIT.read_text(encoding="utf-8"))
    m = entry["model"]
    L = Loader()
    d = pd.concat([_value_rows(L, t, True) for t in VALUE_WINDOWS], ignore_index=True)
    pred = VF.held_out(d, V.COLS[m])
    again = {g: {"n": int((d["pos"] == g).sum()), "rho": round(VF._rho(pred[(d["pos"] == g).to_numpy()], d.loc[d["pos"] == g, "actual"]), 3),
                 "rho_last_yards": round(VF._rho(d.loc[d["pos"] == g, "y1"], d.loc[d["pos"] == g, "actual"]), 3)} for g in V.POSITIONS}
    record = {g: {"n": fit["check"][g]["n"], "rho": fit["check"][g][m]["rho"], "rho_last_yards": fit["check"][g]["rho_last_yards"]} for g in V.POSITIONS}
    same = all(again[g]["n"] == record[g]["n"] and abs(again[g]["rho"] - record[g]["rho"]) <= SAME_FIT
               and abs(again[g]["rho_last_yards"] - record[g]["rho_last_yards"]) <= SAME_FIT for g in V.POSITIONS)
    refit = VF.fit(d, V.COLS[m])
    weights_same = all(abs(refit[g][c] - fit[f"weights_{m}"][g][c]) <= 1e-4 * max(1.0, abs(fit[f"weights_{m}"][g][c])) for g in V.POSITIONS for c in refit[g])
    log(f"the fitted windows rebuilt: {len(d):,} rows (on record {fit['rows']:,}); the fit on record {'reproduced' if same and weights_same else 'NOT reproduced'}")
    N = no_outcomes(season)
    x = _value_rows(N, season, False)
    px = V.predict(x, fit[f"weights_{m}"], V.COLS[m])
    ok = bool(x["actual"].isna().all() and np.isfinite(px).all() and len(x) > 0)
    log(f"window {season} as of May 1, no result read: {len(x):,} rows, a prediction for each: {ok}")
    return {"what": "the value index's clean test, rehearsed: the fitted windows rebuilt through the test's row builder, and the sealed window's rows with no result read",
            "model": m, "weights_sha256": weights_hash(fit[f"weights_{m}"]),
            "fitted_windows": {"windows": list(VALUE_WINDOWS), "rows": int(len(d)), "rows_on_record": int(fit["rows"]), "again": again, "on_record": record,
                               "reproduced": bool(same), "weights_reproduced": bool(weights_same)},
            "sealed_window": {"season": season, "results_read": False, **_value_inputs(x, px), "a_prediction_for_every_row": ok},
            "ready": bool(same and weights_same and ok and len(d) == fit["rows"])}


def _value_reading(bucket, which: str, as_of: pd.Timestamp, held: dict, resume: str, path) -> int:
    """The value test's one reading of the sealed season for `which` ("value_first" or "value_final"): refused before
    the opening it follows has its result on record, for another date or other games than that opening's, and a
    second time."""
    entry = registered_value()
    base = which.removeprefix("value_")
    first = bucket.get(RECORD.format(season=SEASON, which=base))
    then = bucket.get(RESULT.format(season=SEASON, which=base))
    if first is None or then is None:
        raise SystemExit(f"season {SEASON}'s {base} opening has no result on record: the value test reads what that opening read")
    if json.loads(first)["as_of"] != str(as_of.date()):
        raise SystemExit(f"the {base} opening read the season as of {json.loads(first)['as_of']}; the value test reads the same date")
    games = json.loads(then)["opening"]["games"]
    if games["last"] != held["last"] or int(games["completed_games"]) != int(held["completed_games"]):
        raise SystemExit(f"the {base} opening read {games['completed_games']} finished games to {games['last']}; this reading holds "
                         f"{held['completed_games']} to {held['last']}: nothing is read")
    print(f"the weights on file are the ones registered; games on file to {held['last']}, as at the opening", flush=True)
    entries = {"value": entry}
    rec = resume_opening(bucket, SEASON, which, as_of, entries, resume) if resume else record_opening(bucket, SEASON, which, as_of, entries)
    res = {"opening": {**rec, "games": held}, "value": value(SEASON, as_of, entry, log=lambda s: print(s, flush=True))}
    data = (json.dumps(_plain(res), indent=1, sort_keys=True) + "\n").encode("utf-8")
    key = store_result(bucket, SEASON, which, data)
    path.write_bytes(data)
    print(f"wrote {path.relative_to(ROOT)}; the same file is stored as {key}")
    return 0


# ---- 5e: the share of a player who is back (SHARE-LEVEL; registered Dec 9 2026, after the opening) ----------------------
SHARE_BACK_CARD = "models/cfb/player_share/card.yml"


def registered_share_back(root=ROOT) -> dict:
    """The entry of the share given that a player is back (`clean_test` in the share card: registered after the opening,
    apart from the candidates frozen before it). It must name its frozen file."""
    entry = yaml.safe_load((root / SHARE_BACK_CARD).read_text(encoding="utf-8")).get("clean_test")
    if not isinstance(entry, dict) or entry.get("problem") != "share_back":
        raise NotFrozen(f"share_back: no entry is registered in {SHARE_BACK_CARD}")
    f = entry.get("frozen")
    if not isinstance(f, dict) or len(str(f.get("sha256", ""))) != 64 or not f.get("object"):
        raise NotFrozen("share_back: the entry has no frozen file; nothing is read before it has one")
    return entry


def share_back(season: int, as_of: pd.Timestamp, entry: dict, frozen: pd.DataFrame, log=print) -> dict:
    """The registered test: the frozen predictions of players who were then on the same team in `season` (read as of
    `as_of`), against their share of its work, by `component` (rank correlation within position against each registered
    baseline, players resampled). Beside it, not gating: the level by last season's share, and the same score over
    every frozen row. Aggregates only."""
    from cfb.research import share_back as SB
    with opened(season, as_of) as ctx:
        store.load_groups()
        y = targets.outcomes(ctx, season)
    stay = frozen["entity"].map(y["y_stay"])
    back = frozen[(stay == 1).to_numpy()].reset_index(drop=True)
    res = component(entry, back, y["y_share"], season)
    t = back.assign(y=back["entity"].map(y["y_share"]), pred=back["prediction"], share_l1=back["continues"])
    res.update({"run": True, "rows_frozen": int(len(frozen)), "were_back": round(float((stay == 1).mean()), 4),
                "not_on_a_team_the_season_before": int(stay.isna().sum()), "level": SB.level(t[t["y"].notna()]),
                "every_frozen_row": component(entry, frozen, y["y_share"], season), "boot": BOOT, "seed": SEED})
    log(f"share_back on {season}: {res['rows_scored']:,} of {len(frozen):,} frozen rows were back; within {res.get('within')}; "
        f"gate {'passed' if res['passed'] else 'not passed'}")
    return res


def _share_back_reading(bucket, which: str, as_of: pd.Timestamp, held: dict, resume: str, path) -> int:
    """The test's one reading of the sealed season for `which` ("share_back_first" or "share_back_final"): refused
    before the opening it follows has its result on record, for another date or other games than that opening's, and
    a second time."""
    entry = registered_share_back()
    base = which.removeprefix("share_back_")
    first = bucket.get(RECORD.format(season=SEASON, which=base))
    then = bucket.get(RESULT.format(season=SEASON, which=base))
    if first is None or then is None:
        raise SystemExit(f"season {SEASON}'s {base} opening has no result on record: this test reads what that opening read")
    if json.loads(first)["as_of"] != str(as_of.date()):
        raise SystemExit(f"the {base} opening read the season as of {json.loads(first)['as_of']}; this test reads the same date")
    games = json.loads(then)["opening"]["games"]
    if games["last"] != held["last"] or int(games["completed_games"]) != int(held["completed_games"]):
        raise SystemExit(f"the {base} opening read {games['completed_games']} finished games to {games['last']}; this reading holds "
                         f"{held['completed_games']} to {held['last']}: nothing is read")
    frozen = frozen_file(entry, bucket)
    print(f"the frozen file is the one registered ({len(frozen):,} rows); games on file to {held['last']}, as at the opening", flush=True)
    entries = {"share_back": entry}
    rec = resume_opening(bucket, SEASON, which, as_of, entries, resume) if resume else record_opening(bucket, SEASON, which, as_of, entries)
    res = {"opening": {**rec, "games": held}, "share_back": share_back(SEASON, as_of, entry, frozen, log=lambda s: print(s, flush=True))}
    data = (json.dumps(_plain(res), indent=1, sort_keys=True) + "\n").encode("utf-8")
    key = store_result(bucket, SEASON, which, data)
    path.write_bytes(data)
    print(f"wrote {path.relative_to(ROOT)}; the same file is stored as {key}")
    return 0


# ---- the dress rehearsal: one candidate through the opening's scoring, on a finished season ---------------------------------
def dress(name: str, frozen: pd.DataFrame, season: int, as_of: pd.Timestamp, entry: dict | None = None, log=print) -> dict:
    """VAULT-DRESS. `frozen` is a finished season's predictions made as if it were sealed (the freeze's rehearsal), read
    back from the bytes a freeze would store. The candidate goes through exactly what `score` does with a real file:
    the card's rows and test for the profile and the fit, the component test for share and stay (its outcomes read
    as of `as_of` and read finished). The opening spends its one reading on this code, so a key that does not join or
    a baseline the file lacks has to show here. Nothing is fetched, recorded or opened."""
    if season >= SEASON:
        raise ValueError(f"a dress rehearsal is for a finished season, not {season}")
    if name != "yards":
        entry = entry or registered()[name]
    if name == "yards":
        # The yards test on the fit's file for a finished season frozen as if sealed: read early and read finished.
        out = {"path": "yards", "early": yards(season, as_of, frozen, log=log),
               "finished": yards(season, store.block_date(season), frozen, log=log)}
        out["ok"] = bool(out["early"]["run"]) and bool(out["finished"]["run"])
        return out
    if name in UNDER_CARD:
        df, spec, _ = champion(MODEL[name], season, as_of)
        res = candidate_under_card(name, df, spec, entry, frozen)
        log(f"{name} on {season}: {res['rows_with_a_frozen_prediction']:,} of {res['rows_in_the_cards_test']:,} card rows have a frozen prediction "
            f"(coverage {res['coverage']:.1%}, minimum {res['min_coverage']:.0%}); {'scored' if res['run'] else 'NOT RUN'}")
        return {"path": "under_card", "ok": bool(res["run"]), **res}
    store.load_groups()
    final = targets.outcomes(store.Ctx(), season)
    with opened(season, as_of) as ctx:
        ctx.vault_open = False                      # the season is not sealed: the ordinary rule serves it
        early = targets.outcomes(ctx, season)
    col = COMPONENT[name]
    out = {"path": "component", "early": component(entry, frozen, early[col], season), "finished": component(entry, frozen, final[col], season),
           "as_opened": component(entry, frozen, outcomes_as_opened(season, as_of)[col], season)}
    out["ok"] = bool(out["early"]["rows_scored"]) and bool(out["finished"]["rows_scored"])
    log(f"{name} on {season}: {out['finished']['rows_scored']:,} of {out['finished']['rows_frozen']:,} frozen rows scored finished, "
        f"{out['early']['rows_scored']:,} early; within {out['finished'].get('within')} finished, {out['early'].get('within')} early")
    return out


# ---- the whole reading ---------------------------------------------------------------------------------------------------
def score(season: int, as_of: pd.Timestamp, entries: dict[str, dict], files: dict[str, pd.DataFrame], log=print) -> dict:
    out: dict = {"published": {}, "candidates": {}}
    frames = {}
    for name, model in MODEL.items():
        df, spec, audit = champion(model, season, as_of)
        frames[name] = (df, spec)
        out["published"][model] = {**judged(df, spec), "timestamps": audit, "rows": int(len(df))}
        log(f"{model}: {out['published'][model]['evaluation']['point']:.4f} on {len(df):,} rows; gate {'passed' if out['published'][model]['gate']['passed'] else 'not passed'}")
    for name in UNDER_CARD:
        df, spec = frames[name]
        out["candidates"][name] = candidate_under_card(name, df, spec, entries[name], files[name])
    with opened(season, as_of) as ctx:
        store.load_groups()
        y = targets.outcomes(ctx, season)
    for name, col in COMPONENT.items():
        out["candidates"][name] = component(entries[name], files[name], y[col], season)
    for name, c in out["candidates"].items():
        log(f"candidate {name}: {'passed' if c['passed'] else 'not passed'}")
    return out


def rehearse(season: int, as_of: pd.Timestamp, log=print) -> dict:
    """The component path on a season that is not sealed: its outcomes read early (as of `as_of`) against its outcomes
    read finished, so the first score's shortfall is known before the vault's. Nothing is frozen, fetched or recorded."""
    if season >= SEASON:
        raise ValueError(f"a rehearsal is for a finished season, not {season}")
    store.load_groups()
    final = targets.outcomes(store.Ctx(), season)
    with opened(season, as_of) as ctx:
        ctx.vault_open = False                      # the season is not sealed: the ordinary rule serves it
        early = targets.outcomes(ctx, season)
    out = {"season": season, "as_of": str(as_of.date()), "players": int(len(final)), "published": {}, "games": games_on_file(season, as_of)}
    # The published versions through the same code the opening uses, on a fold whose registered result is on file.
    for model in MODEL.values():
        df, spec, _ = champion(model, season, as_of)
        ev = judged(df, spec)["evaluation"]
        out["published"][model] = {"rows": int(len(df)), "point": ev["point"], "baselines": {b: v["value"] for b, v in ev["baselines"].items()}}
        log(f"{model} on {season}: {ev['point']:.4f} on {len(df):,} rows")
    bare = outcomes_as_opened(season, as_of)
    for col in ("y_share", "y_stay", "y_share_dst"):
        a, b = early[col].reindex(final.index), final[col]
        both = a.notna() & b.notna()
        out[col] = {"scored_early": int(a.notna().sum()), "scored_final": int(b.notna().sum()),
                    "rank_correlation_early_with_final": round(S.spearman(a[both].to_numpy(float), b[both].to_numpy(float)), 4),
                    "equal": round(float((a[both] == b[both]).mean()), 4)}
        # The same reading without the research pull's tables for the season (the 2026 opening's condition), against
        # the reading that had them and against the finished season. Among players the full reading scores.
        c = bare[col].reindex(final.index)
        ok, fin = a.notna() & c.notna(), b.notna() & c.notna()
        out[col]["as_opened"] = {
            "players_in_the_reading": int(len(bare)), "scored": int(c.notna().sum()), "scored_in_both": int(ok.sum()),
            "not_scored_here_but_scored_early": int((a.notna() & c.isna()).sum()),
            "mean": round(float(c[ok].mean()), 4), "mean_early_same_players": round(float(a[ok].mean()), 4),
            "equal_to_early": round(float((a[ok] == c[ok]).mean()), 4),
            "rank_correlation_with_early": round(S.spearman(a[ok].to_numpy(float), c[ok].to_numpy(float)), 4),
            "rank_correlation_with_final": round(S.spearman(b[fin].to_numpy(float), c[fin].to_numpy(float)), 4),
            "early_positive_here_zero": int(((a[ok] > 0) & (c[ok] == 0)).sum())}
        log(f"{season} {col}: early with final {out[col]['rank_correlation_early_with_final']}, {out[col]['scored_early']:,} of {out[col]['scored_final']:,} scored")
    return out


def _plain(o):
    """JSON-ready: no NaN (a browser's parser rejects it), numbers as Python's own."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    return o if isinstance(o, (str, int, bool)) or o is None else str(o)


def _yards_reading(bucket, which: str, as_of: pd.Timestamp, held: dict, resume: str, path) -> int:
    """The yards test's one reading of the sealed season for `which` ("yards_first" or "yards_final"): refused before
    the opening it follows has its result on record, for another date than that opening's, and a second time."""
    entry = registered_yards()
    base = which.removeprefix("yards_")
    first = bucket.get(RECORD.format(season=SEASON, which=base))
    if first is None or bucket.get(RESULT.format(season=SEASON, which=base)) is None:
        raise SystemExit(f"season {SEASON}'s {base} opening has no result on record: the yards test reads what that opening read")
    if json.loads(first)["as_of"] != str(as_of.date()):
        raise SystemExit(f"the {base} opening read the season as of {json.loads(first)['as_of']}; the yards test reads the same date")
    frozen = frozen_file({**entry, "problem": "fit"}, bucket)
    print(f"the fit candidate's frozen file fetched and its hash holds ({len(frozen):,} rows); games on file to {held['last']}", flush=True)
    entries = {"yards": entry}
    then = json.loads(bucket.get(RESULT.format(season=SEASON, which=base)))["published"][MODEL["projection"]]
    rec = resume_opening(bucket, SEASON, which, as_of, entries, resume) if resume else record_opening(bucket, SEASON, which, as_of, entries)
    res = {"opening": {**rec, "games": held},
           "yards": yards(SEASON, as_of, frozen, float(entry["min_coverage"]), log=lambda s: print(s, flush=True),
                          published={"rows": then["rows"], "point": then["evaluation"]["point"]})}
    data = (json.dumps(_plain(res), indent=1, sort_keys=True) + "\n").encode("utf-8")
    key = store_result(bucket, SEASON, which, data)
    path.write_bytes(data)
    print(f"wrote {path.relative_to(ROOT)}; the same file is stored as {key}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", required=True)
    ap.add_argument("--games-through", help="the opening is refused unless finished games on file reach this date (US Eastern)")
    ap.add_argument("--rescore", action="store_true", help="the registered second score, after the final")
    ap.add_argument("--rehearse", action="store_true", help="the early-against-final comparison on the season before the sealed one")
    ap.add_argument("--resume", default="", help="an opening on record died before its result: run it again, with what happened (kept on record)")
    ap.add_argument("--recover", action="store_true", help="write out the stored result of a finished opening; nothing is read or scored")
    ap.add_argument("--yards", action="store_true", help="the yards test (registered after the opening): its own record, read once; needs the opening's")
    ap.add_argument("--value", action="store_true", help="the value index's clean test (registered after the opening): its own record, read once; needs the opening's")
    ap.add_argument("--share-back", action="store_true", help="the share of a player who is back (registered after the opening): its own record, read once; needs the opening's")
    a = ap.parse_args()
    as_of = pd.Timestamp(a.as_of)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.value and a.rehearse:
        res = rehearse_value(SEASON, log=lambda s: print(s, flush=True))
        (OUT / f"vault_value_rehearsal_{SEASON}.json").write_text(json.dumps(_plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        return 0 if res["ready"] else 1
    if a.rehearse:
        res = rehearse(SEASON - 1, as_of)
        (OUT / f"vault_rehearsal_{SEASON - 1}.json").write_text(json.dumps(_plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        return 0
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REF") != "refs/heads/main":
        raise SystemExit("the vault is opened by an Actions run on main, with the private bucket")
    which = ("yards_" if a.yards else "value_" if a.value else "share_back_" if a.share_back else "") + ("final" if a.rescore else "first")
    if a.rescore and as_of < store.block_date(SEASON):
        raise SystemExit(f"the rescore is read on or after {store.block_date(SEASON).date()}, when the season is finished")
    from ingest.common.snapshots import store_from_env
    bucket = store_from_env()
    if bucket is None:
        raise SystemExit("no bucket: the frozen files cannot be checked")
    path = OUT / f"vault_{SEASON}_{which}.json"
    if a.recover:
        data = bucket.get(RESULT.format(season=SEASON, which=which))
        if data is None:
            raise SystemExit(f"season {SEASON}'s {which} opening has no result on record")
        path.write_bytes(data)
        print(f"wrote {path.relative_to(ROOT)} from the stored result; nothing was read or scored")
        return 0
    if not a.games_through:
        raise SystemExit("--games-through is required: the date of the last game the opening must hold")
    held = games_on_file(SEASON, as_of)
    if held["last"] is None or held["last"] < a.games_through:
        raise SystemExit(f"finished games on file run to {held['last']}, not to {a.games_through}: nothing is opened on part of the season")
    if a.yards:
        return _yards_reading(bucket, which, as_of, held, a.resume, path)
    if a.value:
        return _value_reading(bucket, which, as_of, held, a.resume, path)
    if a.share_back:
        return _share_back_reading(bucket, which, as_of, held, a.resume, path)
    entries = registered()
    files = {p: frozen_file(e, bucket) for p, e in entries.items()}
    print(f"{len(files)} frozen files fetched and their hashes hold: {', '.join(sorted(files))}; games on file to {held['last']}", flush=True)
    rec = resume_opening(bucket, SEASON, which, as_of, entries, a.resume) if a.resume else record_opening(bucket, SEASON, which, as_of, entries)
    res = {"opening": {**rec, "games": held}, **score(SEASON, as_of, entries, files, log=lambda s: print(s, flush=True))}
    clean = _plain(res)
    data = (json.dumps(clean, indent=1, sort_keys=True) + "\n").encode("utf-8")
    key = store_result(bucket, SEASON, which, data)
    path.write_bytes(data)
    print(f"wrote {path.relative_to(ROOT)}; the same file is stored as {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
