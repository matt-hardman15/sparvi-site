"""VAULT-1: the opening's own rules, on made-up predictions (no outcome of any real season is read here)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cfb.research import search as S
from cfb.research import store, targets
from cfb.research import vault as V
from cfb.research.loader import SEAL, ResearchLoader, VaultSealed
from ingest.common.snapshots import LocalStore, SnapshotExists


def _frozen(n=400, seed=0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    seg = np.repeat(["QB", "RB", "WR", "TE"], n // 4)
    truth = rng.normal(size=n)
    d = pd.DataFrame({"entity": [f"p{i}" for i in range(n)], "segment": seg, "weak": truth * 0.2 + rng.normal(size=n),
                      "prediction": truth * 0.9 + rng.normal(size=n) * 0.5})
    return d, pd.Series(truth + rng.normal(size=n) * 0.3, index=d["entity"])


def _entry(problem, data: bytes | None, baselines=("weak",)) -> dict:
    e = {"problem": problem, "baselines": list(baselines), "pass_gate": {"beats_baseline": list(baselines), "min_skill": 0.0, "ci_excludes_zero": True}}
    e["frozen"] = "not yet" if data is None else {"sha256": S.sha256(data), "object": f"vault/cfbm/{problem}/{S.sha256(data)}.csv"}
    return e


def test_nothing_opens_until_every_candidate_has_a_frozen_file():
    """The cards as committed before the freeze: registered, not frozen. From the day the hashes are in, this test reads
    the same cards and requires all four."""
    import yaml
    cards = {p: yaml.safe_load((V.ROOT / f"models/cfb/{c}/card.yml").read_text(encoding="utf-8"))["backtest"]["vault"] for p, c in V.CARD.items()}
    frozen = [isinstance(next(x for x in v["candidates"] if x["problem"] == p).get("frozen"), dict) for p, v in cards.items()]
    if all(frozen):
        assert set(V.registered()) == set(V.CARD)
    else:
        assert all(v["accesses"] == 0 for v in cards.values())
        with pytest.raises(V.NotFrozen, match="no frozen file"):
            V.registered()


def test_a_stored_file_must_hash_to_what_the_card_registered(tmp_path):
    d, _ = _frozen()
    data = S.frozen_bytes(d)
    bucket = LocalStore(tmp_path / "b")
    e = _entry("share", data)
    with pytest.raises(V.NotFrozen, match="not in the bucket"):
        V.frozen_file(e, bucket)
    bucket.put_new(e["frozen"]["object"], data)
    got = V.frozen_file(e, bucket)
    assert len(got) == len(d) and pd.api.types.is_string_dtype(got["entity"]) and set(got["entity"]) == set(d["entity"])
    back = got.set_index("entity")["prediction"].reindex(d["entity"]).to_numpy()
    assert np.allclose(back, d["prediction"].to_numpy(), rtol=1e-9)                # ten significant digits are kept
    other = S.frozen_bytes(d.assign(prediction=d["prediction"] + 1e-6))
    bad = {**e, "frozen": {**e["frozen"], "object": "vault/cfbm/share/other.csv"}}
    bucket.put_new(bad["frozen"]["object"], other)
    with pytest.raises(V.NotFrozen, match="does not hash"):
        V.frozen_file(bad, bucket)
    with pytest.raises(V.NotFrozen, match="rows"):
        V.frozen_file({**e, "frozen": {**e["frozen"], "rows": len(d) + 1}}, bucket)


def test_a_season_is_opened_once_and_rescored_once(tmp_path):
    bucket = LocalStore(tmp_path / "b")
    d, _ = _frozen()
    entries = {"share": _entry("share", S.frozen_bytes(d))}
    with pytest.raises(V.AlreadyOpened, match="no first opening"):
        V.record_opening(bucket, 2026, "final", pd.Timestamp("2027-02-01"), entries)
    rec = V.record_opening(bucket, 2026, "first", pd.Timestamp("2026-12-07"), entries)
    assert json.loads(bucket.get(rec["object"]))["frozen"] == {"share": entries["share"]["frozen"]["sha256"]}
    with pytest.raises(V.AlreadyOpened, match="exactly one"):
        V.record_opening(bucket, 2026, "first", pd.Timestamp("2026-12-08"), entries)
    V.record_opening(bucket, 2026, "final", pd.Timestamp("2027-02-01"), entries)
    with pytest.raises(V.AlreadyOpened):
        V.record_opening(bucket, 2026, "final", pd.Timestamp("2027-02-02"), entries)


def test_a_component_passes_only_when_it_beats_every_baseline():
    d, y = _frozen()
    good = V.component(_entry("share", b"x"), d, y, 2026)
    assert good["passed"] and good["rows_scored"] == len(d) and good["baselines"]["weak"]["edge"]["ci90"][0] > 0
    assert good["within"] == round(S.within(d.assign(y=d["entity"].map(y), season=2026), d["prediction"].to_numpy()), 4)
    # A baseline as good as the candidate: no pass. A player with no outcome is not scored.
    tie = V.component(_entry("share", b"x", baselines=("weak", "same")), d.assign(same=d["prediction"]), y, 2026)
    assert not tie["passed"] and tie["baselines"]["same"]["edge"]["est"] == 0.0
    fewer = V.component(_entry("share", b"x"), d, y.iloc[:300], 2026)
    assert fewer["rows_scored"] == 300 and fewer["rows_frozen"] == len(d)
    assert not V.component(_entry("share", b"x"), d, y.iloc[:0], 2026)["passed"]


def test_a_candidate_under_its_card_takes_the_published_versions_place():
    d, y = _frozen()
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"entity_id": d["entity"], "player": d["entity"], "group": d["segment"], "fold": 2026, "y": d["entity"].map(y).to_numpy(),
                       "point": rng.normal(size=len(d)), "weak": d["weak"]})                  # the published version here is noise
    spec = {"primary_metric": "spearman_r", "block": "player", "baselines": ["weak"], "bootstrap": 200, "seed": 7,
            "pass_gate": {"beats_baseline": ["weak"], "min_skill": 0.0, "ci_excludes_zero": True}}
    entry = _entry("fit", b"x", baselines=("weak", "champion"))
    key = df["player"] + "|" + df["group"]
    res = V.under_card(df, spec, entry, d, key, 0.8)
    assert res["run"] and res["passed"] and res["coverage"] == 1.0
    assert set(res["evaluation"]["baselines"]) == {"weak", "champion"} and res["evaluation"]["point"] > 0.5
    assert abs(res["evaluation"]["baselines"]["champion"]["value"]) < 0.2                   # the published version, now a baseline
    # Under the registered coverage the test is reported as not run, and nothing is scored.
    thin = V.under_card(df, spec, entry, d.iloc[:200], key, 0.8)
    assert not thin["run"] and not thin["passed"] and thin["coverage"] == 0.5 and "evaluation" not in thin
    assert V.under_card(df, spec, entry, d.iloc[:360], key, 0.8)["run"]


def test_the_seal_is_lifted_only_inside_an_opening():
    L = ResearchLoader()
    assert L.seal == SEAL and store.EARLY_BLOCK == {}
    with pytest.raises(VaultSealed):
        L.load("plays_2026", "2026-12-07")
    assert store.block_date(2026) == pd.Timestamp("2027-02-01")
    with pytest.raises(targets.VaultOutcome):
        targets.outcomes(store.Ctx(), targets.VAULT)
    with V.opened(2026, pd.Timestamp("2026-12-07")) as ctx:
        assert ctx.vault_open and ctx.loader.seal == pd.Timestamp("2026-12-07") and store.block_date(2026) == pd.Timestamp("2026-12-07")
        assert store.block_date(2025) == pd.Timestamp("2026-02-01") and ctx.cache_dir != store.CACHE
        with pytest.raises(VaultSealed):
            ctx.loader.load("plays_2026", "2026-12-08")                       # not a day past the opening
    assert store.EARLY_BLOCK == {} and store.block_date(2026) == pd.Timestamp("2027-02-01") and ResearchLoader().seal == SEAL
    with pytest.raises(targets.VaultOutcome):
        targets.outcomes(store.Ctx(vault_open=True), targets.VAULT + 1)       # a later season is never opened by this
    with pytest.raises(ValueError, match="finished season"):
        V.rehearse(2026, pd.Timestamp("2026-12-07"))


def test_a_dress_rehearsal_reads_a_file_as_the_opening_does_and_never_the_sealed_season():
    """VAULT-DRESS: the bytes a freeze would store are parsed by the opening's own reader, and the sealed season is refused."""
    d, _ = _frozen()
    back = V.parsed(S.frozen_bytes(d), "share", rows=len(d))
    assert list(back["entity"]) == sorted(d["entity"]) and back["entity"].map(type).eq(str).all()
    with pytest.raises(V.NotFrozen):
        V.parsed(S.frozen_bytes(pd.concat([d, d.iloc[:1]])), "share")                    # a row twice
    with pytest.raises(ValueError, match="finished season"):
        V.dress("share", back, targets.VAULT, pd.Timestamp("2026-12-07"), entry=_entry("share", b"x"))
    assert set(V.UNDER_CARD) | set(V.COMPONENT) == set(V.CARD)                           # every candidate has one path


def test_an_opening_that_died_is_resumed_on_record_and_a_finished_one_never(tmp_path):
    """VAULT-RESUME: a resume needs an opening on record with no result, the same frozen files and date, and a reason;
    every attempt is kept; once the result is stored the opening is over."""
    bucket = LocalStore(tmp_path / "b")
    d, _ = _frozen()
    entries = {"share": _entry("share", S.frozen_bytes(d))}
    day, why = pd.Timestamp("2026-12-07"), "the runner was lost during GitHub's outage, before any score was printed"
    with pytest.raises(V.AlreadyOpened, match="nothing to resume"):
        V.resume_opening(bucket, 2026, "first", day, entries, why)
    first = V.record_opening(bucket, 2026, "first", day, entries)
    with pytest.raises(V.AlreadyOpened, match="resumed with --resume"):          # a second plain opening is still refused
        V.record_opening(bucket, 2026, "first", day, entries)
    with pytest.raises(V.AlreadyOpened, match="at least"):
        V.resume_opening(bucket, 2026, "first", day, entries, "it broke")
    with pytest.raises(V.AlreadyOpened, match="keeps both"):                     # another date
        V.resume_opening(bucket, 2026, "first", pd.Timestamp("2026-12-09"), entries, why)
    other = {"share": _entry("share", S.frozen_bytes(d.assign(prediction=d["prediction"] + 1)))}
    with pytest.raises(V.AlreadyOpened, match="keeps both"):                     # other predictions
        V.resume_opening(bucket, 2026, "first", day, other, why)
    one = V.resume_opening(bucket, 2026, "first", day, entries, why)
    two = V.resume_opening(bucket, 2026, "first", day, entries, why + " (again)")
    assert one["frozen"] == first["frozen"] and one["object"] == first["object"] and [a["n"] for a in two["resumed"]] == [1, 2]
    assert json.loads(bucket.get(V.RESUME.format(season=2026, which="first", n=1)))["reason"] == why
    assert json.loads(bucket.get(first["object"])) == {k: v for k, v in first.items() if k != "object"}      # the first record is untouched
    key = V.store_result(bucket, 2026, "first", b'{"published": {}}\n')
    assert bucket.get(key) == b'{"published": {}}\n'
    with pytest.raises(V.AlreadyOpened, match="--recover"):
        V.resume_opening(bucket, 2026, "first", day, entries, why)
    with pytest.raises(V.AlreadyOpened, match="exactly one$"):                 # finished: no hint of a resume
        V.record_opening(bucket, 2026, "first", day, entries)
    with pytest.raises(SnapshotExists):                                            # and its result is never replaced
        V.store_result(bucket, 2026, "first", b"{}\n")


def test_the_report_is_written_from_the_aggregate_file_alone_and_says_not_run_and_resumed():
    """The report's shape was fixed before the opening: the same tables whatever the result."""
    from cfb.research import vault_report as R
    d, y = _frozen()
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"entity_id": d["entity"], "player": d["entity"], "group": d["segment"], "feature": d["segment"], "fold": 2026,
                       "y": d["entity"].map(y).to_numpy(), "point": rng.normal(size=len(d)), "weak": d["weak"]})
    spec = {"primary_metric": "spearman_r", "block": "player", "baselines": ["weak"], "bootstrap": 200, "seed": 7,
            "pass_gate": {"beats_baseline": ["weak"], "min_skill": 0.0, "ci_excludes_zero": True}}
    under = lambda name, frozen: V.candidate_under_card(name, df, spec, _entry(name, b"x", baselines=("weak", "champion")), frozen)      # noqa: E731
    pub = V.judged(df, spec)
    res = {"opening": {"season": 2026, "which": "first", "as_of": "2026-12-07", "code": "abcdef0123", "run": "1", "frozen": {"share": "f" * 64},
                       "games": {"completed_games": 880, "last": "2026-12-05"},
                       "resumed": [{"n": 1, "reason": "the runner was lost before any score", "code": "1234567890", "run": "2", "first_code": "abcdef0123", "first_run": "1"}]},
           "published": {"cfb_system_fit": {**pub, "rows": len(df), "timestamps": {}}},
           "candidates": {"profile": under("profile", d), "fit": under("fit", d.iloc[:200]),
                          "share": V.component(_entry("share", b"x"), d, y, 2026), "stay": V.component(_entry("stay", b"x"), d, y.iloc[:0], 2026)}}
    text = R.report(json.loads(json.dumps(V._plain(res))), "cfb/research/output/vault_2026_first.json")
    assert "the 2026 vault, first score" in text and "880 finished games on file, the last on 2026-12-05" in text
    assert "**This opening was resumed.**" in text and "the runner was lost before any score" in text
    table = [ln for ln in text.split("\n") if ln.startswith("| `")]
    by = {ln.split("`")[1]: ln for ln in table[:4]}
    assert "**passed**" in by["profile"] and "**not run**" in by["fit"] and "**passed**" in by["share"] and "**not passed**" in by["stay"]
    assert f"{res['candidates']['share']['within']:.4f}" in by["share"] and "over `weak`" in by["share"]
    assert "coverage 50.0%; the registered minimum is 80%" in text and "0 of 400 frozen rows have an outcome" in text
    assert "| `cfb_system_fit` | 400 |" in text and f"| `share` | `{'f' * 64}` |" in text
    plain = {**res, "opening": {k: v for k, v in res["opening"].items() if k != "resumed"}}
    assert "resumed" not in R.report(json.loads(json.dumps(V._plain(plain))), "x.json")


def test_a_season_can_be_read_as_the_opening_held_it(tmp_path):
    """The 2026 opening held none of the research pull's tables for 2026. The loader that hides them for a rehearsed
    season says so for that season's `extra_` tables only, and never serves one by another route."""
    L = V.WithoutResearchPull()
    L.season = 2025
    assert L._hidden("extra_box_players_2025") and L._hidden("extra_roster_fcs_2025")
    assert not L._hidden("extra_box_players_2024") and not L._hidden("players_roster_2025") and not L._hidden("coordinators")
    assert not L.has("extra_box_players_2025")
    with pytest.raises(KeyError, match="hidden"):
        L.load("extra_box_players_2025", "2025-12-03")


# ---- the yards test (CFBM-PUBLISH (2); registered after the opening) ---------------------------------------------------
def _projection_rows(n=240, seed=3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Made-up scored rows of a published projection with their terms, and a fit prediction for each transfer."""
    rng = np.random.default_rng(seed)
    pos = np.repeat(["QB", "RB", "WR", "TE"], n // 4)
    share = rng.uniform(0.02, 0.6, n)
    pub = pd.DataFrame({"season": 2025, "player": [f"p{i}" for i in range(n)], "entity_id": [f"e{i}" for i in range(n)], "team": "A", "position": pos,
                        "pos": pos, "category": pd.Series(pos).map({"QB": "QB", "RB": "RB", "WR": "WR_rec", "TE": "TE_rec"}).to_numpy(),
                        "group": pd.Series(pos).map({"QB": "QB", "RB": "RB", "WR": "REC", "TE": "REC"}).to_numpy(), "status": "transfer",
                        "dropbacks": 400.0, "runs": 300.0, "rate": 6.0, "rec_ypd": 7.0, "tpp": 0.7, "ypt": 9.0, "ypt_pos": 9.5, "share": 0.1})
    pub["y"] = share * 2000 + rng.normal(0, 40, n)
    pub["point"] = rng.uniform(0, 500, n)                         # a published projection with nothing in it
    pub["carry"] = pub["y"] * 0.3 + rng.normal(0, 200, n)
    fs = pd.DataFrame({"season": 2025, "player": pub["player"], "segment": pos, "destination": "A", "fit_share": share})
    return pub, fs


def test_rebuilt_yards_are_assembled_only_where_the_fit_predicted_him_there_in_his_position():
    from cfb.proj import rebuilt as R
    pub, fs = _projection_rows()
    fs.loc[0, "destination"] = "B"                                # predicted at another program
    fs.loc[1, "segment"] = "RB"                                   # predicted there, as a running back (he is a quarterback)
    fs = pd.concat([fs, fs.iloc[[2]].assign(segment="TE")], ignore_index=True)     # a second prediction in another position
    pub = pd.concat([pub, pub.iloc[[5]].assign(status="returner", player="r", entity_id="r")], ignore_index=True)
    a = R.assemble(pub, fs)
    assert a["counts"] == {"published_transfers": 240, "with_a_fit_prediction_there": 238, "fit_prediction_in_another_position": 1,
                           "without_a_term": 0, "scored": 238}
    m = a["whole"].set_index("player")
    assert "p0" not in m.index and "p1" not in m.index and "r" not in m.index and m.index.is_unique
    qb, rb, wr = m[m["position"] == "QB"].iloc[0], m[m["position"] == "RB"].iloc[0], m[m["position"] == "WR"].iloc[0]
    assert qb[R.REGISTERED] == pytest.approx(qb["fit_share"] * 400 * 6.0) and rb[R.REGISTERED] == pytest.approx(rb["fit_share"] * 300 * 6.0)
    assert wr[R.REGISTERED] == pytest.approx(wr["fit_share"] * 400 * 9.0)         # his own yards per target, not the program's
    R_boot, R.N_BOOT = R.N_BOOT, 200
    try:
        res = R.compare(a["whole"], R.REGISTERED, ("point", "carry"))
    finally:
        R.N_BOOT = R_boot
    assert res["within"][R.REGISTERED] > 0.9 and res["edge"]["point"]["interval_90"][0] > 0
    with pytest.raises(AssertionError, match="more than one fit prediction"):
        R.assemble(pub, pd.concat([fs, fs.iloc[[3]]], ignore_index=True))


def test_the_yards_test_is_registered_on_the_fit_candidates_frozen_file():
    import yaml
    e = V.registered_yards()
    fit = V.registered()["fit"]["frozen"]
    assert all(e["frozen"][k] == fit[k] for k in ("sha256", "object", "rows")) and e["problem"] == "yards"
    assert e["pass_gate"] == {"beats_baseline": ["published"], "ci_excludes_zero": True, "min_skill": 0.0,
                              "rule": e["pass_gate"]["rule"], "decided": e["pass_gate"]["decided"]}
    assert e["baselines"] == ["published", "last_season"] and float(e["min_coverage"]) == V.YARDS_MIN_COVERAGE
    assert "after the opening" in e["registered"] and e["decided_by"].startswith("Matt, 2026-12-06")
    dev = json.loads((V.ROOT / e["development"]["record"]).read_text(encoding="utf-8"))["of_record"]
    assert dev["version"] == e["version"] and dev["edge"]["point"]["point"] == e["development"]["edge_over_published"]
    assert dev["edge"]["point"]["interval_90"] == e["development"]["ci90"] and dev["rows"] == e["development"]["rows"]
    reh = json.loads((V.ROOT / e["rehearsal"]["record"]).read_text(encoding="utf-8"))["yards"]
    for k in ("early", "finished"):
        assert reh[k]["run"] and reh[k]["edge"]["point"]["point"] == e["rehearsal"][k]["edge_over_published"]
        assert reh[k]["edge"]["point"]["interval_90"] == e["rehearsal"][k]["ci90"] and reh[k]["coverage"] == e["rehearsal"]["coverage"]
    assert reh["early"]["within"] != reh["finished"]["within"]                 # the early reading is not the finished season
    # The candidates frozen before the opening are as they were: this entry is not among them.
    block = yaml.safe_load((V.ROOT / "models/cfb/player_projection/card.yml").read_text(encoding="utf-8"))["backtest"]["vault"]
    assert [c["name"] for c in block["candidates"]] == ["search_share_v1", "search_stay_v1"] and [c["name"] for c in block["after_opening"]] == [e["name"]]


def test_the_yards_test_reads_once_after_the_opening_it_follows(tmp_path):
    bucket = LocalStore(tmp_path / "b")
    entry = V.registered_yards()
    as_of, held = pd.Timestamp("2026-12-03"), {"completed_games": 1, "last": "2026-11-28"}
    with pytest.raises(SystemExit, match="first opening has no result on record"):
        V._yards_reading(bucket, "yards_first", as_of, held, "", tmp_path / "out.json")
    bucket.put_new(V.RECORD.format(season=V.SEASON, which="first"), json.dumps({"as_of": "2026-12-03", "frozen": {}}).encode())
    bucket.put_new(V.RESULT.format(season=V.SEASON, which="first"), b"{}")
    with pytest.raises(SystemExit, match="reads the same date"):
        V._yards_reading(bucket, "yards_first", pd.Timestamp("2026-12-06"), held, "", tmp_path / "out.json")
    with pytest.raises(V.NotFrozen, match="not in the bucket"):               # the file is checked before anything is recorded
        V._yards_reading(bucket, "yards_first", as_of, held, "", tmp_path / "out.json")
    assert bucket.get(V.RECORD.format(season=V.SEASON, which="yards_first")) is None
    entries = {"yards": entry}
    with pytest.raises(V.AlreadyOpened, match="no first opening"):
        V.record_opening(bucket, V.SEASON, "yards_final", pd.Timestamp("2027-02-01"), entries)
    V.record_opening(bucket, V.SEASON, "yards_first", as_of, entries)
    with pytest.raises(V.AlreadyOpened, match="exactly one"):
        V.record_opening(bucket, V.SEASON, "yards_first", as_of, entries)
    V.record_opening(bucket, V.SEASON, "yards_final", pd.Timestamp("2027-02-01"), entries)


def test_the_yards_reading_serves_the_sealed_seasons_tables_no_later_than_its_date(monkeypatch):
    """The projection's outcome code asks for a season as of the March after it; the yards test's loader answers with
    the reading's date for that season's tables and leaves every other table's date alone."""
    from backtest.asof import Loader
    asked = []
    monkeypatch.setattr(Loader, "load", lambda self, table, as_of, columns=None: asked.append((table, pd.Timestamp(as_of))) or pd.DataFrame())
    L = V.read_as_of(2026, pd.Timestamp("2026-12-03"))
    L.load("plays_2026", pd.Timestamp("2027-03-01"))
    L.load("plays_2026", pd.Timestamp("2026-05-01"))
    L.load("plays_2025", pd.Timestamp("2026-03-01"))
    L.load("coaches", pd.Timestamp("2027-03-01"))
    assert asked == [("plays_2026", pd.Timestamp("2026-12-03")), ("plays_2026", pd.Timestamp("2026-05-01")),
                     ("plays_2025", pd.Timestamp("2026-03-01")), ("coaches", pd.Timestamp("2027-03-01"))]


# ---- BOARD-VALUE-TEST: the value index's clean test ------------------------------------------------------------------------
def test_the_value_test_is_registered_on_the_weights_fitted_before_the_opening(tmp_path):
    import shutil
    e = V.registered_value()
    fit = json.loads((V.ROOT / "cfb/portal/output/value_fit.json").read_text(encoding="utf-8"))
    assert e["problem"] == "value" and e["model"] == fit["chosen"] == "B" and e["frozen"]["sha256"] == V.weights_hash(fit["weights_B"])
    assert e["decided"].startswith("Matt, 2026-12-07") and "every position" in e["gate"] and "90% interval above zero" in e["gate"]
    assert "2022-2025" in e["frozen"]["of"] and fit["windows"] == list(V.VALUE_WINDOWS) and 2026 not in fit["windows"]
    # Weights that are not the registered ones are refused before anything is read.
    root = tmp_path / "r"
    for f in (V.VALUE_CARD, "cfb/portal/output/value_fit.json"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(V.ROOT / f, root / f)
    assert V.registered_value(root)["frozen"] == e["frozen"]
    fit["weights_B"]["QB"]["y1"] += 0.001
    (root / "cfb/portal/output/value_fit.json").write_text(json.dumps(fit), encoding="utf-8")
    with pytest.raises(V.NotFrozen, match="not the ones the entry names"):
        V.registered_value(root)


def test_the_value_test_reads_once_the_same_games_as_the_opening_it_follows(tmp_path, monkeypatch):
    bucket = LocalStore(tmp_path / "b")
    as_of, held = pd.Timestamp("2026-12-03"), {"completed_games": 891, "last": "2026-11-28"}
    calls = []
    monkeypatch.setattr(V, "value", lambda season, when, entry, log=print: calls.append(when) or {"run": True, "passed": False})
    out = tmp_path / "out.json"
    monkeypatch.setattr(V, "ROOT", tmp_path)            # the reading names its file relative to the repository
    with pytest.raises(SystemExit, match="first opening has no result on record"):
        V._value_reading(bucket, "value_first", as_of, held, "", out)
    bucket.put_new(V.RECORD.format(season=V.SEASON, which="first"), json.dumps({"as_of": "2026-12-03", "frozen": {}}).encode())
    bucket.put_new(V.RESULT.format(season=V.SEASON, which="first"), json.dumps({"opening": {"games": held}}).encode())
    with pytest.raises(SystemExit, match="reads the same date"):
        V._value_reading(bucket, "value_first", pd.Timestamp("2026-12-07"), held, "", out)
    with pytest.raises(SystemExit, match="nothing is read"):                 # a later pull's games are not the opening's
        V._value_reading(bucket, "value_first", as_of, {"completed_games": 901, "last": "2026-12-05"}, "", out)
    assert not calls and bucket.get(V.RECORD.format(season=V.SEASON, which="value_first")) is None
    assert V._value_reading(bucket, "value_first", as_of, held, "", out) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert calls == [as_of] and res["value"] == {"run": True, "passed": False} and res["opening"]["which"] == "value_first"
    assert json.loads(bucket.get(V.RESULT.format(season=V.SEASON, which="value_first"))) == res
    with pytest.raises(V.AlreadyOpened, match="exactly one"):
        V._value_reading(bucket, "value_first", as_of, held, "", out)
    assert calls == [as_of]


def test_the_value_rehearsal_cannot_read_the_sealed_seasons_results(monkeypatch):
    from backtest.asof import Loader
    asked = []
    monkeypatch.setattr(Loader, "load", lambda self, table, as_of, columns=None: asked.append(table) or pd.DataFrame())
    L = V.no_outcomes(2026)
    for t in ("plays_2026", "games_2026", "players_play_players_2026"):
        with pytest.raises(V.OutcomeRead):
            L.load(t, pd.Timestamp("2027-03-01"))
    for t in ("teams_2026", "players_portal_2026", "plays_2025", "players_roster_2025", "coaches"):
        L.load(t, pd.Timestamp("2026-05-01"))
    assert asked == ["teams_2026", "players_portal_2026", "plays_2025", "players_roster_2025", "coaches"]


def test_the_value_test_scores_the_frozen_weights_by_the_registered_check(monkeypatch):
    """Made-up rows: an index that orders players better than last season's yards at every position passes, and the
    result holds the registered check's figures by position. No season is read."""
    from cfb.portal import value as PV
    rng = np.random.default_rng(5)
    n = 800
    pos = np.repeat(list(PV.POSITIONS), n // 4)
    y1, y2, d1 = rng.gamma(2, 300, n), rng.gamma(2, 250, n), rng.integers(-1, 2, n).astype(float)
    fit = json.loads(PV.FIT.read_text(encoding="utf-8"))
    d = pd.DataFrame({"window": 2026, "pos": pos, "y1": y1, "y2": y2, "d1": d1, "has2": True, "proj": rng.gamma(2, 300, n), "vor": rng.normal(size=n)})
    truth = PV.predict(d, fit["weights_B"], PV.COLS["B"])
    d["actual"] = np.maximum(truth + rng.normal(0, 60, n), 0.0)

    class Quiet:
        served = []
    monkeypatch.setattr(V, "read_as_of", lambda season, as_of: Quiet())
    monkeypatch.setattr(V, "_value_rows", lambda L, t, outcome: d.copy())
    r = V.value(2026, pd.Timestamp("2026-12-03"), V.registered_value(), log=lambda s: None)
    assert r["run"] and r["model"] == "B" and r["inputs"]["rows"] == n and set(r["check"]) == set(PV.POSITIONS)
    for g in PV.POSITIONS:
        c = r["check"][g]
        assert c["n"] == n // 4 and c["B"]["rho"] > c["rho_last_yards"] and c["B"]["edge_90"][0] <= c["B"]["edge"] <= c["B"]["edge_90"][1]
        assert c["B"]["passes"] == (c["B"]["edge_90"][0] > 0)
    assert r["passed"] == all(r["check"][g]["B"]["passes"] for g in PV.POSITIONS) and r["passed"]
    # The same rows with the outcome shuffled: nothing passes.
    d["actual"] = rng.permutation(d["actual"].to_numpy())
    assert not V.value(2026, pd.Timestamp("2026-12-03"), V.registered_value(), log=lambda s: None)["passed"]


def test_the_value_rehearsal_on_record_reproduced_the_fit_and_read_no_result():
    r = json.loads((V.ROOT / "cfb/research/output/vault_value_rehearsal_2026.json").read_text(encoding="utf-8"))
    fit = json.loads((V.ROOT / "cfb/portal/output/value_fit.json").read_text(encoding="utf-8"))
    assert r["ready"] and r["weights_sha256"] == V.registered_value()["frozen"]["sha256"]
    assert r["fitted_windows"]["reproduced"] and r["fitted_windows"]["weights_reproduced"] and r["fitted_windows"]["rows"] == fit["rows"]
    assert r["fitted_windows"]["again"] == r["fitted_windows"]["on_record"]
    s = r["sealed_window"]
    assert s["season"] == V.SEASON and s["results_read"] is False and s["a_prediction_for_every_row"] and s["rows"] == sum(s["by_position"].values())


def test_the_value_cards_reason_quotes_its_clean_tests_stored_result():
    import yaml
    card = yaml.safe_load((V.ROOT / V.VALUE_CARD).read_text(encoding="utf-8"))
    r = json.loads((V.ROOT / card["clean_test"]["opened"]["record"]).read_text(encoding="utf-8"))
    v, reason = r["value"], " ".join(card["experimental"].split())
    assert r["opening"]["which"] == "value_first" and r["opening"]["as_of"] == "2026-12-03" and r["opening"]["games"]["last"] == "2026-11-28"
    assert r["opening"]["frozen"]["value"] == card["clean_test"]["frozen"]["sha256"] == v["weights_sha256"]
    assert v["passed"] is card["clean_test"]["opened"]["passed"] is False and v["positions_passing"] == card["clean_test"]["opened"]["positions_passing"]
    assert "did not pass" in reason and f"{v['inputs']['rows']} players" in reason
    for g in ("QB", "RB", "WR", "TE"):
        c = v["check"][g]
        assert f"{c['B']['rho']:.2f} vs. {c['rho_last_yards']:.2f}" in reason, g
        assert c["B"]["passes"] == (c["B"]["edge_90"][0] > 0) == (g in v["positions_passing"])
        if g != "TE":
            assert f"{c['B']['edge_90'][0]:.2f} to {c['B']['edge_90'][1]:.2f}" in reason, g
    assert f"{v['check']['QB']['n']} quarterbacks, {v['check']['TE']['n']} tight ends" in reason


# ---- SHARE-LEVEL: the share of a player who is back ----------------------------------------------------------------------
def _share_back_card(tmp_path, frozen):
    import yaml
    card = yaml.safe_load((V.ROOT / V.SHARE_BACK_CARD).read_text(encoding="utf-8"))
    if frozen is not None:
        card["clean_test"]["frozen"] = frozen
    else:
        card["clean_test"].pop("frozen", None)
    (tmp_path / V.SHARE_BACK_CARD).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / V.SHARE_BACK_CARD).write_text(yaml.safe_dump(card), encoding="utf-8")
    return tmp_path


def test_the_share_back_test_is_registered_with_the_share_candidates_gate_and_needs_its_frozen_file(tmp_path):
    import yaml
    e = yaml.safe_load((V.ROOT / V.SHARE_BACK_CARD).read_text(encoding="utf-8"))["clean_test"]
    assert e["problem"] == "share_back" and e["decided"].startswith("Matt, 2026-12-09") and e["baselines"] == ["continues", "three_season", "translated"]
    assert "90% interval" in e["gate"] and "above zero" in e["gate"] and "same team in 2026" in e["rows"] and "through 2025" in e["trained_on"]
    with pytest.raises(V.NotFrozen, match="no frozen file"):
        V.registered_share_back(_share_back_card(tmp_path / "a", None))
    f = {"sha256": "a" * 64, "object": "vault/cfbm/share_back/" + "a" * 64 + ".csv"}
    assert V.registered_share_back(_share_back_card(tmp_path / "b", f))["frozen"] == f


def test_the_share_back_test_reads_once_the_same_games_as_the_opening_it_follows(tmp_path, monkeypatch):
    bucket = LocalStore(tmp_path / "b")
    as_of, held = pd.Timestamp("2026-12-03"), {"completed_games": 891, "last": "2026-11-28"}
    frozen, _ = _frozen()
    data = S.frozen_bytes(frozen)
    entry = _entry("share_back", data)
    bucket.put_new(entry["frozen"]["object"], data)
    calls = []
    monkeypatch.setattr(V, "registered_share_back", lambda: entry)
    monkeypatch.setattr(V, "share_back", lambda season, when, e, f, log=print: calls.append((when, len(f))) or {"run": True, "passed": False})
    monkeypatch.setattr(V, "ROOT", tmp_path)
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit, match="first opening has no result on record"):
        V._share_back_reading(bucket, "share_back_first", as_of, held, "", out)
    bucket.put_new(V.RECORD.format(season=V.SEASON, which="first"), json.dumps({"as_of": "2026-12-03", "frozen": {}}).encode())
    bucket.put_new(V.RESULT.format(season=V.SEASON, which="first"), json.dumps({"opening": {"games": held}}).encode())
    with pytest.raises(SystemExit, match="reads the same date"):
        V._share_back_reading(bucket, "share_back_first", pd.Timestamp("2026-12-09"), held, "", out)
    with pytest.raises(SystemExit, match="nothing is read"):
        V._share_back_reading(bucket, "share_back_first", as_of, {"completed_games": 901, "last": "2026-12-05"}, "", out)
    assert not calls and bucket.get(V.RECORD.format(season=V.SEASON, which="share_back_first")) is None
    assert V._share_back_reading(bucket, "share_back_first", as_of, held, "", out) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert calls == [(as_of, len(frozen))] and res["share_back"] == {"run": True, "passed": False} and res["opening"]["which"] == "share_back_first"
    assert res["opening"]["frozen"] == {"share_back": entry["frozen"]["sha256"]}
    assert json.loads(bucket.get(V.RESULT.format(season=V.SEASON, which="share_back_first"))) == res
    with pytest.raises(V.AlreadyOpened, match="exactly one"):
        V._share_back_reading(bucket, "share_back_first", as_of, held, "", out)
    assert len(calls) == 1


def test_the_share_back_test_scores_only_players_who_were_back(monkeypatch):
    import contextlib
    frozen, truth = _frozen(n=800, seed=4)
    frozen = frozen.assign(continues=np.clip(0.3 + 0.1 * frozen["weak"], 0, 1))
    rng = np.random.default_rng(1)
    stay = pd.Series(np.where(rng.random(len(frozen)) < 0.6, 1.0, 0.0), index=frozen["entity"])
    stay.iloc[:5] = np.nan                                           # on no team the season before: no stay outcome
    y = pd.DataFrame({"y_stay": stay, "y_share": truth.where(stay == 1, 0.0)})
    monkeypatch.setattr(V, "opened", contextlib.contextmanager(lambda season, as_of, loader=None: (yield object())))
    monkeypatch.setattr(V.store, "load_groups", lambda: None)
    monkeypatch.setattr(V.targets, "outcomes", lambda ctx, season: y)
    r = V.share_back(2026, pd.Timestamp("2026-12-03"), _entry("share_back", b"x"), frozen, log=lambda s: None)
    n_back = int((stay == 1).sum())
    assert r["rows_frozen"] == 800 and r["rows_scored"] == n_back and r["not_on_a_team_the_season_before"] == 5
    assert r["passed"] and r["baselines"]["weak"]["edge"]["ci90"][0] > 0 and r["were_back"] == round(n_back / 800, 4)
    # Over every frozen row the players who left count as 0: a different question, reported and not the gate.
    assert r["every_frozen_row"]["rows_scored"] == 800 and r["every_frozen_row"]["within"] < r["within"]
    assert all("range_held" not in x for x in r["level"]) and sum(x["n"] for x in r["level"] if x["last_season"] == "all") == n_back
