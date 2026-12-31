"""Every third-party GitHub Action is pinned to a full commit SHA (OPS-1): a moved tag can't change
what runs with write access to the repo. Dependabot (github-actions) keeps the pins current."""
import json
import os
import re
import shutil
import subprocess
import tomllib

import pytest
import yaml

from sparvi.config import ROOT

USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)", re.M)


def test_the_cfb_research_workflow_lets_only_aggregates_out():
    """dev-cfb (CFBM-2b): run by hand, read-only, no artifact (a public repository's artifacts are public); the only
    files it prints are the catalog and its report; row-level blocks go to the repository's cache and nowhere else."""
    text = (ROOT / ".github/workflows/dev-cfb.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(text)
    assert list(wf[True]) == ["workflow_dispatch"] and wf["permissions"] == {"contents": "read"}       # `on` parses as True
    steps = wf["jobs"]["develop"]["steps"]
    uses = [s["uses"] for s in steps if "uses" in s]
    assert not [u for u in uses if "upload-artifact" in u] and all(len(u.split("@")[1].split()[0]) == 40 for u in uses)
    emits = [s["run"] for s in steps if "dev_results.py emit" in str(s.get("run"))]
    assert emits == ["uv run python scripts/dev_results.py emit cfb/research/output/features.json review/cfb-models/features.md",
                     "uv run python scripts/dev_results.py emit cfb/research/output/novel_exam.json review/cfb-models/novel.md",
                     "uv run python scripts/dev_results.py emit cfb/research/output/reliability.json review/cfb-models/reliability.md",
                     'uv run python scripts/dev_results.py emit "cfb/research/output/search_${PROBLEM}_part_${PART}.json"',
                     'uv run python scripts/dev_results.py emit "cfb/research/output/rehearsal_$PROBLEM.json"',
                     'uv run python scripts/dev_results.py emit "cfb/research/output/freeze_$PROBLEM.json"',
                     "uv run python scripts/dev_results.py emit cfb/research/output/vault_rehearsal_2025.json",
                     'uv run python scripts/dev_results.py emit "cfb/research/output/dress_$PROBLEM.json"',
                     'uv run python scripts/dev_results.py emit "cfb/research/output/vault_2026_$WHICH.json"',
                     'uv run python scripts/dev_results.py emit "cfb/research/output/vault_2026_yards_$WHICH.json"',
                     "uv run python scripts/dev_results.py emit cfb/research/output/vault_value_rehearsal_2026.json",
                     'uv run python scripts/dev_results.py emit "cfb/research/output/vault_2026_value_$WHICH.json"',
                     'uv run python scripts/dev_results.py emit "cfb/research/output/refit_rehearsal_${PROBLEM}_${AS_OF//-/}.json"',
                     'uv run python scripts/dev_results.py emit "cfb/research/output/refit_$PROBLEM.json"',
                     "uv run python scripts/dev_results.py emit cfb/research/output/serve_early_fit.json",
                     "uv run python scripts/dev_results.py emit cfb/research/output/serve_levels_fit.json",
                     'uv run python scripts/dev_results.py emit "cfb/research/output/serve_$PROBLEM.json"',
                     "uv run python scripts/dev_results.py emit cfb/research/output/served_board_fit.json",
                     "uv run python scripts/dev_results.py emit cfb/research/output/served_board_share.json",
                     "uv run python scripts/dev_results.py emit cfb/research/output/share_early_table.json",
                     "uv run python scripts/dev_results.py emit cfb/research/output/share_early.json",
                     'uv run python scripts/dev_results.py emit "cfb/research/output/serve_ranges_$PROBLEM.json"',
                     "uv run python scripts/dev_results.py emit cfb/proj/output/development_rebuilt.json cfb/proj/output/development_rebuilt_ranges.json",
                     "uv run python scripts/dev_results.py emit cfb/proj/output/development_ypt_regime.json",
                     "uv run python scripts/dev_results.py emit cfb/proj/output/development_1x_folds_fixed.json",
                     "uv run python scripts/dev_results.py emit cfb/proj/output/development_board_yards.json",
                     "uv run python scripts/dev_results.py emit cfb/research/output/share_back.json",
                     "uv run python scripts/dev_results.py emit cfb/research/output/share_back_rule.json",
                     "uv run python scripts/dev_results.py emit cfb/research/output/freeze_share_back.json",
                     'uv run python scripts/dev_results.py emit "cfb/research/output/vault_2026_share_back_$WHICH.json"',
                     "uv run python scripts/dev_results.py emit cfb/transfer_value/output/predict.json"]
    saved = [s["with"]["path"] for s in steps if "cache/save" in str(s.get("uses"))]
    assert saved == ["data/raw/cfb/research/blocks"]
    # Blocks are reused only on the same model of processor (two processors round a matrix solve differently, and the
    # leak rebuild compares exactly).
    keys = [s["with"]["key"] for s in steps if "cache" in str(s.get("uses")) and "research/blocks" in str(s["with"].get("path"))]
    assert len(keys) == 2 and all("steps.cpu.outputs.id" in k for k in keys)
    assert "git push" not in text and "git commit" not in text and "to_string" not in text and ".head(" not in text
    # The scoring run's summary on record is written only when asked (--record), and only here: the daily portal job
    # commits board data and the ledger, and a tracked file it changed and did not commit stopped its push (Dec 4 2026).
    assert "uv run python -m cfb.portal.served --record" in text
    portal = (ROOT / ".github/workflows/portal.yml").read_text(encoding="utf-8")
    assert "run: uv run python -m cfb.portal.served\n" in portal and "--record" not in portal
    assert "changed and not committed by this job" in portal
    # CFBM-PUBLISH (4): the returning rooms are made after the board (a room leaves out the board's players) and before
    # the standing tests, with a missing scored table a failure; the summary on record is left alone here too.
    room, freeze, tests = (portal.index(x) for x in ("run: uv run python -m cfb.portal.room\n", "run: uv run python cfb/portal/freeze.py", "run: uv run python -m plausibility cfb"))
    assert freeze < room < tests and portal.count('SPARVI_REQUIRE_SCORED: "1"') == 2
    assert "run: uv run python scripts/dev_board_room.py\n" in text


def test_actions_are_pinned_to_commit_shas():
    loose = []
    for wf in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        for ref in USES.findall(wf.read_text(encoding="utf-8")):
            if ref.startswith("./"):
                continue                          # this repo's own reusable workflows
            if not re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref):
                loose.append(f"{wf.name}: {ref}")
    assert not loose, "pin these to a commit SHA (with a # vX.Y.Z comment):\n" + "\n".join(loose)


def _site_paths() -> re.Pattern:
    wf = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")
    return re.compile(re.search(r"SITE_PATHS: '(.+)'", wf).group(1))


def test_site_check_runs_for_everything_the_site_reads():
    """check.yml skips the render and browser test only when a pull request touches none of these."""
    pat = _site_paths()
    must_run = ["site/baseball/stuff-plus/index.qmd", "site/data/nfl/meta.json", "site/assets/js/sparvi.js",
                "site/build/seo.py", "site/_quarto.yml", "sparvi/io.py", "sparvi/registry.py", "sparvi.toml",
                "baseball/export_site_data.py", "nfl/export_site_data.py", "cfb/export_site_data.py", "nfl/team_pages.py",
                "cfb/team_pages.py", "football/common/pages.py", "tests/test_site.py", "tests/conftest.py", "uv.lock",
                "pyproject.toml", "build.sh", ".github/workflows/check.yml"]
    assert [f for f in must_run if not pat.search(f)] == []
    may_skip = ["models/baseball/stuff_plus/card.yml", "models/nfl/team_efficiency/versions/1.0.1.json",
                "nfl/team_efficiency/adjusted.py", "review/model-changes.md", "backtest/runner.py", "README.md",
                "tests/test_registry.py", "ingest/nfl/pull.py", ".github/workflows/nfl.yml"]
    assert [f for f in may_skip if pat.search(f)] == []


def test_site_check_never_skips_when_change_detection_fails():
    wf = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")
    assert "always() && (needs.changes.result != 'success' || needs.changes.outputs.site == 'true')" in wf


def test_backtest_gets_the_history_season_from_cache_before_r2():
    """PQ-TEST-2: the Stuff+ backtest trains on a season the refresh never pulls. Pull requests without secrets
    (Dependabot) must find it in the cache; R2 is read only when the cache misses."""
    steps = {s.get("name"): s for s in yaml.safe_load((ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8"))
             ["jobs"]["run"]["steps"]}
    cache, r2, save = (steps[n] for n in ("Restore the history season (cache)", "Restore the history season (R2 snapshots)",
                                           "Save the history season"))
    assert cache["with"]["key"] == save["with"]["key"] and cache["with"]["path"] == save["with"]["path"]
    assert "steps.hist.outputs.cache-hit != 'true'" in r2["if"] and "steps.hist.outputs.cache-hit != 'true'" in save["if"]
    assert "ingest.baseball.history restore" in r2["run"]
    names = list(steps)
    assert names.index("Restore the history season (R2 snapshots)") < names.index("Pull missing batter heights (MLB Stats API)")


def test_backtests_run_one_job_a_model_and_one_job_decides():
    """BT-CI-FAST: `run` is a job per selected model, each restoring its own sport's data; the job named `backtest`
    (the required check on main) runs whatever happened to them, merges their results and decides."""
    wf = yaml.safe_load((ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8"))
    jobs = wf["jobs"]
    assert list(jobs) == ["select", "run", "backtest"]
    run, last = jobs["run"], jobs["backtest"]
    assert run["needs"] == "select" and run["strategy"]["fail-fast"] is False
    assert run["strategy"]["matrix"]["include"] == "${{ fromJSON(needs.select.outputs.matrix) }}"
    text = (ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8")
    assert "steps.sel.outputs.sports" not in text                      # data steps key on the job's own sport
    assert all("matrix.sport ==" in str(s["if"]) for s in run["steps"]
               if "Restore" in str(s.get("name")) and s.get("name") != "Restore stored backtest fits")      # that one is per model
    assert any("--only" in str(s.get("run")) and "--fast" in str(s.get("run")) for s in run["steps"])
    assert last["needs"] == ["select", "run"] and "always()" in last["if"]
    decide = last["steps"][-1]["run"]
    assert "steps.merge.outputs.ok" in decide and "needs.run.result" in decide
    assert any("--merge" in str(s.get("run")) and "--ran" in str(s.get("run")) for s in last["steps"])
    # A merge to main never cancels the full run of the merge before it; a new push to a pull request does replace its own.
    assert wf["concurrency"]["group"] == "backtest-${{ github.event_name == 'push' && github.sha || github.ref }}"
    # Third-party steps are pinned to a commit.
    uses = [s["uses"] for j in jobs.values() for s in j["steps"] if "uses" in s]
    assert uses and all("@" in u and len(u.split("@")[1].split()[0]) == 40 for u in uses)


def test_a_merge_to_main_can_see_what_it_changed():
    """The selection on a push compares with the commit before it, which needs the history. `cond && 0 || 1` is always
    1 in a workflow expression (0 counts as false): until Dec 1 2026 that left a push without history, and every merge
    backtested every model. No workflow may choose between numbers that way."""
    import re
    wf = yaml.safe_load((ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8"))
    depth = next(s["with"]["fetch-depth"] for s in wf["jobs"]["select"]["steps"] if "fetch-depth" in (s.get("with") or {}))
    assert depth == "${{ github.event_name == 'push' && '0' || '1' }}"
    for f in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        assert not re.search(r"&&\s*(0|false|''|\"\")\s*\|\|", f.read_text(encoding="utf-8")), f.name


def test_stored_backtest_fits_stay_in_the_cache_and_out_of_the_artifact():
    """LOC-BT-STORE: a model's stored fits travel between runs in the repository's cache, restored before the backtest
    and saved after it only when something new was fitted. They are private: the artifact a run job uploads is its
    `out/` folder and nothing else."""
    steps = yaml.safe_load((ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8"))["jobs"]["run"]["steps"]
    names = [s.get("name") for s in steps]
    restore, save = steps[names.index("Restore stored backtest fits")], steps[names.index("Save the stored backtest fits")]
    assert restore["with"]["path"] == save["with"]["path"] == "data/raw/backtest_fits/${{ matrix.model }}"
    assert names.index("Restore stored backtest fits") < names.index("Fast backtest (pull request)") < names.index("Fits to keep") < names.index("Save the stored backtest fits")
    assert "steps.fits.outputs.new != '0'" in save["if"]
    upload = next(s for s in steps if "upload-artifact" in str(s.get("uses")))
    assert upload["with"]["path"] == "out/"


def test_batter_heights_are_saved_whenever_the_pull_adds_one():
    """Saved only on a cold cache, the Nov 13 file was restored for good and 444 batters were asked of the source every
    run: the one live read in Location+'s training frame, and the likely reason its stored fits were fitted again on
    unchanged code (Dec 2 2026)."""
    import yaml
    wf = yaml.safe_load((ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8"))
    steps = wf["jobs"]["run"]["steps"]
    names = [s.get("name") for s in steps]
    order = [names.index(n) for n in ("Restore batter heights", "Note the heights on file", "Pull missing batter heights (MLB Stats API)",
                                      "Note the heights after the pull", "Save batter heights")]
    assert order == sorted(order)
    save = steps[names.index("Save batter heights")]
    assert "steps.heights_before.outputs.sha != steps.heights_after.outputs.sha" in save["if"] and "cache-matched-key" not in save["if"]
    assert save["with"]["key"] == "baseball-heights-${{ github.run_id }}-${{ matrix.model }}"
    restore = steps[names.index("Restore batter heights")]
    assert restore["with"]["restore-keys"] == "baseball-heights-"


def test_a_full_run_hands_its_report_files_to_the_job_that_commits_them(tmp_path):
    """BT-REPORTS-LOST (Dec 9 2026): the per-model jobs listed their reports with a quoted pattern that named no file,
    so from Dec 1 every full run logged its result and committed no report, and the publish gate (which reads a
    report's date) was eight days from calling every model stale. The step's own listing commands, run in a
    repository with one rewritten report and one new one, must name both and nothing else."""
    import subprocess
    steps = yaml.safe_load((ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8"))["jobs"]["run"]["steps"]
    run = next(s for s in steps if s.get("name") == "Collect the result, reports and run-log lines")["run"]
    listing = re.search(r"\{ (git ls-files -m -- '[^']+'); (git ls-files -o --exclude-standard -- '[^']+'); \}", run)
    assert listing, "the step no longer lists report files the way this test reads"

    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    folder = tmp_path / "models" / "baseball" / "stuff_plus" / "backtest"
    folder.mkdir(parents=True)
    (folder / "1.0.0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "models" / "baseball" / "stuff_plus" / "card.yml").write_text("a: 1", encoding="utf-8")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "first")
    (folder / "1.0.0.json").write_text('{"ran_at": "later"}', encoding="utf-8")
    (folder / "1.1.0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "models" / "baseball" / "stuff_plus" / "card.yml").write_text("a: 2", encoding="utf-8")
    found = set()
    for command in listing.groups():
        pattern = re.search(r"'([^']+)'", command).group(1)
        found |= set(git(*command.split(" -- ")[0].split()[1:], "--", pattern).split())
    assert found == {"models/baseball/stuff_plus/backtest/1.0.0.json", "models/baseball/stuff_plus/backtest/1.1.0.json"}


@pytest.mark.parametrize("models", [["stuff_plus"], ["stuff_plus", "nfl_win_prob"]])
def test_the_committing_job_finds_the_reports_of_one_model_and_of_several(tmp_path, models):
    """BT-REPORTS-LOST, second cause (Dec 9 2026): with one artifact the download step unpacks it into results/ itself;
    with several, each into a folder of its own. The loop read only the folders, so a run of one model on main (a
    candidate's official test) committed nothing. The step's own loop, run on both layouts, must lay every report in
    the tree and add every run-log line."""
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("needs bash")
    steps = yaml.safe_load((ROOT / ".github/workflows/backtest.yml").read_text(encoding="utf-8"))["jobs"]["backtest"]["steps"]
    run = next(s for s in steps if s.get("name") == "Commit reports and the run log")["run"]
    loop = re.search(r'^ *for d in [^\n]*results[^\n]*; do\n.*?^ *done$', run, re.S | re.M)
    assert loop, "the step no longer lays the reports over the tree the way this test reads"
    results, repo = tmp_path / "results", tmp_path / "repo"
    (repo / "backtest" / "runs").mkdir(parents=True)
    (repo / "backtest" / "runs" / "runs.jsonl").write_text("earlier\n", encoding="utf-8", newline="\n")
    for m in models:
        d = results if len(models) == 1 else results / f"backtest-{m}"
        (d / "tree" / "models" / "x" / m / "backtest").mkdir(parents=True)
        (d / "tree" / "models" / "x" / m / "backtest" / "1.0.0.json").write_text("{}", encoding="utf-8")
        (d / "result.json").write_text("{}", encoding="utf-8")
        (d / "runs.jsonl").write_text(f"{m}\n", encoding="utf-8", newline="\n")
    subprocess.run([bash, "-ec", loop.group(0)], cwd=repo, check=True, env={**os.environ, "RUNNER_TEMP": tmp_path.as_posix()})
    assert all((repo / "models" / "x" / m / "backtest" / "1.0.0.json").exists() for m in models)
    assert sorted((repo / "backtest" / "runs" / "runs.jsonl").read_text(encoding="utf-8").split()) == sorted(["earlier", *models])


TIMER = ROOT / "scripts/portal_timer"


def test_the_portal_timer_keeps_the_workflows_own_times():
    """PORTAL-TIMER: the outside timer and the fallback schedule say the same thing, and the timer has no address."""
    wf = yaml.safe_load((ROOT / ".github/workflows/portal.yml").read_text(encoding="utf-8"))
    timer = tomllib.loads((TIMER / "wrangler.toml").read_text(encoding="utf-8"))
    assert timer["triggers"]["crons"] == [s["cron"] for s in wf[True]["schedule"]]       # `on` parses as True
    assert "workflow_dispatch" in wf[True] and timer["workers_dev"] is False
    assert len(timer["triggers"]["crons"]) <= 5                                           # the free plan's limit


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("replies, calls, error", [
    ([204], 1, ""),
    ([200], 1, ""),
    ([502, 204], 2, ""),
    (["down", 204], 2, ""),
    ([401], 1, "GitHub answered 401"),
    ([503, 503, 503], 3, "GitHub answered 503"),
])
def test_the_portal_timer_starts_one_run_and_reports_a_failure(tmp_path, replies, calls, error):
    (tmp_path / "worker.mjs").write_text((TIMER / "worker.js").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "run.mjs").write_text("""
import worker from "./worker.mjs";
const replies = JSON.parse(process.argv[2]), seen = [];
globalThis.fetch = async (url, init) => {
  seen.push({ url, ...init });
  const status = replies.shift();
  if (status === "down") throw new Error("down");
  return new Response(null, { status });
};
let error = "";
try { await worker.scheduled({}, { GITHUB_TOKEN: "abc", RETRY_WAIT_MS: "1" }); } catch (e) { error = e.message; }
console.log(JSON.stringify({ seen, error, handlers: Object.keys(worker) }));
""", encoding="utf-8")
    run = subprocess.run(["node", "run.mjs", json.dumps(replies)], cwd=tmp_path, capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    assert len(out["seen"]) == calls and out["handlers"] == ["scheduled"]
    first = out["seen"][0]
    assert first["method"] == "POST" and json.loads(first["body"]) == {"ref": "main"}
    assert first["url"].endswith("/actions/workflows/portal.yml/dispatches") and first["headers"]["Authorization"] == "Bearer abc"
    assert error in out["error"] and bool(error) == bool(out["error"]) and "abc" not in out["error"]


@pytest.mark.parametrize("name,job", [("portal.yml", "board"), ("cfb.yml", "refresh")])
def test_a_cfb_run_drops_the_raw_caches_older_runs_saved(name, job):
    """CACHE-PRUNE (Dec 30 2026): every portal run saved a 230 MB copy of the raw CFB data under its own key; in three
    days the copies filled the repository's cache and GitHub evicted the baseball raw data, so the Dec 28 backtest
    failed. Each run now deletes every copy but its own, right after saving it, and cannot fail on that step."""
    wf = yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))
    assert wf["permissions"] == {"contents": "write", "actions": "write"}
    steps = wf["jobs"][job]["steps"]
    names = [s.get("name") for s in steps]
    save, drop = names.index("Save raw CFB data"), names.index("Drop the older raw CFB caches")
    assert drop == save + 1 and "if" not in steps[drop]
    step = steps[drop]
    assert step["env"]["KEEP"] == steps[save]["with"]["key"] == "cfb-raw-${{ github.run_id }}"
    assert "--key cfb-raw-" in step["run"] and "select(.key != env.KEEP)" in step["run"]
    assert "::warning::" in step["run"] and "exit 1" not in step["run"]


def test_the_baseball_keepalive_fails_when_a_cache_is_gone():
    """CACHE-PRUNE: the weekly job that keeps the raw baseball caches from expiring found none on Dec 28 2026 (GitHub had
    evicted them) and ended green; the backtest that needed them failed the same day. A missing cache now fails it."""
    wf = yaml.safe_load((ROOT / ".github/workflows/refresh-baseball.yml").read_text(encoding="utf-8"))
    steps = wf["jobs"]["keep-cache-warm"]["steps"]
    restores = [s for s in steps if "cache/restore" in str(s.get("uses"))]
    assert len(restores) == 2 and restores[0]["with"]["fail-on-cache-miss"] is True and restores[1]["id"] == "cur"
    stop = steps[steps.index(restores[1]) + 1]
    assert stop["if"] == "steps.cur.outputs.cache-matched-key == ''" and "exit 1" in stop["run"]
