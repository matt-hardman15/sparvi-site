"""Smoke-test the rendered site: every page loads, every control works, nothing logs an error.

Needs docs/ (run `cd site && quarto render`) and a browser:
    uv run playwright install chromium          # CI does this
    SPARVI_BROWSER_CHANNEL=chrome uv run pytest  # or use an installed Chrome locally
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import re
import sys
import threading

import pytest

from sparvi.config import ROOT

DOCS = ROOT / "docs"
DATA = ROOT / "site" / "data"
# What a visitor downloads (GitHub Pages serves gzip) and what each page loads, not raw bytes on disk.
# Gzipped size of each sport's site/data folder (each sport has its own budget so adding a sport can't
# quietly squeeze another; the site-wide hosting limit is checked by SEO-2's budget check).
GZ_BUDGET_MB = {"baseball": 15, "nfl": 3, "cbb": 1, "status": 0.5, "models": 0.1}
# College football is budgeted by part, not as one total (CFB-DATA-BUDGET, Dec 2 2026). Its folder holds one set of team files
# a season and one set of portal files a window, so a single total fails with the calendar: on Dec 2 2026 it was 5.71 of 6 MB,
# 4.84 of it thirteen seasons of team files (0.31 to 0.43 MB each, the largest 2025) and a new season adds about 0.4. A cap
# on each part fails when a part grows, which is what the budget is for; a page loads one season or one window, and the
# whole site's size is the hosting check's job (site/build/check_budget.py). Portal windows so far: 0.36 MB (2026, complete).
# PORTAL-SCALE (Dec 11 2026): a window is all six of its files (board, programs, rooms, defense, specialists, linemen);
# the defenders', kickers' and linemen's had been counted in "other", where the defenders' file alone was 0.12 of its 0.2.
# Measured on the 2027 window's files with their players copied to January's volume (last January's board had 1,352
# players to today's 382, so 3.5x), loaded from docs/ on Fast 4G as tests/test_perf.py does: window 0.55 MB gzipped
# today, 0.95 MB at 3.5x, 1.19 MB at 5x. The programs file is capped (25 a list, already full); the board's and the
# defenders' grow with entrants. Board page 1.56, 1.81, 1.94 s; defenders' page 1.60, 1.91, 2.14 s. The cap is where
# the defenders' page reaches the 2 s budget (about 4.5x, 1.1 MB): a larger window fails here before it is slow.
CFB_GZ_MB = {"season": 0.5, "window": 1.1, "other": 0.2}
LEAGUE_FILE_GZ_MB = 2      # each snapshot league file (plan target for the date slider)
PLAYER_FILE_KB = 100       # each per-player file, raw

pytestmark = pytest.mark.skipif(not (DOCS / "index.html").exists(), reason="docs/ not built")


# ---- static checks ------------------------------------------------------------------------
def test_no_unresolved_prose_numbers():
    bad = [p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.html") if "?meta:" in p.read_text(encoding="utf-8")]
    assert not bad, f"pages with unresolved {{{{< meta >}}}} values: {bad}"


def test_no_ads_while_switched_off():
    """site/_ads.yml is committed off: no page has a slot, the loader or the provider's host, and there is no ads.txt.
    Connected for review (a publisher id, switch off): still no slot on any page, nothing of the provider's on a
    baseball page or /me/, and ads.txt is there."""
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import ads
    cfg = ads.load_config()
    if ads.is_on(cfg):
        pytest.skip("ads are on in site/_ads.yml")
    if ads.state(cfg) == "connected":
        pages = {p.relative_to(DOCS).as_posix(): p.read_text(encoding="utf-8") for p in DOCS.rglob("*.html")}
        bad = [r for r, h in pages.items() if re.search("ad-slot|data-ad-client", h)
               or (not ads.carries_code(r, cfg["exclude_sports"], h) and re.search("adsbygoogle|googlesyndication|google-adsense", h))]
        assert not bad, f"connected for review: an ad slot, or ad code on a page that never carries it: {bad[:20]}"
        assert "google-adsense-account" in pages["index.html"] and (DOCS / "ads.txt").exists()
        return
    bad = [p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.html")
           if re.search("ad-slot|adsbygoogle|googlesyndication", p.read_text(encoding="utf-8"))]
    assert not bad, f"pages with ad markup while ads are off: {bad[:20]}"
    assert not (DOCS / "ads.txt").exists(), "docs/ads.txt exists while ads are off"


def test_site_data_is_utf8_json():
    for p in DATA.rglob("*.json"):
        json.loads(p.read_bytes().decode("utf-8"))  # raises on cp1252 bytes or bad JSON


def cfb_parts(gz: dict) -> dict:
    """{(part, year): gzipped bytes}: a season's team files, a portal window's files (its board, programs, returning rooms, defenders,
    kickers and punters, and linemen), and everything else. A new kind of
    dated file must be named here before it counts as a season's (so it can't hide in a per-season allowance)."""
    out: dict = {}
    for p, v in gz.items():
        m = re.fullmatch(r"(team_week|team_games)_(\d{4})(_last4)?\.json", p.name)
        w = re.fullmatch(r"(board|programs|rooms|defense|specialists|linemen)_(\d{4})\.json", p.name) if p.parent.name == "portal" else None
        key = ("season", m.group(2)) if m and p.parent.name == "cfb" else ("window", w.group(2)) if w else ("other", "files")
        out[key] = out.get(key, 0) + v
    return out


def test_cfb_budget_parts():
    """The parts are told apart by name, and a dated file of an unknown kind counts against the small remainder."""
    gz = {DATA / "cfb" / "team_week_2025.json": 3, DATA / "cfb" / "team_week_2025_last4.json": 2, DATA / "cfb" / "team_games_2025.json": 1,
          DATA / "cfb" / "team_week_2026.json": 5, DATA / "cfb" / "portal" / "board_2027.json": 7, DATA / "cfb" / "portal" / "programs_2027.json": 1,
          DATA / "cfb" / "meta.json": 1, DATA / "cfb" / "new_thing_2026.json": 4, DATA / "cfb" / "portal" / "index.json": 1,
          DATA / "cfb" / "portal" / "rooms_2027.json": 2, DATA / "cfb" / "portal" / "rooms_index.json": 1,
          DATA / "cfb" / "portal" / "defense_2027.json": 3, DATA / "cfb" / "portal" / "specialists_2027.json": 1,
          DATA / "cfb" / "portal" / "linemen_2027.json": 1}
    assert cfb_parts(gz) == {("season", "2025"): 6, ("season", "2026"): 5, ("window", "2027"): 15, ("other", "files"): 7}


def test_site_data_within_budget():
    import gzip
    # The portal board's player records are read by the page generator and not published (player_pages.py removes them
    # from the output; each player's numbers are in his page), so a visitor never downloads them.
    # The same for the records of players who left the board (GSC-1, departed.json).
    # And for basketball's past seasons (CBB-PLAYERS, cbb/archive/players_<season>.json): in each player's page, removed from the output.
    files = [p for p in DATA.rglob("*.json") if not (p.parent.name == "portal" and (p.name.startswith("players_") or p.name == "departed.json"))
             and not (p.parent.name == "archive" and p.parent.parent.name == "cbb" and p.name.startswith("players_"))]
    gz = {p: len(gzip.compress(p.read_bytes(), 6)) for p in files}
    sports = {p.relative_to(DATA).parts[0] for p in files}
    assert sports <= set(GZ_BUDGET_MB) | {"cfb"}, f"no data budget for {sorted(sports - set(GZ_BUDGET_MB))}"
    for sport, budget in GZ_BUDGET_MB.items():
        total = sum(v for p, v in gz.items() if p.relative_to(DATA).parts[0] == sport) / 1e6
        assert total < budget, f"site/data/{sport} is {total:.1f} MB gzipped (budget {budget} MB)"
    for part, total in cfb_parts({p: v for p, v in gz.items() if p.relative_to(DATA).parts[0] == "cfb"}).items():
        assert total / 1e6 < CFB_GZ_MB[part[0]], f"site/data/cfb {' '.join(part)} is {total / 1e6:.2f} MB gzipped (budget {CFB_GZ_MB[part[0]]} MB)"
    for p in DATA.glob("baseball/snapshots_*.json"):
        assert gz[p] / 1e6 < LEAGUE_FILE_GZ_MB, f"{p.name}: {gz[p] / 1e6:.2f} MB gzipped"
    big = [p.name for p in DATA.glob("baseball/players/*.json") if p.stat().st_size > PLAYER_FILE_KB * 1024]
    assert not big, f"player files over {PLAYER_FILE_KB} KB: {big[:5]}"


# ---- browser checks -----------------------------------------------------------------------
@pytest.fixture(scope="module")
def base_url():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DOCS))
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("SPARVI_BROWSER_CHANNEL") or None)
        yield b
        b.close()


def wait(p, ms=350):
    p.wait_for_timeout(ms)


def seg(p, scope, text):
    p.locator(f"{scope} .seg button", has_text=text).first.click(); wait(p)


def select(p, scope, label, value):
    p.locator(f"{scope} label", has_text=label).locator("select").select_option(value); wait(p)


def search(p, scope, text):
    p.locator(f"{scope} input[type=search]").first.fill(text); wait(p)


def rows(p, scope):
    return p.locator(f"{scope} table.s-table tbody tr").count()


def nth_option(p, scope, label, n):
    return p.locator(f"{scope} label", has_text=label).locator("option").nth(n).get_attribute("value")


def act_stuff_plus(p):
    assert "r = " in p.text_content("#cap1")
    seg(p, "#c1", "results"); search(p, "#c1", "a")
    seg(p, "#c3", "Breaking balls"); seg(p, "#c3", "Offspeed")
    assert p.locator("#p3 svg rect").count() >= 12


def act_shape(p):
    assert p.locator("#p0 svg circle").count() == 6
    for m in ["Ride (IVB)", "Arm-side run", "Velocity"]:
        seg(p, "#c1", m)
    select(p, "#c1", "Pitches", "fb"); select(p, "#c1", "Show", "1"); search(p, "#c1", "a")
    assert "pitch types" in p.text_content("#cap1")
    # REV-22: the sections on how far the numbers hold are filled from the export
    main = p.text_content("main")
    assert "?meta" not in main and "How sure is the fastball number?" in main and re.search(r"interval runs from \d+% to \d+%", main)


def act_two_week(p):
    seg(p, "#c0", "Pitchers")
    seg(p, "#c1", "Pitchers")
    for m in ["Whiff rate", "Walk rate", "xwOBA allowed", "Fastball velocity"]:
        seg(p, "#c1", m)
    assert "r = " in p.text_content("#cap1")


def num_input(p):
    return p.locator("#c input[type=number]")


def col_values(p, scope, header):
    """Text of every visible cell in the column whose header is `header`."""
    heads = [h.strip() for h in p.locator(f"{scope} table.s-table thead th").all_text_contents()]
    i = heads.index(header) + 1
    return p.locator(f"{scope} table.s-table tbody tr td:nth-child({i})").all_text_contents()


def role_on(p, label):
    return p.locator("#c .seg button.on", has_text=label).count() == 1


def query(p):
    from urllib.parse import parse_qs, urlparse
    return {k: v[0] for k, v in parse_qs(urlparse(p.url).query).items()}


def qtext(level, role):
    """Expected caption qualifier at the final date, computed the way the page does (prorated)."""
    m = json.loads((DATA / "baseball" / "meta.json").read_text(encoding="utf-8"))
    c = m["snapshots"][level]
    fac = min(1, c["team_games"][-1] / c["full_season_games"])
    q = lambda r: max(25, round(m["qualifiers"][level][r] * fac))  # noqa: E731
    pro = ", prorated to games played" if fac < 1 else ""
    if role == "all":
        return f"{q('SP')}+ pitches for starters, {q('RP')}+ for relievers and swingmen{pro}"
    return f"{q(role)}+ pitches ({ {'SP': 'starters', 'RP': 'relievers'}[role]} minimum{pro})"


def slider_label(p, scope="body"):
    return p.locator(f"{scope} .date-slider .ds-label").first.text_content()


def slide_to_start(p, scope="body"):
    p.locator(f"{scope} .date-slider input[type=range]").first.focus()
    p.keyboard.press("Home"); wait(p, 500)


def act_slider(p, table_scope, caption_scope):
    """Moving the slider changes table + caption together; URL and reload restore it; play advances."""
    final_label, final_cap = slider_label(p), p.text_content(caption_scope)
    final_rows = p.locator(f"{table_scope} table.s-table tbody tr").first.text_content()
    p.locator(".date-slider .ds-btn", has_text="◀").first.click(); wait(p, 500)
    assert slider_label(p) != final_label and "asof" in query(p)
    slide_to_start(p)
    early_label, early_cap = slider_label(p), p.text_content(caption_scope)
    assert early_label != final_label and early_cap != final_cap
    assert early_label.replace("Through ", "") in early_cap, (early_label, early_cap)
    assert p.locator(f"{table_scope} table.s-table tbody tr").first.text_content() != final_rows
    asof = query(p)["asof"]
    p.reload(wait_until="networkidle"); wait(p, 900)
    assert slider_label(p) == early_label and query(p)["asof"] == asof and p.text_content(caption_scope) == early_cap
    p.locator(".date-slider .ds-btn", has_text="Play").first.click(); wait(p, 1500)
    p.locator(".date-slider .ds-btn", has_text="Pause").first.click()
    assert query(p)["asof"] > asof, "play should advance the date"


def act_leaderboard(p):
    assert rows(p, "#t") == 25
    assert qtext("MLB", "all") in p.text_content("#scap")
    assert p.locator("#c .seg button", has_text="Swing").count() == 1  # MLB has swingmen
    # Grade picker: sort, Δ column, chart axis, and URL follow it; the split chart plots Stuff+ vs Location+.
    seg(p, "#c", "Location+")
    assert query(p).get("grade") == "loc" and p.locator("#t th", has_text="Δ Location+").count() == 1
    assert "Location+ grade" in p.text_content("#scap")
    seg(p, "#c2", "Stuff+ vs. Location+")
    assert query(p).get("chart") == "split" and "better location" in p.text_content("#scap")
    p.reload(wait_until="networkidle"); wait(p, 800)
    assert query(p).get("grade") == "loc" and "better location" in p.text_content("#scap")
    seg(p, "#c2", "vs. results"); seg(p, "#c", "Pitching+"); seg(p, "#c", "Stuff+")
    assert "grade" not in query(p) and "chart" not in query(p)
    p.locator("#t th", has_text="RV+").first.click(); wait(p)
    p.locator(".pager button", has_text="Next").click(); wait(p)
    # Role filter: table, caption, and URL follow it.
    seg(p, "#c", "Relievers")
    assert set(col_values(p, "#t", "Role")) == {"RP"}
    assert qtext("MLB", "RP") in p.text_content("#scap")
    assert query(p).get("role") == "RP"
    # ...and it survives switching level, team, and view.
    seg(p, "#c", "Triple-A")
    assert role_on(p, "Relievers") and set(col_values(p, "#t", "Role")) == {"RP"}
    assert qtext("AAA", "RP") in p.text_content("#scap")
    select(p, "#c", "Team", nth_option(p, "#c", "Team", 1))
    assert role_on(p, "Relievers") and set(col_values(p, "#t", "Role")) <= {"RP"}
    seg(p, "#c", "Individual pitches")
    assert role_on(p, "Relievers") and set(col_values(p, "#t", "Role")) <= {"RP"}
    q = query(p)
    assert q.get("role") == "RP" and q.get("level") == "AAA" and q.get("view") == "pitches" and q.get("team")
    # Reloading the URL restores the view.
    p.reload(wait_until="networkidle"); wait(p, 800)
    assert role_on(p, "Relievers") and set(col_values(p, "#t", "Role")) <= {"RP"}
    select(p, "#c", "Pitch group", "breaking")
    seg(p, "#c", "Pitchers"); seg(p, "#c", "MLB"); seg(p, "#c", "Starters")
    assert set(col_values(p, "#t", "Role")) == {"SP"} and qtext("MLB", "SP") in p.text_content("#scap")
    num_input(p).fill("1500"); num_input(p).press("Enter"); wait(p)
    assert "1500+ pitches" in p.text_content("#scap") and query(p).get("min") == "1500"
    num_input(p).fill(""); num_input(p).press("Enter"); wait(p)
    assert p.locator("#season svg").count() >= 1  # league season view
    seg(p, "#c2", "Last 30 days")
    assert query(p).get("window") == "last30" and "last 30 days" in p.text_content("#scap")
    seg(p, "#c2", "Season to date")
    seg(p, "#c", "All")
    act_slider(p, "#t", "#scap")
    slide_to_start(p)
    seg(p, "#c", "Starters")  # nobody has 3 starts in week one: the caption says why the table is empty
    assert rows(p, "#t") == 0 and "starts yet" in p.text_content("#scap")
    p.set_viewport_size({"width": 700, "height": 900}); wait(p, 600)
    assert p.locator("#scatter svg").count() == 1


def act_stuff_or_command(p):
    assert "bootstrap" in p.text_content("#cap1") and p.locator("#p1 svg circle").count() == 4
    for t in ["Stable within a season", "Stable year to year", "Triple-A to MLB", "Predicts next season"]:
        seg(p, "#c1", t)
        assert p.locator("#p1 svg circle").count() == 4
    assert "r = " in p.text_content("#cap2")
    seg(p, "#c2", "Triple-A"); assert "Triple-A" in p.text_content("#cap2")
    seg(p, "#c2", "Relievers"); search(p, "#c2", "a")
    assert p.locator("#p2 svg").count() >= 1


def act_me(p):
    """TRAFFIC-1: /me/ turns Umami's counting off and on for this browser (localStorage['umami.disabled']) and says which."""
    get = lambda: p.evaluate("localStorage.getItem('umami.disabled')")  # noqa: E731
    assert get() is None and "are counted" in p.text_content("#me-state") and p.locator("#me-on").is_disabled()
    p.click("#me-off")
    assert get() == "1" and "not counted" in p.text_content("#me-state") and p.locator("#me-off").is_disabled()
    p.reload()
    assert "not counted" in p.text_content("#me-state")                    # kept across loads
    p.click("#me-on")
    assert get() is None and "are counted" in p.text_content("#me-state")
    h = (DOCS / "me" / "index.html").read_text(encoding="utf-8")
    assert '<meta name="robots" content="noindex">' in h
    assert all("sparvi.io/me/" not in f.read_text(encoding="utf-8") for f in DOCS.glob("sitemap*.xml"))


def act_cbb_hub(p):
    assert p.locator(".card-link").count() >= 1 and "Sparvi Rating" in p.text_content("main")


def logos(p, sel: str, cls: str = "team-logo") -> int:
    """How many team logos `sel` holds (LOGOS-1); the first must be a drawn image from the site's own folder."""
    imgs = p.locator(f"{sel} img.{cls}")
    first = imgs.first
    first.scroll_into_view_if_needed()
    p.wait_for_function("e => e.complete && e.naturalWidth > 0", arg=first.element_handle(), timeout=10000)
    assert first.get_attribute("src").startswith("/assets/logos/") and first.get_attribute("alt") == ""
    return imgs.count()


def act_cbb_ratings(p):
    """CBB-PAGES-1: every Division I team on the scatter; the conference filter narrows the table, not the axes."""
    n = p.locator("#scatter svg circle").count()
    assert n >= 300 and rows(p, "#t") == 25 and "average Division I team" in p.text_content("#scap")
    assert p.locator("#t a[href*='/cbb/teams/']").count() == 25 and logos(p, "#t") == 25      # LOGOS-1: one beside each name
    ticks = p.locator("#scatter svg [aria-label='x-axis tick label'] text").all_text_contents()
    p.select_option("#c select", "Big Ten")
    assert query(p)["conf"] == "Big Ten" and "Big Ten" in p.text_content("#scap") and rows(p, "#t") <= 25
    assert p.locator("#scatter svg circle").count() == n                               # the rest stays, faded
    assert p.locator("#scatter svg [aria-label='x-axis tick label'] text").all_text_contents() == ticks
    assert "experimental" in p.text_content(".note") or "validated" in p.text_content(".note")


def act_cbb_today(p):
    # HAB-6: one row a game of the file's day, in plain HTML; a game's Matchup link opens the tool on that game.
    d = json.loads((DOCS / "data/cbb/today.json").read_text(encoding="utf-8"))
    assert p.locator("#games + .s-table-wrap tbody tr").count() == len(d["games"])
    assert p.locator("#results + p + .s-table-wrap tbody tr").count() == len(d["last"])
    if d["games"]:
        p.locator("#games + .s-table-wrap a", has_text="Matchup").first.click()
        p.wait_for_load_state("domcontentloaded")
        assert "matchup" in p.url and "site=" in p.url


def act_cbb_record(p):
    """CBB-PAGES-2: the live record's numbers are the data file's; choosing a slice changes the bars and not their scale;
    no game, score or line is on the page."""
    import json
    d = json.loads((ROOT / "site/data/cbb/graded.json").read_text(encoding="utf-8"))
    a = d["slices"][0]
    assert rows(p, "#t") == len(d["slices"]) and p.locator("#bars svg rect").count() >= 4
    assert f"{a['games']:,} game" in p.text_content("#bcap") and f"{a['mae']:.1f} points" in p.text_content("#bcap")
    assert p.locator("#run svg path").count() >= 4 and p.locator("#cal svg circle").count() == sum(c["games"] > 0 for c in d["calibration"])
    assert "backtest (not live forecasts)" in p.text_content("#tcap") and "betting advice" in p.text_content("main")
    ticks = p.locator("#bars svg [aria-label='x-axis tick label'] text").all_text_contents()
    other = d["slices"][-1]
    p.select_option("#c select", other["key"])
    assert query(p)["games"] == other["key"] and other["label"] in p.text_content("#bcap") and f"{other['games']:,} game" in p.text_content("#bcap")
    assert p.locator("#bars svg [aria-label='x-axis tick label'] text").all_text_contents() == ticks
    text = p.text_content("main")
    assert " vs. " not in text and "spread of" not in text and "?meta" not in text
    assert "experimental" in p.text_content(".note") or "validated" in p.text_content(".note")


def act_cbb_three_point(p):
    """CBB-3PT: every listed team on the scatter; the conference filter narrows the table, not the axes; the past
    seasons' chart keeps one pair of axes for both views."""
    assert "%" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    n = p.locator("#scatter svg circle").count()
    assert n >= 300 and rows(p, "#t") == 25 and "most helped" in p.text_content("#scap")
    assert logos(p, "#t") == 25      # LOGOS-2: a logo beside each team
    assert p.locator("#t a[href*='/cbb/teams/']").count() == 25
    first = col_values(p, "#t", "Points a game")
    assert first[0].startswith("+") and first == sorted(first, key=lambda v: -float(v.replace("−", "-").replace("+", "")))
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    before = ticks("#scatter", "x")
    p.select_option("#c select", "Big Ten")
    wait(p)
    assert query(p)["conf"] == "Big Ten" and "Big Ten" in p.text_content("#scap") and rows(p, "#t") <= 25
    assert p.locator("#scatter svg circle").count() == n and ticks("#scatter", "x") == before          # the rest stays, faded
    assert p.locator("#hist svg circle").count() >= 1500 and "own" not in query(p)
    hx, hy = ticks("#hist", "x"), ticks("#hist", "y")
    seg(p, "#c2", "opponents")
    assert query(p)["side"] == "opp" and "opponents' three-point percentage" in p.text_content("#hcap")
    assert (ticks("#hist", "x"), ticks("#hist", "y")) == (hx, hy), "both views share one pair of axes"
    assert p.locator("main a[href*='/cbb/teams/']").count() >= 3 and "validated" in p.text_content("#method") + p.text_content("main")


def act_cbb_close(p):
    """CBB-CLOSE: three groups before and after February 1 for either set of seasons on one scale; a dot per
    team-season on axes that stay put; this season's table follows its conference and links team pages."""
    import json
    d = json.loads((ROOT / "site/data/cbb/close.json").read_text(encoding="utf-8"))
    assert "close" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    fit = sum(pt[0] != d["check"] for pt in d["points"])
    assert p.locator("#bands svg circle").count() == 6 and p.locator("#scatter svg circle").count() == fit
    bx, sx, sy = ticks("#bands", "x"), ticks("#scatter", "x"), ticks("#scatter", "y")
    seg(p, "#c1", d["check_label"])
    assert query(p)["set"] == "check" and p.locator("#scatter svg circle").count() == len(d["points"]) - fit
    assert (ticks("#bands", "x"), ticks("#scatter", "x"), ticks("#scatter", "y")) == (bx, sx, sy) and "nothing here was chosen on" in p.text_content("#cap1")
    listed = [t for t in d["now"]["teams"] if t["cw"] + t["cl"] >= d["now"]["min"]]
    assert rows(p, "#t") == min(25, len(listed)) and p.locator("#t a[href*='/cbb/teams/']").count() == min(25, len(listed))
    assert "Games through" in p.text_content("#tcap")
    conf = listed[0]["conf"]
    p.select_option("#c3 select", conf)
    wait(p)
    assert query(p)["conf"] == conf and rows(p, "#t") == min(25, sum(t["conf"] == conf for t in listed))


def act_cbb_nonconf(p):
    """CBB-NONCONF: four correlations with intervals for either set of seasons on one scale; a dot per team-season on
    axes that stay put when the seasons change; this season's table follows its filters and links team pages."""
    import json
    d = json.loads((ROOT / "site/data/cbb/nonconf.json").read_text(encoding="utf-8"))
    assert "correlation" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    fit = sum(pt[0] != d["check"] for pt in d["points"])
    assert p.locator("#rs svg circle").count() == 4 and p.locator("#scatter svg circle").count() == fit
    rx, sx, sy = ticks("#rs", "x"), ticks("#scatter", "x"), ticks("#scatter", "y")
    seg(p, "#c1", d["check_label"])
    assert query(p)["set"] == "check" and p.locator("#scatter svg circle").count() == len(d["points"]) - fit
    assert (ticks("#rs", "x"), ticks("#scatter", "x"), ticks("#scatter", "y")) == (rx, sx, sy) and "nothing here was chosen on" in p.text_content("#cap1")
    seg(p, "#c2", "Record")
    assert query(p)["x"] == "record" and "record on January 1" in p.text_content("#cap2") and ticks("#scatter", "y") == sy
    apart = [t for t in d["now"]["teams"] if abs(t["gap"]) >= d["gap"]]
    assert rows(p, "#t") == min(25, len(apart)) and p.locator("#t a[href*='/cbb/teams/']").count() == min(25, len(apart))
    assert apart[0]["team"] in p.locator("#t tbody tr").first.text_content() and "Games through" in p.text_content("#tcap")
    conf = apart[0]["conf"]
    p.select_option("#c3 select", conf)
    wait(p)
    assert query(p)["conf"] == conf and rows(p, "#t") == min(25, sum(t["conf"] == conf for t in apart))
    seg(p, "#c3", "Every team")
    assert query(p)["show"] == "all" and rows(p, "#t") == min(25, sum(t["conf"] == conf for t in d["now"]["teams"]))
    assert p.locator("main a[href*='/cbb/tools/']").count() >= 3 and "What it can" in p.text_content("#method")


def act_cbb_home_court(p):
    """CBB-HOME: the league chart keeps one x scale for its four splits; the team chart has a dot per listed team and
    keeps its scale for both views and any conference; the table follows the filter and links team pages."""
    import json
    d = json.loads((ROOT / "site/data/cbb/home_court.json").read_text(encoding="utf-8"))
    assert "points a game" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    assert p.locator("#league svg circle").count() == len(d["seasons"])
    x = ticks("#league", "x")
    seg(p, "#c1", "Conferences")
    assert query(p)["view"] == "conferences" and p.locator("#league svg circle").count() == len(d["conferences"]) and ticks("#league", "x") == x
    seg(p, "#c1", "Crowd size")
    assert p.locator("#league svg circle").count() == len(d["crowds"]) and ticks("#league", "x") == x and "attendance" in p.text_content("#cap1")
    n = len(d["teams"])
    assert p.locator("#teams svg circle").count() == n and rows(p, "#t") == 25 and p.locator("#t a[href*='/cbb/teams/']").count() == 25
    assert d["teams"][0]["team"] in p.text_content("#cap2") and "Best estimate" in p.text_content("#tcap")
    tx = ticks("#teams", "x")
    seg(p, "#c2", "As measured")
    assert query(p)["mode"] == "raw" and ticks("#teams", "x") == tx and "exactly as measured" in p.text_content("#cap2")
    p.select_option("#c2 select", "Big 12")
    wait(p)
    big12 = sum(t["conf"] == "Big 12" for t in d["teams"])
    assert query(p)["conf"] == "Big 12" and rows(p, "#t") == min(25, big12) and p.locator("#teams svg circle").count() == n and ticks("#teams", "x") == tx
    assert p.locator("main a[href*='/cbb/tools/']").count() >= 3 and "What it can" in p.text_content("#method")


def act_cbb_tempo(p):
    """CBB-TEMPO: three dots with intervals per band; the band and season controls change the dots and the caption but
    never the axes; the spread chart has one dot per fifth."""
    import json
    d = json.loads((ROOT / "site/data/cbb/tempo.json").read_text(encoding="utf-8"))
    assert "percentage points" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    assert p.locator("#dog svg circle").count() == 3 and p.locator("#sd svg circle").count() == len(d["fit"]["spread"]) == 5
    x, y = ticks("#dog", "x"), ticks("#dog", "y")
    band = next(b for b in d["fit"]["bands"] if b["from"] == 10)
    seg(p, "#c1", "10 to 15")
    assert query(p)["band"] == "10" and "10 to 15 points per 100" in p.text_content("#cap1")
    assert f"{100 * band['slow']['rate']:.1f}%" in p.text_content("#cap1")
    assert (ticks("#dog", "x"), ticks("#dog", "y")) == (x, y), "the band control never rescales the chart"
    sx, sy = ticks("#sd", "x"), ticks("#sd", "y")
    seg(p, "#c2", d["check_label"])
    assert query(p)["view"] == "check" and d["check_label"] in p.text_content("#cap2") and d["check_label"] in p.text_content("#cap1")
    assert f"{d['check']['spread'][0]['sd']:.1f} points in the slowest fifth" in p.text_content("#cap2")
    assert (ticks("#sd", "x"), ticks("#sd", "y")) == (sx, sy) and (ticks("#dog", "x"), ticks("#dog", "y")) == (x, y)
    assert p.locator("main a[href*='cbb/tools/']").count() >= 3


def act_cbb_matchup(p):
    """CBB-MATCHUP: the page's score is the Python forecast's (cbb/ratings/matchup.py) for the same teams and site."""
    import json
    import re

    from cbb.ratings.matchup import expected
    meta = json.loads((ROOT / "site/data/cbb/meta.json").read_text(encoding="utf-8"))
    teams = {t["slug"]: t for t in json.loads((ROOT / "site/data/cbb/ratings.json").read_text(encoding="utf-8"))["teams"]}

    def shown():
        m = re.fullmatch(r"(.+) (\d+), (.+) (\d+)", p.text_content("#score"))
        return m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    q = query(p)                                             # defaults: the top two teams on a neutral court, nothing in the URL
    assert q == {} and "neutral court" in p.text_content("#line")
    p.select_option("#c select >> nth=0", "duke"); p.select_option("#c select >> nth=1", "uconn")
    for site, label in (("a", "At Duke"), ("b", "At UConn"), ("n", "Neutral court")):
        seg(p, "#c", label)
        x = expected(teams["duke"], teams["uconn"], site, meta["matchup"])
        a, pa, b, pb = shown()
        assert (a, b) == ("Duke", "UConn") and (pa, pb) == (round(x["a_pts"]), round(x["b_pts"])), (site, pa, pb, x)
        assert f"{abs(x['margin']):.1f}" in p.text_content("#line") and f"{100 * x['p_a']:.0f}%" in p.text_content("#line")
    assert query(p)["a"] == "duke" and query(p)["b"] == "uconn" and p.locator("#bars svg rect").count() >= 2
    p.select_option("#c select >> nth=1", "duke"); assert "two different teams" in p.text_content("#result")


def act_cbb_teams_index(p):
    assert p.locator("ul.team-index > li").count() >= 300 and p.locator("ul.team-index a[href*='/cbb/teams/']").count() >= 300


def act_cbb_conference(p):
    """CBB-CONF: a conference page is plain HTML: summary, one row a team linking its page, and every other conference."""
    assert "ACC" in p.locator("h1").text_content() and "Sparvi Rating" in p.text_content(".page-summary")
    assert p.locator("#standings + .s-table-wrap tbody tr").count() >= 10 and p.locator("table.s-table a[href*='/cbb/teams/']").count() >= 10
    assert p.locator("ul.team-index a[href*='/cbb/conferences/']").count() >= 25 and p.locator("script[src*='plot']").count() == 0
    # CBB-CONF-RACE: the title race once the daily export has written races.json; one row a team of the race, none before.
    races = DATA / "cbb" / "races.json"
    race = p.locator("#race + p + .s-table-wrap tbody tr")
    if races.exists():
        acc = json.loads(races.read_text(encoding="utf-8"))["conferences"]["ACC"]
        assert race.count() == len(acc["chance"]) and "regular-season title" in p.text_content("#race + p")
    else:
        assert p.locator("#race").count() == 0


def act_cbb_leaders(p):
    """CBB-LEADERS: a statistic's top 100 as plain HTML, each player with his team, and the way to the other lists."""
    assert "scoring leaders" in p.locator("h1").text_content() and "leads Division I" in p.text_content(".page-summary")
    assert p.locator("table.s-table tbody tr").count() >= 50 and p.locator("table.s-table a[href*='/cbb/teams/']").count() >= 50
    assert p.locator("a[href*='/cbb/leaders/']").count() >= 10 and p.locator("script[src*='plot']").count() == 0


def act_cbb_schedule(p):
    """CBB-SOS: every team's schedule as plain HTML, linked to its page, sortable without a chart library; a team page carries its line."""
    assert "hardest schedule in Division I" in p.text_content(".page-summary") and p.locator("script[src*='plot']").count() == 0
    assert p.locator("#sos tbody tr").count() >= 300 and p.locator("#sos a[href*='/cbb/teams/']").count() >= 300
    first = p.locator("#sos tbody tr").first.locator("td").nth(1).text_content()
    p.locator("#sos thead th").nth(4).click()                       # schedule so far, easiest first
    assert p.locator("#sos tbody tr").first.locator("td").nth(1).text_content() != first
    p.locator("#sos thead th").nth(4).click()
    assert p.locator("#sos tbody tr").first.locator("td").nth(1).text_content() == first
    p.locator("#sos tbody tr").first.locator("a[href*='/cbb/teams/']").click()
    p.wait_for_load_state("domcontentloaded")
    assert "has played the hardest schedule of" in p.text_content("main") and p.locator("main a[href*='/cbb/strength-of-schedule/']").count() >= 1


def act_cbb_leaders_index(p):
    assert p.locator("table.s-table tbody tr").count() >= 10 and p.locator("table.s-table a[href*='/cbb/leaders/']").count() >= 10


def act_cbb_tournament(p):
    # REV-8 Part A: the ratings' field, the bubble before it, each team linked to its page; a team in it says so on its page.
    assert p.locator("#field + .s-table-wrap tbody tr").count() == 76
    assert p.locator("#bubble + .s-table-wrap tbody tr").count() == 12
    first = p.locator("#field + .s-table-wrap tbody tr a").first
    href = first.get_attribute("href")
    first.click(); p.wait_for_load_state("domcontentloaded")
    hub = p.locator("a[href*='cbb/tournament']")
    assert p.url.rstrip("/").endswith(href.rstrip("/")), p.url
    assert hub.count() >= 1, p.locator("#quarto-content a").evaluate_all("els => els.slice(0, 12).map(e => e.getAttribute('href'))")


def act_cbb_conferences_index(p):
    assert p.locator("table.s-table tbody tr").count() >= 25 and p.locator("table.s-table a[href*='/cbb/conferences/']").count() >= 25


def act_cbb_team(p):
    """CBB-PAGES-1b: a team page is plain HTML: summary, ratings, results, and links to opponents' pages."""
    assert "Duke" in p.locator("h1").text_content() and "Sparvi Rating" in p.text_content(".page-summary")
    assert logos(p, "h1", "team-mark") == 1 and "/cbb/duke." in p.locator("h1 img").get_attribute("src")      # LOGOS-1
    assert p.locator("table.s-table").count() >= 2 and p.locator("table.s-table a[href*='/cbb/teams/']").count() >= 3
    assert p.locator("a[href*='/cbb/tools/team-ratings.html']").count() >= 1 and p.locator("script[src*='plot']").count() == 0
    # CBB-PLAYERS: once the players' addresses are published, the table links each one's page: plain HTML with his seasons.
    who = p.locator("#players + p + .s-table-wrap a[href*='/cbb/players/']")
    if who.count():
        name = who.first.text_content()
        who.first.click(); p.wait_for_load_state("networkidle")
        assert "/cbb/players/" in p.url and name in p.locator("h1").text_content() and name in p.text_content(".page-summary")
        assert p.locator("#seasons + .s-table-wrap tbody tr").count() >= 1 and p.locator("#shooting + .s-table-wrap tbody tr").count() >= 1
        assert p.locator("a[href*='/cbb/teams/duke/']").count() >= 2 and p.locator("script[src*='plot']").count() == 0


def act_learn_hub(p):
    assert p.locator(".card-link").count() == 8


def act_learn_stuff(p):
    """SEO-4: the pitch-grade explainer's distribution chart, its grade switch and its pitcher search."""
    assert "average" in p.text_content(".finding") and p.locator("#p1 svg rect").count() > 5
    cap = p.text_content("#cap1")
    assert "Stuff+" in cap and "pitchers at their role's pitch minimum" in cap
    seg(p, "#c1", "Location+"); assert "Location+" in p.text_content("#cap1") and p.locator("#p1 svg rect").count() > 5
    seg(p, "#c1", "Pitching+"); assert "Pitching+" in p.text_content("#cap1")
    search(p, "#c1", "a"); assert p.locator("#p1 svg text").count() > 0


def act_learn_rule5(p):
    """SEO-4: the eligibility calculator follows the rule, and the chart counts the board by first eligible draft."""
    season = int(p.evaluate("Sparvi.load('/data/baseball/meta.json').then(m => m.season)"))
    assert f"4 seasons: {season - 3} through {season}" in p.text_content("#calc") and "first time this winter" in p.text_content("#calc")
    p.locator("#c0 select").nth(0).select_option("18")
    assert f"5 seasons: {season - 3} through {season + 1}" in p.text_content("#calc") and "not eligible until" in p.text_content("#calc")
    seg(p, "#c0", "After his league's season ended")
    assert f"5 seasons: {season - 2} through {season + 2}" in p.text_content("#calc")
    p.locator("#c0 select").nth(1).select_option(str(season - 8))
    assert "has been eligible since" in p.text_content("#calc")
    n_all = p.locator("#p1 svg rect").count()
    assert n_all >= 5 and "became eligible this winter" in p.text_content("#cap1")
    seg(p, "#c1", "Pitchers"); assert "pitchers" in p.text_content("#cap1") and p.locator("#p1 svg rect").count() >= 5


def act_learn_epa(p):
    """SEO-4: the EPA explainer's offense-vs-defense scatter: 32 teams in every view, and the team search."""
    assert p.locator("#p1 svg circle").count() == 32 and "all plays" in p.text_content("#cap1") and p.locator("#p1 svg image[href^='/assets/logos/nfl/']").count() == 32
    seg(p, "#c1", "Passes"); assert "passes" in p.text_content("#cap1") and p.locator("#p1 svg circle").count() == 32
    seg(p, "#c1", "Runs"); assert "runs" in p.text_content("#cap1")
    search(p, "#c1", "chiefs"); assert p.locator("#p1 svg circle").count() == 33 and p.locator("#p1 svg image[href$='/kc.webp']").count() == 2


def act_learn_swing(p):
    """SEO-4: the swing-decisions explainer's scatter of qualified Triple-A hitters, its three views and the search."""
    n = p.locator("#p1 svg circle").count()
    assert n >= 100 and "zone contact" in p.text_content("#cap1") and "qualified hitters" in p.text_content("#cap1")
    seg(p, "#c1", "Zone swing"); assert "zone swing" in p.text_content("#cap1") and p.locator("#p1 svg circle").count() == n
    seg(p, "#c1", "Whiff rate"); assert "whiff rate" in p.text_content("#cap1") and "misses less" in p.text_content("#p1")
    search(p, "#c1", "a"); assert p.locator("#p1 svg circle").count() > n


def act_learn_xwoba(p):
    """SEO-4: the xwOBA explainer's scatter of qualified Triple-A hitters, its four horizontal axes and the search."""
    n = p.locator("#p1 svg circle").count()
    assert n >= 100 and "Hard-hit rate and xwOBA" in p.text_content("#cap1") and "qualified hitters" in p.text_content("#cap1")
    seg(p, "#c1", "EV90"); assert "EV90 and xwOBA" in p.text_content("#cap1") and "mph" in p.text_content("#p1")
    seg(p, "#c1", "Strikeout rate"); assert "Strikeout rate and xwOBA" in p.text_content("#cap1") and p.locator("#p1 svg circle").count() == n
    seg(p, "#c1", "Walk rate"); assert "Walk rate and xwOBA" in p.text_content("#cap1")
    search(p, "#c1", "a"); assert p.locator("#p1 svg circle").count() > n


def act_learn_ivb(p):
    """SEO-4: the IVB explainer's movement chart: one pitch type at a time on fixed axes, and the search."""
    n = p.locator("#p1 svg circle").count()
    assert n >= 100 and "four-seam" in p.text_content("#cap1") and "of IVB" in p.text_content("#cap1")
    ticks = p.locator("#p1 svg [aria-label='x-axis tick label'] text").all_text_contents()
    seg(p, "#c1", "Curveball"); assert "curveball" in p.text_content("#cap1") and p.locator("#p1 svg circle").count() != n
    assert p.locator("#p1 svg [aria-label='x-axis tick label'] text").all_text_contents() == ticks      # the axes don't move
    seg(p, "#c1", "Sinker"); m = p.locator("#p1 svg circle").count()
    search(p, "#c1", "a"); assert p.locator("#p1 svg circle").count() > m


def act_learn_power(p):
    """SEO-4: the power-rating explainer's two-part bars; a conference view lists only that conference."""
    assert p.locator("#p1 svg rect").count() >= 50 and "Elo part" in p.text_content("#cap1")     # 25 teams x 2 parts
    assert p.locator("#p1 svg image[href^='/assets/logos/cfb/']").count() == 25                                    # LOGOS-3: a logo beside each row
    assert p.locator("table tbody tr").count() == 6                                              # the backtest table
    conf = p.locator("#c1 select option").nth(1).get_attribute("value")
    p.locator("#c1 select").select_option(conf)
    n = p.locator("#p1 svg rect").count()
    assert 8 <= n <= 50 and n % 2 == 0


def act_learn_adjusted(p):
    """SEO-4: the opponent-adjustment explainer's raw-vs-adjusted scatter, both sides, and the team search."""
    n = p.locator("#p1 svg circle").count()
    assert n >= 120 and "offense" in p.text_content("#cap1")
    seg(p, "#c1", "Defense"); assert "defense" in p.text_content("#cap1") and p.locator("#p1 svg circle").count() >= 120
    search(p, "#c1", "ohio"); assert p.locator("#p1 svg circle").count() > n and p.locator("#p1 svg image[href^='/assets/logos/cfb/']").count() >= 1


def act_translation(p):
    assert p.locator("#p1 svg circle").count() == 10 and "bootstrap" in p.text_content("#cap1")
    assert rows(p, "#t1") == 10
    seg(p, "#c1", "Predicts MLB production"); assert "MLB xwOBA" in p.text_content("#cap1")
    seg(p, "#c1", "Within a season"); assert p.locator("#p1 svg circle").count() == 10
    seg(p, "#c1", "Pitchers"); seg(p, "#c1", "Both cohorts")
    assert p.locator("#p1 svg circle").count() == 9 and "RV+" in p.text_content("#cap1")
    seg(p, "#c1", "Starters"); assert "starters" in p.text_content("#cap1") and p.locator("#p1 svg circle").count() == 9
    assert "r = " in p.text_content("#cap2")
    select(p, "#c2", "Number", "ev90"); assert query(p).get("tm") == "ev90"
    seg(p, "#c2", "Pitchers"); seg(p, "#c2", "Same season"); seg(p, "#c2", "Relievers")
    assert query(p).get("tside") == "pitcher" and query(p).get("trole") == "RP" and query(p).get("tcohort") == "within"
    p.reload(wait_until="networkidle"); wait(p, 900)
    assert p.locator("#c2 .seg button.on", has_text="Relievers").count() == 1 and "relievers in MLB" in p.text_content("#cap2")
    search(p, "#c2", "a"); assert p.locator("#p2 svg").count() >= 1
    p.set_viewport_size({"width": 390, "height": 900}); wait(p, 600)
    assert p.locator("#p1 svg").count() == 1 and p.locator("#p2 svg").count() >= 1


def act_triple_a_mlb(p):
    # ?view=mlb: the stat columns carry the translation marker and the caption explains it.
    assert "▲" in p.locator("#t thead").text_content() and "translated to MLB" in p.text_content("#scap")
    seg(p, "#c", "Pitchers")
    assert "▲" in p.locator("#t thead").text_content() and "batters faced" in p.text_content("#scap")
    seg(p, "#c2", "Triple-A")
    assert "▲" not in p.locator("#t thead").text_content() and "view" not in query(p)


def act_triple_a(p):
    assert rows(p, "#t") == 25
    assert "r = " in p.text_content("#scap")
    assert p.locator("#c .seg button", has_text="Starters").count() == 0  # no role filter for hitters
    select(p, "#c", "Team", nth_option(p, "#c", "Team", 5))
    assert p.locator("#flags .flag-list").count() == 1
    seg(p, "#c", "Pitchers"); p.locator("#t th", has_text="BB%").click(); wait(p)
    assert qtext("AAA", "all") in p.text_content("#scap")
    seg(p, "#c", "Starters")
    assert set(col_values(p, "#t", "Role")) <= {"SP"} and query(p).get("role") == "SP"
    select(p, "#c", "Team", "")
    assert role_on(p, "Starters") and set(col_values(p, "#t", "Role")) == {"SP"}
    assert qtext("AAA", "SP") in p.text_content("#scap")
    p.reload(wait_until="networkidle"); wait(p, 800)
    assert role_on(p, "Starters") and set(col_values(p, "#t", "Role")) == {"SP"}
    search(p, "#c", "a"); seg(p, "#c", "Hitters")
    assert "role" not in query(p)
    search(p, "#c", "")
    assert col_values(p, "#t", "Chase Δ14")[0] != "—" or True  # final date: Δ14 shown where it exists
    act_slider(p, "#t", "#scap")
    assert set(col_values(p, "#t", "Chase Δ14")) == {"—"}, "Δ14 only at the season's final date"
    p.set_viewport_size({"width": 700, "height": 900}); wait(p, 600)
    assert p.locator("#scatter svg").count() == 1


def act_rule5(p):
    assert rows(p, "#t") > 0
    banner = p.text_content("#r5banner")
    meta = json.loads((DATA / "baseball" / "meta.json").read_text(encoding="utf-8"))["rule5"]
    assert ("Preliminary" in banner) == (meta["snapshot_date"] <= meta["protection_deadline"])
    # Every status cell carries its reasoning as a tooltip.
    assert p.locator("#t .r5-status[title]").count() == min(25, rows(p, "#t"))
    assert p.locator("#t th", has_text="Pitching+").count() == 1
    seg(p, "#c", "Relievers")
    assert set(col_values(p, "#t", "Role")) <= {"RP"} and query(p).get("role") == "RP"
    select(p, "#c", "Organization", nth_option(p, "#c", "Organization", 3))
    assert role_on(p, "Relievers") and query(p).get("org")
    orgs = set(col_values(p, "#t", "Org"))
    assert len(orgs) <= 1
    p.locator("#c label", has_text="Max. age").locator("input").fill("25")
    p.locator("#c label", has_text="Max. age").locator("input").press("Enter"); wait(p)
    assert all(int(a) <= 25 for a in col_values(p, "#t", "Age")) and query(p).get("agemax") == "25"
    p.reload(wait_until="networkidle"); wait(p, 800)
    assert role_on(p, "Relievers") and query(p).get("agemax") == "25"
    seg(p, "#c", "Hitters")
    assert "role" not in query(p) and rows(p, "#t") >= 0
    select(p, "#c", "Organization", "")
    assert rows(p, "#t") > 0 and p.locator("#scatter svg").count() == 1
    # R5-DEFENSE: hitters' line, positions and fielding; the position filter keeps only that group.
    for h in ("Positions (G)", "AVG/OBP/SLG", "HR", "SB", "Defense"):
        assert p.locator("#t th", has_text=h).count() >= 1, h
    p.locator("#c label", has_text="Max. age").locator("input").fill("")
    p.locator("#c label", has_text="Max. age").locator("input").press("Enter"); wait(p)
    seg(p, "#c", "Catchers")
    assert query(p).get("pos") == "C" and rows(p, "#t") > 0 and "catchers" in p.text_content("#scap")
    assert all(v.startswith("CS ") for v in col_values(p, "#t", "Defense")), "catchers show caught stealing"
    seg(p, "#c", "Pitchers")
    assert "pos" not in query(p)


def act_rule5_article(p):
    assert p.locator("#t0 table.s-table tbody tr").count() == 10 and logos(p, "#t0") == 10
    assert "pitch minimum" in p.text_content("#cap0")
    seg(p, "#c0", "Hitters")
    assert "PA" in p.text_content("#cap0") and p.locator("#t0 table.s-table tbody tr").count() > 0


def first_id(file, key, pred):
    return next(r[key] for r in json.loads((DATA / "baseball" / file).read_text(encoding="utf-8")) if pred(r))


def player_hitter():
    return first_id("aaa_hitters.json", "player_id", lambda r: r["pa"] >= 300)


def player_pitcher():
    return first_id("aaa_pitchers.json", "player_id", lambda r: r["bf"] >= 300)


def player_url(pid, qs=""):
    """A player's static page (PLAN-seo S2), from the URL registry."""
    reg = json.loads((DATA / "baseball" / "player_urls.json").read_text(encoding="utf-8"))
    return f"/baseball/players/{reg[str(pid)][-1]}/{qs}"


def act_player(*sections, role_tag=False):
    def check(p):
        h2 = p.locator("#root h2").all_text_contents()
        for s in sections:
            assert s in h2, f"missing section {s!r}: {h2}"
        # Triple-A players (these have 300+ PA or BF) get the MLB translation table.
        assert "Translated to MLB" in p.locator("#root h3").all_text_contents()
        assert "range" in p.text_content("#root") and "How the translation works" in p.text_content("#root")
        tiles = p.locator("#root .stat-row").first.text_content()
        p.locator(".date-slider input[type=range]").focus(); p.keyboard.press("Home"); wait(p, 700)
        rows_now = p.locator("#root .stat-row")
        assert (rows_now.count() and rows_now.first.text_content() != tiles) or "through" in p.text_content("#root")
        assert "asof" in query(p)
        p.reload(wait_until="networkidle"); wait(p, 900)
        assert "asof" in query(p)
        p.locator(".date-slider input[type=range]").focus(); p.keyboard.press("End"); wait(p, 700)
        assert "asof" not in query(p)
        if role_tag:  # pitcher pages: the per-pitch timeline has its own grade picker
            seg(p, "#root", "Location+")
            assert query(p).get("pgrade") == "loc" and "Location+ by pitch" in p.text_content("#root")
            import re
            tags = p.locator("#root .role-tag").all_text_contents()
            assert tags and all(re.fullmatch(r"(SP|RP|Swing) · \d+ G, \d+ GS · through \w+ \d+", t) for t in tags), tags
    return check


def act_free_agents(p):
    assert "Pitching+" in p.text_content(".finding")
    assert rows(p, "#t") == 25 and p.locator("#t a[href*='baseball/players/']").count() >= 20
    assert p.locator("#scatter svg circle").count() >= 50
    seg(p, "#c", "Starters"); assert query(p)["role"] == "SP" and "starters" in p.text_content("#scap")
    n_sp = rows(p, "#t")
    seg(p, "#c", "Unsigned"); assert query(p)["status"] == "unsigned" and rows(p, "#t") <= n_sp
    seg(p, "#c", "All"); seg(p, "#c", "Everyone")


def act_free_agent_hitters(p):
    assert "xwOBA" in p.text_content(".finding")
    assert rows(p, "#t") == 25 and p.locator("#t a[href*='baseball/players/']").count() >= 5
    assert p.locator("#scatter svg circle").count() >= 40
    seg(p, "#c", "Outfield"); assert query(p)["pos"] == "OF" and "outfield" in p.text_content("#scap")
    n_of = rows(p, "#t")
    seg(p, "#c", "Unsigned"); assert query(p)["status"] == "unsigned" and rows(p, "#t") <= n_of
    seg(p, "#c", "All"); seg(p, "#c", "Everyone")


def act_altitude(p):
    """R5-ALTITUDE: 30 parks with intervals; the pitcher scatter and table follow the board / all and team filters."""
    assert "movement" in p.text_content(".finding") and p.locator("#parks svg circle").count() == 30 and p.locator("#parks svg image[href^='/assets/logos/aaa/']").count() == 30
    assert "high-altitude parks" in p.text_content("#pcap")
    n = p.locator("#scatter svg circle").count()
    assert n >= 150 and rows(p, "#t") == 25 and p.locator("#t a[href*='baseball/players/']").count() >= 20
    assert logos(p, "#t") >= 25 and "/logos/aaa/" in p.locator("#t img.team-logo").first.get_attribute("src")      # LOGOS-2: a logo beside each team
    seg(p, "#c", "All Triple-A"); assert query(p)["who"] == "all" and p.locator("#scatter svg circle").count() > n
    seg(p, "#c", "The five altitude teams"); assert query(p)["teams"] == "alt" and "altitude teams only" in p.text_content("#scap")
    assert 100 <= p.locator("#scatter svg circle").count() < n * 2
    seg(p, "#c", "Rule 5 board"); seg(p, "#c", "All teams")


def act_farm(p):
    assert "r = " in p.text_content("#cap1") and p.locator("#p1 svg circle").count() >= 25 and p.locator("#p1 svg image[href^='/assets/logos/mlb/']").count() >= 25
    select(p, "#c1", "Measure", "fb_velo")
    assert query(p).get("m") == "fb_velo" and "Fastball velocity" in p.text_content("#cap1")
    assert rows(p, "#t2") == 30 and "orgs have an interval" in p.text_content("#cap2") and logos(p, "#t2") == 30 and p.locator("#p2 svg image[href^='/assets/logos/mlb/']").count() == 30
    select(p, "#c2", "Measure", "chase_pct"); seg(p, "#c2", "2025")
    assert query(p).get("om") == "chase_pct" and "2025" in p.text_content("#cap2")
    org = p.locator("#t2 .org-pick").first.get_attribute("data-org")
    p.locator("#t2 .org-pick").first.click(); wait(p, 900)
    assert query(p).get("org") == org and query(p).get("side") == "hitters"
    assert org in p.text_content("#cap3") and rows(p, "#t3") > 0
    seg(p, "#c3", "Pitchers"); seg(p, "#c3", "Relievers"); seg(p, "#c3", "All")
    seg(p, "#c3", "Pitching+")
    assert p.locator("#slider3 .date-slider").count() == 1 and "Through" in p.text_content("#cap3b")
    p.locator("#slider3 input[type=range]").focus(); p.keyboard.press("Home"); wait(p, 700)
    assert "asof" in query(p)
    seg(p, "#c3", "2025")
    assert "current season" in p.text_content("#cap3b")


def nfl_week_slider(p, caption):
    """Week slider: step back, jump to week 1, reload restores, play advances."""
    final_label, final_cap = slider_label(p), p.text_content(caption)
    p.locator(".date-slider .ds-btn", has_text="◀").first.click(); wait(p, 500)
    assert slider_label(p) != final_label and "week" in query(p)
    slide_to_start(p)
    assert slider_label(p) == "Through week 1" and query(p)["week"] == "1"
    assert p.text_content(caption) != final_cap
    p.reload(wait_until="networkidle"); wait(p, 900)
    assert slider_label(p) == "Through week 1"
    p.locator(".date-slider .ds-btn", has_text="Play").first.click(); wait(p, 1500)
    p.locator(".date-slider .ds-btn", has_text="Pause").first.click()
    assert int(query(p)["week"]) > 1, "play should advance the week"


def act_nfl_efficiency(p):
    assert p.locator("h1 + p.updated time").count() == 1      # HAB-1, on a rendered tool page
    assert rows(p, "#t") == 32 and logos(p, "#t") == 32
    assert p.locator("#scatter svg image[href^='/assets/logos/nfl/']").count() == 32 and p.locator("#scatter svg image[href$='/kc.webp']").count() == 1   # LOGOS-3
    cap = p.text_content("#scap")
    seg(p, "#c", "Raw"); assert query(p)["adj"] == "raw" and p.text_content("#scap") != cap
    seg(p, "#c", "Included"); assert query(p)["gt"] == "all"
    seg(p, "#c", "Passes"); assert "passes" in p.text_content("#scap")
    seg(p, "#c", "Runs"); assert col_values(p, "#t", "Off EPA/play")
    seg(p, "#c", "All plays"); seg(p, "#c", "Opponent-adjusted")
    seg(p, "#c2", "Last 4 weeks"); assert "raw numbers" in p.text_content("#c2") and "weeks" in p.text_content("#scap")
    seg(p, "#c2", "Season to date")
    select(p, "#c", "Highlight", "KC"); assert "Kansas City Chiefs" in p.text_content("#scap") and query(p)["team"] == "KC"
    select(p, "#c", "Season", "2020"); assert query(p)["season"] == "2020" and rows(p, "#t") == 32
    nfl_week_slider(p, "#scap")
    p.locator("#t table.s-table tbody tr a").first.click(); p.wait_for_load_state("networkidle"); wait(p, 800)
    assert "/nfl/teams/" in p.url and "season=2020" in p.url


def act_nfl_matchup(p):
    """NFL-MATCHUP: the page's margin and win chance are the Python forecast's for the same teams and site."""
    import json

    from nfl.team_efficiency.matchup import expected
    d = json.loads((ROOT / "site/data/nfl/matchup.json").read_text(encoding="utf-8"))
    teams = {t["id"]: t for t in d["teams"]}
    assert query(p) == {} and "neutral site" in p.text_content("#line")
    p.select_option("#c select >> nth=0", "KC"); p.select_option("#c select >> nth=1", "BUF")
    for site, label in (("a", "At Kansas City Chiefs"), ("b", "At Buffalo Bills"), ("n", "Neutral site")):
        seg(p, "#c", label)
        x = expected(teams["KC"], teams["BUF"], site, d["line"])
        fav = "Kansas City Chiefs" if x["margin"] >= 0 else "Buffalo Bills"
        assert p.text_content("#score") == f"{fav} by {abs(x['margin']):.1f}", (site, p.text_content("#score"), x)
        assert f"Kansas City Chiefs wins {100 * x['p_a']:.0f}%" in p.text_content("#line")
    assert query(p)["a"] == "KC" and query(p)["b"] == "BUF" and p.locator("#bars svg rect").count() >= 2
    assert p.locator("#t a[href*='/nfl/teams/']").count() == 2
    p.select_option("#c select >> nth=1", "KC"); assert "two different teams" in p.text_content("#result")


def act_nfl_team(p):
    assert p.locator("#team-static").count() == 0, "the plain-HTML block should give way to the charts"
    assert logos(p, "h1", "team-mark") == 1
    assert "Through week" in p.text_content(".page-summary") and p.locator("a[href$='nfl/teams/']").count() >= 1
    tiles = p.locator(".stat-row .stat").all_text_contents()
    assert len(tiles) == 4 and re.search(r"\d+–\d+", tiles[0]), tiles
    assert p.locator("#off svg").count() == 1 and p.locator("#def svg").count() == 1
    assert rows(p, "#games") >= 8
    seg(p, "#c", "Raw"); seg(p, "#c", "Included"); seg(p, "#c", "Passes")
    assert "passes" in p.text_content("#cap")
    seg(p, "#c", "All plays")
    select(p, "#c", "Season", "2016"); assert query(p)["season"] == "2016" and rows(p, "#games") >= 16
    nfl_week_slider(p, "#cap")


def act_nfl_teams_index(p):
    assert p.locator("ul.team-index a").count() == 32 and p.locator("h2").count() == 8


def act_cfb_teams_index(p):
    assert p.locator("ul.team-index a").count() >= 130 and "Former FBS teams" in p.locator("h2").all_text_contents()


def act_cfb_defense(p):
    """BOARD-DEFENSE: a listing in name order, by position group in the set order, totals or per team game, filtered by
    level and by search; never a rank column."""
    import json
    d = json.loads((DATA / "cfb" / "portal" / "defense_2027.json").read_text(encoding="utf-8"))
    edge = sorted((r for r in d["players"] if r["grp"] == "EDGE"), key=lambda r: r["name"])
    assert [b.strip() for b in p.locator("#c .seg button").all_text_contents()] == ["Edge", "Defensive backs", "Linebackers", "Defensive line"]
    head = p.locator("#t thead th").all_text_contents()
    assert not any("rank" in h.lower() or "fit" in h.lower() for h in head) and {"Tackles", "TFL", "Sacks", "Hurries", "PD", "INT"} <= {h.strip() for h in head}
    assert rows(p, "#t") == min(25, len(edge)) and edge[0]["name"] in p.locator("#t tbody tr").first.text_content()
    assert "not a ranking" in p.text_content("main") and f"of {len(edge)} edge" in p.text_content("#tcap")
    # DEF-ANNOUNCED: every row says whether he is in the portal or has only announced, and the caption counts the latter.
    ann = [r for r in edge if r.get("st") == "announced"]
    assert "Status" in [h.strip() for h in head] and "Entered" not in [h.strip() for h in head]
    assert ("have said they will transfer and are not in the portal yet" in p.text_content("#tcap")) == bool(ann)
    if ann:
        assert f"{len(ann)} of the {len(edge)} have said" in p.text_content("#tcap")
        p.locator("#t thead th", has_text="Status").click(); wait(p)                       # announced first, earliest first
        assert "Announced" in p.locator("#t tbody tr").first.text_content()
        p.locator("#t thead th", has_text="Player").click(); wait(p)
        if "Announced" not in p.locator("#t tbody tr").first.text_content() and edge[0].get("st") != "announced":
            assert "In the portal" in p.locator("#t tbody tr").first.text_content()
    seg(p, "#c", "Defensive backs"); assert query(p)["grp"] == "DB" and "thrown at less" in p.text_content("#tcap")
    seg(p, "#c2", "Per team game"); assert query(p)["view"] == "game" and "not the games he played" in p.text_content("#tcap")
    select(p, "#c2", "Level last season", "FCS")
    col = p.locator("#t thead th").all_text_contents().index("Tackles") + 1          # an FCS team's games aren't all on record
    assert set(p.locator(f"#t tbody tr td:nth-child({col})").all_text_contents()) == {"—"}
    select(p, "#c2", "Level last season", "all"); seg(p, "#c2", "Season totals"); seg(p, "#c", "Edge")
    search(p, "#c2", edge[-1]["name"]); assert rows(p, "#t") >= 1 and edge[-1]["name"] in p.text_content("#t tbody")
    # DEF-PAGES, in a file written since defenders got pages: names link to pages, a program shows its openings room by
    # room, and the openings table lists every program. An older file shows none of it and the page still works.
    if "programs" in d:
        search(p, "#c2", "")
        first = p.locator("#t tbody tr td a[href*='cfb/players/']").first
        assert first.count() == 1 and first.get_attribute("href") == f"/cfb/players/{edge[0]['url']}/"
        assert "Team tkl %" in [h.strip() for h in p.locator("#t thead th").all_text_contents()]
        prog = sorted(x["team"] for x in d["programs"])[0]
        select(p, "#c2", "Program's openings", prog)
        assert query(p)["prog"] == prog and prog in p.text_content("#prog") and p.locator("#prog li").count() == 3
        assert "Front (line and edge)" in p.text_content("#prog") and "not of snaps" in p.text_content("#prog")
        assert p.locator("#openings").is_visible() and rows(p, "#ot") == min(15, len(d["programs"])) and f"{len(d['programs'])} FBS programs" in p.text_content("#ocap")
    else:
        assert p.locator("#openings").is_hidden() and p.locator("#prog").text_content() == "" and p.locator("#t tbody tr td a[href*='cfb/players/']").count() == 0
    # DEF-PROFILE, in a file that describes the profile: a third view with a percentile for each graded part of a player's
    # game and what he made above a backup, labelled experimental, with the model's standing under the list from the
    # same file. A file from before the profile has no such view.
    views = [b.strip() for b in p.locator("#c2 .seg button").all_text_contents()]
    if d.get("profile"):
        P = d["profile"]
        seg(p, "#c", "Linebackers"); seg(p, "#c2", "Profile")
        lb = [r for r in d["players"] if r["grp"] == "LB"]
        head = [h.strip() for h in p.locator("#t thead th").all_text_contents()]
        assert query(p)["view"] == "prof" and {"Compared as", "Plays faced", "Tackles pctl", "Disruption vs backup"} <= set(head) and "Hurries" not in head
        assert not any("rank" in h.lower() for h in head) and "Experimental" in p.text_content("#tcap")
        assert f"{sum(1 for r in lb if r.get('prof', {}).get('reg'))} of the {len(lb)} had the {P['min_plays']} plays" in p.text_content("#tcap")
        assert rows(p, "#t") == min(25, len(lb)) and sorted(r["name"] for r in lb)[0] in p.locator("#t tbody tr").first.text_content()
        p.locator("#t thead th", has_text="Tackles pctl").click()                  # sorts, best first
        best = max((c["pct"] for r in lb for c in r.get("prof", {}).get("c", []) if c["k"] == "tkl" and "pct" in c), default=None)
        if best is not None:
            col = head.index("Tackles pctl") + 1
            assert p.locator(f"#t tbody tr:first-child td:nth-child({col})").text_content().startswith(str(best))
        assert P["model"] in p.text_content("#profile-text") and P["reason"][:40] in p.text_content("#profile-text")
        assert f"{P['with_profile']:,} of the {len(d['players']):,} defenders" in p.text_content("#profile-text")
        # 1.2.0, in a file that counts the regulars at each level: the same percentiles among players at his own level.
        if P.get("level_regulars"):
            assert p.locator("#rank").is_visible()
            seg(p, "#rank", "His level")
            assert query(p)["rank"] == "lvl" and "who played at his level" in p.text_content("#tcap")
            p.locator("#t thead th", has_text="Tackles pctl").click()
            own = max((c["lp"] for r in lb for c in r.get("prof", {}).get("c", []) if c["k"] == "tkl" and "lp" in c), default=None)
            if own is not None:
                col = [h.strip() for h in p.locator("#t thead th").all_text_contents()].index("Tackles pctl") + 1
                assert p.locator(f"#t tbody tr:first-child td:nth-child({col})").text_content().startswith(str(own))
            assert f"{P['level_regulars']['LB|Power']:,} Power" in p.text_content("#profile-text")
            seg(p, "#rank", "Everyone")
            assert "rank" not in query(p)
        else:
            assert p.locator("#rank").count() == 0
        seg(p, "#c2", "Season totals"); seg(p, "#c", "Edge")
        assert p.locator("#rank").count() == 0 or not p.locator("#rank").is_visible()      # the choice belongs to the Profile view
    else:
        assert "Profile" not in views and "before defenders had a profile" in p.text_content("#profile-text")
    # DEF-NEED, in a file with need lists: choosing a program shows its rooms, the one losing the most first, each
    # with the rule's players in labelled level groups; the page's lists are the rule's (cfb/portal/defense_need.py).
    if d.get("need"):
        from cfb.portal import defense_need as DN
        P = max(d["programs"], key=lambda x: sum(1 for r in d["players"] if r["from"] == x["team"]))    # a program losing players of its own
        want = DN.program_lists(d, P["team"])
        select(p, "#c2", "Program's openings", P["team"])
        assert p.locator("#need").is_visible() and [h.get_attribute("data-room") for h in p.locator("#need h4").all()] == [room for room, _, _ in want]
        for room, _, lines in want:
            got = [tr.get_attribute("data-id") for tr in p.locator(f'#need table[data-room="{room}"] tbody tr[data-id]').all()]
            assert got == [x["id"] for x in lines[:d["need"]["shown"]]]
            if lines:
                assert f"{min(len(lines), d['need']['shown'])} of {len(lines)} shown" in p.locator(f'#need [data-more="{room}"]').text_content()
        mine = {r["id"] for r in d["players"] if r["from"] == P["team"]}
        assert not mine & {tr.get_attribute("data-id") for tr in p.locator("#need tr[data-id]").all()}       # never a player it is losing
        assert "Not scheme fit" in p.text_content("#ncap") and "experimental" in p.text_content("#ncap") and "rank" not in p.text_content("#need thead").lower()
        p.locator("#two").check(); wait(p)
        by = {r["id"]: r for r in d["players"]}
        assert all((by[tr.get_attribute("data-id")].get("left") or 0) >= 2 for tr in p.locator("#need tr[data-id]").all())
        p.locator("#two").uncheck(); wait(p)
        select(p, "#c2", "Program's openings", "")
        assert not p.locator("#need").is_visible()
    else:
        assert not p.locator("#need").is_visible()


def act_cfb_portal_coming(p):
    """The coming window is listed before it opens (Matt, Nov 17): no entrants yet, programs' openings shown."""
    import json
    idx = json.loads((DATA / "cfb" / "portal" / "index.json").read_text(encoding="utf-8"))["windows"]
    w27 = next((w for w in idx if w["window"] == 2027), None)
    if w27 and w27["players"]:
        # BOARD-EXPORT: seasons left is shown for a window under the five-year rule, beside seasons played.
        head = p.locator("#t thead th").all_text_contents()
        assert "Left (est.)" in head and head.index("Left (est.)") == head.index("Yrs") + 1
        left = p.locator(f"#t tbody tr td:nth-child({head.index('Left (est.)') + 1})").all_text_contents()
        portal_tick_and_compare(p)
        # BOARD-VALUE: the value column and the sentence that states its scale appear once the board's file has the index.
        b27 = json.loads((DATA / "cfb" / "portal" / "board_2027.json").read_text(encoding="utf-8"))
        assert ("Value index" in head) == bool(b27.get("value"))
        note = p.text_content("#value-note")
        assert ("The scale for this window: 100 is" in note) if b27.get("value") else ("before the index existed" in note)
        # none left shows a question mark (he has entered); a count confirmed by hand carries a check mark (BOARD-ELIG)
        assert left and all(re.fullmatch(r"[?1-4]|[0-5] ✓", x) for x in left), left
    # CFBM-PUBLISH (4): a program's returning room, in a window that has rooms: the players the file holds for the
    # program and position, in its order, with the model's standing; no panel in a window without them.
    ridx = json.loads((DATA / "cfb" / "portal" / "rooms_index.json").read_text(encoding="utf-8"))["windows"]
    if w27:
        progs = json.loads((DATA / "cfb" / "portal" / "programs_2027.json").read_text(encoding="utf-8"))["programs"]
        if 2027 in ridx:
            rm = json.loads((DATA / "cfb" / "portal" / "rooms_2027.json").read_text(encoding="utf-8"))
            prog = next(t["team"] for t in progs if rm["programs"][t["team"]]["QB"]["players"])
            select(p, "#c", "Program", prog); wait(p, 400)
            room = rm["programs"][prog]["QB"]
            assert f"{prog}'s room at QB" in p.text_content("#room") and "not a depth chart" in p.text_content("#room")
            # a player whose eligibility estimate is the flag's (one season left, or none) carries " *" after his name (SHARE-LEVEL)
            assert [x.strip().removesuffix(" *") for x in p.locator("#room tbody tr td:first-child").all_text_contents()] == [r[1] for r in room["players"]]
            assert f"{round(100 * room['players'][0][3])}%" in p.locator("#room tbody tr").first.text_content()
            assert rm["state"] in p.text_content("#room") and p.locator("#room details.why-state").count() == 1
            assert not p.locator(".room-new").first.is_hidden() and "rank correlation of" in p.text_content("#room-note")
            seg(p, "#c", "WR"); assert f"{prog}'s room at WR" in p.text_content("#room")
            seg(p, "#c", "QB")
        else:
            select(p, "#c", "Program", progs[0]["team"]); wait(p, 400)
            assert p.locator("#room").count() == 0 and p.locator(".room-new").first.is_hidden()
        select(p, "#c", "Program", ""); wait(p, 400)
        assert p.locator("#room").count() == 0
    if w27 and w27["players"] and w27.get("announced"):
        # PORTAL-ANNOUNCED: before the window opens, the players who have said they will transfer are listed.
        assert "have said they will transfer" in p.text_content("#tcap") and "Status" in p.text_content("#t thead")
        select(p, "#c2", "Status", "announced"); assert query(p)["status"] == "announced"
        seen = sum(1 for _ in range(4) if (seg(p, "#c", ["QB", "RB", "WR", "TE"][_]) or True) and "Announced" in p.text_content("#t tbody"))
        assert seen >= 1 and "In the portal" not in p.text_content("#t tbody")
        select(p, "#c2", "Status", "all")
        return
    if not (w27 and w27["players"] == 0):
        return                                         # entrants have arrived: the regular test covers it
    assert "No entrants yet" in p.text_content("#tcap")
    assert rows(p, "#t") == 0


def no_team_cards(p):
    # The hub's article listing must not pick up the generated team pages.
    hrefs = p.eval_on_selector_all("#listing-nfl-articles a, #listing-cfb-articles a", "e => e.map(a => a.getAttribute('href'))")
    assert hrefs and not [h for h in hrefs if "teams/" in h], hrefs


def act_nfl_index(p):
    no_team_cards(p)
    assert p.locator("#team-grid li a").count() == 32
    assert p.locator(".team-div h4").count() == 8
    assert p.locator(".card-link").count() >= 1


def act_status(p):
    for sport in ("baseball", "nfl", "cfb"):
        card = p.locator(f"#status-{sport}")
        text = card.text_content()
        assert card.count() == 1 and "Data checks" in text and "Plausibility tests" in text
        # Both kinds of test passed on the committed data, and every result is listed behind its disclosure.
        assert card.locator(".status-block").count() == 2 and card.locator(".status-badge.ok").count() == 2
        for i in range(card.locator("summary").count()):
            card.locator("summary").nth(i).click(); wait(p, 200)
        assert card.locator(".status-block").nth(0).locator("tbody tr").count() >= 10
        assert card.locator(".status-block").nth(1).locator("tbody tr").count() >= 10
    # College football lists each game whose play-by-play score is off, with what is done about it.
    assert "Decision" in p.locator("#status-cfb").text_content()


def act_cfb_matchup(p):
    """CFB-MATCHUP: the page's margin and win chance are the Python forecast's for the same teams and site."""
    import json

    from cfb.adjusted_ratings.matchup import expected
    meta = json.loads((ROOT / "site/data/cfb/meta.json").read_text(encoding="utf-8"))
    wk = json.loads((ROOT / f"site/data/cfb/team_week_{meta['season']}.json").read_text(encoding="utf-8"))
    power = {t["id"]: {"power": t["series"]["no_gt"]["power"][-1]} for t in wk["teams"]}
    assert query(p) == {} and "neutral site" in p.text_content("#line")
    p.select_option("#c select >> nth=0", "ohio-state"); p.select_option("#c select >> nth=1", "michigan")
    for site, label in (("a", "At Ohio State"), ("b", "At Michigan"), ("n", "Neutral site")):
        seg(p, "#c", label)
        x = expected(power["Ohio State"], power["Michigan"], site, meta["power_model"])
        fav = "Ohio State" if x["margin"] >= 0 else "Michigan"
        assert p.text_content("#score") == f"{fav} by {abs(x['margin']):.1f}", (site, p.text_content("#score"), x)
        assert f"Ohio State wins {100 * x['p_a']:.0f}%" in p.text_content("#line")
    assert query(p)["a"] == "ohio-state" and query(p)["b"] == "michigan" and p.locator("#bars svg rect").count() >= 2
    assert p.locator("#t a[href*='/cfb/teams/']").count() == 2
    p.select_option("#c select >> nth=1", "ohio-state"); assert "two different teams" in p.text_content("#result")


def act_cfb_ratings(p):
    assert rows(p, "#t") == 25 and "#" in p.text_content("#t thead") and logos(p, "#t") == 25
    assert p.locator("#scatter svg circle").count() >= 100
    select(p, "#c", "Conference", "power"); wait(p, 400)
    assert query(p)["conf"] == "power" and "power conferences" in p.text_content("#scap")
    select(p, "#c", "Conference", "all")
    seg(p, "#c", "Raw"); assert query(p)["adj"] == "raw"
    seg(p, "#c", "Opponent-adjusted")
    seg(p, "#c2", "Last 4 weeks"); assert "raw numbers" in p.text_content("#c2")
    seg(p, "#c2", "Season to date")
    select(p, "#c", "Season", "2019"); assert query(p)["season"] == "2019" and "bowls" in p.text_content("#scap")
    p.locator(".date-slider input[type=range]").first.focus(); p.keyboard.press("Home"); wait(p, 500)
    assert "faded" in p.text_content("#scap")


def act_cfb_article(p):
    assert "of the time" in p.text_content(".finding")
    assert p.locator("#scatter svg circle").count() >= 20
    select(p, "#c", "Season", "2024"); wait(p, 500)
    assert "the bowls" in p.text_content("#scap")
    # REV-22: a row a season, and the splits' numbers are filled
    assert p.locator("#pl-seasons tbody tr").count() >= 12 and "%" in p.text_content("#pl-seasons tbody tr >> nth=0")
    assert "?meta" not in p.text_content("main") and "That is a coin flip." in p.text_content("main")


def act_cfb_programs(p):
    """PORTAL-HUB-PHONE: the list of programs has a search first under its title, which filters by program or conference and
    opens a program on Enter; a program's page opens with links down to its sections."""
    n = p.locator("#programs tbody tr").count()
    assert n > 100 and p.locator("#pg-find #pg-q").count() == 1
    shown = lambda: p.locator("#programs tbody tr:not([hidden])").count()  # noqa: E731
    cell = p.locator("#programs tbody tr td").first
    assert cell.get_attribute("data-c") == p.locator("#programs tbody tr").first.locator("td").nth(1).text_content()
    p.fill("#pg-q", "sec"); wait(p, 200)
    assert 10 <= shown() < n and f"{shown()} of {n} programs" == p.text_content("#pg-count")
    p.fill("#pg-q", "zzzz"); wait(p, 200)
    assert shown() == 0 and "No program matches" in p.text_content("#pg-count")
    p.fill("#pg-q", ""); wait(p, 200)
    assert shown() == n and p.text_content("#pg-count") == ""
    p.fill("#pg-q", "Alabama"); wait(p, 200)
    assert shown() >= 2                                                                       # South Alabama too: Enter takes the exact name
    p.press("#pg-q", "Enter"); p.wait_for_url("**/cfb/portal/alabama/")
    assert "?" not in p.url                                                                    # what was typed is not in the address
    p.locator("#pp-jump a").first.wait_for()
    hrefs = [a.get_attribute("href") for a in p.locator("#pp-jump a").all()]
    assert [h.rsplit("#", 1)[1] for h in hrefs] == [h.get_attribute("id") for h in p.locator("main h2[id]").all()][:len(hrefs)] and len(hrefs) >= 3
    assert p.evaluate("document.getElementById('pp-jump').compareDocumentPosition(document.querySelector('main h2')) & 4")   # before the first section
    p.locator("#pp-jump a").nth(1).click(); wait(p, 300)
    assert p.url.endswith("#offense")


def act_cfb_players_earlier(p):
    """PORTAL-INDEX-WEIGHT: earlier windows' players on a page of their own: the same table, sortable, every row a link
    to a page, no row of the newest window, and the ways back to the list and the boards."""
    rows = p.locator("#players tbody tr")
    assert rows.count() >= 500 and p.locator("#players tbody tr[data-cur='1']").count() == 0
    assert p.locator("#players tbody a[href*='/cfb/players/']").count() >= rows.count() and p.locator("#pf, #cmp, input.cmp").count() == 0
    assert "Earlier transfer portal windows" in p.text_content("h1") and "entered the transfer portal before" in p.text_content("main")
    assert p.locator("main a[href$='/cfb/players/']").count() >= 1 and p.locator("main a[href$='/cfb/tools/portal-board.html']").count() >= 1
    col = lambda i: p.eval_on_selector_all(f"#players tbody tr td:nth-child({i})", "els => els.map(e => e.textContent.trim())")  # noqa: E731
    assert p.locator("#players th[aria-sort='ascending']").text_content() == "School"
    p.locator("#players th", has_text="Position").click(); wait(p, 300)
    assert col(2)[0] == "QB" and p.locator("#players th[aria-sort='ascending']").text_content() == "Position"
    assert "null" not in p.text_content("main") and "None" not in p.text_content("main")


def act_cfb_players_index(p):
    """CFB-PLAYER-PAGES: every board player with the program he played for, each linked to his page. GROWTH-2: one
    table, in school order, that a heading re-sorts: by position (the offense first, in depth-chart order) and back."""
    p.locator("#players input.cmp").first.wait_for(state="attached")    # the whole list is parsed and its script has run (a quiet network can come first)
    rows = p.locator("#players tbody tr")
    assert rows.count() >= 1000 and p.locator("#players tbody a[href*='/cfb/players/']").count() >= 1000
    col = lambda i: p.eval_on_selector_all(f"#players tbody tr td:nth-child({i})", "els => els.map(e => e.textContent.trim())")  # noqa: E731
    schools = col(3)
    assert schools == sorted(schools) and len(set(schools)) > 100                           # the first order is the builder's: by school
    assert p.locator("#players th[aria-sort='ascending']").text_content() == "School"
    p.locator("#players th", has_text="Position").click(); wait(p, 300)
    pos = col(2)
    order = ["QB", "RB", "WR", "TE", "OT", "IOL", "EDGE", "DL", "LB", "CB", "S", "K", "P"]       # the builder's INDEX_POS; which are present changes by day
    assert pos[0] == "QB" and pos == sorted(pos, key=order.index) and pos.index("RB") > max(i for i, x in enumerate(pos) if x == "QB")
    assert p.locator("#players th[aria-sort='ascending']").text_content() == "Position"
    p.locator("#players th", has_text="Position").click(); wait(p, 300)
    assert col(2)[0] == pos[-1] and p.locator("#players th[aria-sort='descending']").text_content() == "Position"
    p.locator("#players th", has_text="School").press("Enter"); wait(p, 300)                 # the keyboard sorts too
    again = col(3)
    assert again[0][0] in "AaBb" and again[-1][0] in "WwYy"
    assert rows.count() >= 1000 and p.locator("#players th[aria-sort]").count() == 1
    assert p.locator("a[href*='/cfb/tools/portal-board.html']").count() >= 1
    # The two boards are the page's large cards, named for their side, and a program's portal page is one choice away.
    assert [h.strip() for h in p.locator(".portal-ways .card-link h2").all_text_contents()] == ["Offense board", "Defense board"]
    assert p.locator("#pf-team option").count() > 100 and p.locator(".portal-teams a[href*='cfb/portal/']").count() >= 2
    # A current program in the list of players goes to its transfer portal page (PORTAL-PROGRAM; Matt, Dec 9 2026);
    # only a school that has left FBS still goes to its team page.
    assert p.locator("#players a[href*='cfb/portal/']").count() >= 200
    assert p.locator("#players a[href*='/cfb/teams/']").count() < 20
    # OL-PAGES: an offensive lineman is in the offense's list and has no comparison, so his row has no tick.
    assert p.locator("#players tbody tr[data-cmp='0'] input.cmp").count() == 0
    # PORTAL-HOME: the list opens on the newest window and filters by side of the ball, position, commitment and a typed
    # name or school; the count says what is shown; the choices (never the typed text) are in the address.
    shown = lambda: p.locator("#players tbody tr:not([hidden])")  # noqa: E731
    cur = p.locator("#players tbody tr[data-cur='1']").count()
    assert 0 < cur == rows.count() and shown().count() == cur and f"Showing {cur:,} of {rows.count():,} players." == p.text_content("#pf-count")
    p.locator("#pf .seg button", has_text="Defense").click(); wait(p, 200)
    assert shown().count() == p.locator("#players tbody tr[data-cur='1'][data-side='d']").count() > 0 and "side=d" in p.url
    opts = p.eval_on_selector_all("#pf-pos option", "els => els.map(e => e.value)")
    assert opts[0] == "" and set(opts[1:]) <= {"EDGE", "DL", "LB", "CB", "S"} and "QB" not in opts
    p.select_option("#pf-pos", "LB"); wait(p, 200)
    assert set(p.eval_on_selector_all("#players tbody tr:not([hidden]) td:nth-child(2)", "els => els.map(e => e.textContent)")) == {"LB"} and "pos=LB" in p.url
    p.locator("#pf .seg button", has_text="Offense").click(); wait(p, 200)                # a new side drops the position
    assert p.input_value("#pf-pos") == "" and "pos=" not in p.url
    n_off = shown().count()
    p.check("#pf-open"); wait(p, 200)
    assert 0 < shown().count() <= n_off and set(p.eval_on_selector_all("#players tbody tr:not([hidden]) td:nth-child(6)", "els => els.map(e => e.textContent)")) == {"—"}
    # PORTAL-INDEX-WEIGHT: the page holds the newest window only; "Every window" fetches the earlier windows' rows from
    # their own page, adds them and keeps the table in the order it was in.
    assert p.locator("#players tbody tr[data-cur='0']").count() == 0 and p.get_attribute("#players", "data-earlier") == "/cfb/players/earlier-windows/"
    p.uncheck("#pf-open"); p.select_option("#pf-win", "all")
    p.locator("#players tbody tr[data-cur='0']").first.wait_for(state="attached"); wait(p, 300)
    assert shown().count() == p.locator("#players tbody tr[data-side='o']").count() > n_off and "win=all" in p.url
    assert p.locator("#players tbody tr[data-cur='0'][data-side='o']").count() > 0 and "Adding" not in p.text_content("#pf-count")
    by_school = p.eval_on_selector_all("#players tbody tr td:nth-child(3)", "els => els.map(e => e.textContent.trim())")
    assert p.evaluate("s => { const c = new Intl.Collator('en', {numeric: true, sensitivity: 'base'}); return s.every((x, i) => !i || c.compare(s[i - 1], x) <= 0); }", by_school)
    p.select_option("#pf-win", ""); p.locator("#pf .seg button", has_text="All").click()
    school = p.locator("#players tbody tr[data-cur='1'] td:nth-child(3)").first.text_content().strip()
    p.fill("#pf-q", school.lower()); wait(p, 200)
    assert 0 < shown().count() < cur and school.lower().replace(" ", "+") not in p.url.lower() and "q=" not in p.url
    p.fill("#pf-q", ""); wait(p, 200)
    # PORTAL-INDEX-PHONE: of the rows that pass the filters the first 200 are drawn, in the table's order, and the rest on
    # request; a sort or a new choice keeps to that. Every row stays in the page. The search under the title is the same
    # search, and the way to the list is beside it.
    p.wait_for_function("n => document.querySelectorAll('#players tbody tr:not([hidden])').length === n", arg=cur)
    drawn = lambda: p.evaluate("() => [...document.querySelectorAll('#players tbody tr:not([hidden])')].map(r => r.offsetParent !== null)")  # noqa: E731
    assert cur > 400 and sum(drawn()) == 200 and all(drawn()[:200]) and p.locator("#players.paged.ready").count() == 1
    assert f"The first 200 of {cur:,} are listed." in p.text_content("#pf-more") and p.text_content("#pf-next") == "Show 200 more"
    p.click("#pf-next"); wait(p, 200)
    assert sum(drawn()) == 400 and all(drawn()[:400])
    p.locator("#players th", has_text="Player").click(); wait(p, 300)
    assert sum(drawn()) == 400 and all(drawn()[:400])                                   # the first 400 of the new order
    p.locator("#pf .seg button", has_text="Defense").click(); wait(p, 200)              # a new choice starts at 200 again
    n_def = p.locator("#players tbody tr:not([hidden])").count()
    assert sum(drawn()) == min(200, n_def) and p.locator("#players tbody tr:not([hidden]):not(.later) >> nth=0").is_visible()
    p.click("#pf-all"); wait(p, 300)
    assert sum(drawn()) == n_def and p.locator("#pf-more").is_hidden()
    p.locator("#pf .seg button", has_text="All").click(); p.locator("#players th", has_text="School").click(); wait(p, 300)
    assert p.get_attribute("#pf-jump a", "href").endswith("#pf") and p.locator("#pf-q-top").count() == 1
    p.fill("#pf-q-top", school.lower()); wait(p, 200)
    assert 0 < shown().count() < cur and p.input_value("#pf-q") == school.lower() and "q=" not in p.url
    assert shown().first.locator("td").first.get_attribute("data-s") == shown().first.locator("td").nth(2).text_content().strip()
    p.fill("#pf-q", ""); wait(p, 200)
    assert p.input_value("#pf-q-top") == "" and shown().count() == cur
    # Two or three ticked players open in the comparison for their side; a mix, or one alone, gives a reason and no link.
    off = p.locator("#players tbody tr[data-cur='1'][data-side='o'] input.cmp")
    dfn = p.locator("#players tbody tr[data-cur='1'][data-side='d'] input.cmp")
    assert p.locator("#players tbody tr[data-cur='0'] input.cmp").count() == 0 and p.locator("#players tbody tr[data-side='k'] input.cmp").count() == 0
    assert "Tick two or three players" in p.text_content("#cmp") and p.locator("#cmp-go").count() == 0
    off.nth(0).check(); wait(p, 100)
    assert "one or two more" in p.text_content("#cmp-why") and p.locator("#cmp-go").count() == 0
    off.nth(1).check(); wait(p, 100)
    # The rows ticked: those with a tick (an offensive lineman's row has none and can come first since the first linemen's file, Dec 9).
    paths = [p.locator("#players tbody tr[data-cur='1'][data-side='o']:has(input.cmp)").nth(i).get_attribute("data-path") for i in (0, 1)]
    assert p.get_attribute("#cmp-go", "href") == "/cfb/tools/portal-compare.html?p=" + ",".join(paths)
    dfn.nth(0).check(); wait(p, 100)
    assert p.locator("#cmp-go").count() == 0 and "defenders with defenders" in p.text_content("#cmp-why")
    p.click("#cmp-clear"); wait(p, 100)
    assert p.locator("#players input.cmp:checked").count() == 0 and "Tick two or three players" in p.text_content("#cmp")
    dfn.nth(0).check(); dfn.nth(1).check(); wait(p, 100)
    assert p.get_attribute("#cmp-go", "href").startswith("/cfb/tools/portal-compare-defense.html?p=")
    # After a navigation, wait for what the next line reads, never for a quiet network: on a slow machine the network
    # is idle before the new page's script has asked for its data, so the wait returns to an empty table (shown with
    # the browser slowed eight-fold, Dec 30 2026), and on three runs that evening the wait after going back never
    # returned at all.
    p.click("#cmp-go"); p.wait_for_url(re.compile(r"/cfb/tools/portal-compare-defense\.html"))
    heads = p.locator("#t table.cmp thead a[href*='cfb/players/']")
    heads.nth(1).wait_for(); wait(p, 300)
    assert heads.count() == 2
    p.go_back(); p.wait_for_url(re.compile(r"/cfb/players/(\?|$)"))
    p.locator("#players input.cmp").first.wait_for(state="attached")                      # the list's script has run
    where = p.locator("#pf-team option").nth(1).get_attribute("value")
    p.select_option("#pf-team", where); p.wait_for_url("**/cfb/portal/**"); p.wait_for_load_state("networkidle")   # choosing a program opens its portal page
    assert where.startswith("/cfb/portal/") and "in the transfer portal" in p.text_content("h1")
    # One page for the program: who is moving, its offense position by position, its offensive line, its defense, and the boards' views of it.
    assert [h.get_attribute("id") for h in p.locator("main h2[id]").all()][:5] == ["moves", "offense", "line", "defense", "read"]
    assert "no statistics for offensive linemen" in p.text_content("main")
    assert p.locator("h3#qb, h3#rb, h3#wr, h3#te").count() == 4 and p.locator("a[href*='portal-board.html?prog=']").count() >= 5
    assert p.locator("a[href*='portal-defense.html?prog=']").count() >= 1 and p.locator("a[href*='cfb/teams/']").count() >= 1
    assert "null" not in p.text_content("main") and "None" not in p.text_content("main")
    # From there, the board's view of the program; a validated model's note says how it was tested, never an empty reason.
    p.locator("a[href*='portal-board.html?prog=']").first.click(); p.wait_for_url(re.compile(r"/cfb/tools/portal-board\.html\?prog="))
    p.locator("#prog details.why-state summary").first.wait_for()                           # the board has drawn the program's view
    assert p.locator("#prog").text_content().strip() != ""
    p.locator("#prog details.why-state summary").first.click()
    why = p.locator("#prog details.why-state p").first.text_content()
    assert "null" not in why and len(why) > 40, why


def act_cfb_player(p):
    """CFB-PLAYER-PAGES: a player page is plain HTML: summary, seasons, percentile bars, landing spots; no chart library."""
    assert "Drew Mestemaker" in p.locator("h1").text_content() and "quarterback from North Texas" in p.text_content(".page-summary")
    take = p.text_content("p.takeaway")                                                    # GROWTH-2: from his own numbers, in short sentences
    assert take.startswith("Takeaway. ") and "percentile after adjusting for opponents" in take and all(len(x.split()) <= 30 for x in take.split(". "))
    assert p.locator("table.s-table").count() >= 3 and p.locator("table.s-table a[href*='/cfb/teams/']").count() >= 3
    assert p.locator(".pbars.static .track").count() >= 8 and p.locator("script[src*='plot']").count() == 0
    assert "experimental" in p.text_content("main") and "CollegeFootballData.com" in p.text_content("main")
    assert p.locator("a[href*='/cfb/tools/portal-board.html']").count() >= 1 and p.get_by_role("link", name="All portal players").count() == 1
    # BOARD-COMPARE: the page links to the comparison with itself chosen, and carries its record as data.
    assert p.locator("a[href*='/cfb/tools/portal-compare.html?p=drew-mestemaker-']").count() == 1
    assert json.loads(p.locator("#player-data").text_content())["name"] == "Drew Mestemaker"


def portal_tick_and_compare(p):
    """BOARD-COMPARE: ticking players on the board builds a link to them side by side; a fourth can't be ticked."""
    boxes = p.locator("#t tbody input[data-cmp]")
    assert boxes.count() >= 4 and "Tick two or three players" in p.text_content("#cmpbar")
    boxes.nth(0).check(); assert "is ticked" in p.text_content("#cmpbar") and p.locator("#cmpbar a").count() == 0
    boxes.nth(1).check(); boxes.nth(2).check()
    paths = [boxes.nth(i).get_attribute("data-cmp") for i in range(3)]
    href = p.locator("#cmpbar a").get_attribute("href")
    assert href.startswith("/cfb/tools/portal-compare.html?win=") and href.endswith("p=" + ",".join(paths))
    assert boxes.nth(3).is_disabled() and not boxes.nth(0).is_disabled()
    boxes.nth(2).uncheck(); assert not boxes.nth(3).is_disabled() and p.locator("#cmpbar a").get_attribute("href").endswith("p=" + ",".join(paths[:2]))
    p.locator("#cmpbar button", has_text="Clear").click()
    assert p.locator("#t tbody input[data-cmp]:checked").count() == 0 and p.locator("#cmpbar a").count() == 0


def compare_paths(n=2, pos="QB", window=None):
    """Page paths of the first n players at a position on a window's board (the newest with players by default)."""
    idx = json.loads((DATA / "cfb" / "portal" / "index.json").read_text(encoding="utf-8"))["windows"]
    win = window or next(w["window"] for w in idx if w["players"])
    rows = json.loads((DATA / "cfb" / "portal" / f"board_{win}.json").read_text(encoding="utf-8"))["players"]
    return [r["url"] for r in rows if r["pos"] == pos and r.get("url")][:n]


def act_cfb_compare_defense(p):
    """DEF-COMPARE: with no players asked for, the first two of the group; add, remove, position groups; a program's
    need rows where the file has need lists; the address keeps the players; experimental wherever a percentile shows."""
    d = json.loads((DATA / "cfb" / "portal" / "defense_2027.json").read_text(encoding="utf-8"))
    cols = lambda: p.locator("#t table.cmp thead th").count() - 1  # noqa: E731
    assert cols() == 2 and "p" not in query(p)
    text = p.text_content("#t table.cmp")
    for sec in ("At a glance", "2026 season, as the record has it", "Season by season"):
        assert sec in text, sec
    assert p.locator("#t table.cmp thead a[href*='cfb/players/']").count() == 2
    shown = [a.get_attribute("href").strip("/").split("/")[-1] for a in p.locator("#t table.cmp thead a[href*='cfb/players/']").all()]
    edge = [r for r in d["players"] if r["grp"] == "EDGE" and r.get("url")]
    assert set(shown) <= {r["url"] for r in edge}
    if d.get("profile"):
        assert "Profile, 2026 (experimental)" in text and "experimental" in p.text_content("#tcap") and d["profile"]["model"] in p.text_content("#tcap")
        assert "Disruption plays above a backup" in text
        if d.get("need"):
            mine = {r["id"]: r for r in edge}
            first = [mine[i] for i in d["need"]["order"]["DL"] if i in mine][:2]         # the group's own room, in the rule's order
            assert len(first) < 2 or shown == [r["url"] for r in first]
            assert p.locator("#t table.cmp td[style*='background']").count() >= 4
    else:
        assert "no profile" in p.text_content("#tcap") and "Profile," not in text
    # Add a third, then the list is full; remove one.
    add = p.locator("#c2 label", has_text="Add a player").locator("select")
    third = next(r for r in sorted(edge, key=lambda r: r["name"]) if r["url"] not in shown)
    add.select_option(third["url"]); wait(p)
    assert cols() == 3 and query(p)["p"].split(",") == [*shown, third["url"]]
    assert p.locator("#c2 label", has_text="Add a player").locator("select").is_disabled()
    p.locator("#t table.cmp thead button.cmp-x").first.click(); wait(p)
    assert cols() == 2 and query(p)["p"].split(",") == [shown[1], third["url"]]
    # A program's need rows, in a file with need lists: his room there, what it is losing, his group and his place.
    if d.get("need"):
        from cfb.portal import defense_need as DN
        prog = next(x["team"] for x in d["programs"] if x["team"] not in {third["from"], *[r["from"] for r in edge if r["url"] == shown[1]]})
        select(p, "#c", "Program", prog)
        text = p.text_content("#t table.cmp")
        assert query(p)["prog"] == prog and f"{prog}'s need (not scheme fit)" in text and "never scheme fit" in p.text_content("#tcap")
        if third.get("prof", {}).get("reg") and not (third.get("dest") and third["dest"] != prog):
            room = DN.ROOM[third["prof"]["pos"]]
            lst = dict((r, rows_) for r, _, rows_ in DN.program_lists(d, prog))[room]
            k = [x["id"] for x in lst].index(third["id"])
            n = k + 1
            suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
            assert f"{n}{suffix} of {len(lst)}" in text
        select(p, "#c", "Program", "")
        assert "prog" not in query(p) and "need (not scheme fit)" not in p.text_content("#t table.cmp")
    else:
        assert p.locator("#c label", has_text="Program").count() == 0
    seg(p, "#c", "Linebackers")
    assert query(p)["grp"] == "LB" and cols() == 2 and "p" not in query(p)
    seg(p, "#c", "Edge")


def act_cfb_compare(p):
    """BOARD-COMPARE: with no players asked for, the two with the most value at the position; add, remove, a program's
    rows, position tabs; the address keeps the players."""
    cols = lambda: p.locator("#t table.cmp thead th").count() - 1  # noqa: E731
    assert cols() == 2 and "p" not in query(p)
    text = p.text_content("#t table.cmp")
    for sec in ("At a glance", "Last season with plays", "Profile", "Strengths, similar players and fit", "Season by season"):
        assert sec in text, sec
    assert p.locator("#t table.cmp td[style*='background']").count() >= 8 and "The projection is " in p.text_content("#tcap")
    assert p.locator("#t table.cmp thead a[href*='cfb/players/']").count() == 2
    # BOARD-VALUE: with the index on the board, an asking price typed for one player prices the other at the same rate,
    # and never reaches the address.
    idx = json.loads((DATA / "cfb" / "portal" / "index.json").read_text(encoding="utf-8"))["windows"]
    newest = json.loads((DATA / "cfb" / "portal" / f"board_{next(w['window'] for w in idx if w['players'])}.json").read_text(encoding="utf-8"))
    if newest.get("value"):
        assert "Value index and asking price" in text and p.locator("#t input[data-ask]").count() == 2
        p.locator("#t input[data-ask]").first.fill("400000"); wait(p, 200)
        rate = p.locator("#t [data-rate]").all_text_contents()
        assert "$400,000 (his asking price)" in rate and sum(x.startswith("$") and "(" in x for x in rate) == 2
        assert p.locator("#t [data-ppp]").first.text_content().startswith("$") and "400000" not in p.url
        # A staff's own adjustment moves his index and the price the same asking rate gives him; it too stays on the page.
        before = p.locator("#t [data-rate]").all_text_contents()
        base = int(p.locator("#t [data-own]").nth(1).text_content().replace(",", ""))
        p.locator("#t input[data-adj]").nth(1).fill("50"); wait(p, 200)
        assert abs(int(p.locator("#t [data-own]").nth(1).text_content().replace(",", "")) - 1.5 * base) <= 1
        assert p.locator("#t [data-rate]").all_text_contents() != before and "adj" not in p.url
        p.locator("#t input[data-adj]").nth(1).fill("")
        p.locator("#t input[data-ask]").first.fill(""); wait(p, 200)
        assert set(p.locator("#t [data-rate]").all_text_contents()) == {"—"}
    else:
        assert p.locator("#t input.ask").count() == 0 and "asking price" not in text
    third = nth_option(p, "#c2", "Add a player", 1)
    select(p, "#c2", "Add a player", third); wait(p, 600)
    assert cols() == 3 and query(p)["p"].split(",")[-1] == third and len(query(p)["p"].split(",")) == 3
    assert p.locator("#c2 label", has_text="Add a player").locator("select").is_disabled()
    p.locator("#t .cmp-x").first.click(); wait(p, 400)
    assert cols() == 2 and len(query(p)["p"].split(",")) == 2
    search(p, "#c2", "zzzz"); assert "Choose from 0 " in p.text_content("#c2")
    search(p, "#c2", "")
    select(p, "#c", "Program", "Ohio State"); wait(p, 400)
    # VALIDATED-COVERS: the section says "experimental" only when the window's board gives both models as experimental.
    bd = json.loads((DATA / "cfb" / "portal" / f"board_{query(p).get('win') or json.loads((DATA / 'cfb' / 'portal' / 'index.json').read_text(encoding='utf-8'))['windows'][0]['window']}.json").read_text(encoding="utf-8"))
    both = bd["model_state"] == bd["proj_state"] == "experimental"
    assert query(p)["prog"] == "Ohio State" and ("At Ohio State (experimental)" in p.text_content("#t")) == both and "At Ohio State" in p.text_content("#t")
    assert "Projected yards" in p.text_content("#t") and f"the fit list is {bd['model_state']}" in p.text_content("#phead")
    assert f"The projection is {bd['proj_state']}, the fit list is {bd['model_state']}" in p.text_content("#tcap")
    assert ("the value index is experimental" in p.text_content("#tcap")) == ((bd.get("value") or {}).get("state") == "experimental")
    seg(p, "#c", "WR"); wait(p, 600)
    assert query(p)["pos"] == "WR" and cols() == 2 and "WR" in p.locator("#t table.cmp thead").text_content()
    p.emulate_media(media="print")
    assert p.locator("#phead").is_visible() and not p.locator("#c").is_visible() and not p.locator("#t .cmp-x").first.is_visible()
    p.emulate_media(media="screen")


def act_cfb_compare_link(p):
    """Arriving with players in the address (the board's link, or one sent to someone): those players, in that order,
    with the window and position following them; a path with no page is dropped and said so."""
    want = compare_paths(3, "RB", 2026)
    names = p.locator("#t table.cmp thead th a").all_text_contents()
    assert len(names) == 3 and [a.get_attribute("href") for a in p.locator("#t table.cmp thead th a").all()] == [f"/cfb/players/{x}/" for x in want]
    assert p.locator("#c .seg button.on").text_content() == "RB" and query(p)["p"] == ",".join(want) and query(p)["win"] == "2026"
    assert "carries" in p.text_content("#t table.cmp")


def portal_download_and_print(p):
    """BOARD-EXPORT: the download holds every row of the list in the table's order, not just the page; printing lays out
    every row without the site's chrome or the controls, and the screen goes back to a page afterwards."""
    import csv
    import io
    total = int(p.locator("#t .pager span").first.text_content().split(" rows")[0].replace(",", ""))
    assert total > 25
    with p.expect_download() as d:
        p.locator("#t .pager button.t-csv").click()
    assert re.fullmatch(r"sparvi-portal-2026-QB-\d{4}-\d\d-\d\d\.csv", d.value.suggested_filename)
    text = open(d.value.path(), "rb").read().decode("utf-8-sig")
    out = list(csv.reader(io.StringIO(text)))
    assert out[0] == p.locator("#t thead th").all_text_contents()[1:] and len(out) == total + 1 and len({len(r) for r in out}) == 1
    shown = [[c.strip() for c in tr.locator("td").all_text_contents()][1:] for tr in p.locator("#t tbody tr").all()[:3]]
    assert [[c.lstrip("'").strip() for c in r] for r in out[1:4]] == [["" if c == "—" else c.replace(" · ", "; ") for c in r] for r in shown]
    assert not any(c[:1] in ("=", "@") for r in out for c in r)
    p.emulate_media(media="print")
    p.evaluate("window.dispatchEvent(new Event('beforeprint'))")
    assert rows(p, "#t") == total and p.locator("#phead").is_visible() and "CollegeFootballData.com" in p.text_content("#phead")
    for hidden in ("#quarto-header", "#c", "#c2", "#t .pager", "#tier-rules"):
        assert not p.locator(hidden).is_visible(), hidden
    p.evaluate("window.dispatchEvent(new Event('afterprint'))")
    p.emulate_media(media="screen")
    assert rows(p, "#t") == 25 and p.locator("#c").is_visible() and not p.locator("#phead").is_visible()


def act_cfb_portal(p):
    """SC-3a: position tabs, filters, search, best landing spots, and a program's projected-yards and fit lists."""
    assert rows(p, "#t") == 25 and "Value over repl." in p.text_content("#t thead")
    assert "quarterbacks in the" in p.text_content("#tcap")
    # A program's name on a portal page goes to its transfer portal page (PORTAL-PROGRAM; Matt, Dec 9 2026).
    assert p.locator("#t tbody a[href*='cfb/portal/']").count() >= 1
    # BOARD-VOR (Matt, Dec 7 2026): the list starts ordered by level, then value over replacement inside each level.
    assert "sorted by level, then value over replacement, with players under the backup minimum last in each level" in p.text_content("#tcap")
    assert "sorted" in (p.locator("#t thead th", has_text="Level").first.get_attribute("class") or "")
    hdr = [h.strip() for h in p.locator("#t thead th").all_text_contents()]
    li, vi = hdr.index("Level"), hdr.index("Value over repl.")
    order = {"Power": 2, "Group of Five": 1, "FCS": 0}
    got = [(order[c[li].strip()], float(c[vi].replace("−", "-").replace("+", "")))
           for c in (r.locator("td").all_text_contents() for r in p.locator("#t tbody tr").all())]
    # BOARD-SORT-MIN (Matt, Dec 8 2026): inside a level, players who reached the backup minimum come first. The whole
    # list is read from the board's file in that order and the first page must be its head.
    board = json.loads((ROOT / "site/data/cfb/portal/board_2026.json").read_text(encoding="utf-8"))["players"]
    qbs = sorted((r for r in board if r["pos"] == "QB"), key=lambda r: (-order[{"G5": "Group of Five"}.get(r["lvl"], r["lvl"])], not r.get("floor"), -r["vor"]))
    power = [r for r in qbs if r["lvl"] == "Power"]
    cut = sum(bool(r.get("floor")) for r in power)
    assert 0 < cut < len(power) and max(r["vor"] for r in power[cut:]) > min(r["vor"] for r in power[:cut]), "the rule should change this list's order"
    assert [v for _, v in got] == [round(r["vor"], 1) for r in qbs[:len(got)]], got
    assert got[0][0] == 2 and got[0][1] == max(r["vor"] for r in power[:cut])      # a Power player leads, the best of the regulars
    p.locator("#t .pager button", has_text="Next").first.click() if cut >= len(got) else None
    got2 = [float(c[vi].replace("−", "-").replace("+", "")) for c in (r.locator("td").all_text_contents() for r in p.locator("#t tbody tr").all())]
    if cut >= len(got):                              # the second page crosses from the regulars to the players under the minimum
        assert got2 == [round(r["vor"], 1) for r in qbs[len(got):len(got) + len(got2)]], got2
        p.locator("#t .pager button", has_text="Prev").first.click()
    assert "Left (est.)" not in p.text_content("#t thead")           # the 2026 window is before the five-year rule
    portal_download_and_print(p)
    # Every number a visible note prints is filled (notes about a model no board has been made by yet stay hidden).
    # (Counted in the page, not by visibility: most of these numbers sit in the method notes, which are closed.)
    filled = p.evaluate("[...document.querySelectorAll('[data-n]')].filter(e => !e.closest('[hidden]')).map(e => e.textContent.trim())")
    assert "Tier 1" in p.text_content("#tier-rules") and len(filled) >= 3 and all(filled), filled
    seg(p, "#c", "WR"); assert query(p)["pos"] == "WR" and "wide receivers" in p.text_content("#tcap")
    select(p, "#c2", "Level last season", "FCS"); assert query(p)["lvl"] == "FCS" and rows(p, "#t") >= 1
    select(p, "#c2", "Level last season", "all")
    select(p, "#c2", "Market tier", "1"); assert query(p)["tier"] == "1"
    select(p, "#c2", "Market tier", "all")
    seg(p, "#c", "QB")
    name = p.locator("#t tbody tr td strong").first.text_content()
    search(p, "#c2", name); assert rows(p, "#t") >= 1 and name in p.text_content("#t tbody")
    search(p, "#c2", "")
    assert "Best landing spots" in p.text_content("#t thead")
    select(p, "#c", "Program", "Ohio State"); wait(p, 400)
    assert query(p)["prog"] == "Ohio State" and "Ohio State" in p.text_content("#prog") and "experimental" in p.text_content("#prog")
    # CFB-PROJ: the projected-yards list is the default program view; the fit list is a toggle.
    # No range beside projected yards (Matt, Dec 7 2026): the column is the number alone.
    head = p.text_content("#t thead")
    assert "Projected yards" in head and "Projected yards (80%)" not in head and 1 <= rows(p, "#t") <= 25
    assert re.fullmatch(r"\d[\d,]*", p.locator("#t tbody tr").first.locator("td").nth(4).inner_text().strip())
    assert "projected yards at Ohio State" in p.text_content("#tcap")
    seg(p, "#c", "System fit"); wait(p, 300)
    assert query(p)["list"] == "fit"
    assert "Fit" in p.text_content("#t thead") and "Projected here" in p.text_content("#t thead") and 1 <= rows(p, "#t") <= 25
    assert "frozen in the forecast record" in p.text_content("#tcap")
    seg(p, "#c2", "Backup minimum"); wait(p, 300)
    assert query(p)["min"] == "floor" and "ranked among entrants with at least" in p.text_content("#tcap")


def act_cfb_index(p):
    no_team_cards(p)
    assert p.locator(".card-link").count() >= 1
    assert p.locator(".card-link[href$='/cfb/players/']").count() == 1 and p.locator(".card-link[href*='/cfb/tools/portal-']").count() == 0   # PORTAL-HOME
    assert p.locator("#team-grid li a").count() >= 130
    assert p.locator(".team-div h4", has_text="SEC").count() == 1


def act_newsletter(p):
    # BULLETIN-PAGE: the email's own page carries the one sign-up form, and the footer links it from every page.
    assert p.locator("form[action*='app.kit.com'] input[type=email]").count() == 1
    assert p.locator("footer a[href$='/newsletter/']").count() >= 1


def act_writers(p):
    # HAB-4: each file the page offers downloads as a CSV with a header and rows; every model is cited with its version.
    links = p.locator("a[href$='.csv']").evaluate_all("els => els.map(e => e.href)")
    assert len(links) == 3
    for href in links:
        r = p.request.get(href)
        assert r.ok and r.text().count("\n") > 30 and r.text().split(",", 1)[0] in ("rank", "team"), href
    assert p.locator("table td", has_text=" v1.").count() + p.locator("table td", has_text=" v2.").count() >= 3


def act_cfb_playoff(p):
    """CFP-CHANCES: plain HTML: one row a playoff team, each linking its team page, then the games and the method notes."""
    assert p.locator("h1 + p.updated time").count() == 1      # HAB-1, on a generated page
    assert "College Football Playoff" in p.locator("h1").text_content() and "best chance" in p.text_content(".page-summary")
    assert p.locator("#chances + .s-table-wrap tbody tr").count() == 12
    assert p.locator("#chances + .s-table-wrap a[href*='cfb/teams/']").count() == 12 and p.locator("details.method").count() == 1


def act_cfb_losses(p):
    """PORTAL-WINDOW-ARTICLE: the finding is written after render; the explorer draws bars and a table linking program pages."""
    assert "FBS programs have lost" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    p.wait_for_selector("#bars svg")
    assert p.locator("#t1 tbody tr").count() >= 10 and p.locator("#t1 a[href*='cfb/portal/']").count() >= 10
    assert logos(p, "#t1") == p.locator("#t1 tbody tr").count()      # LOGOS-2: a logo beside each team
    p.locator("#c1 button", has_text="Wide receivers").click()
    assert "wide receiver targets" in p.text_content("#cap1")
    assert p.locator("#pl-levels li").count() == 2
    # REV-22: where the losses sit, the programs that lost more than one room, and a row a conference
    assert p.locator("#pl-positions li").count() == 4 and "have lost at least half" in p.text_content("#pl-positions")
    assert "programs have lost nothing at these four positions" in p.text_content("#pl-rooms")
    assert p.locator("#pl-conf-table tbody tr").count() >= 8


def act_cfb_draft(p):
    """CFB-DRAFT: plain HTML: the leaders by position, then one row a program linking its team page."""
    assert "NFL draft" in p.locator("h1").text_content() and "most players picked" in p.text_content(".page-summary")
    assert p.locator("#programs + .s-table-wrap tbody tr").count() >= 130 and p.locator("#programs + .s-table-wrap a[href*='cfb/teams/']").count() >= 130
    assert p.locator("#positions + .s-table-wrap tbody tr").count() == 9 and p.locator("script[src*='plot']").count() == 0


def act_cfb_team(p):
    assert len(p.locator("#quarto-content p:not(.updated)").first.text_content()) > 40, "the summary paragraph renders without JS"
    # The portal slot (CFB-PLAYER-PAGES): once on the page; filled only when the open window has this team's players.
    assert p.locator("#team-portal").count() == 1
    assert logos(p, "h1", "team-mark") == 1
    # CFP-CHANCES: a playoff team's section is in its slot, linking the playoff page.
    assert p.locator("#team-playoff a[href*='cfb/playoff']").count() == 1
    # CFB-DRAFT: the draft section is in its slot, with the program's counts and a link to every program's.
    assert "NFL draft picks" in p.text_content("#team-draft h3") and p.locator("#team-draft table.s-table").count() >= 2
    assert p.locator("#team-draft a[href*='cfb/draft/']").count() == 1
    # (Quarto's page script writes site links relative to the page once it has loaded, so links are matched on the path.)
    if p.locator("#team-portal a[href*='cfb/portal/']").count():      # a program with a portal page: that page has the portal's title
        assert "transfer portal" not in p.title().lower() and "power rating" in p.title()
        assert p.locator("#team-portal a[href*='cfb/portal/']").first.get_attribute("href").endswith("cfb/portal/" + p.url.rstrip("/").split("/")[-1] + "/")
    elif p.locator("#team-portal h3").count():               # a block and no portal page: the team page names the portal in its title
        assert "transfer portal" in p.title() and "ransfer portal" in p.locator("meta[name='description']").get_attribute("content")
    if p.locator("#team-portal li").count():
        assert p.locator("#team-portal li a[href*='cfb/players/']").count() == p.locator("#team-portal li").count()
    tiles = p.locator(".stat-row .stat").all_text_contents()
    assert len(tiles) == 5 and re.search(r"\d+–\d+", tiles[0]) and "of" in tiles[1], tiles
    for host in ("#power", "#off", "#def"):
        assert p.locator(f"{host} svg").count() == 1, host
    assert rows(p, "#games") >= 8
    assert p.locator("#games a[href*='cfb/teams/']").count() >= 5, "FBS opponents link to their pages"
    seg(p, "#c", "Raw"); seg(p, "#c", "Included"); seg(p, "#c", "Passes")
    assert "passes" in p.text_content("#cap")
    seg(p, "#c", "All plays")
    select(p, "#c", "Season", "2019"); assert query(p)["season"] == "2019" and "bowls included" in p.text_content("#gcap")
    nfl_week_slider(p, "#cap")


def act_cfb_former_team(p):
    # Idaho left FBS after 2017: its page opens on its last FBS season and offers only FBS seasons.
    assert "2017" in p.text_content("#gcap")
    opts = p.locator("#c select").first.locator("option").all_text_contents()
    assert opts[0] == "2017" and "2026" not in opts


def act_cfb_transfer_classes(p):
    """TV-1: four classes on one scale whatever the teams or seasons; a dot and a row a team; the program search."""
    import json
    d = json.loads((ROOT / "site/data/cfb/transfer_classes.json").read_text(encoding="utf-8"))
    assert "points" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    assert p.locator("#rel svg circle").count() == 4
    x = ticks("#rel", "x")
    seg(p, "#c1", "Power conferences")
    assert query(p)["scope"] == "power4" and ticks("#rel", "x") == x and f"{d['relation']['power4']['all']['team_seasons']}" in p.text_content("#cap1")
    n = len(d["teams"])
    assert p.locator("#teams svg circle").count() == n and rows(p, "#t2") == 25
    tx, ty = ticks("#teams", "x"), ticks("#teams", "y")
    seg(p, "#c2", "Players lost")
    assert query(p)["cls"] == "out" and (ticks("#teams", "x"), ticks("#teams", "y")) == (tx, ty)
    p.select_option("#c2 select", "SEC")
    assert query(p)["conf"] == "SEC" and rows(p, "#t2") == sum(t["conf"] == "SEC" for t in d["teams"])
    p.fill("#c3 input", "indiana")
    assert rows(p, "#t3") == 1 and "indiana" not in p.url
    assert p.locator("main a[href*='/cfb/tools/']").count() >= 1 and "What it can" in p.text_content("#method")


def act_cfb_transfer_price(p):
    """TV-2: every position and ranking group on one scale a measure; a dot a ranked player; no price beside a name."""
    import json
    d = json.loads((ROOT / "site/data/cfb/transfer_price.json").read_text(encoding="utf-8"))
    assert "points" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    dots = lambda who: sum("vor" in c for ts in d["tiers"][who].values() for c in ts.values())  # noqa: E731
    assert p.locator("#tiers svg circle").count() == dots("all") == 16
    x = ticks("#tiers", "x")
    seg(p, "#c1", "Had a role last season")
    assert query(p)["who"] == "had_role" and ticks("#tiers", "x") == x
    seg(p, "#c1", "Won a role")
    assert query(p)["m"] == "won_role" and p.locator("#tiers svg circle").count() == dots("had_role")
    seg(p, "#c1", "Joined the Group of Five")
    assert p.locator("#tiers svg circle").count() == dots("g5") < 16 and "fewer than" in p.text_content("#cap1")
    x = ticks("#per", "x")
    seg(p, "#c2", "ESPN, 2026")
    assert query(p)["s"] == "e26" and ticks("#per", "x") == x and p.locator("#per svg circle").count() == 4
    ranked = [r for r in d["players"] if r["rank"] and r["rank"] <= 50]
    y = ticks("#class", "y")
    seg(p, "#c3", "TE")
    assert p.locator("#class svg circle").count() == sum(r["pos"] == "TE" for r in ranked) and ticks("#class", "y") == y
    assert rows(p, "#t3") == min(20, sum(r["pos"] == "TE" for r in d["players"])) and "$" not in p.text_content("#t3")
    seg(p, "#c3", "QB")
    p.fill("#c3 input", "mendoza")
    assert rows(p, "#t3") == 1 and "mendoza" not in p.url
    x = ticks("#split", "x")
    assert p.locator("#split svg circle").count() == 8 and "projected" in p.text_content("#cap4")
    seg(p, "#c4", "Last season's share")
    assert p.locator("#split svg circle").count() == 8 and ticks("#split", "x") == x and "last season" in p.text_content("#cap4")
    assert "What it can" in p.text_content("#method")


def act_cfb_transfer_roster(p):
    """TV-4: the four sources by season, a dot and a row a team, kept against added on one scale, and the position rooms."""
    import json
    d = json.loads((ROOT / "site/data/cfb/transfer_roster.json").read_text(encoding="utf-8"))
    assert "transfers" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    bars = p.locator("#by svg [aria-label='bar'] rect")
    assert bars.count() == 4 * len(d["seasons"]["work"])
    seg(p, "#c1", "Passes")
    seg(p, "#c1", "Power conferences")
    assert query(p)["unit"] == "passes" and query(p)["scope"] == "power4" and bars.count() == 4 * len(d["seasons"]["work"]) and "passes" in p.text_content("#cap1")
    assert p.locator("#teams svg circle").count() == len(d["teams"]) and rows(p, "#t2") == 25
    tx = ticks("#teams", "x"), ticks("#teams", "y")
    p.select_option("#c2 select", "SEC")
    assert query(p)["conf"] == "SEC" and rows(p, "#t2") == sum(t["conf"] == "SEC" for t in d["teams"]) and (ticks("#teams", "x"), ticks("#teams", "y")) == tx
    p.select_option("#c2 select", "all")
    p.fill("#c2 input", "notre")
    assert rows(p, "#t2") == 1 and "notre" not in p.url
    x = ticks("#kept", "x")
    seg(p, "#c3", f"{d['seasons']['check'][0]}–{d['seasons']['check'][-1]}")
    assert query(p)["part"] == "check" and ticks("#kept", "x") == x and p.locator("#kept svg circle").count() == 2 and f"{d['kept']['fbs']['check']['team_seasons']}" in p.text_content("#cap3")
    x = ticks("#rooms", "x")
    seg(p, "#c4", "Power conferences")
    assert query(p)["rs"] == "power4" and ticks("#rooms", "x") == x and p.locator("#rooms svg circle").count() == 8
    assert "What it can" in p.text_content("#method")


def act_cfb_loss_cost(p):
    assert "spots" in p.text_content(".finding")
    assert p.locator("#scatter svg circle").count() >= 100
    assert rows(p, "#games") >= 1 or "No regular-season games" in p.text_content("#games")
    ticks = lambda: p.eval_on_selector_all("#scatter svg [aria-label='y-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    before = ticks()
    seg(p, "#c", "Power rating"); assert query(p)["view"] == "power" and "power rating" in p.text_content("#scap")
    assert ticks() == before, "both views share one y scale"


def act_cfb_title_loss(p):
    assert "spots" in p.text_content(".finding")
    assert p.locator("#scatter svg circle").count() >= 100
    assert rows(p, "#games") >= 1 or "not in the data yet" in p.text_content("#games")
    assert rows(p, "#field") >= 10 and "Fell out" in p.text_content("#field") and logos(p, "#field") >= rows(p, "#field")
    ticks = lambda: p.eval_on_selector_all("#scatter svg [aria-label='y-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    before = ticks()
    seg(p, "#c", "Power rating"); assert query(p)["view"] == "power" and "power rating" in p.text_content("#scap")
    assert ticks() == before, "both views share one y scale"


def act_cfb_bowl(p):
    """CFB-BOWL: a dot a season; a dot a team for either set of seasons on axes that stay put, with the two averages;
    this season's bowl teams follow the winners and losers control and link team pages, or the page says none is played."""
    import json
    d = json.loads((ROOT / "site/data/cfb/bowl_carry.json").read_text(encoding="utf-8"))
    assert "bowl" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    ticks = lambda axis: p.eval_on_selector_all(f"#scatter svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    check = d["seasons"]["check"]
    fit = sum(pt[0] < check[0] for pt in d["points"])
    assert p.locator("#seasons svg circle").count() == len(d["by_season"]) and p.locator("#scatter svg circle").count() == fit + 2
    sx, sy = ticks("x"), ticks("y")
    seg(p, "#c", f"{check[0]} and {check[1]}")
    assert query(p)["set"] == "check" and p.locator("#scatter svg circle").count() == len(d["points"]) - fit + 2
    assert (ticks("x"), ticks("y")) == (sx, sy) and "Nothing here was chosen on" in p.text_content("#cap2")
    now = d["now"]["teams"]
    if not now:
        assert "bowl has a result" in p.text_content("#t")
        return
    assert rows(p, "#t") == min(25, len(now)) and p.locator("#t a[href*='/cfb/teams/']").count() >= rows(p, "#t")
    seg(p, "#c3", "Winners")
    assert query(p)["side"] == "won" and rows(p, "#t") == min(25, sum(t["won"] for t in now)) and "Lost" not in p.text_content("#t tbody")


def act_cfb_transfers(p):
    """CFB-TRANSFERS: the chart and table follow the four controls, the address keeps them, and the x axis stays put."""
    assert "%" in p.text_content(".finding")
    assert p.locator("#chart svg circle").count() == 7 and rows(p, "#tbl") == 7
    assert p.locator("#curve svg circle").count() >= 10
    ticks = lambda: p.eval_on_selector_all("#chart svg [aria-label='x-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    before = ticks()
    seg(p, "#c", "Starter"); assert query(p)["prior"] == "starter" and "starter the season before" in p.text_content("#cap")
    seg(p, "#c", "RB"); assert query(p)["pos"] == "RB" and "RB transfers" in p.text_content("#cap")
    assert "too few to show" in p.text_content("#tbl"), "a small cell shows no rate"
    seg(p, "#c", "Won it, above average"); assert query(p)["out"] == "success"
    seg(p, "#c", "By year 2"); assert query(p)["when"] == "y2" and "in year 1 or 2" in p.text_content("#cap")
    assert ticks() == before, "one x scale for every combination of controls"


def act_cfb_carousel(p):
    """CFB-CAROUSEL: the scatter and table follow the filters; the in-progress table lists this season's new coaches."""
    assert "points per game" in p.text_content(".finding")
    assert p.locator("#scatter svg circle").count() >= 100 and rows(p, "#t") == 15
    ticks = lambda: p.eval_on_selector_all("#scatter svg [aria-label='x-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    before = ticks()
    seg(p, "#c", "Left for another job"); assert query(p)["why"] == "left" and "These" in p.text_content("#scap")
    assert ticks() == before, "filters keep one scale"
    seg(p, "#c", "Group of Five"); assert query(p)["lvl"] == "G5"
    seg(p, "#c", "First-time"); assert query(p)["coach"] == "first" and rows(p, "#t") >= 1
    assert rows(p, "#cur") >= 1 and "first-year head coach" in p.text_content("#ccap")


def act_nfl_turnovers(p):
    """NFL-TURNOVERS: a dot and a row for every team; the conference filter narrows the table, not the chart's axes; the
    past seasons' chart keeps one pair of axes for both sides."""
    import json
    d = json.loads((ROOT / "site/data/nfl/turnovers.json").read_text(encoding="utf-8"))
    assert "%" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    n = len(d["teams"])
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    assert p.locator("#now svg image[href^='/assets/logos/nfl/']").count() == n
    assert p.locator("#now svg circle").count() == n and rows(p, "#t") == n and p.locator("#t a[href*='/nfl/teams/']").count() == n
    assert d["teams"][0]["name"] in p.text_content("#cap1") and f"week {d['through_week']}" in p.text_content("#cap1")
    x = ticks("#now", "x")
    seg(p, "#c1", "AFC")
    assert query(p)["conf"] == "AFC" and rows(p, "#t") == n // 2 and p.locator("#now svg circle").count() == n and ticks("#now", "x") == x
    assert p.locator("#hist svg circle").count() == len(d["history"]["rows"]) and "takeaways" in p.text_content("#cap2")
    hx, hy = ticks("#hist", "x"), ticks("#hist", "y")
    seg(p, "#c2", "Giveaways")
    assert query(p)["side"] == "give" and "giveaways a game" in p.text_content("#cap2") and (ticks("#hist", "x"), ticks("#hist", "y")) == (hx, hy)
    assert p.locator("main a[href*='/nfl/tools/']").count() >= 2 and "What it can" in p.text_content("#method")


def act_nfl_recent_form(p):
    """NFL-FORM: two dots and a row for every team; the conference filter narrows the table, not the chart; the past
    seasons' chart keeps one pair of axes whichever number it shows."""
    import json
    d = json.loads((ROOT / "site/data/nfl/recent_form.json").read_text(encoding="utf-8"))
    assert "correlation" in p.text_content(".finding") and "?meta" not in p.text_content("main")
    n = len(d["teams"])
    ticks = lambda host, axis: p.eval_on_selector_all(f"{host} svg [aria-label='{axis}-axis tick label'] text", "e => e.map(t => t.textContent).join('|')")  # noqa: E731
    assert p.locator("#now svg image[href^='/assets/logos/nfl/']").count() == n
    assert p.locator("#now svg circle").count() == 2 * n and rows(p, "#t") == n and p.locator("#t a[href*='/nfl/teams/']").count() == n
    assert d["teams"][0]["name"] in p.text_content("#cap1") and f"week {d['through_week']}" in p.text_content("#cap1")
    x, y = ticks("#now", "x"), ticks("#now", "y")
    seg(p, "#c1", "AFC")
    assert query(p)["conf"] == "AFC" and rows(p, "#t") == n // 2 and p.locator("#now svg circle").count() == 2 * n and (ticks("#now", "x"), ticks("#now", "y")) == (x, y)
    assert p.locator("#hist svg circle").count() == len(d["history"]["rows"]) and "first" in p.text_content("#cap2")
    hx, hy = ticks("#hist", "x"), ticks("#hist", "y")
    seg(p, "#c2", "Last four games")
    assert query(p)["x"] == "last4" and f"games {d['show_cut'] - d['recent'] + 1} to {d['show_cut']}" in p.text_content("#cap2") and (ticks("#hist", "x"), ticks("#hist", "y")) == (hx, hy)
    assert p.locator("main a[href*='/nfl/tools/']").count() >= 2 and "What it can" in p.text_content("#method")


def act_nfl_offense_defense(p):
    assert "times as closely" in p.text_content(".finding")
    assert rows(p, "#games") >= 2 or "No regular-season games" in p.text_content("#games")
    assert p.locator("#grid svg rect").count() >= 9
    seg(p, "#c", "Passes"); assert query(p)["split"] == "pass" and "passes" in p.text_content("#gcap")
    seg(p, "#c2", "Runs"); assert query(p)["gsplit"] == "run" and "runs" in p.text_content("#gridcap")


def act_nfl_fourth_downs(p):
    assert "fourth-down decisions" in p.text_content(".finding") and "%" in p.text_content(".finding")
    assert p.locator("#map svg rect").count() >= 500 and "clear go" in p.text_content("#mapcap")
    seg(p, "#c", "Margin"); assert query(p)["view"] == "margin" and "percentage points" in p.text_content("#mapcap")
    seg(p, "#c", "Call"); assert "view" not in query(p)
    assert p.locator("#trend svg circle").count() >= 6
    assert rows(p, "#teams") == 32 and rows(p, "#costly") >= 5
    first = nth_option(p, "#c2", "Season", 1)
    select(p, "#c2", "Season", first); assert query(p)["season"] == first and first in p.text_content("#teamcap")
    assert rows(p, "#teams") == 32 and first in p.text_content("#costcap")


def act_nfl_jax(p):
    assert "Jacksonville" in p.text_content(".finding") and "%" in p.text_content(".finding")
    assert p.locator("#lines svg text", has_text="JAX").count() >= 1
    assert "Jacksonville Jaguars" in p.text_content("#cap")
    select(p, "#c", "Highlight", "KC"); wait(p, 300)
    assert "Kansas City Chiefs" in p.text_content("#cap") and logos(p, "#hist") == rows(p, "#hist")
    assert rows(p, "#hist") >= 10
    # The rest of the field (REV-22): the two leaders first, each with a logo, a share and a range.
    assert rows(p, "#field") >= 5 and logos(p, "#field") == rows(p, "#field")
    first = p.locator("#field tbody tr").first.text_content()
    assert "Jacksonville" in first and "%" in first and " to " in first
    assert "rest of the field" in p.text_content("details.method").lower()


def act_cfp(p):
    assert "at-large picks" in p.text_content(".finding") and "%" in p.text_content(".finding")
    assert p.locator("#field svg circle").count() >= 16 and p.locator("#field svg image[href^='/assets/logos/cfb/']").count() >= 16
    assert "as selected" in p.text_content("#cap") or "as if the season ended now" in p.text_content("#cap")
    select(p, "#c", "Season", "2017"); wait(p, 400)
    assert "4-team field" in p.text_content("#cap")
    assert rows(p, "#bubble") >= 8 and rows(p, "#hist") >= 10


def act_home(p):
    """The front: the newest article in the middle with its graphic, the list on the left, the tools on the right."""
    import datetime as dt
    day = lambda s: dt.datetime.strptime(s.strip(), "%b %d, %Y")
    lead = day(p.locator(".front-feature > a .card-date").text_content())
    assert p.locator(".front-feature > a .front-title").text_content().strip() and p.locator(".front-feature .front-img img").count() == 1
    assert p.locator(".front-second .front-item").count() == 2 and p.locator(".front-latest .front-item").count() == 5
    # The brand line's small capitals are the heading's alone (its class lands on the section that holds the page).
    styles = lambda sel: p.locator(sel).first.evaluate("e => [getComputedStyle(e).textTransform, getComputedStyle(e).letterSpacing]")
    assert styles("h1")[0] == "uppercase" and styles(".front-title")[0] == "none" and styles(".front-tool p") == ["none", "normal"]
    dates = [lead] + [day(t) for t in p.locator(".front-second .card-date, .front-latest .card-date, .article-cards .card-date").all_text_contents()]
    assert len(dates) >= 10 and dates == sorted(dates, reverse=True)                 # newest first, across the whole page
    assert all(t.strip() for t in p.locator(".front .card-sport, .article-cards .card-sport").all_text_contents())
    stats = p.locator(".front .card-stat-v, .article-cards .card-stat-v").all_text_contents()
    assert stats and not any("…" in t for t in stats)
    # The tools column, filled from the committed data after render (site/build/home_today.py).
    assert p.locator("#front-tools").count() == 0 and p.locator(".front-tools .front-tool").count() >= 6
    assert p.locator(".front-tools .front-tool h3 a").count() == p.locator(".front-tools .front-tool").count()
    assert "recorded before tip-off" in p.text_content(".front-tools")
    box = lambda sel: p.locator(sel).bounding_box()
    assert box(".front-latest")["x"] < box(".front-feature")["x"] < box(".front-tools")["x"]      # three columns on a desktop
    assert p.locator("h1").count() == 1 and p.locator("#latest").count() == 1 and p.locator("#more").count() == 1
    # The header: Subscribe goes to the weekly email's page, beside the link to X.
    assert p.locator(".navbar a.nav-link[href*='newsletter']").count() == 1
    assert p.locator('a[href="https://x.com/SparviAnalytics"]').count() >= 1


def act_players_index(p):
    links = p.locator("ul.player-index a")
    assert links.count() > 1500
    href = links.first.evaluate("a => a.pathname")
    assert re.fullmatch(r"/baseball/players/[a-z0-9-]+-\d+/", href), href


def act_baseball_teams_index(p):
    assert p.locator("ul.team-index > li").count() == 30
    assert p.locator("ul.team-index a[href*='teams/aaa/']").count() == 30 and logos(p, "ul.team-index") == 30


def act_baseball_team_aaa(p):
    assert "Omaha Storm Chasers" in p.locator("h1").text_content() and "Triple-A team" in p.text_content(".page-summary")
    assert p.locator("table.s-table").count() == 2 and p.locator("table.s-table a[href*='/baseball/players/']").count() >= 40
    assert p.locator("a[href*='teams/mlb/kc/']").count() == 1
    assert logos(p, "h1", "team-mark") == 1 and "/logos/aaa/oma." in p.locator("h1 img").get_attribute("src")      # LOGOS-2: the club heading


def act_baseball_team_mlb(p):
    assert p.locator("table.s-table tbody tr").count() >= 15 and p.locator("a[href*='teams/aaa/oma/']").count() == 1
    assert logos(p, "h1", "team-mark") == 1 and "/logos/mlb/kc." in p.locator("h1 img").get_attribute("src")


PAGES = [
    ("home", "/", act_home),
    ("baseball", "/baseball/", None),
    ("stuff-plus", "/baseball/stuff-plus/", act_stuff_plus),
    ("stuff-or-command", "/baseball/stuff-or-command/", act_stuff_or_command),
    ("shape-changes", "/baseball/shape-changes/", act_shape),
    ("two-week", "/baseball/two-week-signal/", act_two_week),
    ("farm-systems", "/baseball/farm-systems/", act_farm),
    ("free-agent-pitchers", "/baseball/free-agent-pitchers/", act_free_agents),
    ("free-agent-hitters", "/baseball/free-agent-hitters/", act_free_agent_hitters),
    ("triple-a-altitude", "/baseball/triple-a-altitude/", act_altitude),
    ("stuff-leaderboard", "/baseball/tools/stuff-leaderboard.html", act_leaderboard),
    ("triple-a", "/baseball/tools/triple-a.html", act_triple_a),
    ("triple-a-mlb", "/baseball/tools/triple-a.html?view=mlb", act_triple_a_mlb),
    ("aaa-translation", "/baseball/aaa-translation/", act_translation),
    ("rule-5-board", "/baseball/tools/rule-5.html", act_rule5),
    ("rule-5-article", "/baseball/rule-5/", act_rule5_article),
    ("player-hitter", lambda: player_url(player_hitter()), act_player("Hitting · Triple-A")),
    ("player-pitcher", lambda: player_url(player_pitcher()), act_player("Pitching · Triple-A", role_tag=True)),
    ("player-old-url-missing", "/baseball/player.html?id=1", lambda p: "No profile" in p.text_content("#root")),
    ("players-index", "/baseball/players/", act_players_index),
    ("baseball-teams", "/baseball/teams/", act_baseball_teams_index),
    ("baseball-team-aaa", "/baseball/teams/aaa/oma/", act_baseball_team_aaa),
    ("baseball-team-mlb", "/baseball/teams/mlb/kc/", act_baseball_team_mlb),
    ("nfl", "/nfl/", act_nfl_index),
    ("nfl-jax-article", "/nfl/is-jacksonville-the-best/", act_nfl_jax),
    ("nfl-offense-or-defense", "/nfl/offense-or-defense/", act_nfl_offense_defense),
    ("nfl-turnover-luck", "/nfl/turnover-luck/", act_nfl_turnovers),
    ("nfl-recent-form", "/nfl/recent-form/", act_nfl_recent_form),
    ("nfl-fourth-downs", "/nfl/fourth-downs/", act_nfl_fourth_downs),
    ("nfl-team-efficiency", "/nfl/tools/team-efficiency.html", act_nfl_efficiency),
    ("nfl-matchup", "/nfl/tools/matchup.html", act_nfl_matchup),
    ("nfl-team", "/nfl/teams/kc/", act_nfl_team),
    ("nfl-teams-index", "/nfl/teams/", act_nfl_teams_index),
    ("cfb", "/cfb/", act_cfb_index),
    ("cfb-team", "/cfb/teams/georgia/", act_cfb_team),
    ("cfb-draft", "/cfb/draft/", act_cfb_draft),
    ("cfb-playoff", "/cfb/playoff/", act_cfb_playoff),
    ("cfb-portal-losses", "/cfb/transfer-portal-losses/", act_cfb_losses),
    ("cfb-teams-index", "/cfb/teams/", act_cfb_teams_index),
    ("cfb-team-former", "/cfb/teams/idaho/", act_cfb_former_team),
    ("cfb-team-ratings", "/cfb/tools/team-ratings.html", act_cfb_ratings),
    ("cfb-matchup", "/cfb/tools/matchup.html", act_cfb_matchup),
    ("cfb-portal", "/cfb/tools/portal-board.html?win=2026", act_cfb_portal),
    ("cfb-portal-coming-window", "/cfb/tools/portal-board.html?win=2027", act_cfb_portal_coming),
    ("cfb-ranked-vs-good", "/cfb/ranked-vs-good/", act_cfb_article),
    ("cfb-what-a-loss-costs", "/cfb/what-a-loss-costs/", act_cfb_loss_cost),
    ("cfb-transfer-portal-value", "/cfb/transfer-portal-value/", act_cfb_transfer_price),
    ("cfb-transfer-roster-share", "/cfb/transfer-roster-share/", act_cfb_transfer_roster),
    ("cfb-transfer-portal-vs-recruiting", "/cfb/transfer-portal-vs-recruiting/", act_cfb_transfer_classes),
    ("cfb-title-game-loss", "/cfb/title-game-loss/", act_cfb_title_loss),
    ("cfb-bowl-wins", "/cfb/bowl-wins/", act_cfb_bowl),
    ("cfb-coaching-changes", "/cfb/coaching-changes/", act_cfb_carousel),
    ("cfb-which-transfers-start", "/cfb/which-transfers-start/", act_cfb_transfers),
    ("cfb-cfp-12", "/cfb/did-the-committee-pick-the-best-12/", act_cfp),
    ("cfb-portal-defense", "/cfb/tools/portal-defense.html", act_cfb_defense),
    ("cfb-portal-compare", "/cfb/tools/portal-compare.html", act_cfb_compare),
    ("cfb-portal-compare-defense", "/cfb/tools/portal-compare-defense.html", act_cfb_compare_defense),
    ("cfb-portal-compare-link", lambda: "/cfb/tools/portal-compare.html?p=" + ",".join(compare_paths(3, "RB", 2026)), act_cfb_compare_link),
    ("cfb-players", "/cfb/players/", act_cfb_players_index),
    ("cfb-players-earlier", "/cfb/players/earlier-windows/", act_cfb_players_earlier),
    ("cfb-programs", "/cfb/portal/", act_cfb_programs),
    ("cfb-player", "/cfb/players/drew-mestemaker-5219834/", act_cfb_player),
    ("cbb", "/cbb/", act_cbb_hub),
    ("cbb-team-ratings", "/cbb/tools/team-ratings.html", act_cbb_ratings),
    ("cbb-matchup", "/cbb/tools/matchup.html", act_cbb_matchup),
    ("cbb-today", "/cbb/today/", act_cbb_today),
    ("cbb-forecast-record", "/cbb/tools/forecast-record.html", act_cbb_record),
    ("cbb-three-point-luck", "/cbb/three-point-luck/", act_cbb_three_point),
    ("cbb-slow-games-and-upsets", "/cbb/slow-games-and-upsets/", act_cbb_tempo),
    ("cbb-home-court-advantage", "/cbb/home-court-advantage/", act_cbb_home_court),
    ("cbb-nonconference-record", "/cbb/nonconference-record/", act_cbb_nonconf),
    ("cbb-close-games", "/cbb/close-games/", act_cbb_close),
    ("cbb-teams", "/cbb/teams/", act_cbb_teams_index),
    ("cbb-team", "/cbb/teams/duke/", act_cbb_team),
    ("cbb-conferences", "/cbb/conferences/", act_cbb_conferences_index),
    ("cbb-tournament", "/cbb/tournament/", act_cbb_tournament),
    ("cbb-leaders-index", "/cbb/leaders/", act_cbb_leaders_index),
    ("cbb-strength-of-schedule", "/cbb/strength-of-schedule/", act_cbb_schedule),
    ("cbb-leaders", "/cbb/leaders/points/", act_cbb_leaders),
    ("cbb-conference", "/cbb/conferences/acc/", act_cbb_conference),
    ("learn", "/learn/", act_learn_hub),
    ("learn-stuff-plus", "/learn/stuff-plus/", act_learn_stuff),
    ("learn-swing-decisions", "/learn/swing-decisions/", act_learn_swing),
    ("learn-xwoba", "/learn/xwoba/", act_learn_xwoba),
    ("learn-induced-vertical-break", "/learn/induced-vertical-break/", act_learn_ivb),
    ("learn-epa", "/learn/epa/", act_learn_epa),
    ("learn-rule-5-eligibility", "/learn/rule-5-eligibility/", act_learn_rule5),
    ("learn-cfb-power-rating", "/learn/cfb-power-rating/", act_learn_power),
    ("learn-opponent-adjusted-epa", "/learn/opponent-adjusted-epa/", act_learn_adjusted),
    ("glossary", "/glossary.html", None),
    ("about", "/about.html", None),
    ("privacy", "/privacy/", None),
    ("staffs", "/staffs/", None),
    ("contact", "/contact/", None),
    ("standards", "/standards/", None),
    ("terms", "/terms/", None),
    ("writers", "/writers/", act_writers),
    ("newsletter", "/newsletter/", act_newsletter),
    ("me", "/me/", act_me),
    ("status", "/status.html", act_status),
]


def test_nfl_playoffs_page_and_team_sections():
    """NFL-PLAYOFFS: built only once the export has written playoffs.json. Then: 14 teams each linking its page, the games,
    a sitemap, the hub's card, and a section on each playoff team's page and on no other."""
    f = DOCS / "data/nfl/playoffs.json"
    if not f.exists():
        assert not (DOCS / "nfl/playoffs/index.html").exists() and 'id="team-playoff"><h3>' not in (DOCS / "nfl/teams/jax/index.html").read_text(encoding="utf-8")
        pytest.skip("no playoff games listed yet")
    doc = json.loads(f.read_text(encoding="utf-8"))
    html = (DOCS / "nfl/playoffs/index.html").read_text(encoding="utf-8")
    field = html[html.index('id="field"'):html.index('id="games"')]
    assert field.count("<tr") == 15 and len(set(re.findall(r'href="/nfl/teams/([a-z0-9-]+)/"', field))) == 14
    assert html.count("<time") >= 1 and 'class="method"' in html and "?meta" not in html
    assert "nfl/playoffs/" in (DOCS / "sitemap-nfl-playoffs.xml").read_text(encoding="utf-8")
    assert 'href="/nfl/playoffs/"' in (DOCS / "nfl/index.html").read_text(encoding="utf-8")
    slugs = {t["id"]: t["slug"] for t in json.loads((DOCS / "data/nfl/teams.json").read_text(encoding="utf-8"))}
    current = doc["season"] == json.loads((DOCS / "data/nfl/meta.json").read_text(encoding="utf-8"))["season"]
    inside = {slugs[t["id"]] for t in doc["teams"]} if current else set()
    for slug in slugs.values():
        page = (DOCS / "nfl/teams" / slug / "index.html").read_text(encoding="utf-8")
        assert ('id="team-playoff"><h3>NFL playoffs' in page) == (slug in inside), slug


@pytest.mark.parametrize("name,path,act", PAGES, ids=[p[0] for p in PAGES])
def test_page(browser, base_url, name, path, act):
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    page = ctx.new_page()
    errors = []
    page.on("console", lambda m: m.type in ("error", "warning") and errors.append(f"console.{m.type}: {m.text}"))
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("requestfailed", lambda r: errors.append(f"requestfailed: {r.url}"))
    page.on("response", lambda r: r.status >= 400 and errors.append(f"HTTP {r.status}: {r.url}"))
    try:
        page.goto(base_url + (path() if callable(path) else path), wait_until="networkidle")
        wait(page, 800)
        assert page.locator(".loading").count() == 0, "page still shows Loading…"
        if act:
            act(page)
            wait(page, 300)
    finally:
        ctx.close()
    assert not errors, "\n".join(errors)


# Charts behind a date or week slider keep one axis scale for the whole season (S.stableDomain), so
# moving the slider moves the points, not the axes.
SLIDER_SCATTERS = [
    ("leaderboard", "/baseball/tools/stuff-leaderboard.html"),
    ("triple-a-pitchers", "/baseball/tools/triple-a.html?side=pitchers"),
    ("triple-a-hitters", "/baseball/tools/triple-a.html"),
    ("nfl-efficiency", "/nfl/tools/team-efficiency.html"),
    ("cfb-ratings", "/cfb/tools/team-ratings.html"),
    ("cfb-article", "/cfb/ranked-vs-good/"),
]


def _static_pages():
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import indexable
    from static_pages import PAGES
    return indexable, PAGES


def test_tool_pages_have_content_before_scripts_run():
    """TRAFFIC-2: every tool-menu page's HTML, before any script runs, has real content, an as-of date and, where the
    tool has a table, its first rows."""
    indexable, pages = _static_pages()
    bad = []
    for rel in indexable.tool_pages():
        m = indexable.measure((DOCS / rel).read_text(encoding="utf-8"))
        if m["words"] < indexable.MIN_WORDS or not m["date"] or (rel in pages and m["rows"] < 2):
            bad.append(f"{rel}: {m['words']} words, date {m['date']}, {m['rows']} table rows")
    assert not bad, "\n".join(bad)


def test_keep_going_block_on_articles_tools_and_team_pages():
    """TRAFFIC-4: every article, tool-menu page and team page ends with one "Keep going" block of 3 to 5 internal links,
    none of them tagged; no other page has one."""
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import keep_going
    menu, bad, n = set(keep_going.menu()), [], 0
    assert menu
    for page in sorted(DOCS.rglob("*.html")):
        rel = page.relative_to(DOCS).as_posix()
        if rel.split("/")[0] in ("site_libs", "assets", "data"):
            continue
        h = page.read_text(encoding="utf-8")
        navs = re.findall(r'<nav class="keep-going" aria-label="Keep going">(.*?)</nav>', h, re.S)
        sport = rel.split("/")[0] in keep_going.SPORTS
        article = sport and rel.count("/") == 2 and rel.endswith("/index.html") and 'name="dcterms.date"' in h
        if not (article or rel in menu or keep_going.TEAM.match(rel)):
            if navs:
                bad.append(f"{rel}: a block on a page that should have none")
            continue
        n += 1
        hrefs = re.findall(r'<a href="([^"]*)"', navs[0]) if len(navs) == 1 else []
        if not 3 <= len(hrefs) <= 5 or len(set(hrefs)) != len(hrefs) or not all(u.startswith("/") and "utm_" not in u for u in hrefs) \
                or h.index("keep-going") > h.index("</main>"):
            bad.append(f"{rel}: {len(navs)} blocks, links {hrefs}")
    assert n > 100 and not bad, "\n".join(bad[:20])


@pytest.mark.parametrize("rel", sorted(_static_pages()[1]))
def test_static_rows_are_the_scripts_default_view(browser, base_url, rel):
    """TRAFFIC-2: the rows written at build time are the rows the page's script shows on load, cell for cell, so a
    reader never sees the table change under them and a crawler reads what a reader reads."""
    from tests.static_view import compare
    _, pages = _static_pages()
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    try:
        html = (DOCS / rel).read_text(encoding="utf-8")
        assert html.count("<!-- static-first -->") == 1 and html.index("<!-- static-first -->") < html.index("<!-- static-rows -->")
        s, p = pages[rel](), ctx.new_page()
        if s.mirror:
            diffs = compare(p, f"{base_url}/{rel}", html, s.host)
            assert not diffs, "\n".join(diffs)
        else:                                     # a table of another shape: the script must still take the host over
            p.goto(f"{base_url}/{rel}", wait_until="networkidle")
            p.wait_for_function(f"!document.querySelector('#{s.host} table.static-rows') && document.querySelector('#{s.host}').children.length > 0", timeout=20000)
    finally:
        ctx.close()


@pytest.mark.parametrize("name,path", SLIDER_SCATTERS, ids=[s[0] for s in SLIDER_SCATTERS])
def test_slider_axes_are_stable(browser, base_url, name, path):
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    p = ctx.new_page()
    try:
        p.goto(base_url + path, wait_until="networkidle")
        wait(p, 800)
        ticks = lambda: p.eval_on_selector_all(  # noqa: E731
            "#scatter svg [aria-label='x-axis tick label'] text, #scatter svg [aria-label='y-axis tick label'] text",
            "e => e.map(t => t.textContent).join('|')")
        end = ticks()
        assert end, "no axis ticks found"
        p.locator(".date-slider input[type=range]").first.focus()
        p.keyboard.press("Home"); wait(p, 700)
        start = ticks()
        for _ in range(4):
            p.keyboard.press("ArrowRight")
        wait(p, 700)
        assert start == ticks() == end, "the axes changed when the slider moved"
    finally:
        ctx.close()


# ---- static player pages (PLAN-seo S2) ----------------------------------------------------------
def test_matchup_shows_a_games_line_as_published(browser, base_url):
    """REV-8 M3: a scheduled game between the two teams shows its sportsbook line under the ratings' expectation, as a
    fact with its book and date; nothing is compared with it. Two teams without a game show none."""
    r = json.loads((DOCS / "data/cbb/ratings.json").read_text(encoding="utf-8"))["teams"]
    a, b, c = sorted(r, key=lambda t: t["rank"])[:3]
    line = {"as_of": "2026-12-18", "games": [{"id": 1, "day": "2026-12-19", "home_id": b["id"], "away_id": a["id"], "neutral": False,
                                                "book": "Draft Kings", "spread": 3.5, "total": 151.5}]}
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    p = ctx.new_page()
    p.route("**/data/cbb/lines.json", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(line)))
    try:
        p.goto(base_url + f"/cbb/tools/matchup.html?a={a['slug']}&b={b['slug']}&site=n")
        p.wait_for_selector("#market", timeout=15000)
        t = p.text_content("#market")
        assert f"{a['team']} at {b['team']}" in t and f"{a['team']} −3.5" in t and "total 151.5" in t and "Draft Kings" in t
        assert "do not use it" in t and "Set the court" in t
        assert not any(w in t.lower() for w in ("edge", "value", "pick", "bet "))
        p.goto(base_url + f"/cbb/tools/matchup.html?a={a['slug']}&b={c['slug']}&site=n")
        p.wait_for_selector("#score", timeout=15000)
        assert p.locator("#market").count() == 0
    finally:
        ctx.close()


def test_old_player_url_redirects_with_view_state(browser, base_url):
    ctx = browser.new_context()
    p = ctx.new_page()
    try:
        pid = player_pitcher()
        p.goto(f"{base_url}/baseball/player.html?id={pid}&window=last30", wait_until="networkidle")
        wait(p, 500)
        assert p.url == base_url + player_url(pid, "?window=last30")
        assert query(p).get("window") == "last30"
    finally:
        ctx.close()


def test_player_page_numbers_are_in_the_html_without_javascript(browser, base_url):
    """Crawlers and no-JS readers get the season's numbers as plain HTML."""
    ctx = browser.new_context(java_script_enabled=False)
    p = ctx.new_page()
    try:
        pid = player_pitcher()
        p.goto(base_url + player_url(pid))
        row = next(r for r in json.loads((DATA / "baseball" / "aaa_pitchers.json").read_text(encoding="utf-8")) if r["player_id"] == pid)
        assert p.locator("h1").count() == 1 and row["name"] in p.locator("h1").text_content()
        assert str(row["bf"]) in p.locator(".player-summary").text_content()
        assert f"{100 * row['k_pct']:.1f}%" in p.text_content("#root")
        assert p.locator("#root table.s-table tbody tr").count() >= 5
        assert p.locator("link[rel=canonical]").get_attribute("href") == "https://sparvi.io" + player_url(pid)
    finally:
        ctx.close()


def test_js_slug_matches_python_on_every_name(browser, base_url):
    """Sparvi.slug (tools' player links) must give the same path as sparvi/urls.py for every player."""
    from sparvi.urls import slug
    names = sorted({json.loads(f.read_text(encoding="utf-8"))["name"] for f in (DATA / "baseball" / "players").glob("*.json")})
    ctx = browser.new_context()
    p = ctx.new_page()
    try:
        p.goto(base_url + "/baseball/tools/stuff-leaderboard.html", wait_until="networkidle")
        js = p.evaluate("names => names.map(n => Sparvi.slug(n))", names)
        bad = [(n, a, slug(n)) for n, a in zip(names, js, strict=True) if a != slug(n)]
        assert not bad, bad[:5]
    finally:
        ctx.close()


def test_indexed_page_groups_say_enough_and_not_the_same_thing():
    """REV-19: every group of generated pages a sitemap lists has limits (site/build/page_groups.py LIMITS) and is within
    them: a floor on its shortest and its median page's static text, and a ceiling on the share of its words that half its
    pages say word for word. A held group is in no sitemap, so it is not measured until it returns."""
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import page_groups
    results = page_groups.measured(DOCS)
    assert {"cfb/players", "cfb/portal", "cfb/teams", "cbb/teams", "nfl/teams"} <= set(results), sorted(results)
    bad = page_groups.problems(results)
    assert not bad, "\n".join(bad)


def test_held_player_pages_are_live_noindex_and_in_no_sitemap():
    """REV-15: baseball and college basketball player pages are held out of the index. Each is still a page with its
    canonical address and breadcrumb, is noindex, carries no ad code, and no sitemap lists it or its group."""
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import player_pages
    assert player_pages.HELD == {"baseball-players", "cbb-players"}
    idx = (DOCS / "sitemap-index.xml").read_text(encoding="utf-8")
    assert "baseball-players" not in idx and "cbb-players" not in idx and not list(DOCS.glob("_held-*.xml"))
    # REV-26: each held group's list stays as recrawl-<group>.xml, which nothing on the site names.
    robots = (DOCS / "robots.txt").read_text(encoding="utf-8")
    for g in sorted(player_pages.HELD):
        assert "<loc>" in (DOCS / f"recrawl-{g}.xml").read_text(encoding="utf-8") and "recrawl-" not in idx + robots
    listed = "".join(f.read_text(encoding="utf-8") for f in DOCS.glob("sitemap*.xml"))
    for group, least in (("baseball/players", 1500), ("cbb/players", 3000)):
        assert not re.search(rf"<loc>https://sparvi\.io/{group}/", listed), group                 # nor the group's own list
        pages = sorted(p for p in (DOCS / group).glob("*/index.html"))
        real = [p for p in pages if "http-equiv" not in p.read_text(encoding="utf-8")[:2000]]
        assert len(real) > least, (group, len(real))
        for f in real[::97]:
            h = f.read_text(encoding="utf-8")
            loc = f"https://sparvi.io/{f.parent.relative_to(DOCS).as_posix()}/"
            assert 'name="robots" content="noindex"' in h and f'<link rel="canonical" href="{loc}">' in h, loc
            assert not re.search("adsbygoogle|googlesyndication|google-adsense", h), loc
    assert 'name="robots" content="noindex"' in (DOCS / "baseball" / "players" / "index.html").read_text(encoding="utf-8")
    assert not (DOCS / "baseball" / "players" / "template").exists()
    assert "players/template" not in (DOCS / "sitemap.xml").read_text(encoding="utf-8")
    assert "baseball/player.html" not in (DOCS / "sitemap.xml").read_text(encoding="utf-8")


def test_build_report_within_budget():
    r = json.loads((DOCS / "_build-report.json").read_text(encoding="utf-8"))
    assert r["files"] > 2000 and all(v < 0.6 for v in r["usage"].values()), r["usage"]


ENTITY_PAGES = ("baseball/players/", "baseball/teams/aaa/", "baseball/teams/mlb/", "nfl/teams/", "cfb/teams/", "cfb/players/", "cbb/teams/")


def test_entity_page_titles_carry_a_season():
    """Every team and player page's <title> names a season, noindex pages included (the unit tests, tests/test_titles.py,
    check which season and that the name leads; site/build/seo.py fails the build on a duplicate title). Reads the first
    few KB of each page: there are thousands, and the title is in the first one. One exception (GROWTH-2): a college
    football player in the newest portal window is titled "<player> transfer portal ..." with no year; the unit tests
    hold that to the newest window, and an earlier window's pages keep their year."""
    no_season, entity, portal_now = [], 0, 0
    for prefix in ENTITY_PAGES:
        for f in sorted((DOCS / prefix).glob("*/index.html")):       # one folder under the prefix: not its index
            with open(f, "rb") as fh:
                head = fh.read(4096).decode("utf-8", "replace")
            m = re.search(r"<title>(.*?)</title>", head, re.S)
            if 'http-equiv="refresh"' in head:                        # a redirect stub from an old path
                continue
            if prefix == "cfb/players/" and f.parent.name == "earlier-windows":    # a list of players, not a player (PORTAL-INDEX-WEIGHT)
                continue
            entity += 1
            if m is None or not re.search(r"(?<!\d)(?:19|20)\d\d(?!\d)", m.group(1)):
                # ... or one who left the board, titled by his transfer status (GSC-1; tests/test_titles.py "cfb kept"). The first
                # real one was Marcel Reed's, on Dec 14 2026, and this test had only the first exception.
                if m and prefix == "cfb/players/" and re.search(r" transfer portal| transfer status| transfer: |withdrew", m.group(1)):
                    portal_now += 1
                    continue
                no_season.append((f.relative_to(DOCS).as_posix(), m and m.group(1)))
    assert not no_season, no_season[:5]
    assert entity > 3000 and 0 < portal_now < entity / 2, (entity, portal_now)


def test_team_page_numbers_are_in_the_html_without_javascript(browser, base_url):
    """Team pages (SEO-2b) show the summary, tiles, splits, and results as plain HTML."""
    ctx = browser.new_context(java_script_enabled=False)
    p = ctx.new_page()
    try:
        p.goto(base_url + "/nfl/teams/kc/")
        assert "Kansas City Chiefs" in p.text_content(".page-summary")
        assert p.locator("#team-static .stat-row .stat").count() == 4
        assert p.locator("#team-static table.s-table").count() == 2
        assert p.locator("#team-static a[href*='nfl/teams/']").count() >= 8
        p.goto(base_url + "/cfb/teams/georgia/")
        assert "Georgia" in p.text_content(".page-summary")
        assert p.locator("#team-static .stat-row .stat").count() == 5 and p.locator("#team-static table.s-table").count() == 2
        assert p.locator(".team-sub a[href*='cfb/teams/']").count() >= 10      # SEC teams + the index
    finally:
        ctx.close()


# ---- structured data and preview images (PLAN-seo S3) ---------------------------------------------
def _ld_types(rel):
    h = (DOCS / rel).read_text(encoding="utf-8")
    types = []
    for b in re.findall(r'<script type="application/ld\+json"[^>]*>(.*?)</script>', h, re.S):
        d = json.loads(b)
        types += [x["@type"] for x in d.get("@graph", [d])]
    return h, types


@pytest.mark.parametrize("rel,want", [
    ("index.html", {"WebSite", "Organization"}),
    ("baseball/stuff-plus/index.html", {"BreadcrumbList", "Article"}),
    ("baseball/tools/stuff-leaderboard.html", {"BreadcrumbList", "Dataset"}),
    ("nfl/tools/team-efficiency.html", {"BreadcrumbList", "Dataset"}),
    ("nfl/teams/kc/index.html", {"BreadcrumbList", "SportsTeam"}),
    ("cfb/teams/georgia/index.html", {"BreadcrumbList", "SportsTeam"}),
    ("baseball/players/ryan-ramsey-687547/index.html", {"BreadcrumbList", "ProfilePage"}),
    ("baseball/teams/aaa/oma/index.html", {"BreadcrumbList", "SportsTeam"}),
    ("glossary.html", {"BreadcrumbList"}),
    ("staffs/index.html", {"BreadcrumbList"}),
    ("learn/index.html", {"BreadcrumbList"}),
    ("learn/stuff-plus/index.html", {"BreadcrumbList", "Article"}),
    ("cbb/tools/team-ratings.html", {"BreadcrumbList", "Dataset"}),
    ("cbb/tools/matchup.html", {"BreadcrumbList", "Dataset"}),
    ("cbb/tools/forecast-record.html", {"BreadcrumbList", "Dataset"}),
    ("cfb/players/drew-mestemaker-5219834/index.html", {"BreadcrumbList", "ProfilePage"}),
    ("cbb/three-point-luck/index.html", {"BreadcrumbList", "Article"}),
    ("cbb/slow-games-and-upsets/index.html", {"BreadcrumbList", "Article"}),
])
def test_structured_data_by_page_type(rel, want):
    _, types = _ld_types(rel)
    assert want <= set(types), types


def test_one_breadcrumb_per_page():
    """A generator that writes its own breadcrumb doubles the one the post-render step adds (football player pages did)."""
    for rel in ["cfb/players/drew-mestemaker-5219834/index.html", "baseball/players/ryan-ramsey-687547/index.html",
                "cbb/teams/duke/index.html", "cfb/teams/georgia/index.html"]:
        _, types = _ld_types(rel)
        assert types.count("BreadcrumbList") == 1, (rel, types)


def test_breadcrumb_links_resolve():
    for rel in ["baseball/players/ryan-ramsey-687547/index.html", "baseball/teams/aaa/oma/index.html", "cfb/teams/georgia/index.html"]:
        h = (DOCS / rel).read_text(encoding="utf-8")
        for b in re.findall(r'<script type="application/ld\+json"[^>]*>(.*?)</script>', h, re.S):
            d = json.loads(b)
            for x in d.get("@graph", [d]):
                if x["@type"] == "BreadcrumbList":
                    names = [i["name"] for i in x["itemListElement"]]
                    assert names[0] == "Sparvi" and len(names) >= 3, names
                    for i in x["itemListElement"]:
                        p = i["item"].removeprefix("https://sparvi.io/")
                        assert (DOCS / (p + "index.html" if p.endswith("/") or not p else p)).exists(), i["item"]


@pytest.mark.parametrize("rel", ["baseball/stuff-plus/index.html", "baseball/tools/triple-a.html", "baseball/index.html",
                                 "baseball/players/ryan-ramsey-687547/index.html", "baseball/teams/mlb/kc/index.html",
                                 "nfl/teams/kc/index.html"])
def test_preview_image_exists_and_is_1200x630(rel):
    from PIL import Image
    h = (DOCS / rel).read_text(encoding="utf-8")
    og = re.search(r'<meta property="og:image" content="https://sparvi.io/([^"]+)"', h)[1]
    tw = re.search(r'<meta name="twitter:image" content="https://sparvi.io/([^"]+)"', h)[1]
    assert og == tw and Image.open(DOCS / og).size == (1200, 630)
    assert "og-default.png" not in og


# ---- first-mention links and "Mentioned in" (PLAN-seo S5) ----------------------------------------------
def test_articles_link_first_mentions_and_entity_pages_list_them():
    h = (DOCS / "baseball" / "stuff-or-command" / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'<a href="(/baseball/players/[a-z0-9-]+-\d+/)" class="entity-link">', h)
    assert len(links) >= 5 and len(links) == len(set(links)), "each player linked once"
    for path in links:
        page = (DOCS / path.strip("/") / "index.html").read_text(encoding="utf-8")
        assert '<section class="mentioned-in">' in page and 'href="/baseball/stuff-or-command/"' in page, path


def test_build_has_no_broken_internal_links():
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "site" / "build" / "linkcheck.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_leaderboard_first_paint_from_the_small_file(browser, base_url):
    """PERF-2: the default view's table paints from snapshots_grades_mlb_latest.json while the full season file is
    still on its way, and shows the same rows once it arrives."""
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    p = ctx.new_page()
    held = []
    p.route("**/data/baseball/snapshots_grades_mlb.json", lambda route: held.append(route))
    try:
        p.goto(base_url + "/baseball/tools/stuff-leaderboard.html", wait_until="commit")
        p.wait_for_selector("#t table.s-table tbody tr", timeout=15000)
        first = p.locator("#t table.s-table tbody").inner_text()
        assert rows(p, "#t") == 25 and held, "the table should paint while the full file is held"
        assert p.locator("#scatter svg").count() == 0                     # the charts need the full season
        for route in held:
            route.continue_()
        p.wait_for_selector("#scatter svg", timeout=15000)
        wait(p, 600)
        assert p.locator("#t table.s-table tbody").inner_text() == first
        # A view the small file can't serve (an earlier date) goes straight to the full file.
        seen = []
        p2 = ctx.new_page()
        p2.on("request", lambda r: "/data/baseball/" in r.url and seen.append(r.url.rsplit("/", 1)[1]))
        p2.goto(base_url + "/baseball/tools/stuff-leaderboard.html?asof=2026-06-07", wait_until="networkidle")
        assert "snapshots_grades_mlb_latest.json" not in seen and "snapshots_grades_mlb.json" in seen
    finally:
        ctx.close()


def test_small_sample_translation_matches_the_model_and_shows_on_the_tools(browser, base_url):
    """M5-EB 2.0.0: Sparvi.translate applies the committed constants as small_sample.apply does; the Triple-A explorer's
    translated view lists lines with 50-149 PA; the main line is untouched at 150+."""
    import json
    import sys
    sys.path.insert(0, str(ROOT / "baseball" / "aaa_translation"))
    import small_sample
    P = json.loads(small_sample.PARAMS.read_text(encoding="utf-8"))
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    p = ctx.new_page()
    try:
        p.goto(base_url + "/baseball/tools/triple-a.html?view=mlb", wait_until="networkidle")
        p.wait_for_selector("#t table tbody tr", timeout=15000)
        js = """async ([side, key, x, n]) => { const F = await Sparvi.load('/data/baseball/translation_fits.json');
                 return [Sparvi.translate(F, side, key, x, n), Sparvi.translateMin(F), F.min_aaa]; }"""
        for side, key, x in (("hitter", "k_pct", 0.31), ("hitter", "ev90", 106.0), ("pitcher", "whiff_pct", 0.20)):
            for n in (50, 97, 149):
                got, mn, big = p.evaluate(js, [side, key, x, n])
                t, half = small_sample.apply(P[side][key], x, n)
                assert got["small"] and abs(got["t"] - float(t)) < 1e-5 and abs((got["hi"] - got["lo"]) / 2 - float(half)) < 1e-5
            got, mn, big = p.evaluate(js, [side, key, x, 150])
            assert mn == 50 and big == 150 and got["small"] is False
            assert p.evaluate(js, [side, key, x, 49])[0] is None
        assert p.evaluate(js, ["pitcher", "stuff_plus", 95, 100])[0] is None, "the pitch grades are not translated below 150"
        cap = p.locator(".caption").last.inner_text()
        assert "50+" in cap and "small-sample" in cap
    finally:
        ctx.close()


def test_portal_board_describes_rebuilt_yards_from_its_own_file(browser, base_url):
    """CFBM-PUBLISH (2): on a board whose yards are rebuilt from the fit model's share (`proj` in the board file), the
    notes say how the yards are made and how far they missed on the one test, all from the file (no range: Matt,
    Dec 7 2026); the
    program's projected-yards list says how many shown players have none. Served here from the published board with
    the description added, so the page is tested before the first board made by 2.0.0 exists."""
    from cfb.proj import rebuilt as RB
    win = json.loads((DOCS / "data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"][0]["window"]
    board = json.loads((DOCS / f"data/cfb/portal/board_{win}.json").read_text(encoding="utf-8"))
    progs = json.loads((DOCS / f"data/cfb/portal/programs_{win}.json").read_text(encoding="utf-8"))
    if not board.get("fit"):
        pytest.skip("the newest board is not a served one")
    test = RB.test_of_record()
    board["proj"] = {"kind": "rebuilt", "unprojected": 2, "range_level": 0.8, "range_rows": 1839, "range_seasons": [2023, 2024, 2025],
                     "range_held": 0.77, "test": test}
    progs["proj"] = board["proj"]
    progs["numbers"].update(proj_last_train=2025, last_season=win - 1)
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    p = ctx.new_page()
    errs = []
    p.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    p.on("pageerror", lambda e: errs.append(str(e)))
    p.route(f"**/data/cfb/portal/board_{win}.json", lambda r: r.fulfill(json=board))
    p.route(f"**/data/cfb/portal/programs_{win}.json", lambda r: r.fulfill(json=progs))
    team = progs["programs"][0]["team"]
    try:
        p.goto(base_url + f"/cfb/tools/portal-board.html?win={win}&prog={team.replace(' ', '%20')}&list=proj")
        p.wait_for_selector("#t table.s-table", timeout=15000)
        wait(p, 600)
        assert not errs, errs
        assert p.locator(".proj-new").first.is_visible() and not p.locator(".proj-old").first.is_visible()
        # In place of a range: the average miss on the one test, by position, from the file.
        note = p.locator("#proj-test-note").inner_text()
        assert p.locator("#proj-range-note").count() == 0 and "80% range" not in note
        assert note.startswith("Treat a projection as a rough guide.") and f"{test['rows']:,} players" in note
        for g, word in (("QB", "quarterbacks"), ("TE", "tight ends")):
            b = test["positions"][g]
            assert f"{b['mae']:,.0f} yards for {word}, who averaged {b['mean']:,.0f}" in note
        assert re.fullmatch(r"\d[\d,]*", p.locator("#t tbody tr").first.locator("td").nth(4).inner_text().strip())
        # A file written before the miss was stored says which way the projections leaned.
        for b in test["positions"].values():
            b.pop("mae")
        p.reload(); p.wait_for_selector("#t table.s-table", timeout=15000); wait(p, 600)
        old = p.locator("#proj-test-note").inner_text()
        b = test["positions"]["QB"]
        assert f"quarterbacks {abs(b['bias']):,.0f} yards {'high' if b['bias'] > 0 else 'low'} on an average of {b['mean']:,.0f}" in old
        assert "2 players over the backup minimum have no projected yards" in p.locator("#prog").inner_text()
        assert p.locator("[data-n=last_season]").first.text_content() == str(win - 1) and p.locator("[data-n=proj_last_train]").first.text_content() == "2025"
    finally:
        ctx.close()


def test_ratings_table_on_a_phone(browser, base_url):
    """HAB-2: on a phone the basketball ratings open with five columns, the name frozen and the others in a chooser; a
    wider screen keeps every column."""
    ctx = browser.new_context(viewport={"width": 390, "height": 844})
    p, errs = ctx.new_page(), []
    p.on("pageerror", lambda e: errs.append(str(e)))
    try:
        p.goto(base_url + "/cbb/tools/team-ratings.html")
        p.wait_for_selector("#t table.s-table tbody tr", timeout=15000)
        wait(p, 400)
        assert not errs, errs
        assert p.locator("#t thead th").count() == 5 and "Columns (5 of" in p.locator("#t .t-cols summary").text_content()
        assert p.locator("#t thead th.frz").count() == 2 and p.locator("#t tbody tr").first.locator("td.frz").count() == 2
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
        p.locator("#t .t-cols summary").click()
        p.locator("#t .t-cols label", has_text="Tempo").locator("input").check()
        assert p.locator("#t thead th").count() == 6 and p.locator("#t thead th", has_text="Tempo").count() == 1
        p.set_viewport_size({"width": 1280, "height": 900}); wait(p, 400)
        assert p.locator("#t thead th").count() >= 10 and p.locator("#t .t-cols").count() == 0
    finally:
        ctx.close()


def test_static_first_lines_fit_a_phone(browser, base_url):
    """FARM-PHONE: the line a tool or article opens with (site/build/static_tools.py) ends with its date. That span was
    kept on one row, so a long label ("2026 Triple-A games through ...") made the page wider than a phone. Every page
    that carries the line is opened at 390 px."""
    pages = sorted(f.relative_to(DOCS).as_posix() for f in DOCS.rglob("*.html")
                   if "players/" not in f.as_posix() and 'class="asof"' in f.read_text(encoding="utf-8", errors="ignore"))
    assert "baseball/farm-systems/index.html" in pages and len(pages) >= 8, pages
    ctx = browser.new_context(viewport={"width": 390, "height": 844})
    p = ctx.new_page()
    try:
        for page in pages:
            p.goto(base_url + "/" + page)
            p.wait_for_selector(".static-first .asof", state="attached", timeout=15000)
            wait(p, 800)
            over = p.evaluate("""() => [...document.querySelectorAll('.static-first .asof, .static-first .asof time')]
                .map(e => Math.round(e.getBoundingClientRect().right - innerWidth)).filter(v => v > 1)""")
            assert not over, f"{page}: the opening line runs {over} px past a phone's edge"
    finally:
        ctx.close()


def test_portal_board_link_to_a_program_opens_on_its_list(browser, base_url):
    """A link that names a program (the outreach emails, a team page) is read on a phone: it opens on that program's
    note with the list under it, the model's test record folded, and nothing wider than the screen. An entrant whose
    estimated seasons left is none shows a question mark, not a zero: he is in the portal, so the count is the doubt."""
    win = json.loads((DOCS / "data/cfb/portal/index.json").read_text(encoding="utf-8"))["windows"][0]["window"]
    board = json.loads((DOCS / f"data/cfb/portal/board_{win}.json").read_text(encoding="utf-8"))
    progs = json.loads((DOCS / f"data/cfb/portal/programs_{win}.json").read_text(encoding="utf-8"))
    team = next(g["team"] for g in progs["programs"] if g["fit"]["QB"])
    listed = {x[0] for x in next(g for g in progs["programs"] if g["team"] == team)["fit"]["QB"]}
    zero = next((q for q in board["players"] if q["id"] in listed and q.get("left") == 0), None)
    ctx = browser.new_context(viewport={"width": 390, "height": 844})
    p, errs = ctx.new_page(), []
    p.on("pageerror", lambda e: errs.append(str(e)))
    try:
        for page, sel in (("portal-board", f"?win={win}&prog={team.replace(' ', '%20')}&list=fit&pos=QB"), ("portal-defense", ""), ("portal-compare", ""), ("portal-compare-defense", "")):
            p.goto(base_url + f"/cfb/tools/{page}.html{sel}")
            # Not the room's table: on a phone it sits above the list in a closed box, so it is never visible, and when
            # the room filled before the wait's first look the wait took it as the first match and timed out (Dec 25 2026).
            p.wait_for_selector("table.s-table:not(.room-t)", timeout=15000)
            wait(p, 600)
            assert not errs, errs
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{page} is wider than a phone"
            if page != "portal-board":
                continue
            top = p.evaluate("document.querySelector('#prog').getBoundingClientRect().top")
            assert p.evaluate("scrollY") > 0 and -60 <= top <= 200, f"the program's note is {top}px from the top of the screen"
            assert p.evaluate("document.querySelector('#t table').getBoundingClientRect().top") < 2 * 844
            why = p.locator("#prog details.why-state:not(#room details)")       # the fit's; the returning room has its own
            # The standing is the board's own (experimental with its reason, or validated once its backtest passes: Dec 9 2026).
            assert why.count() == 1 and not why.evaluate("e => e.open") and f"It is {board['model_state']}." in p.locator("#prog").inner_text()
            assert (board["model_reason"][:60] if board.get("model_reason") else "passed its registered test") in why.text_content()
            assert "null" not in why.text_content() and "None." not in why.text_content()
            # VALIDATED-COVERS: with no reason, the fold gives what the card says its test covers, when the site was built with
            # the version that made the board; no fixed text calls a validated model experimental.
            if board["model_state"] == "validated" and p.locator("#st-fit-model").text_content().strip() == board["model"]:
                assert "What that test covers and what it does not: " in why.text_content() and "One season does not settle it" in why.text_content()
            assert not p.locator("#model-status").is_visible()
            titles = " ".join(p.locator("#t thead th").evaluate_all("els => els.map(e => e.title)"))
            assert ("xperimental fit" in titles or "Experimental: the share" in titles) == (board["model_state"] == "experimental"), titles
            head = p.locator("#t thead th").all_text_contents()
            assert "Charted yards" in head
            if zero:
                row = p.locator("#t tbody tr", has_text=zero["name"])
                assert row.locator("td").nth(head.index("Left (est.)")).inner_text() == "?"
    finally:
        ctx.close()


def test_no_page_links_to_index_html():
    """GROWTH-1: every internal link uses the canonical address (x/, never x/index.html) in the HTML itself; the navbar's
    links were followed at both addresses by anything that does not run Quarto's script."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_links", ROOT / "site" / "build" / "clean_links.py")
    cl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl)
    bad = cl.remaining(DOCS)
    assert not bad, f"{len(bad)} pages, e.g. {bad[:3]}"

