"""PORTAL-SCALE probe: the 2027 window's files at January size, their gzipped size, and the portal pages' load time on
Fast 4G (served from docs/ with gzip, as tests/test_perf.py does). Counts and timings only.

    SPARVI_BROWSER_CHANNEL=chrome uv run python scripts/portal_scale_probe.py 3.54 5   (needs the portal pages built in docs/)
"""
import copy
import functools
import gzip
import http.server
import json
import os
import shutil
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "site/data/cfb/portal"
DST = ROOT / "docs/data/cfb/portal"
sys.path.insert(0, str(ROOT / "tests"))
from test_perf import FAST_4G, GzipHandler  # noqa: E402

WINDOW = ["board", "programs", "rooms", "defense", "specialists", "linemen"]


def gz(b: bytes) -> int:
    return len(gzip.compress(b, 6))


def inflate(players: list, factor: float, key: str = "id") -> list:
    """Copies of the real rows with new ids, to factor times the count (later copies sit beyond gzip's 32 KB window,
    so they compress about as real new rows would)."""
    out, n, k = list(players), int(round(len(players) * factor)), 0
    while len(out) < n:
        r = copy.deepcopy(players[k % len(players)])
        r[key] = f"{r[key]}9{k}"
        if "url" in r and isinstance(r["url"], str):
            r["url"] = r["url"].rstrip("/") + f"-{k}/"
        out.append(r)
        k += 1
    return out


def write(factor: float) -> dict:
    sizes = {}
    for name in WINDOW:
        d = json.loads((SRC / f"{name}_2027.json").read_text(encoding="utf-8"))
        if name in ("board", "defense", "specialists", "linemen") and "players" in d:
            d["players"] = inflate(d["players"], factor)
        b = json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode()
        (DST / f"{name}_2027.json").write_bytes(b)
        sizes[name] = gz(b)
    for name in ("index.json", "rooms_index.json"):
        shutil.copy(SRC / name, DST / name)
    return sizes


def timed(base: str, path: str, ready: str) -> float:
    from playwright.sync_api import sync_playwright
    times = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("SPARVI_BROWSER_CHANNEL") or None)
        for _ in range(3):
            ctx = b.new_context()
            page = ctx.new_page()
            page.add_init_script(f"""new MutationObserver((_, o) => {{ if (document.querySelector('{ready}')) {{
                window.__ready = performance.now(); o.disconnect(); }} }}).observe(document, {{childList: true, subtree: true}});""")
            cdp = ctx.new_cdp_session(page)
            cdp.send("Network.enable")
            cdp.send("Network.setCacheDisabled", {"cacheDisabled": True})
            cdp.send("Network.emulateNetworkConditions", FAST_4G)
            page.goto(base + path, wait_until="commit")
            page.wait_for_function("window.__ready !== undefined", timeout=30000)
            times.append(page.evaluate("window.__ready") / 1000)
            ctx.close()
        b.close()
    return sorted(times)[1]


def main() -> None:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(GzipHandler, directory=str(ROOT / "docs")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    for f in [1.0] + [float(x) for x in sys.argv[1:]]:
        s = write(f)
        tb = timed(base, "/cfb/tools/portal-board.html?win=2027", "#t table:not(.static-rows) tbody tr")
        td = timed(base, "/cfb/tools/portal-defense.html", "#t table:not(.static-rows) tbody tr")
        print(f"x{f}: " + ", ".join(f"{k} {v / 1e3:.0f} KB" for k, v in s.items())
              + f"; window {sum(s.values()) / 1e6:.2f} MB gz; board page {tb:.2f} s, defense page {td:.2f} s (median of 3, Fast 4G)")
    write(1.0)
    srv.shutdown()


if __name__ == "__main__":
    main()
