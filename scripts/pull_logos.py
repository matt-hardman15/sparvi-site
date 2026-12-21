"""Team logos for the ratings tables and team page headers (LOGOS-1), copied once and served from the site itself.

    uv run python scripts/pull_logos.py             # fetch every logo in sources.json that has no file yet
    uv run python scripts/pull_logos.py --sources   # first add teams new to site/data (needs the raw team tables)
    uv run python scripts/pull_logos.py --check     # every team in site/data has a file that matches the manifest

The pages never load an image from another host. `site/assets/logos/sources.json` names, for each team page slug, the
address its logo was copied from (the id is the one each data source gives for the team: the football table's `id`, the
basketball table's `sourceId`, nflverse's logo column). Each image is trimmed to its drawing, fitted into a 96-pixel
square and written as WebP at `site/assets/logos/<sport>/<slug>.webp`; the manifest records each file's sha256. A team
whose logo the source does not have gets a transparent square, so a page never asks for a file that is not there, and
is listed under `blank`.

The logos are the teams' marks, shown beside a team's name to identify it. A team that asks for its logo to come down:
delete its line from sources.json and its file, and run this again (it gets the transparent square).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LOGOS = ROOT / "site" / "assets" / "logos"
SOURCES = LOGOS / "sources.json"
DATA = ROOT / "site" / "data"
SIZE = 96                                     # twice the largest size a page shows one at
AGENT = "sparvi-logos/1.0"
PAUSE = 0.15                                  # seconds between requests
COLLEGE = "https://a.espncdn.com/i/teamlogos/ncaa/500/{id}.png"


def teams(sport: str) -> list[dict]:
    """The teams that have a page: site/data/<sport>/teams.json."""
    return json.loads((DATA / sport / "teams.json").read_text(encoding="utf-8"))


def load() -> dict:
    if not SOURCES.exists():
        return {"teams": {"cbb": {}, "cfb": {}, "nfl": {}}, "blank": [], "sha256": {}}
    return json.loads(SOURCES.read_text(encoding="utf-8"))


def save(doc: dict) -> None:
    doc["blank"] = sorted(doc["blank"])
    doc["sha256"] = dict(sorted(doc["sha256"].items()))
    doc["teams"] = {s: dict(sorted(t.items())) for s, t in sorted(doc["teams"].items())}
    SOURCES.parent.mkdir(parents=True, exist_ok=True)
    SOURCES.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def add_sources(doc: dict) -> int:
    """Add an address for every team in site/data that has none, from the raw team tables."""
    import pandas as pd

    from sparvi.config import RAW

    added = 0
    want = {s: [t for t in teams(s) if t["slug"] not in doc["teams"][s]] for s in ("cfb", "cbb", "nfl")}
    if want["nfl"]:
        url = pd.read_parquet(RAW / "nfl" / "teams.parquet").set_index("team_abbr")["team_logo_espn"].to_dict()
        for t in want["nfl"]:
            doc["teams"]["nfl"][t["slug"]] = url[t["id"]]
            added += 1
    if want["cfb"]:
        ids: dict[str, int] = {}
        for f in sorted((RAW / "cfb").glob("teams_*.parquet")):           # a later season's id wins
            ids.update(pd.read_parquet(f, columns=["school", "id"]).set_index("school")["id"].to_dict())
        for t in want["cfb"]:
            doc["teams"]["cfb"][t["slug"]] = COLLEGE.format(id=int(ids[t["id"]]))
            added += 1
    if want["cbb"]:
        from ingest.common.asof import read_asof
        from ingest.common.snapshots import store_from_env
        from sparvi.config import load as config

        store = store_from_env()
        if store is None:
            raise SystemExit("the basketball team table is in the private snapshots: R2 is not configured here")
        df, _ = read_asof(store, "cbb", f"cbb_teams_{config().cbb.season}", pd.Timestamp.now())
        ids = df.set_index("id")["sourceId"].to_dict()
        for t in want["cbb"]:
            doc["teams"]["cbb"][t["slug"]] = COLLEGE.format(id=int(ids[t["id"]]))
            added += 1
    return added


def fetch(url: str) -> bytes | None:
    """The image at `url`, or None when the source has none for the team."""
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "image/png"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise


def fitted(png: bytes | None) -> bytes:
    """The drawing trimmed of its empty border, in a SIZE square, as WebP. None gives a transparent square."""
    from PIL import Image

    out = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    if png is not None:
        im = Image.open(io.BytesIO(png)).convert("RGBA")
        box = im.getchannel("A").getbbox()
        if box:
            im = im.crop(box)
            scale = SIZE / max(im.size)
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
            out.paste(im, ((SIZE - im.width) // 2, (SIZE - im.height) // 2))
    buf = io.BytesIO()
    out.save(buf, "WEBP", quality=90, method=6)
    return buf.getvalue()


def path(sport: str, slug: str) -> Path:
    return LOGOS / sport / f"{slug}.webp"


def pull(doc: dict) -> int:
    """Write the file of every team that has none. One request per address, however many teams share it."""
    seen: dict[str, bytes | None] = {}
    wrote = 0
    for sport in sorted(doc["teams"]):
        for t in teams(sport):
            slug, key = t["slug"], f"{sport}/{t['slug']}"
            if path(sport, slug).exists():
                continue
            url = doc["teams"][sport].get(slug)
            if url and url not in seen:
                seen[url] = fetch(url)
                time.sleep(PAUSE)
            png = seen.get(url) if url else None
            if png is None and key not in doc["blank"]:
                doc["blank"].append(key)
            data = fitted(png)
            path(sport, slug).parent.mkdir(parents=True, exist_ok=True)
            path(sport, slug).write_bytes(data)
            doc["sha256"][key] = hashlib.sha256(data).hexdigest()
            wrote += 1
    return wrote


def problems(doc: dict) -> list[str]:
    """What is wrong with the committed files: a team without one, a file the manifest does not describe."""
    out = []
    want = {f"{s}/{t['slug']}" for s in doc["teams"] for t in teams(s)}
    for key in sorted(want):
        sport, slug = key.split("/", 1)
        f = path(sport, slug)
        if not f.exists():
            out.append(f"no logo file for {key}: run scripts/pull_logos.py --sources")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != doc["sha256"].get(key):
            out.append(f"{key}: the file is not the one the manifest records")
    have = {f"{f.parent.name}/{f.stem}" for f in LOGOS.glob("*/*.webp")}
    out += [f"{key}: a file with no manifest entry" for key in sorted(have - set(doc["sha256"]))]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", action="store_true", help="add teams new to site/data from the raw team tables first")
    ap.add_argument("--check", action="store_true", help="check the committed files and write nothing")
    args = ap.parse_args()
    doc = load()
    if args.check:
        bad = problems(doc)
        print("\n".join(bad) if bad else f"pull_logos: {len(doc['sha256'])} logo files match the manifest")
        return 1 if bad else 0
    if args.sources:
        print(f"pull_logos: {add_sources(doc)} addresses added")
    wrote = pull(doc)
    save(doc)
    print(f"pull_logos: {wrote} files written, {len(doc['blank'])} teams without a logo at the source")
    return 0


if __name__ == "__main__":
    sys.exit(main())
