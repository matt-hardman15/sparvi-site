"""A sparvi.io link tagged for a post on X, so Umami can tell which post sent a visit.

    python scripts/utm.py /cbb/three-point-luck/ three-point-luck
    https://sparvi.io/cbb/three-point-luck/?utm_source=x&utm_medium=social&utm_campaign=three-point-luck

A third argument names another place the link is going (GROWTH-3, the team share kit): `bluesky` (HAB-8), `reddit`, or `outreach` for a
link sent to a writer by email. X is the default. Never put these parameters on a link inside the site: an internal link with a campaign on it
would be counted as a visit from X. A path may carry its own query and fragment (a tool's view state); both are kept.
"""
from __future__ import annotations

import re
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

BASE = "https://sparvi.io"
SOURCES = {"x": "social", "bluesky": "social", "reddit": "social", "outreach": "email"}       # where a link is posted -> its medium
SOURCE, MEDIUM = "x", SOURCES["x"]
CAMPAIGN = re.compile(r"[a-z0-9][a-z0-9-]{0,59}")


def tagged(path: str, campaign: str, source: str = SOURCE) -> str:
    """The full URL for `path` (a site path, or a sparvi.io URL) with the three campaign parameters."""
    if source not in SOURCES:
        raise ValueError(f"source {source!r}: one of {', '.join(SOURCES)}")
    if not CAMPAIGN.fullmatch(campaign):
        raise ValueError(f"campaign {campaign!r}: lower-case letters, digits and hyphens only, at most 60 characters")
    u = urlsplit(path)
    if u.netloc and (u.scheme, u.netloc) != ("https", "sparvi.io"):
        raise ValueError(f"{path!r} is not a sparvi.io address")
    if not u.path.startswith("/"):
        raise ValueError(f"{path!r}: give a site path that starts with / (for example /cbb/tools/matchup.html)")
    query = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if not k.startswith("utm_")]
    query += [("utm_source", source), ("utm_medium", SOURCES[source]), ("utm_campaign", campaign)]
    return urlunsplit(("https", "sparvi.io", u.path, urlencode(query), u.fragment))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: python scripts/utm.py <path> <campaign> [x|bluesky|reddit|outreach]")
    try:
        print(tagged(*sys.argv[1:]))
    except ValueError as e:
        sys.exit(str(e))
