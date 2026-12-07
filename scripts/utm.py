"""A sparvi.io link tagged for a post on X, so Umami can tell which post sent a visit.

    python scripts/utm.py /cbb/three-point-luck/ three-point-luck
    https://sparvi.io/cbb/three-point-luck/?utm_source=x&utm_medium=social&utm_campaign=three-point-luck

For links posted on X only. Never put these parameters on a link inside the site: an internal link with a campaign on it
would be counted as a visit from X. A path may carry its own query and fragment (a tool's view state); both are kept.
"""
from __future__ import annotations

import re
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

BASE = "https://sparvi.io"
SOURCE, MEDIUM = "x", "social"
CAMPAIGN = re.compile(r"[a-z0-9][a-z0-9-]{0,59}")


def tagged(path: str, campaign: str) -> str:
    """The full URL for `path` (a site path, or a sparvi.io URL) with the three campaign parameters."""
    if not CAMPAIGN.fullmatch(campaign):
        raise ValueError(f"campaign {campaign!r}: lower-case letters, digits and hyphens only, at most 60 characters")
    u = urlsplit(path)
    if u.netloc and (u.scheme, u.netloc) != ("https", "sparvi.io"):
        raise ValueError(f"{path!r} is not a sparvi.io address")
    if not u.path.startswith("/"):
        raise ValueError(f"{path!r}: give a site path that starts with / (for example /cbb/tools/matchup.html)")
    query = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if not k.startswith("utm_")]
    query += [("utm_source", SOURCE), ("utm_medium", MEDIUM), ("utm_campaign", campaign)]
    return urlunsplit(("https", "sparvi.io", u.path, urlencode(query), u.fragment))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/utm.py <path> <campaign>")
    try:
        print(tagged(sys.argv[1], sys.argv[2]))
    except ValueError as e:
        sys.exit(str(e))
