"""One module per group of tools; each exports PAGES: {rendered page path: a function returning its static_tools.Static}.
Every module in this folder is loaded. While developing one, STATIC_PAGES_ONLY=<module> loads that module alone."""
from __future__ import annotations

import importlib
import os
import pkgutil

PAGES: dict = {}
_only = os.environ.get("STATIC_PAGES_ONLY")
for _m in sorted(m.name for m in pkgutil.iter_modules(__path__)):
    if _only and _m != _only:
        continue
    _pages = importlib.import_module(f"{__name__}.{_m}").PAGES
    _dup = set(PAGES) & set(_pages)
    if _dup:
        raise ImportError(f"static_pages: {sorted(_dup)} defined twice")
    PAGES.update(_pages)
