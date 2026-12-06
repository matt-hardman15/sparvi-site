"""The register of our own new signals (CFBM-N): cfb/research/novel_signals.yml, read and checked.

    python -m cfb.research.novel        # prints the count and the columns the register promises

An entry is written with its football reason and exact definition before it is tested, and is never edited afterwards
(a changed definition is a new entry naming the one it replaces). `load()` refuses a register that breaks the form;
the test suite also compares it with main, so an edit to an entry already there fails. Reports take their counts from
`counts()`: how many entries the register holds is the number of tries any single result has to be read against.
"""
from __future__ import annotations

import datetime as dt

import yaml

from sparvi.config import ROOT

REGISTER = ROOT / "cfb" / "research" / "novel_signals.yml"
MODELS = {"profile", "projection", "fit", "stay"}
FIELDS = {"name", "written", "models", "reason", "definition", "columns", "prompted_by"}
OPTIONAL = {"replaces", "examined"}
FIRST_DAY = dt.date(2026, 12, 1)          # the day the register opened


def load(text: str | None = None) -> list[dict]:
    d = yaml.safe_load(text if text is not None else REGISTER.read_text(encoding="utf-8"))
    entries = d["entries"]
    names, columns = set(), set()
    for e in entries:
        missing, extra = FIELDS - set(e), set(e) - FIELDS - OPTIONAL
        if missing or extra:
            raise ValueError(f"{e.get('name')}: missing {sorted(missing)}, unknown {sorted(extra)}")
        if e["name"] in names:
            raise ValueError(f"{e['name']}: a name is used twice")
        names.add(e["name"])
        if not isinstance(e["written"], dt.date) or e["written"] < FIRST_DAY:
            raise ValueError(f"{e['name']}: `written` is the date the entry was written")
        if not e["models"] or not set(e["models"]) <= MODELS:
            raise ValueError(f"{e['name']}: models are among {sorted(MODELS)}")
        if len(e["reason"].split()) < 12 or len(e["definition"].split()) < 12:
            raise ValueError(f"{e['name']}: an entry states its football reason and its exact definition")
        if not e["columns"] or columns & set(e["columns"]):
            raise ValueError(f"{e['name']}: an entry names its own columns, used by no other entry")
        columns |= set(e["columns"])
        if e.get("replaces") and e["replaces"] not in names:
            raise ValueError(f"{e['name']}: replaces an entry that is not above it")
    return entries


def counts(entries: list[dict] | None = None) -> dict:
    """What every report states: entries held, entries examined, columns."""
    entries = load() if entries is None else entries
    return {"entries": len(entries), "examined": sum(1 for e in entries if e.get("examined")),
            "columns": sum(len(e["columns"]) for e in entries)}


def unchanged_since(old_text: str, new_text: str) -> list[str]:
    """Names of entries in the old register that are missing or different in the new one (`examined` aside, which is
    filled in after the fact). The rule is that this list is empty."""
    strip = lambda e: {k: v for k, v in e.items() if k != "examined"}  # noqa: E731
    new = {e["name"]: strip(e) for e in load(new_text)}
    return [e["name"] for e in load(old_text) if new.get(e["name"]) != strip(e)]


if __name__ == "__main__":
    es = load()
    print(counts(es))
    for e in es:
        print(f"{e['written']}  {e['name']:28s} {', '.join(e['models']):24s} {', '.join(e['columns'])}")
