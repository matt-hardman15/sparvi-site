"""The research loader (CFBM-1a): the only way research code reads data, and the vault's seal.

It is the point-in-time loader (backtest/asof.py) with four differences, each of which makes a leak impossible to
write by accident, not merely against the rules:

1. **The seal.** Any read dated after SEAL (August 1, 2026) raises VaultSealed. Event rows are served by the date
   they became public, so no game of the 2026 season can come back from any allowed date.
2. **Strict dates.** The standard loader treats a row whose rule date is in the future as "public when first seen",
   which is right for a live pull and wrong here: read on August 1, 2026 it would hand back the 2026 season's player
   tables as they stand today. This loader uses each table's rule date alone. A row with no date (an unplayed game,
   a portal entry without a filing date) is never served.
3. **No undated season tables.** A table with no date rule is served only under a rule written here: the teams table
   from January 1 of its season (membership for the coming season is public by then), poll rankings from February 1
   after the season. Anything else undated is refused.
4. **Never a feature.** Betting lines and the announced-transfers table are refused outright.

Everything else (the read ledger, the poison hook the leakage tests use) is inherited.
"""
from __future__ import annotations

import re

import pandas as pd

from backtest.asof import Loader, Served

SEAL = pd.Timestamp("2026-08-01")
NEVER = pd.Timestamp("2100-01-01", tz="UTC")           # "first seen" for a row with no date: never
REFUSED = ("lines_", "players_announced_")
UNDATED = {"teams": lambda s: pd.Timestamp(s, 1, 1), "rankings": lambda s: pd.Timestamp(s + 1, 2, 1)}


class VaultSealed(RuntimeError):
    pass


class NotAResearchTable(RuntimeError):
    pass


def _rebuilt(cls, plain: dict):
    loader = cls()
    for k, v in plain.items():
        setattr(loader, k, v)
    return loader


class ResearchLoader(Loader):
    # The last date this loader serves. Every loader is sealed at SEAL; the one made by cfb/research/vault.py for the
    # registered opening sets its own to the opening's date (VAULT-1), and no other code sets it.
    seal = SEAL

    def __post_init__(self):
        super().__post_init__()
        if self.source != "raw":
            raise ValueError("the research loader reads local files (the development workflow restores them)")
        self._frames: dict[str, tuple[pd.DataFrame, pd.Series | None]] = {}

    def __reduce__(self):
        """Into another process (a rolled run builds its features in one of its own): the class and its plain settings
        (the seal, a subclass's season or window). The table definitions hold functions that cannot be sent and are made
        again there; frames read so far, the read ledger and a test's poison hook stay behind."""
        plain = {k: v for k, v in vars(self).items() if isinstance(v, (int, str, pd.Timestamp))}
        return _rebuilt, (type(self), plain)

    def has(self, table: str) -> bool:
        return table in self.tables and self.tables[table][1].path.exists()

    def _dated(self, table: str) -> tuple[pd.DataFrame, pd.Series | None]:
        """The file and each row's public date, read once (the poison hook, when set, sees a fresh copy every time)."""
        if table not in self._frames or self.poison is not None:
            sport, t = self.tables[table]
            df = pd.read_parquet(t.path)
            if t.available_at is not None:
                avail = pd.to_datetime(t.available_at(df, NEVER))
            else:
                m = re.fullmatch(r"(teams|rankings)_(\d{4})", table)
                if sport != "cfb" or not m:
                    raise NotAResearchTable(f"{table} has no date rule; the research loader does not serve it")
                avail = pd.Series(UNDATED[m.group(1)](int(m.group(2))), index=df.index)
            if self.poison is not None:
                return df, avail
            self._frames[table] = (df, avail)
        return self._frames[table]

    def load(self, table: str, as_of, columns: list[str] | None = None) -> pd.DataFrame:
        as_of = pd.Timestamp(as_of)
        if as_of > self.seal:
            raise VaultSealed(f"{table} asked as of {as_of.date()}: nothing after {self.seal.date()} is read before VAULT-1")
        if table.startswith(REFUSED):
            raise NotAResearchTable(f"{table} is never a feature")
        df, avail = self._dated(table)
        if self.poison is not None:
            df = self.poison(df, avail, as_of)
        keep = (avail <= as_of).to_numpy()
        out = df.loc[keep, columns] if columns is not None else df[keep]
        got = avail[keep]
        self.served.append(Served(table, as_of, len(out), (got.max() if len(got) else None), "event"))
        return out.reset_index(drop=True)
