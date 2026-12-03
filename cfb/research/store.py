"""The point-in-time feature store for the player models (CFBM-1a).

A feature row is (target season t, player): everything known about the player on the decision date for season t. No
outcome of season t is in the store or can be: every read goes through the research loader (loader.py), which serves
a row only from the date it became public and refuses any date after the vault's seal.

Two layers:

- **Season blocks.** One wide frame per finished season s and block (the player's profile, box-score lines, games,
  role by game, volatility, splits ...), read as of block_date(s) = February 1 after the season, the first date all
  of a season's numbers are public. A block depends on its season only, so it is built once and kept
  (data/raw/cfb/research/blocks/, keyed by the code that made it).
- **Feature groups.** For a target season t, a group joins blocks of earlier seasons (t-1 as `_l1`, t-2 as `_l2`,
  t-3 as `_l3`) and adds what needs several seasons at once: trend, best season, career. Building the features for
  t reads no block later than t-1, which the loader enforces: the block for t-1 is read as of February 1 of t.

A block is indexed by player, or by team (`@block(name, index="team")`): a team block holds what is true of a program
in a season, and a group gives it to a player through the team he was on, or to a destination. A block may use the
helpers of another group's module; its cache key follows them.

A group that reads the decision date itself (portal entries, the draft, signing classes, a coach's hiring) is
registered `dated`: its columns are built again for every decision date a model uses.

A group is a function registered with @group; `build(t)` returns the wide matrix for the registered groups, and
`catalog()` describes every column (group, block, statistic, lag) for the report and the search's group switches.
Adding a group is adding a module under cfb/research/groups/ and importing it in GROUP_MODULES.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from cfb.research.loader import ResearchLoader
from sparvi.config import RAW, ROOT, cfb

CACHE = RAW / "cfb" / "research" / "blocks"
LAGS = (1, 2, 3)
GROUP_MODULES = ("cfb.research.groups.own", "cfb.research.groups.who", "cfb.research.groups.source", "cfb.research.groups.context",
                 "cfb.research.groups.destination", "cfb.research.groups.novel")
GROUPS_PACKAGE = "cfb.research.groups."
POS_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
             "OL": "OL", "OT": "OL", "G": "OL", "C": "OL", "DL": "DL", "DE": "DL", "DT": "DL", "NT": "DL", "EDGE": "DL",
             "LB": "LB", "DB": "DB", "S": "DB", "CB": "DB", "PK": "ST", "P": "ST", "LS": "ST"}


# A season read before it is finished: season -> the date its block is read as of. Empty except inside the registered
# vault opening (cfb/research/vault.py), which reads the sealed season through the conference championships.
EARLY_BLOCK: dict[int, pd.Timestamp] = {}


def block_date(s: int) -> pd.Timestamp:
    """The date a finished season's block is read as of: February 1 after it (bowls and the playoff are over, and
    end-of-season tables are public from January 31)."""
    return EARLY_BLOCK.get(s, pd.Timestamp(s + 1, 2, 1))


def first_season() -> int:
    return cfb().first_season


RELEASE_OVER = 32 * 2**20          # Ctx.release keeps anything smaller: small tables cost more to remake than to hold


def _nbytes(v) -> int:
    """Roughly the memory a memo entry holds (frames and series, alone or in a tuple, list or dict)."""
    if isinstance(v, pd.DataFrame):
        return int(v.memory_usage(deep=True).sum())
    if isinstance(v, pd.Series):
        return int(v.memory_usage(deep=True))
    if isinstance(v, dict):
        return sum(_nbytes(x) for x in v.values())
    if isinstance(v, (tuple, list)):
        return sum(_nbytes(x) for x in v)
    return 0


@dataclass
class Ctx:
    """What a block or group may use: the loader, and season inputs shared between blocks (read once)."""
    loader: ResearchLoader = field(default_factory=ResearchLoader)
    cache_dir: Path | None = CACHE
    decision: str = "05-01"            # month and day of the decision in the target season (May 1: after the spring window)
    vault_open: bool = False           # only the context cfb/research/vault.py makes for the registered opening sets this
    today: pd.Timestamp | None = None  # set only by cfb/research/refit.py: a decision made before its season's decision date
    _memo: dict = field(default_factory=dict)

    def memo(self, key, make: Callable):
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    def release(self, before: int, over: int = RELEASE_OVER) -> int:
        """Forget the large season inputs of seasons before `before` (anything over `over` bytes; blocks stay). The
        memo only saves work, so a build after this returns what it would have; returns how many were dropped."""
        drop = [k for k, v in self._memo.items()
                if k[0] != "block" and len(k) > 1 and isinstance(k[1], int) and k[1] < before and _nbytes(v) > over]
        for k in drop:
            del self._memo[k]
        return len(drop)

    def load(self, table: str, s: int, columns: list[str] | None = None) -> pd.DataFrame:
        """A season table as of that season's block date; an empty frame when this machine does not hold it."""
        name = f"{table}_{s}"
        if not self.loader.has(name):
            return pd.DataFrame(columns=columns or [])
        return self.loader.load(name, block_date(s), columns)

    def as_of(self, t: int) -> pd.Timestamp:
        """The decision date for target season t. Blocks do not use it (a finished season is read on its block date);
        groups that hold what is known on the day itself (portal entries, the draft, signing classes) do. With `today`
        set (a refit: the board is made in December for a season whose decision date is months off), the date is
        today when that is earlier, so the season's rows hold what is known now and nothing is asked of the future."""
        d = pd.Timestamp(f"{t}-{self.decision}")
        return d if self.today is None else min(d, pd.Timestamp(self.today))

    def load_at(self, name: str, as_of, columns: list[str] | None = None) -> pd.DataFrame:
        """A table as of a date; an empty frame when this machine does not hold it."""
        if not self.loader.has(name):
            return pd.DataFrame(columns=columns or [])
        return self.loader.load(name, as_of, columns)

    # ---- season inputs shared by several blocks ----
    def events(self, s: int) -> tuple[pd.DataFrame, pd.Series]:
        from cfb.fit import data as D
        return self.memo(("events", s), lambda: D.season_events(self.loader, s, block_date(s)))

    def games(self, s: int) -> pd.DataFrame:
        """Every game we hold a row for: FBS teams' games and FCS teams' games, completed ones only."""
        def make():
            cols = ["id", "seasonType", "week", "startDate", "completed", "neutralSite", "conferenceGame", "homeTeam", "homeConference",
                    "homeClassification", "homePoints", "awayTeam", "awayConference", "awayClassification", "awayPoints"]
            g = pd.concat([self.load("games", s, cols), self.load("extra_games_fcs", s, cols)], ignore_index=True)
            g = g[g["completed"].fillna(False).astype(bool)].drop_duplicates("id")
            return g.assign(id=g["id"].astype("int64")).sort_values(["startDate", "id"]).reset_index(drop=True)
        return self.memo(("games", s), make)

    def team_games(self, s: int) -> pd.DataFrame:
        """One row per team and game in kickoff order: team, game id, opponent, home flag, and `k`, the game's number in
        the team's season (1 = its first game)."""
        def make():
            g = self.games(s)
            a = g.rename(columns={"homeTeam": "team", "awayTeam": "opponent", "awayClassification": "opp_class", "awayConference": "opp_conf"}).assign(home=1.0)
            b = g.rename(columns={"awayTeam": "team", "homeTeam": "opponent", "homeClassification": "opp_class", "homeConference": "opp_conf"}).assign(home=0.0)
            keep = ["team", "id", "opponent", "opp_class", "opp_conf", "home", "neutralSite", "conferenceGame", "seasonType", "week", "startDate"]
            tg = pd.concat([a[keep], b[keep]], ignore_index=True).sort_values(["team", "startDate", "id"])
            tg["home"] = tg["home"].where(~tg["neutralSite"].fillna(False).astype(bool), 0.5)
            tg["k"] = tg.groupby("team").cumcount() + 1
            tg["n_games"] = tg.groupby("team")["id"].transform("size")
            return tg.rename(columns={"id": "game_id"}).reset_index(drop=True)
        return self.memo(("team_games", s), make)

    def box(self, s: int) -> pd.DataFrame:
        return self.memo(("box", s), lambda: self.load("extra_box_players", s))

    def roster(self, s: int) -> pd.DataFrame:
        def make():
            r = self.load("players_roster", s)
            return r.assign(id=r["id"].astype(str)).drop_duplicates("id") if len(r) else r
        return self.memo(("roster", s), make)


# ---- registries ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Block:
    name: str
    fn: Callable[[Ctx, int], pd.DataFrame]          # (ctx, season) -> wide frame indexed by player_id (or team)
    doc: str
    index: str = "player_id"

    @property
    def version(self) -> str:
        """The cache key, worked out when first needed: by then the block's module is fully loaded, so the functions
        and constants defined after it are seen too."""
        return _code_version(self.fn)


@dataclass(frozen=True)
class Group:
    name: str
    fn: Callable[[Ctx, int], pd.DataFrame]          # (ctx, target season) -> wide frame indexed by player_id
    doc: str
    dated: bool = False                             # reads the decision date itself: its columns differ from one date to another


BLOCKS: dict[str, Block] = {}
GROUPS: dict[str, Group] = {}


STORE_VERSION = "1"                # raise when this file changes what a block holds (not for a new group or helper)
UPSTREAM = ("cfb/profile/engine.py", "cfb/profile/events.py", "cfb/profile/features.yml", "cfb/fit/data.py", "cfb/fit/labels.py",
            "football/common/filters.py")


def _code_version(fn: Callable) -> str:
    """A block's cache key: the source of its function and of everything it reaches in its own module and in the other
    group modules (functions and constants, followed through the names its code uses, `module.name` included;
    comments and docstrings do not count), the code it is computed with outside them (UPSTREAM, and the files its
    module lists in MODULE_UPSTREAM), this file's Ctx, and STORE_VERSION. Editing a group, or another block, leaves a
    block's key alone; editing anything the block runs changes it, so a cached block is never stale."""
    home = inspect.getmodule(fn)

    def label(mod, name):                        # a name in the block's own module keeps its bare name
        return name if mod is home else f"{mod.__name__}.{name}"

    def ours(obj):
        return inspect.isfunction(obj) and (obj.__module__ == home.__name__ or obj.__module__.startswith(GROUPS_PACKAGE))

    seen, todo, parts = {label(home, fn.__name__)}, [fn], {}
    while todo:
        f = todo.pop()
        mod = inspect.getmodule(f)
        src = inspect.getsource(f)
        parts[label(mod, f.__name__)] = src
        tree = ast.parse(textwrap.dedent(src))
        found = [(mod, n.id, mod.__dict__.get(n.id)) for n in ast.walk(tree) if isinstance(n, ast.Name)]
        for n in ast.walk(tree):                 # own.by_game: a helper reached through an imported group module
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                m = mod.__dict__.get(n.value.id)
                if inspect.ismodule(m) and m.__name__.startswith(GROUPS_PACKAGE):
                    found.append((m, n.attr, m.__dict__.get(n.attr)))
        for where, name, obj in found:
            if ours(obj):
                where = inspect.getmodule(obj)
                if label(where, obj.__name__) not in seen:
                    seen.add(label(where, obj.__name__))
                    todo.append(obj)
            elif obj is not None and name.isupper() and not callable(obj) and not inspect.ismodule(obj):
                parts[label(where, name)] = repr(obj)
    src = "".join(f"{k}\n{v}\n" for k, v in sorted(parts.items())) + STORE_VERSION + inspect.getsource(Ctx)
    src += "".join((ROOT / f).read_text(encoding="utf-8") for f in (*UPSTREAM, *getattr(home, "MODULE_UPSTREAM", ())))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]


def block(name: str, index: str = "player_id"):
    def deco(fn):
        BLOCKS[name] = Block(name, fn, (fn.__doc__ or "").strip(), index)
        return fn
    return deco


def group(name: str, dated: bool = False):
    def deco(fn):
        GROUPS[name] = Group(name, fn, (fn.__doc__ or "").strip(), dated)
        return fn
    return deco


def load_groups() -> None:
    for m in GROUP_MODULES:
        importlib.import_module(m)


def season_block(ctx: Ctx, name: str, s: int) -> pd.DataFrame:
    """A block for one season, from the cache when the code that made it is unchanged. Indexed by player_id; every
    column is a number."""
    b = BLOCKS[name]
    key = ("block", name, s)
    if key in ctx._memo:
        return ctx._memo[key]
    path = ctx.cache_dir / f"{name}_{s}_{b.version}.parquet" if ctx.cache_dir else None
    if path is not None and path.exists() and ctx.loader.poison is None:
        df = pd.read_parquet(path)
    else:
        df = b.fn(ctx, s)
        df = df[~df.index.duplicated()].sort_index()
        df.index = df.index.astype(str)
        df.index.name = b.index
        df = df.astype("float64")
        if path is not None and ctx.loader.poison is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            for old in path.parent.glob(f"{name}_{s}_*.parquet"):
                old.unlink()
            df.to_parquet(path)
    ctx._memo[key] = df
    return df


def lagged(ctx: Ctx, name: str, t: int, lags: tuple[int, ...] = LAGS) -> pd.DataFrame:
    """Blocks of seasons t-1, t-2, ... side by side, columns suffixed `_l1`, `_l2`, ...; a season before the first one
    held contributes nothing."""
    parts = [season_block(ctx, name, t - k).add_suffix(f"_l{k}") for k in lags if t - k >= first_season()]
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


def history(ctx: Ctx, name: str, t: int) -> dict[int, pd.DataFrame]:
    """Every block of a season before t, by season (for career and best-season features)."""
    return {s: season_block(ctx, name, s) for s in range(first_season(), t)}


# ---- who gets a row --------------------------------------------------------------------------------------------------
def units(ctx: Ctx, t: int, seasons_back: int = 3) -> pd.DataFrame:
    """Every player with a roster row or a box-score line in the `seasons_back` seasons before t: his most recent
    season, team, listed position and position group. The set is defined by what was public before t; whether he plays
    in t is an outcome and is not looked at."""
    rows = []
    for s in range(t - 1, max(t - 1 - seasons_back, first_season() - 1), -1):
        r = ctx.roster(s)
        if len(r):
            rows.append(pd.DataFrame({"player_id": r["id"], "season": s, "team": r["team"], "position": r["position"], "src": 0}))
        b = ctx.box(s)
        if len(b):
            bb = b[b["athleteId"].notna() & ~b["athleteId"].astype(str).str.startswith("-")]
            team = bb.groupby("athleteId")["team"].agg(lambda x: x.mode().iloc[0])
            rows.append(pd.DataFrame({"player_id": team.index.astype(str), "season": s, "team": team.to_numpy(), "position": None, "src": 1}))
    if not rows:
        return pd.DataFrame(columns=["season", "team", "position", "group"]).rename_axis("player_id")
    u = pd.concat(rows, ignore_index=True).sort_values(["player_id", "season", "src"], ascending=[True, False, True])
    pos = u[u["position"].notna()].drop_duplicates("player_id").set_index("player_id")["position"]
    u = u.drop_duplicates("player_id").set_index("player_id")[["season", "team"]]
    u["position"] = pos.reindex(u.index)
    u["group"] = u["position"].map(POS_GROUP).fillna("other")
    return u.rename(columns={"season": "last_season", "team": "last_team"}).sort_index()


def build(t: int, ctx: Ctx | None = None, groups: list[str] | None = None) -> pd.DataFrame:
    """The feature matrix for target season t: one row per unit, the registered groups' columns side by side."""
    load_groups()
    ctx = ctx or Ctx()
    u = units(ctx, t)
    parts = []
    for name in groups or sorted(GROUPS):
        df = GROUPS[name].fn(ctx, t)
        clash = [c for p in parts for c in df.columns if c in p.columns]
        if clash:
            raise ValueError(f"group {name} repeats columns: {clash[:5]}")
        parts.append(df.reindex(u.index))
    return pd.concat([u, *parts], axis=1)


def catalog(x: pd.DataFrame) -> pd.DataFrame:
    """One row per feature column of a built matrix: its group (the prefix before the first underscore), its lag or
    summary suffix, and how much of it is filled. Aggregates only."""
    cols = [c for c in x.columns if c not in ("last_season", "last_team", "position", "group")]
    suffix = pd.Series(cols).str.extract(r"_(l\d|trend|best|career|mean3|seasons)$")[0].fillna("")
    return pd.DataFrame({"feature": cols, "group": [c.split("_", 1)[0] for c in cols], "suffix": suffix.to_numpy(),
                         "filled": [float(x[c].notna().mean()) for c in cols]})
