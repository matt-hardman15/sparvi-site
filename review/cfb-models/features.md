# CFB player models: the feature store

*Written by `python -m cfb.research.features_report` from `cfb/research/output/features.json`. Column names and aggregates only; the matrices themselves stay in `data/raw/cfb/research/features/`.*

A row is a player and a target season: what was public about him on the decision date for that season. The store reads through the research loader, which refuses any date after 2026-08-01, so no feature of any target season, the vault season included, can hold an outcome of the vault season.

**2,965 features** across 10 target seasons (2017 to 2026).

## Groups and blocks

- **own**: The player's own record: the three seasons before t, with trend, best season and career.
- **src**: The source's own season numbers for the three seasons before t, with a trend for the headline ones.
- **who**: Size, career path, eligibility, recruiting, portal entry and the draft, as known on the decision date.

| Block | What it holds |
|---|---|
| `box` | Season totals, longest plays, and totals per game played. |
| `games` | Games played and missed, against the team's games that have a box score; how much of its schedule that is. |
| `gppa` | The source's predicted points added game by game. |
| `ppa` | The source's predicted points added, average and total. |
| `prof` | Every profile component six ways. |
| `role` | Share of the team's dropbacks, carries and targets, game by game. |
| `split` | Opportunities, EPA, success rate and yards per opportunity in each situation. |
| `stats` | The season statistics table, every category and statistic. |
| `succ` | The source's success rates with their plays. |
| `usage` | The source's usage rates. |
| `vol` | Game-to-game spread of efficiency and yards. |
| `wepa` | The source's opponent-adjusted value by kind, with its plays. |

## Rows and features by target season

Rows are every player with a roster row or a box-score line in the three seasons before. "Skill, rostered" is quarterbacks, backs, receivers and tight ends on a roster the season before: the players the three models score today.

| Target season | Rows | Skill, rostered | Features | Not yet available | Always empty |
|---|---|---|---|---|---|
| 2017 | 29,580 | 5,803 | 2,884 | 81 | 0 |
| 2018 | 30,267 | 5,734 | 2,926 | 39 | 0 |
| 2019 | 30,649 | 5,736 | 2,958 | 7 | 0 |
| 2020 | 31,696 | 5,953 | 2,958 | 7 | 0 |
| 2021 | 30,935 | 5,297 | 2,965 | 0 | 1 |
| 2022 | 29,949 | 5,825 | 2,941 | 24 | 0 |
| 2023 | 40,719 | 9,498 | 2,929 | 36 | 0 |
| 2024 | 43,160 | 7,474 | 2,917 | 48 | 0 |
| 2025 | 44,067 | 7,556 | 2,917 | 48 | 0 |
| 2026 | 44,515 | 9,224 | 2,929 | 36 | 0 |

"Not yet available" counts features that exist for some other target season and not this one (a third season back before enough seasons are held; a statistic the source began carrying later).

## Features by block, target season 2026

Share filled: the mean, over the block's features, of the share of rows that hold a value. Most features describe one kind of opportunity (dropbacks, carries or targets), so a player holds the features of his own position.

| Block | Columns for | Features | Filled, all rows | Filled, skill and rostered |
|---|---|---|---|---|
| `(as of the decision date)` | other | 55 | 72.5% | 74.3% |
| `(as of the decision date)` | seasons played | 3 | 100.0% | 100.0% |
| `box` | best season | 45 | 55.9% | 61.8% |
| `box` | career | 39 | 63.0% | 68.1% |
| `box` | last season | 84 | 32.6% | 58.5% |
| `box` | two seasons back | 84 | 31.8% | 39.4% |
| `box` | three seasons back | 84 | 30.2% | 25.0% |
| `box` | trend | 39 | 18.9% | 36.4% |
| `games` | career | 2 | 63.0% | 68.1% |
| `games` | last season | 14 | 34.8% | 61.8% |
| `games` | two seasons back | 14 | 33.9% | 41.5% |
| `games` | three seasons back | 14 | 32.2% | 26.4% |
| `games` | seasons played | 1 | 63.0% | 68.1% |
| `games` | trend | 2 | 18.9% | 36.4% |
| `gppa` | last season | 22 | 10.5% | 50.4% |
| `gppa` | two seasons back | 22 | 8.4% | 27.6% |
| `gppa` | three seasons back | 22 | 8.8% | 18.9% |
| `gppa` | trend | 2 | 6.0% | 28.9% |
| `ppa` | last season | 16 | 11.7% | 56.3% |
| `ppa` | two seasons back | 16 | 9.2% | 30.3% |
| `ppa` | three seasons back | 16 | 9.8% | 20.8% |
| `ppa` | trend | 2 | 6.0% | 28.9% |
| `prof` | best season | 42 | 6.1% | 18.4% |
| `prof` | career | 84 | 6.1% | 18.4% |
| `prof` | last season | 247 | 3.1% | 14.8% |
| `prof` | two seasons back | 235 | 2.9% | 9.6% |
| `prof` | three seasons back | 235 | 2.9% | 6.0% |
| `prof` | trend | 72 | 1.3% | 6.2% |
| `role` | best season | 3 | 12.7% | 32.7% |
| `role` | career | 6 | 12.7% | 32.7% |
| `role` | last season | 57 | 6.5% | 27.6% |
| `role` | two seasons back | 57 | 6.0% | 17.9% |
| `role` | three seasons back | 57 | 5.7% | 11.2% |
| `role` | trend | 6 | 3.0% | 14.3% |
| `split` | last season | 288 | 4.6% | 20.6% |
| `split` | two seasons back | 288 | 4.3% | 13.1% |
| `split` | three seasons back | 288 | 4.1% | 8.1% |
| `stats` | last season | 54 | 5.9% | 13.2% |
| `stats` | two seasons back | 54 | 5.6% | 8.9% |
| `stats` | three seasons back | 54 | 5.5% | 5.6% |
| `succ` | last season | 6 | 8.0% | 34.2% |
| `succ` | two seasons back | 6 | 7.5% | 22.4% |
| `succ` | three seasons back | 6 | 6.8% | 13.6% |
| `usage` | last season | 8 | 12.5% | 60.1% |
| `usage` | two seasons back | 8 | 9.9% | 32.6% |
| `usage` | three seasons back | 8 | 10.4% | 22.4% |
| `usage` | trend | 3 | 6.0% | 28.9% |
| `vol` | last season | 45 | 4.5% | 19.8% |
| `vol` | two seasons back | 45 | 4.1% | 12.4% |
| `vol` | three seasons back | 45 | 3.9% | 7.8% |
| `vol` | trend | 6 | 2.1% | 9.9% |
| `wepa` | last season | 6 | 0.7% | 2.6% |
| `wepa` | two seasons back | 6 | 0.6% | 1.8% |
| `wepa` | three seasons back | 6 | 0.7% | 1.2% |

Features per block: `(as of the decision date)` 58, `box` 375, `games` 47, `gppa` 68, `ppa` 50, `prof` 915, `role` 186, `split` 864, `stats` 162, `succ` 18, `usage` 27, `vol` 141, `wepa` 18.

## Invariance on the real data

The matrix for a target season, rebuilt from scratch with every table of that season or later taken away from the loader and every row dated after a read overwritten (`python -m cfb.research.features_build --invariance <season>`). Numbers are compared exactly. The store reads a season after it ends, so few real rows are dated after a read: on real data the removed tables are the test, and the planted-leak test on a made-up league in CI (`tests/test_cfb_store.py`) is the one that exercises the overwriting, with a second test that a deliberate leak does change the features.

| Target season | Rows | Features | Later tables removed | Reads | Later rows overwritten | Identical |
|---|---|---|---|---|---|---|
| 2022 | 29,949 | 2,941 | 253 | 114 | 159 | yes |
| 2026 | 44,515 | 2,929 | 42 | 161 | 104 | yes |

## How it is built, and what it does not do yet

*Written by hand; no result.*

**Two layers.** A *block* is one wide table for a finished season (a player's profile components, his box-score
totals, his games, his role game by game, his volatility, his splits). It is read as of February 1 after the season
and depends on nothing else, so each is built once and reused by every target season. A *group* joins the blocks of
the three seasons before the target season and adds what needs several seasons at once (trend, best season, career).

**Why the loader, not a rule.** The standard point-in-time loader treats a row whose public date is still in the
future as "public when first seen". Read on the seal date that would return the 2026 season's player tables as they
stand today. The research loader uses each table's rule date alone, never serves a row without a date, and refuses
tables with no date rule unless one is written for them. A test shows the difference on the same file.

**Who has a row.** Every player with a roster row or a box-score line in the three seasons before the target,
defenders and specialists included. Whether he plays in the target season is not looked at: that is an outcome.
The models choose their own rows from these (the projection's roster, the fit model's entrants).

**Missing values mean something.** A receiver has no dropback features; a player who did not play two seasons ago has
no `l2` columns. They are left missing, not filled, so a model can tell "no record" from "a record of zero". Box-score
totals are the exception: a player who appeared in a game and has no line in a category has a true zero there.

**Known limits, carried from Phase 0.**

- Player ids are the source's current ids. A player whose id the source later merged or changed is one player here.
- Roster positions are the source's current listing for that season.
- The play-by-play parse names a target on few incompletions before 2025 (CFB-RECV-FIX), so target counts in `role`,
  `vol` and `split` undercount for those seasons. The per-team-play receiving measures in `prof` were built for that.
- Box scores carry defensive lines from the season the source starts recording them, not from the first season held.
- **Box scores do not cover every team's schedule in every season.** Before 2021 the source has box scores for an FCS
  team's games against FBS opponents only (about one game a team); from 2021 it has nearly all of them. Games played
  and missed are counted against the games that have a box score, and `games_box_coverage` says how much of the
  schedule that is, so a model can discount the record of an FCS player from those seasons instead of reading it as
  a season of missed games.

- **Eligibility is an estimate.** A game counts when the player has a box-score line in it; a player who took the
  field without recording a statistic has none, so seasons used are undercounted for backups and special-teams
  players. Waivers and medical redshirts are not public. Where box scores cover under 80% of a team's schedule, one
  appearance is taken as a season used and the season is counted in `who_elig_uncertain`.
- **Size is the source's current value.** No player's height or weight differs between two rosters, so the store
  cannot say what he weighed then. Weight gained since signing comes from the recruiting row.
- **Portal stars and ratings, and recruiting ratings, are final values**, as Phase 0 found.
- **A decision date matters for one group.** `who` reads the day itself: the full matrix is as of May 1 (after the
  spring window and the draft), and a second file holds `who` as of February 1 for the profile, with no draft columns
  and no spring entries.

**Left out of `who` on purpose:** the portal's destination (the source overwrites it; it belongs to the destination
group with that caveat), the portal's eligibility field (its "Withdrawn" value records what happened later), and
announced transfers (one window of history, so nothing could be trained on it).

**Next groups** (rows CFBM-1c and 1d): the context he produced in; the destination. Each registers itself with the
store and appears in this report when it lands.
