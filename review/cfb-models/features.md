# CFB player models: the feature store

*Written by `python -m cfb.research.features_report` from `cfb/research/output/features.json`. Column names and aggregates only; the matrices themselves stay in `data/raw/cfb/research/features/`.*

A row is a player and a target season: what was public about him on the decision date for that season. The store reads through the research loader, which refuses any date after 2026-08-01, so no feature of any target season, the vault season included, can hold an outcome of the vault season.

**6,033 features** across 10 target seasons (2017 to 2026).

## Groups and blocks

- **ctx**: The context he produced in for the three seasons before t: his team, line, coach, quarterback and competition.
- **dst**: The program his portal entry names, as known on the decision date: the opening, its last season, the move.
- **home**: The coming season at his own team as known on the decision date: who is back, who is leaving, who is arriving.
- **nov**: Our own new signals, each written into the register with its reason and definition before it was tested.
- **own**: The player's own record: the three seasons before t, with trend, best season and career.
- **src**: The source's own season numbers for the three seasons before t, with a trend for the headline ones.
- **who**: Size, career path, eligibility, recruiting, portal entry and the draft, as known on the decision date.

| Block | What it holds |
|---|---|
| `box` | Season totals, longest plays, and totals per game played. |
| `cline` | The line in the games he played, weighted by his carries or dropbacks; the other backs behind the same line. |
| `cmates` | His place among teammates for each kind of opportunity, their efficiency without him, and the room. |
| `cqb` | A receiver's passers on their other throws; a passer's receivers on their other targets. |
| `csched` | The defenses he faced, weighted by his own opportunities, and against what his team's plays of that kind faced. |
| `games` | Games played and missed, against the team's games that have a box score; how much of its schedule that is. |
| `gppa` | The source's predicted points added game by game. |
| `ppa` | The source's predicted points added, average and total. |
| `prof` | Every profile component six ways. |
| `role` | Share of the team's dropbacks, carries and targets, game by game. |
| `split` | Opportunities, EPA, success rate and yards per opportunity in each situation. |
| `stats` | The season statistics table, every category and statistic. |
| `succ` | The source's success rates with their plays. |
| `tcoach` | The head coach that season: seasons at the program, a first season, a change during it, his record before. |
| `tcoord` | The offensive coordinator that season: seasons at the program, a new one, where he coordinated before. |
| `tline` | The line: the source's line numbers by game, raw and adjusted for the fronts faced; pressure allowed; the linemen. |
| `tm` | The offense and the defense from the plays, raw and opponent-adjusted; shares, rooms, style, drives, schedule. |
| `tsrc` | The source's team tables: advanced statistics, predicted points, statistics per game, ratings, record, class. |
| `tuse` | How the program spreads each kind of opportunity over position groups, and over the players inside a group. |
| `usage` | The source's usage rates. |
| `vol` | Game-to-game spread of efficiency and yards. |
| `wepa` | The source's opponent-adjusted value by kind, with its plays. |

## Rows and features by target season

Rows are every player with a roster row or a box-score line in the three seasons before. "Skill, rostered" is quarterbacks, backs, receivers and tight ends on a roster the season before: the players the three models score today.

| Target season | Rows | Skill, rostered | Features | Not yet available | Always empty |
|---|---|---|---|---|---|
| 2017 | 29,580 | 5,803 | 4,828 | 1,205 | 22 |
| 2018 | 30,267 | 5,734 | 4,892 | 1,141 | 13 |
| 2019 | 30,649 | 5,736 | 4,940 | 1,093 | 10 |
| 2020 | 31,696 | 5,953 | 4,940 | 1,093 | 11 |
| 2021 | 30,935 | 5,297 | 6,021 | 12 | 14 |
| 2022 | 29,949 | 5,825 | 6,003 | 30 | 14 |
| 2023 | 40,719 | 9,498 | 5,991 | 42 | 12 |
| 2024 | 43,160 | 7,474 | 5,985 | 48 | 11 |
| 2025 | 44,067 | 7,556 | 5,985 | 48 | 10 |
| 2026 | 44,515 | 9,224 | 5,997 | 36 | 10 |

"Not yet available" counts features that exist for some other target season and not this one (a third season back before enough seasons are held; a statistic the source began carrying later).

## Features by block, target season 2026

Share filled: the mean, over the block's features, of the share of rows that hold a value. Most features describe one kind of opportunity (dropbacks, carries or targets), so a player holds the features of his own position.

| Block | Columns for | Features | Filled, all rows | Filled, skill and rostered |
|---|---|---|---|---|
| `(as of the decision date)` | other | 2 | 28.4% | 47.4% |
| `(as of the decision date)` | other | 165 | 4.8% | 10.1% |
| `(as of the decision date)` | other | 79 | 22.7% | 45.6% |
| `(as of the decision date)` | other | 19 | 10.2% | 43.0% |
| `(as of the decision date)` | other | 55 | 72.5% | 74.3% |
| `(as of the decision date)` | seasons played | 1 | 5.8% | 8.8% |
| `(as of the decision date)` | seasons played | 1 | 32.5% | 48.3% |
| `(as of the decision date)` | seasons played | 3 | 100.0% | 100.0% |
| `box` | best season | 45 | 55.9% | 61.8% |
| `box` | career | 39 | 63.0% | 68.1% |
| `box` | last season | 84 | 32.6% | 58.5% |
| `box` | two seasons back | 84 | 31.8% | 39.4% |
| `box` | three seasons back | 84 | 30.2% | 25.0% |
| `box` | trend | 39 | 18.9% | 36.4% |
| `cline` | last season | 42 | 4.2% | 18.4% |
| `cline` | two seasons back | 42 | 4.0% | 12.3% |
| `cline` | three seasons back | 42 | 3.8% | 7.7% |
| `cmates` | last season | 85 | 11.6% | 32.8% |
| `cmates` | two seasons back | 85 | 9.9% | 20.7% |
| `cmates` | three seasons back | 85 | 9.5% | 13.2% |
| `cqb` | last season | 19 | 5.1% | 21.9% |
| `cqb` | two seasons back | 19 | 4.6% | 13.7% |
| `cqb` | three seasons back | 19 | 4.4% | 8.7% |
| `csched` | last season | 24 | 6.2% | 26.5% |
| `csched` | two seasons back | 24 | 5.7% | 17.2% |
| `csched` | three seasons back | 24 | 5.6% | 11.1% |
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
| `tcoach` | other | 19 | 5.1% | 7.9% |
| `tcoach` | last season | 10 | 32.6% | 48.5% |
| `tcoach` | two seasons back | 10 | 35.0% | 36.6% |
| `tcoach` | three seasons back | 10 | 34.0% | 25.4% |
| `tcoach` | seasons played | 1 | 5.2% | 8.0% |
| `tcoord` | other | 14 | 4.9% | 7.6% |
| `tcoord` | last season | 7 | 32.0% | 47.7% |
| `tcoord` | two seasons back | 7 | 33.3% | 34.8% |
| `tcoord` | three seasons back | 7 | 32.8% | 24.8% |
| `tline` | other | 106 | 7.0% | 10.9% |
| `tline` | last season | 53 | 65.6% | 97.9% |
| `tline` | two seasons back | 53 | 48.7% | 54.0% |
| `tline` | three seasons back | 53 | 47.2% | 36.1% |
| `tline` | trend | 2 | 32.7% | 53.4% |
| `tm` | other | 292 | 7.1% | 11.0% |
| `tm` | last season | 146 | 67.0% | 99.7% |
| `tm` | two seasons back | 146 | 50.7% | 56.6% |
| `tm` | three seasons back | 146 | 49.1% | 37.8% |
| `tm` | trend | 9 | 34.0% | 56.7% |
| `tsrc` | other | 424 | 5.6% | 8.7% |
| `tsrc` | last season | 212 | 36.2% | 53.9% |
| `tsrc` | two seasons back | 212 | 36.5% | 38.3% |
| `tsrc` | three seasons back | 212 | 35.8% | 26.9% |
| `tuse` | other | 56 | 7.0% | 11.0% |
| `tuse` | last season | 28 | 66.7% | 99.4% |
| `tuse` | two seasons back | 28 | 50.5% | 56.6% |
| `tuse` | three seasons back | 28 | 49.0% | 37.7% |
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

Features per block: `(as of the decision date)` 325, `box` 375, `cline` 126, `cmates` 255, `cqb` 57, `csched` 72, `games` 47, `gppa` 68, `ppa` 50, `prof` 915, `role` 186, `split` 864, `stats` 162, `succ` 18, `tcoach` 50, `tcoord` 35, `tline` 267, `tm` 739, `tsrc` 1,060, `tuse` 140, `usage` 27, `vol` 141, `wepa` 18.

## Invariance on the real data

The matrix for a target season, rebuilt from scratch with every table of that season or later taken away from the loader and every row dated after a read overwritten (`python -m cfb.research.features_build --invariance <season>`). Numbers are compared exactly. The store reads a season after it ends, so few real rows are dated after a read: on real data the removed tables are the test, and the planted-leak test on a made-up league in CI (`tests/test_cfb_store.py`) is the one that exercises the overwriting, with a second test that a deliberate leak does change the features.

| Target season | Rows | Features | Later tables removed | Reads | Later rows overwritten | Identical |
|---|---|---|---|---|---|---|
| 2022 | 29,949 | 6,003 | 206 | 282 | 9,260 | yes |
| 2026 | 44,515 | 5,997 | 31 | 380 | 1,559 | yes |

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
- **A decision date matters for the groups that read the day itself** (`who`, `home`, `dst`): the full matrix is as of
  May 1 (after the spring window and the draft), and a second file holds those groups as of February 1 for the profile.

**Left out of `who` on purpose:** the portal's destination (the source overwrites it; it belongs to the destination
group with that caveat), the portal's eligibility field (its "Withdrawn" value records what happened later), and
announced transfers (one window of history, so nothing could be trained on it).

**The context group (`ctx`).** Four of its blocks hold one row a program, not a player (`tm`, `tsrc`, `tline`,
`tcoach`); a player gets the row of the team he was on in each of the three seasons, so a transfer's `l2` columns
describe the program he left. The other four are his own: the passers who threw to him, the line in the games he
played, his place among teammates, the defenses he faced.

- **Teammates are measured without the player.** A receiver's quarterback is the passer's result on throws to
  everyone else; a back's line is the other backs' result behind it. The count behind each number is beside it,
  because for a backup's quarterback it is nearly the whole season and for a workhorse's fellow backs it can be a
  handful of carries.
- **Opponent adjustment is a two-way ridge fit** (unit and opposing unit), by plays for the numbers computed from
  plays and by games for the source's by-game line numbers. An FCS team with one game in the data before 2022 has
  numbers from that game alone; its play count is in the block.
- **The line is the team's.** There is no participation data, so the group cannot say which five linemen were on the
  field. It holds the source's line yards, stuff rate and power success by game (the source's pass and rush detail by
  player exists for 2025 only), sacks, hurries and tackles for loss from the opponents' box scores (kept from 2016),
  and the linemen on the roster.
- **Coaches.** The source has head coaches only. Offensive coordinators come from Wikipedia's team-season pages
  (2016 on; CC BY-SA 4.0), which are today's revision of a page about a past season: a row is served only once its
  season is over, so the store knows who coordinated a finished season and never who will coordinate the coming one.
  Some team-seasons have no coordinator on their page (`tcoord_known`). A coach's or coordinator's record before a season
  starts in the first season held, so early seasons undercount it.
- **The source's team tables are for FBS teams**, apart from its SRS (FBS and FCS on one scale), records and talent.
  A talent or expected-wins figure of zero is the source having none, and is left missing.
- **Finished seasons only.** What the coming season looks like at his team on the decision date (the next head coach,
  departures, arrivals) is in the groups below.

**The coming season (`home`, `dst`).** Both groups are read on the decision date and nothing in them is a finished
season's block: who is back at a program, who has left, who is arriving, who will coach it. `home` is the player's own
team; `dst` is the program his portal entry names, and `destination.pair` returns the same columns for any player and
program, which is what the fit model needs (it scores every program for an entrant).

- **"Back" is a statement about three public facts, not a forecast.** A player is counted as back unless he entered
  the portal by the date, was drafted (known from May 1), or is out of eligibility by the store's own estimate. A
  player who entered and later withdrew is counted as gone; one who leaves for a reason no table records is counted
  as back. The share of last season's work behind each of the three is its own column.
- **The destination is the one the source shows now.** The portal table keeps one destination an entry and overwrites
  it, undated. An entry filed by the decision date is read with its current destination even if he chose after the
  date. That is hindsight in every `dst_` column and in the transfers counted as arriving (`*_room_in*`); Phase 0
  measured its size. It cannot be repaired for past windows. A few entries name the program the player was already
  at (`dst_same_team`): a withdrawal, recorded after the fact.
- **A coming head coach is known from his hiring date** (a coach who stays, from December 1). His row exists only if
  he went on to coach that season, so a coach in place on the date who left before the first game is missing on the
  date. The count of games he coached that season is in the same row and is never read.
- **What earlier moves came to** (`dst_rec_*`, `dst_move_*`) uses moves into seasons before the target only: a move
  is an outcome of its own season. A move is a player on a different team than the season before, from rosters and
  box scores, not from the portal table, so it reaches back before the portal's first window.
- **The level of a program is last season's.** Its level in the target season is public only in part on the date.
- **Before the 2021 window there are no portal entries**, so `dst` is empty for target seasons before 2021 and `home`
  counts no one as gone to the portal.
- **Two decision dates.** The full matrix is as of May 1. A second file a target season holds every group that reads
  the date (`who`, `home`, `dst`) as of February 1, for the profile: no draft, no spring entries, no signing class.

**What the reading added (CFBM-1f).** Four things the published work supports and the store lacked
(`review/cfb-models/literature.md`, list 1). Share of the work is not expected to carry from one team to the next
(Matt, Dec 1): a player's old share is an input, and his new role is read from the destination.

- **How a program uses each position** (`tuse`): the share of its carries, targets and dropbacks that goes to each
  position group, and how the work is spread among the players in a group. A team block, so it reaches a player
  through his team in each of the last three seasons (`ctx_tuse_*`) and through the program he is moving to, with the
  difference from his own (`dst_tuse_*`, `dst_tuse_*_diff`). Pairs that mean nothing (a quarterback's targets) are
  left out.
- **Level translation** (`dst_trn_*`): what the move is expected to do to his share and to his efficiency. One fit
  per position group over every player with two consecutive seasons, stayers and movers together: how much of last
  season carries over, the gain from another season on a roster, what a move costs at the same level, and one
  strength per level from movers in both directions. A level pair few have crossed is pulled toward no effect, and
  each translated number has a standard error (`_level_se`) and the count of movers behind it (`_n`). Two windows
  (`w5`: moves into the last five seasons; `all`), and a form on the source's SRS in place of the classes (`srs`).
  Fitted on moves into seasons before the target only. The earlier `dst_move_*` columns are the plain average of
  movers' changes, which is too harsh on players who move up after a good year; they stay as inputs.
- **His standing in the program's room** (`dst_room_trn_*`): his translated share against what each returning
  player there would hold if nothing changed and what each other arrival is expected to bring, by the same fit: his
  rank, the work expected ahead of him, the gap to the top, and his share of the room's total. The arrivals are the
  portal entries filed by the date, with the destination the source shows now (the same hindsight as the rest of
  `dst`).
- **The coach he would play for**: whether the program's coming head coach was his head coach last season
  (`dst_coach_followed`) or at any earlier team of his (`dst_coach_known_before`); whether the coming head coach was
  an offensive coordinator last season (`dst_next_coach_was_oc`, by name against the coordinators' table); and the
  program's SRS over the five seasons before, with last season's distance from it (`dst_prog_srs_*`).
- **Not built here:** translation of explosive plays and turnovers (the fit holds share and efficiency), and the
  program effect against a destination-blind projection, which uses outcomes and is built inside the search.
- **Built on a runner.** From this group on, the matrices are built by the `dev-cfb` workflow, not on the laptop. Its
  first job was to rebuild the catalog of the groups before this one: every name and every share filled matched the
  laptop's.

**Our own new signals (`nov`, CFBM-N).** Every column in this group is promised by an entry of the register,
`cfb/research/novel_signals.yml`, which states its football reason and its exact definition and was written before
the column was built or looked at. The code follows the definitions; a test holds the register and the group to the
same list of columns. None has been tested against an outcome: each is to be examined alone on development seasons,
and every report states how many entries the register holds and how many were examined, because a signal that
"works" is one of that many tries. The group reads the decision date (portal entries, the coming coach), so it is in
the February 1 file too. The record with a half-life (`nov_eff_halflife_*`) is for every skill-position player the
store has a row for; the rest are for players on a team last season, and the destination ones for players whose
portal entry names a program (with the hindsight the destination group carries).
