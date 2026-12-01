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
- **Head coaches only.** The source has no coordinators. A coach's record before a season starts in the first season
  held, so early seasons undercount it (`tcoach_hc_no_record_before`).
- **The source's team tables are for FBS teams**, apart from its SRS (FBS and FCS on one scale), records and talent.
  A talent or expected-wins figure of zero is the source having none, and is left missing.
- **Finished seasons only.** What the coming season looks like at his team on the decision date (the next head coach,
  departures, arrivals) is the destination group's.

**Next group** (row CFBM-1d): the destination.
