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

**Next groups** (rows CFBM-1b to 1d): who he is and the source's own season tables; the context he produced in; the
destination. Each registers itself with the store and appears in this report when it lands.
