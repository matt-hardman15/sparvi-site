## What the tables are for, and how each is kept honest

*From here on the text is written by hand; it holds no result.*

**The player's own record.** `box_players` is the largest addition: a line for every player in every game, every
division, back to the first season held. It gives games played and missed, starts and stops inside a season, role by
game, and production for the players the play-text parse never names: defenders (tackles, sacks, pass breakups,
interceptions, from the season the source starts carrying them), returners, kickers and punters. It also gives FCS
players a real record before they move up, which the profile's FBS-only events could not. `game_player_ppa` and
`player_success` are the source's own values by game and season, as second opinions on what we compute from plays.

**The context he produced in.** `game_advanced`, `game_havoc`, `game_ppa`, `box_teams` and `drives` describe each
team's offense and defense game by game (line yards, stuff rate, success by down type, havoc allowed, pace), so line
quality, quarterback environment and opponent quality can be built as of any date, not as season totals. The season
tables (`team_advanced`, `team_stats`, `team_ppa`, `fpi`, `core`) are the same as end-of-season numbers.

**Level.** `srs` puts FCS and FBS programs on one scale; `all_teams`, `games_fcs`, `roster_fcs` and
`conference_changes` give every program's division by season, FCS schedules and results, FCS rosters with size, and
programs that changed level themselves. These are what a level-change translation needs.

**Who he is, and what happened next.** `recruits_juco` adds junior college signees to the high school class we hold.
`talent` and `recruit_teams` describe the roster he competes with. `draft` is an outcome we do not define ourselves,
and the reason some players leave.

**Dates.** Every file is the source's current value for a past season, not a record of what it said then. Each table
takes the date its content was public by, in the last column of the table above, and a research read before that date
returns nothing. Three are deliberately late:

- `returning` is computed by the source from the final roster, so it knows who left in the spring. It is treated as
  public on September 1 of the season it describes: a winter decision about that season cannot read it. Our own
  opening, computed as of the decision date, stays the input of record.
- `coach_seasons` leaves out the coach's draft picks after the season; the rest is public at the end of the season.
- `talent` is published in the autumn; it is treated as public on December 1.

Recruiting ratings and ranks (`recruits_juco`, `recruit_teams`) are final values, like the recruits table: flagged in
Phase 0 as favouring nobody in particular, and not correctable from this source.

**Not built, with the reason.**

- `/recruiting/groups`: it returns several unlabeled rows for one team and position group. The recruits file holds
  every signee it is summed from, so the same numbers are built from that.
- `/coaches/tenures`: a call a team. Hire dates are already in the coaches table.
- `/plays/stats` (play-level defensive credit): capped a call, a call a game.
- Weekly Elo and the source's weekly ratings: our own power rating supplies team strength as of any date.
- Game-level passing and rushing detail by player and team: the same fields as the pass and rush plays, which are
  pulled, and empty before the same season.
