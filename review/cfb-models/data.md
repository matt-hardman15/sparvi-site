# CFB player models: the data pull (CFBM-D1, CFBM-D2)

*Written by `python -m cfb.research.data_report` from `cfb/research/output/probe.json` and `extra_tables.json`. Aggregates only: no row of the source's data is in this file or the repository.*

## What the probe found

119 requests were made by the probe (111 answered, 8 refused for a missing parameter). With the pull that followed, 1,008 calls were logged against the monthly quota.

**The pass and rush detail starts in 2025.** Depth of target, yards after catch, completion probability, run direction and line yards by player come back empty for every earlier season asked (2014, 2019, 2020, 2021, 2022, 2023, 2024). A feature for a decision before season t reads season t-1, so no development fold up to 2025 can train on these fields; the first season a model could be scored with them is the one after 2025, the vault season, with no earlier season to learn their weights from. They are pulled and recorded so the history starts now, and they are not candidates' inputs before the freeze.

Rows returned by season, for the endpoints asked in more than one season:

| Endpoint | 2014 | 2015 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|
| `/coaches/seasons` | 132 |  | 134 |  |  |  |  |  | 161 |  |
| `/conferences/changes` | 19 |  | 12 |  |  |  |  |  | 30 |  |
| `/draft/picks` |  | 256 |  | 255 |  |  |  |  |  | 257 |
| `/drives` | 22,491 |  |  |  |  |  |  |  | 38,890 |  |
| `/games/players (one week)` | 122 |  | 125 |  |  |  |  |  | 191 |  |
| `/games/teams (one week)` | 54 |  |  |  |  |  |  |  | 191 |  |
| `/passing/players/season` | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 819 |  |
| `/passing/plays (one week)` | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 7,375 |  |
| `/player/returning` | 125 |  | 130 |  |  |  |  |  | 134 |  |
| `/ratings/srs/expanded` | 253 |  | 257 |  |  |  |  |  | 266 |  |
| `/recruiting/groups` | 2,280 |  |  |  |  |  |  |  | 2,775 |  |
| `/rushing/players/season` | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 1,622 |  |
| `/rushing/plays (one week)` | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 8,438 |  |
| `/stats/game/advanced` | 1,698 |  |  |  |  |  |  |  | 3,316 |  |
| `/stats/game/havoc` | 558 |  |  |  |  |  |  |  | 2,250 |  |
| `/stats/season/advanced` | 128 |  | 130 |  |  |  |  |  | 136 |  |
| `/talent` | 0 | 232 | 231 |  |  |  |  |  | 134 |  |

Responses that stopped at a round count (a cap, so the endpoint cannot be pulled in bulk): `/plays/stats`.

Refused requests (each needs a team or a week, so it costs a call a week or more):

- `/coaches/tenures` with no parameters
- `/passing/players/games` with {'year': 2025}
- `/rushing/players/games` with {'year': 2025}
- `/ppa/players/games` with {'year': 2025}
- `/stats/player/success/game` with {'year': 2025}
- `/passing/teams/games` with {'year': 2025}
- `/rushing/teams/games` with {'year': 2025}
- `/coaches/tenures` with {'active': 'true'}

## Tables built

Seasons 2014 to 2025, from 920 cached responses. The current season is not requested: it is the sealed vault season until VAULT-1. Files are in `data/raw/cfb/extra/` (not committed), held to `contracts/cfb_extra_ingest.yml`, and recorded in the private snapshots with the date each became public.

| Table | What | Seasons | Rows | Columns | Public from |
|---|---|---|---|---|---|
| `all_teams` | Every program in every division with its classification that season | 2014-2025 | 8,094 | 22 | September 1 of the season |
| `box_players` | Player box scores, every division's games: one row per game, team, player and statistic (the source's text in `stat`, its number in `value`) | 2014-2025 | 5,202,338 | 14 | the day after the game's kickoff |
| `box_teams` | Team box scores: one row per game, team and statistic | 2014-2025 | 786,102 | 13 | the day after the game's kickoff |
| `coach_seasons` | Head coach seasons: record, splits, poll resume, ratings | 2014-2025 | 1,702 | 65 | January 31 after the season (end-of-season numbers) |
| `conference_changes` | Programs changing conference or division, by the year it takes effect | 2014-2025 | 273 | 12 | September 1 of the season |
| `core` | The source's opponent-relative efficiency rating (end of season) | 2016-2025 | 1,309 | 11 | January 31 after the season (end-of-season numbers) |
| `draft` | NFL draft picks in the draft after the season, with the college athlete id | 2014-2025 | 3,078 | 25 | May 1 after the season |
| `drives` | Drives: start, end, result, plays, yards | 2014-2025 | 319,144 | 30 | the day after the game's kickoff |
| `fpi` | FPI and its efficiencies (end of season) | 2014-2025 | 1,565 | 14 | January 31 after the season (end-of-season numbers) |
| `game_advanced` | Team advanced statistics by game (success, explosiveness, line yards, by down type) | 2014-2025 | 25,754 | 63 | the day after the game's kickoff |
| `game_havoc` | Havoc created and allowed by game | 2014-2025 | 19,607 | 23 | the day after the game's kickoff |
| `game_player_ppa` | The source's average predicted points added by player and game | 2014-2025 | 250,301 | 13 | the day after the game's kickoff |
| `game_ppa` | Team predicted points added by game | 2014-2025 | 19,361 | 20 | the day after the game's kickoff |
| `games_fcs` | Games involving an FCS team, regular season and postseason (the FBS games table holds FBS teams' games only) | 2014-2025 | 9,026 | 32 | the day after the game's kickoff |
| `passing_plays` | Pass attempts with passer and target ids, depth, direction, air yards, yards after catch, completion probability (FBS and FCS offenses) | 2025 | 98,147 | 42 | the day after the game's kickoff |
| `passing_season` | Passing detail by passer and season | 2025 | 819 | 194 | January 31 after the season (end-of-season numbers) |
| `passing_team` | Passing detail by team, offense and defense | 2025 | 136 | 381 | January 31 after the season (end-of-season numbers) |
| `player_success` | Success rate by player, passing and rushing | 2014-2025 | 32,116 | 12 | January 31 after the season (end-of-season numbers) |
| `punting_season` | Punting and punt returns by player and season | 2025 | 609 | 30 | January 31 after the season (end-of-season numbers) |
| `punting_team` | Punting detail by team | 2025 | 136 | 51 | January 31 after the season (end-of-season numbers) |
| `records` | Team records by split | 2014-2025 | 8,094 | 35 | January 31 after the season (end-of-season numbers) |
| `recruit_teams` | Recruiting class rank and points by team | 2014-2025 | 2,569 | 4 | February 15 of the class year, as for the recruits table |
| `recruits_juco` | Junior college recruits | 2014-2025 | 5,122 | 20 | February 15 of the class year, as for the recruits table |
| `returning` | The source's returning production by team | 2014-2025 | 1,555 | 15 | September 1 of the season |
| `roster_fcs` | FCS rosters | 2014-2025 | 59,290 | 17 | September 1 of the season |
| `rushing_plays` | Carries with rusher id, direction, rusher and team yards, sacks and kneels flagged | 2025 | 62,459 | 34 | the day after the game's kickoff |
| `rushing_season` | Rushing detail by rusher and season | 2025 | 1,622 | 89 | January 31 after the season (end-of-season numbers) |
| `rushing_team` | Rushing detail by team, offense and defense | 2025 | 136 | 175 | January 31 after the season (end-of-season numbers) |
| `srs` | Simple rating system, FBS and FCS programs on one scale | 2014-2025 (11) | 2,831 | 7 | January 31 after the season (end-of-season numbers) |
| `talent` | Team talent composite | 2015-2025 | 2,275 | 3 | December 1 of the season |
| `team_advanced` | Team advanced statistics by season | 2014-2025 | 1,566 | 82 | January 31 after the season (end-of-season numbers) |
| `team_ppa` | Team predicted points added by season | 2014-2025 | 1,566 | 21 | January 31 after the season (end-of-season numbers) |
| `team_stats` | Team season statistics, one row per statistic | 2014-2025 | 97,551 | 5 | January 31 after the season (end-of-season numbers) |

## Checks

1,654 checks, 0 failed (`python -m ingest.cfb.extra --check`): every file against the contract (columns, types, one row per key, no missing key), and three that the tables mean what the features will assume:

- **Box scores cover the schedule.** The lowest season is 2014: 867 of 868 completed FBS games have a player box score (99.9%).
- **Box-score player ids are the season tables' ids.** Receiving yards summed from box scores match the season table within 5% for every player with 100 or more yards in 11 of 12 seasons; the lowest is 2023 (1,619 of 1,723, 94.0%).
- **Draft picks link to rosters.** The lowest season is 2015: 221 of 246 picks from programs we hold a roster for carry an athlete id on that roster (89.8%).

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
