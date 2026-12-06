# CFB player models: how reliable the inputs are

*Written by `python -m cfb.research.reliability` from `cfb/research/output/reliability.json`. Aggregates only.*

Before the search, three questions of every column of every season block, within position group: is the spread between players real or the luck of which plays happened (**reliability**: the block made from each half of a season's games, the halves correlated and stepped up to a full season); does it last (**stability**: this season against the one before, same player); and how many independent things a group of features holds (**redundancy**).

Reliability from seasons 2021 to 2025; stability from 2019 to 2025, each against the season before. A correlation needs 40 players (or teams) with a value on both sides. **1,473 columns** in 22 blocks; 340 come from season tables and cannot be split into halves.

## By block

The median over a block's columns and position groups, and the share of its measured columns under one half: a column under one half is more luck than player.

| Block | What it holds | Columns | Reliability (median) | Under 0.5 | Stability (median) |
|---|---|---|---|---|---|
| `box` | Season totals, longest plays, and totals per game played | 84 | 0.42 | 58% | 0.20 |
| `cline` | The line in the games he played, weighted by his carries or dropbacks; the other backs behind the same line | 42 | 0.40 | 84% | 0.22 |
| `cmates` | His place among teammates for each kind of opportunity, their efficiency without him, and the room | 85 | 0.68 | 27% | 0.30 |
| `cqb` | A receiver's passers on their other throws; a passer's receivers on their other targets | 19 | 0.51 | 42% | 0.24 |
| `csched` | The defenses he faced, weighted by his own opportunities, and against what his team's plays of that kind faced | 24 | 0.70 | 39% | 0.39 |
| `games` | Games played and missed, against the team's games that have a box score; how much of its schedule that is | 14 | 0.28 | 59% | 0.32 |
| `gppa` | The source's predicted points added game by game | 22 | 0.25 | 83% | 0.14 |
| `ppa` | The source's predicted points added, average and total | 16 |  |  | 0.18 |
| `prof` | Every profile component six ways | 247 | 0.53 | 48% | 0.34 |
| `role` | Share of the team's dropbacks, carries and targets, game by game | 57 | 0.70 | 13% | 0.36 |
| `split` | Opportunities, EPA, success rate and yards per opportunity in each situation | 288 | 0.19 | 80% | 0.11 |
| `stats` | The season statistics table, every category and statistic | 54 |  |  | 0.29 |
| `succ` | The source's success rates with their plays | 6 |  |  | 0.41 |
| `tcoach` | The head coach that season: seasons at the program, a first season, a change during it, his record before | 10 |  |  | 0.25 |
| `tcoord` | The offensive coordinator that season: seasons at the program, a new one, where he coordinated before | 7 |  |  | 0.31 |
| `tline` | The line: the source's line numbers by game, raw and adjusted for the fronts faced; pressure allowed; the linemen | 53 | 0.56 | 27% | 0.43 |
| `tm` | The offense and the defense from the plays, raw and opponent-adjusted; shares, rooms, style, drives, schedule | 146 | 0.55 | 38% | 0.37 |
| `tsrc` | The source's team tables: advanced statistics, predicted points, statistics per game, ratings, record, class | 212 |  |  | 0.34 |
| `tuse` | How the program spreads each kind of opportunity over position groups, and over the players inside a group | 28 | 0.71 | 14% | 0.21 |
| `usage` | The source's usage rates | 8 |  |  | 0.44 |
| `vol` | Game-to-game spread of efficiency and yards | 45 | 0.29 | 80% | 0.14 |
| `wepa` | The source's opponent-adjusted value by kind, with its plays | 6 |  |  | 0.31 |

## The profile's components

Each component as the profile publishes it (opponent-adjusted and shrunk) beside its raw value: how reliable within a season and how well it lasts to the next. The reading said volume and style persist and per-opportunity efficiency, touchdowns and turnovers least; this is that claim in our own data.

| Component | Position | Reliability, shrunk | Reliability, raw | Stability, shrunk | Stability, raw |
|---|---|---|---|---|---|
| `qb_rush_share` | QB | 0.81 | 0.81 | 0.50 | 0.50 |
| `rb_carry_share` | RB | 0.88 | 0.88 | 0.47 | 0.47 |
| `rec_target_share` | WR | 0.81 | 0.81 | 0.45 | 0.45 |
| `rec_catch_tp` | WR | 0.78 | 0.78 | 0.43 | 0.43 |
| `rec_target_share` | TE | 0.71 | 0.71 | 0.43 | 0.43 |
| `rec_yptp` | WR | 0.72 | 0.72 | 0.41 | 0.41 |
| `rb_target_share` | RB | 0.67 | 0.67 | 0.39 | 0.39 |
| `rec_epa_tp` | WR | 0.69 | 0.68 | 0.39 | 0.39 |
| `rec_yptp` | TE | 0.56 | 0.60 | 0.39 | 0.41 |
| `qb_dropback_share` | QB | 0.70 | 0.70 | 0.38 | 0.38 |
| `rb_rec_yptp` | RB | 0.57 | 0.54 | 0.36 | 0.34 |
| `rec_catch_tp` | TE | 0.63 | 0.64 | 0.36 | 0.38 |
| `qb_success` | QB | 0.54 | 0.38 | 0.34 | 0.21 |
| `rec_epa_tp` | TE | 0.52 | 0.54 | 0.33 | 0.32 |
| `qb_sack` | QB | 0.52 | 0.41 | 0.31 | 0.15 |
| `qb_epa` | QB | 0.47 | 0.35 | 0.30 | 0.16 |
| `qb_ypa` | QB | 0.49 | 0.36 | 0.28 | 0.20 |
| `qb_comp` | QB | 0.50 | 0.41 | 0.28 | 0.19 |
| `qb_rush_explosive` | QB | 0.31 | 0.28 | 0.28 | 0.22 |
| `qb_early` | QB | 0.42 | 0.30 | 0.27 | 0.19 |
| `qb_rush_epa` | QB | 0.31 | 0.19 | 0.27 | 0.17 |
| `rb_success` | RB | 0.38 | 0.28 | 0.26 | 0.13 |
| `rec_ypr` | WR | 0.40 | 0.36 | 0.23 | 0.19 |
| `qb_td` | QB | 0.36 | 0.30 | 0.23 | 0.14 |
| `rb_ypc` | RB | 0.33 | 0.31 | 0.23 | 0.18 |
| `qb_explosive` | QB | 0.42 | 0.31 | 0.23 | 0.17 |
| `rb_epa` | RB | 0.35 | 0.27 | 0.22 | 0.17 |
| `rb_stuff` | RB | 0.31 | 0.22 | 0.19 | 0.09 |
| `rb_run10` | RB | 0.29 | 0.29 | 0.19 | 0.15 |
| `qb_third` | QB | 0.34 | 0.25 | 0.18 | 0.14 |
| `rec_catch` | WR | 0.34 | 0.28 | 0.17 | 0.12 |
| `rec_ypt` | WR | 0.29 | 0.28 | 0.16 | 0.13 |
| `rb_goal_line` | RB | 0.34 | 0.42 | 0.15 | 0.20 |
| `rec_ypt` | TE | 0.26 | 0.27 | 0.15 | 0.14 |
| `rec_success` | WR | 0.31 | 0.18 | 0.15 | 0.09 |
| `rec_ypr` | TE | 0.27 | 0.32 | 0.14 | 0.17 |
| `qb_long` | QB | 0.16 | 0.15 | 0.14 | 0.09 |
| `rb_run20` | RB | 0.20 | 0.35 | 0.13 | 0.19 |
| `rec_explosive` | WR | 0.26 | 0.31 | 0.13 | 0.12 |
| `rec_td` | WR | 0.18 | 0.35 | 0.13 | 0.16 |
| `rec_epa` | WR | 0.29 | 0.26 | 0.13 | 0.10 |
| `rec_explosive` | TE | 0.18 | 0.32 | 0.12 | 0.17 |
| `rec_success` | TE | 0.21 | 0.12 | 0.12 | 0.06 |
| `rb_rec_epa` | RB | 0.12 | 0.10 | 0.12 | 0.08 |
| `qb_int` | QB | 0.15 | 0.14 | 0.11 | 0.01 |
| `rec_epa` | TE | 0.21 | 0.17 | 0.10 | 0.08 |
| `rec_redzone_share` | TE | 0.16 | 0.17 | 0.09 | 0.07 |
| `rec_third_share` | WR | 0.21 | 0.17 | 0.09 | 0.06 |
| `rec_third` | WR | 0.13 | 0.07 | 0.08 | 0.06 |
| `rec_td` | TE | 0.16 | 0.24 | 0.08 | 0.07 |
| `rec_third_share` | TE | 0.17 | 0.19 | 0.08 | 0.07 |
| `rec_redzone_share` | WR | 0.16 | 0.24 | 0.07 | 0.12 |
| `qb_redzone` | QB | 0.01 | 0.08 | 0.05 | -0.01 |
| `rec_third` | TE | 0.09 | 0.13 | 0.05 | 0.02 |
| `rec_catch` | TE | 0.22 | 0.16 | 0.04 | 0.05 |
| `rb_short` | RB | 0.03 | 0.01 | 0.03 | 0.03 |

## The least reliable columns

The thirty measured columns with the lowest reliability (with at least twice the minimum count behind them). Candidates to shrink harder or to leave out of a search space; nothing is removed by this report.

| Block | Column | Position | Reliability | Stability | Players behind it |
|---|---|---|---|---|---|
| `games` | `games_team_schedule` | TE | -6.49 | 0.39 | 2,817 |
| `games` | `games_team_schedule` | WR | -6.45 | 0.39 | 8,039 |
| `games` | `games_team_schedule` | RB | -6.45 | 0.41 | 5,352 |
| `games` | `games_team_schedule` | QB | -6.36 | 0.41 | 2,790 |
| `games` | `games_team_games` | TE | -5.53 | 0.42 | 2,817 |
| `tm` | `tm_sched_games` | team | -5.25 | 0.47 | 1,202 |
| `tm` | `tm_games` | team | -5.25 | 0.47 | 1,202 |
| `games` | `games_team_games` | WR | -5.15 | 0.44 | 8,039 |
| `games` | `games_team_games` | RB | -5.01 | 0.46 | 5,352 |
| `games` | `games_team_games` | QB | -4.56 | 0.47 | 2,790 |
| `tm` | `tm_sched_home` | team | -2.04 | 0.58 | 1,202 |
| `tm` | `tm_off_games` | team | -1.78 | 0.66 | 1,201 |
| `tline` | `tline_line_games` | team | -1.77 | 0.66 | 1,201 |
| `tm` | `tm_def_games` | team | -1.74 | 0.66 | 1,202 |
| `tm` | `tm_def_plays` | team | -1.09 | 0.59 | 1,202 |
| `tline` | `tline_pressure_games` | team | -1.05 | 0.73 | 741 |
| `tm` | `tm_off_plays` | team | -0.70 | 0.62 | 1,201 |
| `games` | `games_missed_after_first` | RB | -0.29 | 0.16 | 5,352 |
| `games` | `games_missed_after_first` | WR | -0.23 | 0.09 | 8,039 |
| `split` | `split_target_short_yardage_success` | WR | -0.20 | 0.06 | 523 |
| `games` | `games_missed_after_first` | QB | -0.20 | 0.08 | 2,790 |
| `cmates` | `cmates_carry_mates_n` | WR | -0.19 | 0.44 | 1,339 |
| `split` | `split_target_short_yardage_epa` | WR | -0.15 | 0.05 | 522 |
| `split` | `split_target_short_yardage_yards` | WR | -0.15 | 0.09 | 523 |
| `games` | `games_postseason` | RB | -0.14 | 0.24 | 5,352 |
| `games` | `games_postseason` | WR | -0.14 | 0.25 | 8,039 |
| `cmates` | `cmates_carry_mates_n` | QB | -0.14 | 0.45 | 1,997 |
| `split` | `split_carry_season_half1_success` | WR | -0.11 | 0.00 | 577 |
| `games` | `games_missed_after_first` | TE | -0.11 | 0.08 | 2,817 |
| `games` | `games_postseason` | TE | -0.10 | 0.20 | 2,817 |

## Redundancy

From the feature matrix for target season 2025 (players on a roster the season before). "Columns" counts those at least 50% filled for the position; "effective" is how many independent columns they amount to. The store's thousands of columns are far fewer signals than that.

| Feature group | QB: columns | QB: effective | RB: columns | RB: effective | WR: columns | WR: effective | TE: columns | TE: effective |
|---|---|---|---|---|---|---|---|---|
| `ctx` | 1,044 | 33 | 1,025 | 32 | 971 | 30 | 1,186 | 30 |
| `dst` | 0 |  | 0 |  | 0 |  | 0 |  |
| `home` | 58 | 13 | 55 | 12 | 46 | 11 | 40 | 11 |
| `nov` | 11 | 4 | 8 | 3 | 6 | 2 | 6 | 2 |
| `own` | 375 | 13 | 484 | 20 | 344 | 13 | 260 | 13 |
| `src` | 64 | 6 | 63 | 7 | 40 | 5 | 30 | 4 |
| `who` | 43 | 10 | 38 | 9 | 37 | 9 | 38 | 10 |
| **all groups together** | 1,595 | 41 | 1,673 | 47 | 1,444 | 41 | 1,560 | 41 |

## Limits

- Halves by game id are two random halves of a schedule, not two samples of the same opponents; a number that depends on who was played is a little less reliable by this measure than it would be against a fixed schedule.
- A count (plays, attempts) is reliable by construction: both halves of a starter's season are large. Reliability says a number separates players, not that it is useful.
- Stability mixes a player's own change with his team's and his role's. A number can be reliable within a season and unstable across seasons for good reasons (a new quarterback, a new scheme).
- Columns from season tables (the source's ratings, recruiting, rosters) have no reliability figure here; their stability is reported.
- These are finished seasons that have been looked at before. Nothing here is a test of a model.
