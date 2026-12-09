# The share model read in December, scored on 2025 (SHARE-EARLY)

*Written by `python -m cfb.research.share_early --report` from `cfb/research/output/share_early.json` and `share_early_table.json`. Season 2025 only; no outcome of the sealed season is involved.*

The share candidate's clean test scored predictions made as of May 1. The board reads the model in December. Here the registered procedure (40 trials, seed 1) is run as of 2024-12-03 (finished games on file through 2024-11-30), its three selected trials are kept as fitted models, and they score the 2025 season's rows as built on each date below, the way the board's daily job does. Season 2025 was a development season of the search, so the level of these scores is a development score's; what they support is December against May on the same season, and the model against the baselines on the same rows.

Trials selected as of 2024-12-03: [2, 17, 21]; on May 1: [2, 17, 21] (the same three). The May 1 reading rebuilt here scores 0.5631 on 7,556 players (the rehearsal on record: 0.5626).

## Rank correlation within position group

Each date is read twice: a portal entry's destination has no date in the source, so rows built for an early date hold commitments made later. The truth on the day lay between the two readings.

| Read as of | Destinations | Players | Model | Last season's share | Three seasons' share | Share adjusted for a move | Smallest edge (90% interval) | May 1, same players | Rank correlation with May 1 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 2024-12-03 | destinations as the source shows them now | 7,556 | 0.5215 | 0.3537 | 0.3414 | 0.3539 | +0.1675 (+0.1564 to +0.1783), share adjusted for a move | 0.5631 | 0.9615 |
| 2024-12-03 | no destination known | 7,556 | 0.5213 | 0.3537 | 0.3414 | 0.3537 | +0.1676 (+0.1567 to +0.1782), last season's share | 0.5631 | 0.9615 |
| 2024-12-08 | destinations as the source shows them now | 7,556 | 0.5216 | 0.3541 | 0.3417 | 0.3543 | +0.1673 (+0.1563 to +0.1781), share adjusted for a move | 0.5631 | 0.9618 |
| 2024-12-08 | no destination known | 7,556 | 0.5215 | 0.3541 | 0.3417 | 0.3541 | +0.1674 (+0.1566 to +0.1782), last season's share | 0.5631 | 0.9618 |
| 2024-12-20 | destinations as the source shows them now | 7,556 | 0.5241 | 0.3543 | 0.3419 | 0.3570 | +0.1671 (+0.1561 to +0.1779), share adjusted for a move | 0.5631 | 0.9640 |
| 2024-12-20 | no destination known | 7,556 | 0.5227 | 0.3543 | 0.3419 | 0.3543 | +0.1684 (+0.1575 to +0.1791), last season's share | 0.5631 | 0.9633 |
| 2025-01-15 | destinations as the source shows them now | 7,556 | 0.5384 | 0.3593 | 0.3465 | 0.3752 | +0.1631 (+0.1517 to +0.1742), share adjusted for a move | 0.5631 | 0.9746 |
| 2025-01-15 | no destination known | 7,556 | 0.5293 | 0.3593 | 0.3465 | 0.3593 | +0.1700 (+0.1591 to +0.1807), last season's share | 0.5631 | 0.9689 |
| May 1, 2025 | as filed by then | 7,556 | 0.5631 | 0.3595 | 0.3467 | 0.3814 | +0.1817 (+0.1694 to +0.1938), share adjusted for a move | | |

Of the players scored here, those in the portal by each date; and the entries filed by the date, at any position, that name a program in the source today:

| Read as of | Scored players in the portal | Entries at any position naming a program | Players not in the May 1 reading | May 1 players not in this one |
|---|---:|---:|---:|---:|
| 2024-12-03 | 13 | 8 | 0 | 0 |
| 2024-12-08 | 19 | 9 | 0 | 0 |
| 2024-12-20 | 213 | 410 | 0 | 0 |
| 2025-01-15 | 743 | 1,775 | 0 | 0 |

## The level: projected against what happened

Read as of 2024-12-03 (no destination known). A starter held at least the starter's share of his team's work last season (QB 50.0%, RB 35.0%, TE 20.0%, WR 20.0%); the rotation cut is QB 25.0%, RB 20.0%, TE 12.0%, WR 12.0%. Shares are means over players; a projected share averages over leaving, injury and losing the job, so it is compared both with everyone and with those who were on the same team the next season.

| Position | Role last season | Players | Last season | Projected | Actual | Stayed | Projected, who stayed | Actual, who stayed | Actual, who did not |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Quarterbacks | starter | 244 | 83.3% | 36.7% | 39.5% | 41.8% | 43.3% | 64.9% | 21.3% |
| Quarterbacks | rotation | 83 | 35.6% | 25.8% | 32.9% | 51.8% | 29.0% | 47.1% | 17.6% |
| Quarterbacks | other | 809 | 2.9% | 10.4% | 12.9% | 47.7% | 11.2% | 16.0% | 10.1% |
| Quarterbacks | all | 1,136 | 22.5% | 17.2% | 20.1% | 46.7% | 18.8% | 27.9% | 13.2% |
| Running backs | starter | 182 | 47.5% | 20.0% | 15.0% | 26.4% | 25.8% | 34.8% | 7.8% |
| Running backs | rotation | 215 | 26.7% | 15.9% | 16.0% | 47.9% | 18.6% | 25.2% | 7.5% |
| Running backs | other | 1,418 | 3.5% | 5.8% | 7.2% | 58.2% | 6.2% | 8.8% | 5.0% |
| Running backs | all | 1,815 | 10.7% | 8.4% | 9.0% | 53.8% | 8.5% | 11.8% | 5.8% |
| Wide receivers | starter | 63 | 23.6% | 8.8% | 11.1% | 28.6% | 10.8% | 21.8% | 6.9% |
| Wide receivers | rotation | 274 | 15.2% | 7.1% | 8.0% | 31.0% | 9.0% | 17.6% | 3.7% |
| Wide receivers | other | 2,825 | 2.2% | 2.8% | 3.8% | 52.3% | 3.1% | 5.1% | 2.5% |
| Wide receivers | all | 3,162 | 3.8% | 3.3% | 4.3% | 50.0% | 3.5% | 5.9% | 2.8% |
| Tight ends | rotation | 21 | 14.0% | 6.4% | 8.2% | 33.3% | n/a | n/a | 5.2% |
| Tight ends | other | 1,416 | 1.5% | 1.6% | 1.9% | 53.6% | 1.7% | 2.7% | 1.1% |
| Tight ends | all | 1,443 | 1.8% | 1.7% | 2.0% | 53.1% | 1.7% | 2.8% | 1.2% |

## The order inside a room

What the page shows: a program's room at a position, its first 8 players by projected share. Rooms are FBS programs' (134 programs), drawn from players not in the portal by the date, with 3 players or more. The rank correlation is taken inside each room and averaged with a room's players as its weight; the interval resamples rooms.

| Read as of | Destinations | Position | Rooms | Model | Last season's share | Edge (90% interval) | Listed first led the room | Last season's leader led it | Listed first: projected | Listed first: actual | Listed first who stayed: projected | actual |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2024-12-03 | destinations as the source shows them now | Quarterbacks | 134 | 0.553 | 0.417 | +0.136 (+0.096 to +0.177) | 57.5% | 42.5% | 43.4% | 54.2% | 45.4% | 68.0% |
| 2024-12-03 | destinations as the source shows them now | Running backs | 134 | 0.531 | 0.327 | +0.204 (+0.169 to +0.239) | 38.8% | 28.4% | 22.9% | 21.0% | 22.9% | 28.4% |
| 2024-12-03 | destinations as the source shows them now | Wide receivers | 134 | 0.382 | 0.133 | +0.249 (+0.204 to +0.293) | 38.1% | 22.4% | 9.4% | 12.8% | 9.6% | 17.4% |
| 2024-12-03 | destinations as the source shows them now | Tight ends | 134 | 0.429 | 0.292 | +0.137 (+0.099 to +0.175) | 40.3% | 27.6% | 4.1% | 5.3% | 4.0% | 7.4% |
| 2024-12-03 | no destination known | Quarterbacks | 134 | 0.552 | 0.417 | +0.135 (+0.095 to +0.175) | 57.5% | 42.5% | 43.4% | 54.2% | 45.4% | 68.0% |
| 2024-12-03 | no destination known | Running backs | 134 | 0.534 | 0.327 | +0.207 (+0.172 to +0.243) | 39.6% | 28.4% | 22.8% | 21.2% | 22.7% | 28.3% |
| 2024-12-03 | no destination known | Wide receivers | 134 | 0.382 | 0.133 | +0.249 (+0.205 to +0.293) | 37.3% | 22.4% | 9.4% | 12.7% | 9.6% | 17.5% |
| 2024-12-03 | no destination known | Tight ends | 134 | 0.429 | 0.292 | +0.137 (+0.099 to +0.175) | 40.3% | 27.6% | 4.1% | 5.3% | 4.0% | 7.4% |
| 2024-12-08 | destinations as the source shows them now | Quarterbacks | 134 | 0.556 | 0.420 | +0.137 (+0.096 to +0.177) | 57.5% | 42.5% | 43.4% | 54.2% | 45.5% | 68.0% |
| 2024-12-08 | destinations as the source shows them now | Running backs | 134 | 0.533 | 0.329 | +0.204 (+0.169 to +0.238) | 38.8% | 28.4% | 22.8% | 21.0% | 23.0% | 28.8% |
| 2024-12-08 | destinations as the source shows them now | Wide receivers | 134 | 0.384 | 0.136 | +0.248 (+0.204 to +0.292) | 38.1% | 22.4% | 9.4% | 12.8% | 9.6% | 17.4% |
| 2024-12-08 | destinations as the source shows them now | Tight ends | 134 | 0.433 | 0.294 | +0.140 (+0.102 to +0.177) | 39.6% | 28.4% | 4.2% | 5.3% | 4.1% | 7.3% |
| 2024-12-08 | no destination known | Quarterbacks | 134 | 0.555 | 0.420 | +0.135 (+0.095 to +0.175) | 57.5% | 42.5% | 43.4% | 54.2% | 45.5% | 68.0% |
| 2024-12-08 | no destination known | Running backs | 134 | 0.535 | 0.329 | +0.206 (+0.171 to +0.242) | 39.6% | 28.4% | 22.8% | 21.2% | 22.8% | 28.8% |
| 2024-12-08 | no destination known | Wide receivers | 134 | 0.384 | 0.136 | +0.248 (+0.204 to +0.292) | 37.3% | 22.4% | 9.4% | 12.7% | 9.6% | 17.5% |
| 2024-12-08 | no destination known | Tight ends | 134 | 0.433 | 0.294 | +0.140 (+0.102 to +0.177) | 39.6% | 28.4% | 4.2% | 5.3% | 4.1% | 7.3% |
| 2024-12-20 | destinations as the source shows them now | Quarterbacks | 133 | 0.546 | 0.408 | +0.138 (+0.091 to +0.184) | 57.9% | 42.9% | 40.8% | 52.2% | 43.3% | 65.0% |
| 2024-12-20 | destinations as the source shows them now | Running backs | 134 | 0.533 | 0.329 | +0.205 (+0.170 to +0.239) | 43.3% | 31.3% | 22.1% | 21.1% | 22.5% | 28.5% |
| 2024-12-20 | destinations as the source shows them now | Wide receivers | 134 | 0.371 | 0.120 | +0.251 (+0.209 to +0.292) | 38.1% | 23.1% | 8.9% | 12.3% | 9.1% | 16.7% |
| 2024-12-20 | destinations as the source shows them now | Tight ends | 133 | 0.437 | 0.295 | +0.141 (+0.102 to +0.179) | 42.9% | 29.3% | 4.0% | 5.2% | 4.0% | 7.5% |
| 2024-12-20 | no destination known | Quarterbacks | 133 | 0.549 | 0.408 | +0.141 (+0.095 to +0.188) | 57.9% | 42.9% | 41.4% | 52.2% | 43.9% | 65.0% |
| 2024-12-20 | no destination known | Running backs | 134 | 0.535 | 0.329 | +0.207 (+0.172 to +0.242) | 43.3% | 31.3% | 22.3% | 21.1% | 22.7% | 28.5% |
| 2024-12-20 | no destination known | Wide receivers | 134 | 0.371 | 0.120 | +0.251 (+0.209 to +0.293) | 37.3% | 23.1% | 9.0% | 12.3% | 9.2% | 16.8% |
| 2024-12-20 | no destination known | Tight ends | 133 | 0.437 | 0.295 | +0.141 (+0.102 to +0.179) | 42.9% | 29.3% | 4.0% | 5.2% | 4.0% | 7.5% |
| 2025-01-15 | destinations as the source shows them now | Quarterbacks | 126 | 0.598 | 0.476 | +0.122 (+0.072 to +0.176) | 64.3% | 48.4% | 37.9% | 50.7% | 41.0% | 61.5% |
| 2025-01-15 | destinations as the source shows them now | Running backs | 134 | 0.532 | 0.327 | +0.205 (+0.168 to +0.240) | 47.0% | 33.6% | 20.6% | 19.8% | 20.9% | 26.6% |
| 2025-01-15 | destinations as the source shows them now | Wide receivers | 134 | 0.387 | 0.122 | +0.265 (+0.218 to +0.310) | 36.6% | 22.4% | 8.2% | 11.2% | 8.5% | 15.7% |
| 2025-01-15 | destinations as the source shows them now | Tight ends | 131 | 0.449 | 0.299 | +0.149 (+0.109 to +0.188) | 39.7% | 28.2% | 3.7% | 4.8% | 3.9% | 7.0% |
| 2025-01-15 | no destination known | Quarterbacks | 126 | 0.594 | 0.476 | +0.118 (+0.069 to +0.170) | 63.5% | 48.4% | 39.2% | 50.7% | 42.6% | 62.2% |
| 2025-01-15 | no destination known | Running backs | 134 | 0.527 | 0.327 | +0.201 (+0.164 to +0.236) | 47.0% | 33.6% | 21.1% | 19.8% | 21.4% | 26.8% |
| 2025-01-15 | no destination known | Wide receivers | 134 | 0.390 | 0.121 | +0.269 (+0.222 to +0.314) | 36.6% | 22.4% | 8.5% | 11.2% | 8.8% | 15.5% |
| 2025-01-15 | no destination known | Tight ends | 131 | 0.448 | 0.299 | +0.149 (+0.108 to +0.188) | 39.7% | 28.2% | 3.8% | 4.8% | 3.9% | 7.0% |

## The 80% range

The table from earlier seasons is the search's errors on 2022 to 2024 (22,797 players; inside those seasons, each against a table from the others, the range held 78.3%). The published table also learned from the May 1 reading of 2025, so its column is not a clean check on this season.

| Read as of | Destinations | Table from earlier seasons: held | starters | mean width | Published table: held | starters | mean width |
|---|---|---:|---:|---:|---:|---:|---:|
| 2024-12-03 | destinations as the source shows them now | 74.5% | 66.7% | 15.2% | 76.5% | 67.7% | 15.9% |
| 2024-12-03 | no destination known | 74.5% | 66.7% | 15.2% | 76.4% | 67.7% | 15.9% |
| 2024-12-08 | destinations as the source shows them now | 74.5% | 66.7% | 15.2% | 76.5% | 67.3% | 15.9% |
| 2024-12-08 | no destination known | 74.5% | 66.7% | 15.2% | 76.4% | 67.3% | 15.9% |
| 2024-12-20 | destinations as the source shows them now | 74.7% | 67.6% | 15.3% | 76.8% | 68.8% | 16.0% |
| 2024-12-20 | no destination known | 74.6% | 67.6% | 15.3% | 76.5% | 68.4% | 16.0% |
| 2025-01-15 | destinations as the source shows them now | 75.6% | 69.5% | 15.5% | 77.7% | 70.1% | 16.2% |
| 2025-01-15 | no destination known | 75.2% | 67.9% | 15.6% | 77.1% | 69.1% | 16.3% |
| May 1, 2025 | as filed by then | 76.7% | 71.4% | 15.7% | 78.6% | 71.0% | 16.4% |
