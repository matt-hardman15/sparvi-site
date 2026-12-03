# The 2025 season read before and after its conference championship games

*Written by `python -m cfb.research.early_reading` from the aggregate files in `cfb/research/output/` and `cfb/research/output/early_reading/`. Season 2025 only; no 2026 outcome is involved.*

Two readings of the same season with the same code: as of **2025-12-03** (878 finished games, the last on 2025-11-29) and as of **2025-12-08** (887 finished games, the last on 2025-12-06). The second is the reading the opening was first registered for.

## Each candidate through the opening's scoring

| Candidate | Rows, 2025-12-03 | Score | Lowest edge's low end | Result | Rows, 2025-12-08 | Score | Lowest edge's low end | Result |
|---|---|---|---|---|---|---|---|---|
| `profile` | 4,178 | 0.3695 | +0.0508 (`champion`) | passed | 4,187 | 0.3682 | +0.0505 (`champion`) | passed |
| `fit` | 753 | 0.4373 | -0.0065 (`share_before`) | not passed | 753 | 0.4373 | -0.0065 (`share_before`) | not passed |
| `share` | 7,556 | 0.5636 | +0.1676 (`translated`) | passed | 7,556 | 0.5635 | +0.1676 (`translated`) | passed |
| `stay` | 7,556 | 0.6040 | +0.1907 (`no_entry`) | passed | 7,556 | 0.6031 | +0.1896 (`no_entry`) | passed |

A candidate passes when the low end of the 90% interval of its edge is above zero against every baseline.

Identical at both dates: `fit`. The fit card's outcome is read as held on the day the code runs, not by date, so on a finished season the two readings are the same reading and this rehearsal cannot show what the title games change for it. The nearest evidence is the share-at-destination outcome below. At the opening itself the data on file is the data of that day.

Each reading is its own run: the candidates are fitted again on the runner it gets, and two runners have given scores a few ten-thousandths apart from the same inputs (the trials selected were the same). Where an outcome below is unchanged between the dates and the score still differs (`stay`), that difference is the runner's, not the date's.

## The outcomes themselves: the early reading against the finished season

| Outcome | Players | Rank correlation with the finished season, 2025-12-03 | Unchanged | Rank correlation, 2025-12-08 | Unchanged |
|---|---|---|---|---|---|
| Share of the team's work | 13,585 | 0.9965 | 89.1% | 0.9966 | 90.0% |
| Stayed with his team | 7,556 | 1.0000 | 100.0% | 1.0000 | 100.0% |
| Share at the destination (transfers) | 1,002 | 0.9979 | 62.0% | 0.9982 | 63.6% |

## The published versions, by their own registered tests

| Model | Rows, 2025-12-03 | Score | Rows, 2025-12-08 | Score |
|---|---|---|---|---|
| `cfb_player_profile` | 4,178 | 0.2944 | 4,187 | 0.2936 |
| `cfb_player_projection` | 5,545 | 0.4339 | 5,545 | 0.4340 |
| `cfb_system_fit` | 762 | 0.3190 | 762 | 0.3190 |

## How to read this

- One season. It says what the title games changed in 2025, not what they will change in another season.
- The title games add a game for a small share of teams; the outcomes are season-long shares and rates.
- Neither reading includes bowls or the playoff. The finished season is scored separately in both, and for 2026 it is the registered rescore.
