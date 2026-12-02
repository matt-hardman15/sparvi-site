# CFB player models: the profile search

*Written by `python -m cfb.research.search_run profile` from `cfb/research/output/search_profile.json`. Aggregates only.*

**60 trials** drawn from space `v1` (seed 1), on 55,218 rows (5,137 players, 33 segments, outcome seasons 2016 to 2025). Each trial predicts every season from the seasons before it. For each test season the trials are ranked on the 2 seasons before it and the best 3 are averaged, so no test season's result comes from a choice that saw it.

## The result

Trials are ranked on the **within-segment** measure. On test seasons 2022 to 2025 (27,482 rows, 2,980 players), the selected procedure's rank correlation with the outcome is **0.365 within segment** (telling players apart inside a segment and season) and 0.381 pooled (which also rewards knowing which segment runs higher).

| Against | Within segment | Edge | 90% interval | Pooled | Edge | 90% interval | Clear of the seed spread |
|---|---|---|---|---|---|---|---|
| `champion` | 0.329 | +0.0361 | +0.0252 to +0.0445 | 0.331 | +0.0505 | +0.0408 to +0.0600 | yes |
| `last_season` | 0.277 | +0.0887 | +0.0748 to +0.1014 | 0.281 | +0.1007 | +0.0880 to +0.1129 | yes |
| `three_season` | 0.285 | +0.0798 | +0.0687 to +0.0910 | 0.289 | +0.0922 | +0.0800 to +0.1054 | yes |

By test season, on the ranking measure: 2022 0.304, 2023 0.355, 2024 0.376, 2025 0.404.

## How much of that is luck

- **Other seeds.** The same search with other trials drawn: 0.365, 0.364, 0.366 (seeds 1, 2, 3; the ranking measure). The spread is 0.0019; an edge smaller than that is a tie.
- **Shuffled outcomes.** The whole procedure on outcomes moved among players of the same season and segment finds **-0.004 within segment** and +0.048 pooled. Within segment there is nothing left to find, so that figure should be near zero; the pooled one keeps whatever the segments' own averages give away, which is why it is not the measure to rank on where it is far from zero.
- **Peeking.** The best single trial chosen with the test seasons in view scores 0.377 on the ranking measure, against 0.365 for the selected procedure, chosen blind. The gap (+0.012) is what peeking would have overstated.
- **Probability the search overfit.** 0.00 over 12,870 ways of splitting 16 blocks in half (60 trials): how often the trial that is best on one half is below the median on the other. Near one half means the ranking of trials is luck.

## What the selected trials have in common

Across the test seasons, 12 selections. Family: ridge 10, gbm 2. a model a segment 8, one model 4. Feature groups beside the core: `history` 10, `mates` 10, `detail` 9, `role` 9, `team` 9, `who` 9, `novel` 7, `move` 4.

| Group | Columns |
|---|---|
| `core` | 1 |
| `detail` | 4 |
| `history` | 5 |
| `mates` | 3 |
| `move` | 5 |
| `novel` | 3 |
| `role` | 4 |
| `team` | 5 |
| `who` | 6 |

## Limits

- These seasons have been seen before. This chooses a procedure to freeze; the sealed season tests it.
- The procedure is the candidate: the ranking rule and the space, not the trials it happened to pick here.
- A row is a player who had the opportunities in both seasons: how well he plays if he plays.
