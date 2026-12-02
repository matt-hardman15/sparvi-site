# CFB player models: the stay search

*Written by `python -m cfb.research.search_run stay` from `cfb/research/output/search_stay.json`. Aggregates only.*

**40 trials** drawn from space `v1` (seed 1), on 53,073 rows (22,581 players, 4 segments, outcome seasons 2018 to 2025). Each trial predicts every season from the seasons before it. For each test season the trials are ranked on the 2 seasons before it and the best 3 are averaged, so no test season's result comes from a choice that saw it.

## The result

Trials are ranked on the **within-segment** measure. On test seasons 2022 to 2025 (30,353 rows, 15,294 players), the selected procedure's rank correlation with the outcome is **0.550 within segment** (telling players apart inside a segment and season) and 0.520 pooled (which also rewards knowing which segment runs higher).

| Against | Within segment | Edge | 90% interval | Pooled | Edge | 90% interval | Clear of the seed spread |
|---|---|---|---|---|---|---|---|
| `eligibility` | 0.092 | +0.4579 | +0.4475 to +0.4670 | 0.089 | +0.4314 | +0.4213 to +0.4413 | yes |
| `no_entry` | 0.365 | +0.1848 | +0.1774 to +0.1914 | 0.367 | +0.1535 | +0.1469 to +0.1599 | yes |

By test season, on the ranking measure: 2022 0.561, 2023 0.459, 2024 0.603, 2025 0.604.

## How much of that is luck

- **Other seeds.** The same search with other trials drawn: 0.550, 0.548, 0.543 (seeds 1, 2, 3; the ranking measure). The spread is 0.0071; an edge smaller than that is a tie.
- **Shuffled outcomes.** The whole procedure on outcomes moved among players of the same season and segment finds **-0.009 within segment** and -0.010 pooled. Within segment there is nothing left to find, so that figure should be near zero; the pooled one keeps whatever the segments' own averages give away, which is why it is not the measure to rank on where it is far from zero.
- **Peeking.** The best single trial chosen with the test seasons in view scores 0.551 on the ranking measure, against 0.550 for the selected procedure, chosen blind. The gap (+0.001) is what peeking would have overstated.
- **Probability the search overfit.** 0.00 over 12,870 ways of splitting 16 blocks in half (40 trials): how often the trial that is best on one half is below the median on the other. Near one half means the ranking of trials is luck.

## What the selected trials have in common

Across the test seasons, 12 selections. Family: gbm 12. one model 12. Feature groups beside the core: `ctx_tcoach` 12, `who` 12, `ctx_cline` 11, `own_vol` 11, `own_games` 10, `own_prof` 10, `ctx_cqb` 10, `own_box` 10, `src_usage` 9, `src_ppa` 9, `ctx_csched` 8, `ctx_tuse` 8, `ctx_tline` 7, `src_succ` 7, `own_split` 7, `ctx` 6, `ctx_tcoord` 6, `ctx_tm` 6, `ctx_cmates` 5, `home` 5, `src_stats` 5, `src_gppa` 5, `ctx_tsrc` 5, `own_role` 4, `src_wepa` 4.

| Group | Columns |
|---|---|
| `core` | 4 |
| `ctx` | 2 |
| `ctx_cline` | 126 |
| `ctx_cmates` | 255 |
| `ctx_cqb` | 57 |
| `ctx_csched` | 72 |
| `ctx_tcoach` | 30 |
| `ctx_tcoord` | 21 |
| `ctx_tline` | 161 |
| `ctx_tm` | 447 |
| `ctx_tsrc` | 636 |
| `ctx_tuse` | 84 |
| `home` | 80 |
| `own_box` | 375 |
| `own_games` | 47 |
| `own_prof` | 951 |
| `own_role` | 186 |
| `own_split` | 864 |
| `own_vol` | 141 |
| `src_gppa` | 68 |
| `src_ppa` | 50 |
| `src_stats` | 162 |
| `src_succ` | 18 |
| `src_usage` | 27 |
| `src_wepa` | 14 |
| `who` | 55 |

## Limits

- These seasons have been seen before. This chooses a procedure to freeze; the sealed season tests it.
- The procedure is the candidate: the ranking rule and the space, not the trials it happened to pick here.
- A row is a player who had the opportunities in both seasons: how well he plays if he plays.
