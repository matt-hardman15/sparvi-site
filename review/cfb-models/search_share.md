# CFB player models: the share search

*Written by `python -m cfb.research.search_run share` from `cfb/research/output/search_share.json`. Aggregates only.*

**40 trials** drawn from space `v1` (seed 1), on 53,073 rows (22,581 players, 4 segments, outcome seasons 2018 to 2025). Each trial predicts every season from the seasons before it. For each test season the trials are ranked on the 2 seasons before it and the best 3 are averaged, so no test season's result comes from a choice that saw it.

## The result

Trials are ranked on the **within-segment** measure. On test seasons 2022 to 2025 (30,353 rows, 15,294 players), the selected procedure's rank correlation with the outcome is **0.548 within segment** (telling players apart inside a segment and season) and 0.501 pooled (which also rewards knowing which segment runs higher).

| Against | Within segment | Edge | 90% interval | Pooled | Edge | 90% interval | Clear of the seed spread |
|---|---|---|---|---|---|---|---|
| `continues` | 0.425 | +0.1231 | +0.1175 to +0.1286 | 0.437 | +0.0647 | +0.0578 to +0.0714 | yes |
| `three_season` | 0.415 | +0.1330 | +0.1268 to +0.1380 | 0.431 | +0.0701 | +0.0641 to +0.0763 | yes |
| `translated` | 0.441 | +0.1076 | +0.1014 to +0.1132 | 0.457 | +0.0445 | +0.0381 to +0.0508 | yes |

By test season, on the ranking measure: 2022 0.572, 2023 0.502, 2024 0.573, 2025 0.563.

## How much of that is luck

- **Other seeds.** The same search with other trials drawn: 0.548, 0.555, 0.553 (seeds 1, 2, 3; the ranking measure). The spread is 0.0072; an edge smaller than that is a tie.
- **Shuffled outcomes.** The whole procedure on outcomes moved among players of the same season and segment finds **-0.003 within segment** and +0.094 pooled. Within segment there is nothing left to find, so that figure should be near zero; the pooled one keeps whatever the segments' own averages give away, which is why it is not the measure to rank on where it is far from zero.
- **Peeking.** The best single trial chosen with the test seasons in view scores 0.549 on the ranking measure, against 0.548 for the selected procedure, chosen blind. The gap (+0.001) is what peeking would have overstated.
- **Probability the search overfit.** 0.00 over 12,870 ways of splitting 16 blocks in half (40 trials): how often the trial that is best on one half is below the median on the other. Near one half means the ranking of trials is luck.

## What the selected trials have in common

Across the test seasons, 12 selections. Family: gbm 12. one model 7, a model a segment 5. Feature groups beside the core: `who` 12, `own_box` 11, `ctx_cline` 10, `dst` 10, `ctx` 9, `ctx_cqb` 9, `ctx_csched` 9, `ctx_tline` 8, `ctx_tm` 8, `src_succ` 8, `own_role` 7, `home` 6, `nov` 6, `own_prof` 6, `src_gppa` 6, `src_stats` 6, `ctx_tuse` 6, `src_ppa` 6, `own_vol` 5, `ctx_tcoach` 5, `ctx_tcoord` 5, `src_usage` 5, `src_wepa` 3, `ctx_tsrc` 3, `ctx_cmates` 3, `own_games` 2, `own_split` 2.

| Group | Columns |
|---|---|
| `core` | 3 |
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
| `dst` | 1074 |
| `home` | 80 |
| `nov` | 19 |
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
| `who` | 58 |

## Limits

- These seasons have been seen before. This chooses a procedure to freeze; the sealed season tests it.
- The procedure is the candidate: the ranking rule and the space, not the trials it happened to pick here.
- A row is a player who had the opportunities in both seasons: how well he plays if he plays.
