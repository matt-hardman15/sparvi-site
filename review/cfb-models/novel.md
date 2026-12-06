# CFB player models: our own new signals, each examined alone

*Written by `python -m cfb.research.novel_exam` from `cfb/research/output/novel_exam.json`. Aggregates only.*

The register (`cfb/research/novel_signals.yml`) holds **10 entries**, each written with its football reason and exact definition before it was built. An entry is tried once for each model it names: **19 tries** here.

Each try asks whether the entry adds to a short, fixed model for its target, on outcome seasons 2022 to 2025, each predicted from the seasons before it. The edge is the gain in rank correlation with the outcome; its interval comes from resampling players.

## What the best of that many useless ideas shows

With every entry's columns shuffled among players of the same season and position, the largest edge across all 19 tries is +0.0003 at the median and **+0.0022** at the 95th percentile. That, not zero, is the bar: one of this many tries will look that good by luck.

**7 of 19 tries** have an interval above zero and an edge above that bar: `outranked_those_ahead` for projection, `rating_vs_production` for fit, `rating_vs_production` for projection, `rating_vs_production` for profile, `big_fish` for projection, `traits_that_travel` for projection, `record_decay` for projection.

Nothing is promoted on this. Every entry stays in the store and the nested search decides what any model uses.

## Every try

| Entry | Model | Outcome | Rows | Filled | Simple model | With the entry | Edge | 90% interval | Its own shuffled 95th |
|---|---|---|---|---|---|---|---|---|---|
| `blocked_behind` | fit | y_share_dst | 2,873 | 98% | 0.423 | 0.422 | -0.0009 | -0.0056 to +0.0039 | -0.0007 |
| `blocked_behind` | projection | y_share | 30,353 | 98% | 0.385 | 0.379 | -0.0066 | -0.0075 to -0.0056 | -0.0003 |
| `outranked_those_ahead` | fit | y_share_dst | 2,873 | 76% | 0.423 | 0.421 | -0.0027 | -0.0052 to -0.0002 | -0.0001 |
| `outranked_those_ahead` | projection | y_share | 30,353 | 42% | 0.385 | 0.393 | +0.0081 | +0.0058 to +0.0104 | +0.0001 |
| `rating_vs_production` | fit | y_share_dst | 2,873 | 76% | 0.423 | 0.427 | +0.0034 | +0.0001 to +0.0067 | +0.0004 |
| `rating_vs_production` | projection | y_share | 30,353 | 42% | 0.385 | 0.404 | +0.0182 | +0.0159 to +0.0205 | +0.0002 |
| `rating_vs_production` | profile | y_eff | 4,905 | 57% | 0.666 | 0.672 | +0.0057 | +0.0042 to +0.0071 | +0.0003 |
| `big_fish` | fit | y_share_dst | 2,873 | 97% | 0.423 | 0.419 | -0.0043 | -0.0089 to -0.0005 | +0.0006 |
| `big_fish` | projection | y_share | 30,353 | 9% | 0.385 | 0.395 | +0.0098 | +0.0083 to +0.0113 | +0.0001 |
| `traits_that_travel` | fit | y_share_dst | 2,873 | 97% | 0.423 | 0.427 | +0.0039 | -0.0012 to +0.0095 | +0.0017 |
| `traits_that_travel` | projection | y_share | 30,353 | 9% | 0.385 | 0.392 | +0.0069 | +0.0053 to +0.0084 | +0.0002 |
| `crowded_destination` | fit | y_share_dst | 2,873 | 99% | 0.423 | 0.421 | -0.0021 | -0.0090 to +0.0047 | -0.0004 |
| `crowded_destination` | projection | y_share | 30,353 | 9% | 0.385 | 0.386 | +0.0005 | -0.0013 to +0.0025 | -0.0001 |
| `program_transfer_habit` | fit | y_share_dst | 2,873 | 95% | 0.423 | 0.425 | +0.0020 | -0.0013 to +0.0056 | +0.0004 |
| `record_decay` | profile | y_eff | 4,905 | 100% | 0.666 | 0.667 | +0.0006 | -0.0007 to +0.0020 | -0.0030 |
| `record_decay` | projection | y_share | 30,353 | 59% | 0.385 | 0.392 | +0.0064 | +0.0035 to +0.0089 | +0.0001 |
| `entered_after_coach_change` | fit | y_share_dst | 2,873 | 21% | 0.423 | 0.424 | +0.0006 | -0.0005 to +0.0018 | +0.0004 |
| `entered_after_coach_change` | projection | y_share | 30,353 | 3% | 0.385 | 0.385 | -0.0000 | -0.0003 to +0.0002 | +0.0000 |
| `draft_eligible_starter` | stay | y_stay | 30,353 | 100% | 0.334 | 0.335 | +0.0006 | -0.0001 to +0.0013 | +0.0000 |

## The simple models

Fixed before any entry was examined: a ridge regression on standardised inputs with position dummies (penalty 1.0), a flag for each missing input.

| Model | Outcome | Rows | Inputs |
|---|---|---|---|
| fit | y_share_dst | a portal entry that names a program | share_l1, eff_l1, dst_class_change, dst_trn_share_w5_expected, who_roster_seasons |
| profile | y_eff | had the opportunities next season, and a number last season | eff_l1, eff_raw_l1, eff_l2, eff_l3, share_l1 |
| projection | y_share | on a team last season | share_l1, share_l2, eff_l1, who_roster_seasons, who_portal_in |
| stay | y_stay | on a team last season | share_l1, who_roster_seasons, who_elig_left, who_portal_in |

## Limits

- These seasons have been looked at before (they are the champions' registered folds), so this is a screen, not a test. The sealed 2026 season is the test.
- An entry examined alone can fail here and still help a model that has its interactions, and the reverse.
- The simple model for the projection knows nothing about where a player is going. An entry that carries the destination can gain there from that alone, not from its own idea. The fit rows, where the simple model already holds the destination and the level translation, are the fair test of such an entry.
- With tens of thousands of rows the shuffled copies cluster tightly around zero, so the bar is low and a gain can clear it while being small. Read the size of an edge against the simple model's own correlation, in the table.
- A negative edge with an interval below zero means the entry made the simple model worse out of sample.
- The destination entries carry the hindsight of the destination group: the program named is the one the source shows now.
- 200 shuffles and 1000 resamples a try; seed 7.
