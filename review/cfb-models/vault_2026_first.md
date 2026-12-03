# CFB player models: the 2026 vault, first score

*Written by `python -m cfb.research.vault_report` from `cfb/research/output/vault_2026_first.json`. Aggregates only. A season is read once for its first score and once more when it is finished; each candidate's predictions were stored and hashed before either.*

Season 2026 read as of **2026-12-03**: 891 finished games on file, the last on 2026-11-28. Commit `bcbaeae1`, run 47038874761.

## What passed

| Candidate | Test | Rows scored | Score | Best baseline | Smallest edge | Its 90% interval | Result |
|---|---|---|---|---|---|---|---|
| `profile` | its card's test, on the card's rows (the published version is a baseline) | 4,763 | 0.3636 | `champion` 0.2923 | +0.0713 over `champion` | +0.0488 to +0.0930 | **passed** |
| `fit` | its card's test, on the card's rows (the published version is a baseline) | 877 | 0.4513 | `champion` 0.3669 | +0.0844 over `champion` | +0.0234 to +0.1434 | **passed** |
| `share` | component test: rank correlation within position group | 9,224 | 0.5459 | `translated` 0.3824 | +0.1635 over `translated` | +0.1525 to +0.1744 | **passed** |
| `stay` | component test: rank correlation within position group | 9,224 | 0.5973 | `no_entry` 0.3794 | +0.2179 over `no_entry` | +0.2056 to +0.2294 | **passed** |

A candidate passes when the low end of the 90% interval of its edge is above zero against every registered baseline (the smallest low end is shown). "Not passed" covers both a candidate that is worse and one whose edge the season's rows cannot separate from zero: read the interval.

`profile`: 4,763 of the card's 4,763 rows have a frozen prediction (coverage 100.0%; the registered minimum is 99%).
`fit`: 877 of the card's 907 rows have a frozen prediction (coverage 96.7%; the registered minimum is 80%).
`share`: 9,224 of 9,224 frozen rows have an outcome; pooled across position groups the rank correlation is 0.4991.
`stay`: 9,224 of 9,224 frozen rows have an outcome; pooled across position groups the rank correlation is 0.5980.

## Each candidate against its baselines

### `profile`: passed

Score 0.3636 on 4,763 rows.

| Baseline | Its score | Edge | 90% interval | Clear of zero |
|---|---|---|---|---|
| `champion` | 0.2923 | +0.0713 | +0.0488 to +0.0930 | yes |
| `three_season` | 0.2745 | +0.0891 | +0.0586 to +0.1173 | yes |
| `last_season` | 0.2424 | +0.1211 | +0.0909 to +0.1498 | yes |

### `fit`: passed

Score 0.4513 on 877 rows.

| Baseline | Its score | Edge | 90% interval | Clear of zero |
|---|---|---|---|---|
| `champion` | 0.3669 | +0.0844 | +0.0234 to +0.1434 | yes |
| `raw_production` | 0.2980 | +0.1533 | +0.0934 to +0.2099 | yes |
| `profile_only` | 0.2852 | +0.1661 | +0.0960 to +0.2326 | yes |
| `share_before` | 0.2825 | +0.1688 | +0.1114 to +0.2257 | yes |
| `transfer_rating` | 0.1590 | +0.2923 | +0.2227 to +0.3640 | yes |

### `share`: passed

Score 0.5459 on 9,224 rows.

| Baseline | Its score | Edge | 90% interval | Clear of zero |
|---|---|---|---|---|
| `translated` | 0.3824 | +0.1635 | +0.1525 to +0.1744 | yes |
| `continues` | 0.3568 | +0.1891 | +0.1777 to +0.2008 | yes |
| `three_season` | 0.3551 | +0.1908 | +0.1798 to +0.2024 | yes |

### `stay`: passed

Score 0.5973 on 9,224 rows.

| Baseline | Its score | Edge | 90% interval | Clear of zero |
|---|---|---|---|---|
| `no_entry` | 0.3794 | +0.2179 | +0.2056 to +0.2294 | yes |
| `eligibility` | 0.2275 | +0.3698 | +0.3509 to +0.3876 | yes |

## The published versions, by their own registered tests

| Model | Rows | Score | Best baseline | Gate |
|---|---|---|---|---|
| `cfb_player_profile` | 4,763 | 0.2923 | `three_season` 0.2745 | not passed |
| `cfb_player_projection` | 5,335 | 0.5063 | `carry` 0.5152 | not passed |
| `cfb_system_fit` | 907 | 0.3741 | `raw_production` 0.3071 | passed |

## How to read this

- **First score and rescore.** The first score reads the regular season (as amended on December 3, 2026, before the season was read; it was first registered through the conference championship games). Title games, bowls and the playoff are not in it. The same frozen files are scored again on the finished season, and both are reported. The first score decides the gate.
- **A pass is for the procedure.** A candidate that passes is refitted with this season in its training data before anything is published.
- **One season.** Each test here is one season's rows. The searches' own estimates, over several seasons, are in the search reports beside this one.
- **Nothing here was tuned on this season.** The candidates, their baselines and their gates were registered, and the predictions stored under the hashes below, before the season was read.

| Candidate | sha256 of its frozen file |
|---|---|
| `fit` | `29ed12a060ad2352f6dbea6e1383ceb3f079c19c99e7f4c99549da9c6d1856e8` |
| `profile` | `406226b755ea553a75ce226ece91e903f54a89d2d12bb44bd76e5d84cf0af895` |
| `share` | `dfc2f3b946393d8fae8c16d33236a312db4d51deabf21931c7ad70a3a7122077` |
| `stay` | `64fb2d70296bf82f24717ec8e2c8d1b94f716d3d799ba315985853250cd49f7b` |
