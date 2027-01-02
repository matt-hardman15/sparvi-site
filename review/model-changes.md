# Model changes

Newest first. Each entry: date, model and version, what changed, why, and before/after metrics.

## 2027-01-01 · CFB system fit 2.0.14 → 2.0.15, player projection 2.0.4 → 2.0.5, player share 2.0.1 → 2.0.2 (patch; BOARD-FIVE-YEAR)
**Why.** A program's openings counted a player past his third season who was not in the portal as likely gone, at leave
rates measured on the five seasons before Division I's rule of June 23 2026 (five years from first enrolling to play).
A player past his fourth season was then mostly out of eligibility and now has a season left. On Dec 23 the board had
Northwestern's quarterback and lead back and Louisville's and Iowa State's quarterbacks mostly on the way out; each has
a 2027 season. The returning rooms left some of the same players out: their seasons left were the lesser of the clock
and four seasons of competition, the old rule.

**What changed** (Matt, Jan 1 2027: the rule of Dec 9 for the returning rooms, applied here). From the 2027 window:
- Openings, offense and defense (`cfb/fit/model.py` `availability`, `cfb/portal/defense_open.py`): a player not in the
  portal counts in full once five seasons have passed since he first enrolled, and not at all before. No leave rate is
  read. A portal entry or a draft declaration counts in full as before.
- Returning rooms (`cfb/portal/room.py`): seasons left are the five-year clock's (`who_clock_left`).
- The programs file carries `open_clock` and the defense file `clock_years`; the pages say the count is an estimate.

**What did not change.** No fitted model, input, prediction, range or test. Openings are shown beside the fit list and
decide which programs count as having an opening among a player's best spots; the share model's inputs still describe
a room by the old estimate. The 2026 window stays frozen. The projection card is bumped only because it lists the
shared file.

**Measured** (a laptop copy of the data as of Jan 1, whose portal entries are behind the live board's; 552 program
rooms on offense): the mean open share falls from 33.1% to 31.5% at quarterback, 18.9% to 13.5% at running back, 21.8%
to 16.2% at receiver and 5.8% to 4.2% at tight end. 126 rooms fall by more than 10 points and 42 rise by more than 10
(a player past his fifth season counted at a rate below one and now counts in full). Louisville's quarterback room goes
from 32.5% open to 0.3% and Iowa State's from 30.3% to 0.0%. The median open share, which a best spot must reach, falls
to near zero at quarterback on this copy, so more programs qualify there; with the live board's entries it is higher.
Not measured: the rooms (the scored table is on the runner), and the live board before its next refresh.

## 2026-12-18 · College basketball conference title chances: candidate 1.1.0 tested and not passed (CBB-RACE-UNC); 1.0.0 stays
**Why.** 1.0.0's race simulation treats every team's rating as exact, so its favorites run high: on the development
seasons, teams given 80-90% won 78% of the time (in January, 85% given and 66% won).

**What was tried.** Each simulated season draws a fixed offset for every team, from a normal distribution whose spread
shrinks with the team's games played (spread `tau` times `sqrt(g0 / (g0 + games))`); `cbb/tournament/race_unc.py`. The
values (tau 5, g0 15) were chosen on 2022-2025 by leaving one season out, and were chosen in three of the four folds
(`cbb/tournament/output/race_unc_development.json`). There, the Brier score per team was 0.03398 against 1.0.0's 0.03435
(difference -0.00037, 90% interval -0.00099 to +0.00021), and teams given 80-90% won 89% of the time.

**The test** (registered on the branch before 2026 was read, commit 5fefca83; gate decided by Matt on Dec 18): on the 2026
races, no worse than 1.0.0 on the Brier score (the worse end of the 90% interval of the difference below +0.0005), and
favorites better calibrated (the row-weighted gap between chance and result over 80-90%, 90-95% and 95-100% smaller than
1.0.0's). Both gate options are in `backtest/runner.py` and `backtest/metrics.py`, with tests.

**Result** (a local dry run of the registered block on 2026, 3,153 team-days; leakage checks all passed): Brier 0.02944
against 0.02960 for 1.0.0 (difference -0.00016, 90% interval -0.00084 to +0.00118): **the first part failed**. Favorites'
calibration gap 0.036 against 0.064: the second part passed. The candidate did not pass, so 1.0.0 stays published and the
pages keep saying that its favorites run high. The margin was sized on the four development seasons pooled; one season's
interval is about twice as wide, which the gate should have allowed for. It is not loosened after the fact.

**Next.** The card's block is back to testing 1.0.0 (the candidate block was never merged). The candidate's code is kept
(`cbb/tournament/race_unc.py`, `models/cbb/conf_race/candidate.py`, referenced by no card) for a retest on the 2027 races,
with a margin set before those races are read.

## 2026-12-18 · College basketball conference title chances 1.0.0 (new model; CBB-CONF-RACE, registered before its test)
**What it is.** Each team's chance to finish first in its conference's regular season: the conference games left are
simulated 5,000 times with the published team rating's game chances on top of the standings (`cbb/tournament/race.py`).
Tied teams share the title. Conference tournaments are not part of the race.

**The test** (`models/cbb/conf_race/card.yml`, Matt left the choice to the recommendation on Dec 18): the 2026 season,
chances each Monday from January 1 to March 10, Brier score per team against coin flips on the games left (the
standings and schedule alone); the 90% interval of the difference, resampled by conference-season, must exclude zero.

**Metrics** (development, 2022-2025 through the development loader, 12,844 team rows in 1,128 conference-Mondays;
`cbb/tournament/output/race_development.json`): Brier per team 0.0343 against 0.0414 for coin flips (difference
-0.0071, 90% interval -0.0103 to -0.0039) and 0.0523 for the current leader. One season at a time the gate clears in
2023, 2024 and 2025, not in 2022 (-0.0050, -0.0124 to +0.0025). 2026 had not been read when the block was written.

## 2026-12-18 · College basketball tournament game forecast 1.0.0 (new model; REV-8, registered before its test)
**Why.** The NCAA tournament pages (PLAN-march-madness) publish a chance for every tournament game, and the bracket and
the conference title races (CBB-CONF-RACE) simulate from the same game chance. A new published number needs a card and a
registered test before its first run.

**What it is.** The published team rating alone (cbb_team_rating, PUBLISHED settings): the neutral-court margin the
ratings expect that morning, made a chance with the published spread (`cbb/tournament/game.py`). The daily forecast's
second stage is left out: on the 2023-2025 tournaments it changed the log loss by +0.001 (90% interval -0.008 to
+0.010), and the ratings alone forecast any pair, which a bracket's later rounds need.

**The test** (`models/cbb/tournament/card.yml`, gate decided by Matt on Dec 18): the 2026 tournament, log loss against a
seed baseline (one logistic slope on seed difference, fit on 2022-2025); the worse end of the 90% interval of the
difference must be below +0.02 (no worse than the seeds, a new `no_worse_than` gate in `backtest/runner.py`). The plan's
first proposal, beating the seeds with an interval excluding zero, was not cleared on the four development tournaments
together, and one tournament's interval is about twice as wide.

**Metrics** (development, 2022-2025 through the development loader, 268 games; `cbb/tournament/output/development.json`):
log loss 0.566 against 0.579 for the seed baseline (difference -0.013, 90% interval -0.036 to +0.010); winner picked in
70.9% of games against 71.6% for the better seed. 2026 had not been read when the block was written.

## 2026-12-14 · CFB player share 2.0.0 → 2.0.1 (patch: a player who declared for the draft is not in a returning room; PORTAL-DECLARED)
**Why.** A returning room lists the players taken to be back: eligibility left by Sparvi's estimate and not in the portal
(Matt, Dec 9). A draft declaration makes that wrong and no portal entry records it, so a declared starter sat in his
program's room with a projected share, and the room's other projections were scaled around him.

**What changed.** `cfb/portal/room.py` reads the declarations table (`ingest/cfb/declared.py`: Pro Football Network's
tracker and hand rows; NFL.com's list is a cross-check only), links each declaration to the one scored player of that
name on that team, takes him out of the room before it is counted and scaled, and lists him under the room's `declared`
with last season's share. A declaration that links to nobody, or to two players, changes nothing and is counted. A
declared player who is on the board stays the board's. The program page and the board's room panel name him as
"declared for the NFL draft, so not counted as back". The standing test checks the new list. Nothing is written to the
ledger, whose lists are built from portal entries alone. Also a fix in the same file: a room whose projections added to a hair over one was
scaled by a factor that rounds to 1.0 and written as "a scale of 1.0", which the standing test refuses as not a reduction;
the portal run of Dec 14 stopped on one such room and the board did not refresh. Such a room now states no scale.

**Metrics.** None change: the fitted model, its ranges and its stored test are the ones 2.0.0 published, and no row is
scored differently. A room a player declared from shows one player fewer, and where it was scaled to add to one it is
scaled without him.

## 2026-12-11 · CFB system fit 2.0.13 → 2.0.14, CFB player projection 2.0.3 → 2.0.4 (patches: an unreviewed name-only link is held, not published; PORTAL-LINK-HOLD)
**Why.** Since PORTAL-LINK (Dec 8), a portal entry linked to the one roster player in the country with his name (rule 3)
had to be covered by a row of `cfb/portal/link_reviewed.csv` before it could be published, and the standing test stopped
the whole board until it was. On the 2021 to 2026 windows that kind of link to another school with the position agreeing
was right 147 times in 164: nearly always the right man, but each one needs a person. With the portal job running every
two hours in the window (PORTAL-2H) and January's volume, one such entry would keep the board from refreshing for
everyone until someone reviewed him (the run of Dec 11 stopped on three).

**What changed.** From the 2027 window on, `cfb.fit.portal.link` leaves a rule-3 link that the review list does not cover
unlinked, with the method `held`. Every list made from the links (the board, the defenders', the specialists', the
linemen's, the ledger's) already leaves out an unlinked entry, so a held player is off the site and out of the forecast
record until his review row is added; the next run then publishes him. A review row covers his two schools or him alone,
as before. The standing test keeps its rule (a published player linked by name alone and not reviewed fails it, so a
broken hold still stops the board) and now lists the held players on /status/. `cfb/portal/links.py` reads the links
without the hold (`hold=False`), which is the list a person reviews. A stricter school test was measured first and not
taken (PORTAL-SAME-SCHOOL: 184 kept, 166 right, against 185 and 167).

**Metrics.** None change. Entry by entry, no link of the 2021 to 2026 windows differs with and without the hold (7, 30,
31, 65, 130 and 40 rule-3 links kept), so no fitted model, backtest or stored result moves. On the laptop's copy of the
2027 window (1,013 entries with the wire's), 5 links are held and 13 reviewed ones stand; every link that changed is a
hold. A held player's lists in the ledger change the day he is held and again the day he is reviewed, as any list does.

## 2026-12-10 · Location+ 3.0.1 → 4.0.0, Pitching+ 2.0.2 → 3.0.0 (new training), Stuff+ 2.0.2 → 2.0.3 (patch; LOC-STABLE part 2, SCORE-CUR)
**What.** `train.py` trains the two models behind Location+ and Pitching+ (Pitching+ and its no-location twin) at
learning rate 0.005 in bags of 20, with a pitcher split per model family; Stuff+ keeps 0.005 in bags of 10. Past
seasons' pitch-level predictions are stored by the model set's key and read back (`scored.py`): a pitch now passes
through about 178,000 trees, and scoring every season on every refresh took 157 of the first registration run's
minutes. The records were made on a runner (dev-baseball run 48565316080) from CI's raw data; a second pass from the
stored models and predictions wrote all 22 outputs byte for byte as the first.

**Why.** Location+ moved 0.74 points on average between seeds, above the other grades (row LOC-STABLE). The setup
passed both registered tests before `train.py` changed: Location+ 4.0.0 on Dec 1 (next-season r 0.150 against 0.014
for the location-only features, run 93ccb63996cc restating it) and Pitching+ 3.0.0 on Dec 10 (its partial correlation
with next-season RV/100 given Stuff+ above zero at 90%, run b5359e35335b).

**Metrics.** Seed sensitivity (`stability.py`, run 48463515059, 562 MLB pitchers with 300+ pitches; points on average,
largest): Location+ 0.74, 6.0 → 0.32, 1.6; Pitching+ 0.38, 2.7 → 0.14, 1.2; Stuff+ 0.35, 3.5 → 0.32, 2.5. Next-season
r on the registry's frozen set: Location+ 0.163 → 0.186, Pitching+ 0.313 → 0.318, Stuff+ 0.3069 → 0.3069 (CI's raw
files for 2024 to 2026 differ from the laptop copy 2.0.2 was registered from, so its bags are refit; its other metrics
move in the fourth decimal or below).

## 2026-12-10 · CFB player share 1.0.2 → 2.0.0 (new spec: the share given that a player is back; SHARE-LEVEL)
**What.** The returning rooms are scored by the share-back model: the share candidate's procedure fitted on players
who were back with their team and had not filed a portal entry, refitted with 2026 (run 48452236375) and served
(`cfb/research/output/serve_share_back.json`), with its own range table (`serve_ranges_share_back.json`). A room lists
the players taken to be back: those with eligibility left by Sparvi's estimate who are not in the portal. A player the
estimate gives no season left is left out and counted; one it gives a single season, or none, is flagged. A room whose
projections add to more than all of the work has them and their ranges scaled down to add to one, and the page says so.
The weekly backtest restates the share-back test's own record (`stored_result.entry`, a new key in `backtest/runner.py`).

**Why.** Version 1 counted a player on no team as 0, so a returning starter's projection averaged over leaving
(Kansas's quarterback: 89% of dropbacks, 40% projected). Matt, Dec 9: a player with eligibility left who is not in the
portal is taken to be back, and the rooms show his share if he is.

**Metrics.** The test (`cfb/research/output/vault_2026_share_back_first.json`, run 48443144104): on the 4,628 frozen
players who were back in 2026, rank correlation within position 0.6753 against 0.6566 (last season's share), 0.6659
(three seasons) and 0.6566 (adjusted for a move), each edge's 90% interval above zero. The refit path as of May 1 agrees
with the tested frozen file at rank correlation 0.998 within position, not byte for byte, and the served model (run
48473911029) with the refit at 0.997 (pandas 3.1.1 to 3.1.2 between those runs; the card's limits). The
range table's 80% ranges held 80.0% of held-out outcomes on 2022 to 2025. It stays experimental: the board's version is
the refit, which no test has scored.

## 2026-12-10 · CFB player share 1.0.1 → 1.0.2, CFB player profile 2.0.4 → 2.0.5, CFB system fit 2.0.12 → 2.0.13 (patches: the refit can run the share-back model; SHARE-LEVEL)
**What.** `cfb/research/matrix_problems.py` gains the problem `share_back` (the share problem on players who were back
with no portal entry filed, the rows its registered test froze), and `cfb/research/refit.py` clears that model by its
own test's stored result (`share_back_first`) instead of the opening's candidates. The two files are in these models'
code lists, so each takes a patch.

**Why.** The share-back test passed on 2026 (Dec 10, run 48443144104: rank correlation within position 0.6753 on the
4,628 players who were back, every baseline's edge above zero at 90%). Matt, Dec 9: if it passes, refit it with 2026
and serve it in the returning rooms. A refit and a served model are made only on main, so this code goes first.

**Metrics.** None change. No published number changes; the refit, the served model and the rooms come next.

## 2026-12-09 · CFB player share 1.0.0 → 1.0.1, CFB player profile 2.0.3 → 2.0.4, CFB system fit 2.0.11 → 2.0.12 (patches: the test of a share given that the player is back; SHARE-LEVEL)
**What.** A test is registered in the share card (`clean_test`) and given a place in the vault module
(`cfb/research/vault.py` `share_back`; `python -m cfb.research.vault --share-back`), with its own record, read once on
the regular season and once after the final. The model it tests is the share candidate's procedure fitted only on
players who were back with their team and had not filed a portal entry (`cfb/research/share_back.py`). The vault module
is in all three models' code lists, so each takes a patch.

**Why.** The published share counts a player who is on no team as 0, so a returning starter's projection averages over
leaving (Kansas's quarterback: 89% of dropbacks last season, 40% projected). Matt, Dec 9: a player with eligibility
left who is not in the portal is taken to be back; score the model for that question once on 2026, as the value index
was, with the gate the share candidate had, on players who were back.

**Metrics.** None change. No published share, profile value or fit share changes; version 1.0.0's procedure and its
served model are untouched. Development seasons 2022 to 2025 (`cfb/research/output/share_back.json`, not a test):
rank correlation within position 0.71 against 0.66 to 0.67 for the baselines; a quarterback who had 70% or more of his
team's dropbacks and was back was projected 73.7% and had 73.2%. The test's result is recorded when it is read.

## 2026-12-08 · CFB system fit 2.0.10 → 2.0.11, CFB player projection 2.0.2 → 2.0.3 (patches: a unique name is no longer enough to link a portal entry; PORTAL-LINK)
**Why.** A portal entry has no athlete id. When its player is not on its school's roster, rule 3 of `cfb/fit/portal.py`
linked it to the one roster player in the country with that full name. The rule was written for a school spelled
differently. On December 8, 2026 it had put two other men on the live site as announced transfers: an FCS running
back for a Big Ten edge the wire called by another first name, and a Big Ten quarterback for a Division II receiver.
Both were corrected by hand (sparvi-site #267); the rule could do it again.

**What changed.** From the 2027 window on, a rule-3 link stands only when the entry's school is the roster's team
with words added or dropped and is not itself a team on that season's rosters, or when the entry's position and the
roster's are in the same family (quarterback; running back; receiver or tight end; offensive line; defensive front
and linebackers; defensive backs; specialists). Likeness of spelling is not used: it would take one directional
school for another. A refused link leaves the entry unlinked, as the hand rule already does for a name two players
share; it does not go on to rule 4, which has only ever been tried for a name no roster holds exactly once. Windows
before 2027 keep their links (`CHECKED_FROM`): the published models were fitted and tested on them.

**Evidence** (`python -m cfb.qa.portal_link`, counts only). On the 2021 to 2026 windows, 227 rule-3 links have a
destination on the next season's rosters; a link is counted right when the linked player is on that roster. 168
were right. The check would have refused 42 of them, 1 of them right, and kept 185, 167 of them right. By kind:
at another school with the position agreeing 147 of 164 right, differing 1 of 36, missing 0 of 6; at the same school
respelled 19 of 19 with the position agreeing, 1 of 1 differing, 0 of 1 missing.

**Metrics.** None change. No link of the 2021 to 2026 windows is different (compared entry by entry with the
previous code), so no fitted model, backtest or stored result moves. On the 2027 window, with the wire's rows as
they arrive, 2 of 1,013 entries lose their link: the two men above, already removed by hand. 18 rule-3 links
remain.

**Not done here.** The fitted models learned from the earlier windows' links, the 42 doubtful ones among about
12,400: cleaning them changes training rows and belongs with the next refit (row PORTAL-LINK-TRAIN). Rule 4 (first
initial and last name at the entry's school) shows the same pattern on a small count: 310 of 338 right with the
position agreeing, 7 of 17 differing.

## 2026-12-08 · CFB player share 1.0.0 (new: a program's returning room; CFBM-PUBLISH 4)
**What.** A new model card, `cfb_player_share`: the share candidate of the CFB models program (registered on
2026-12-02 in the projection's card as `search_share_v1`), refitted with the 2026 season and kept as fitted models in
the private bucket, scored each day by the portal job (`cfb/portal/room.py`) for every skill-position player who was on
a team last season. The board's program view shows a program's room at a position: last season's players who are not
on the board, the top 8 by projected share, each with last season's share and an 80% range, and the committed
high-school recruits by name (no rating, no stars; a recruit has no projected share). Its own module and its own file
(`rooms_<window>.json`, read when a program is picked), so the board's export and the fit model's code do not change.
The weekly backtest restates the candidate's stored result (`backtest/runner.py` `_research_scored` arranges the
research scorer's record as a report and computes nothing).

**Why.** Matt, Dec 3: publish the candidates that passed the vault. Matt, Dec 8: this one as its own model, on the
board's program view. A program reading the board saw what is leaving its room and not who is still in it.

**Metrics.** The one clean test (the 2026 regular season, read once on December 3, 2026; 9,224 players): rank
correlation within position group 0.546, against 0.357 for his share last season
(edge +0.189, 90% +0.178 to +0.201), 0.355 for his share over three seasons
(+0.191, +0.180 to +0.202) and 0.382 for his share adjusted for a change of level (+0.164,
+0.152 to +0.174). Passed. The range (run 47978520341; the search's own misses on 2022 to 2025,
30,353 players, each season against a table made from the others) held 78.7% of results: quarterbacks
81.5%, running backs 80.7%, wide receivers 75.8%, tight ends 80.2%.

**Limits, stated in the card.** Experimental. One season. The version served has 2026 among the seasons it learns
from and no test of its own. The tested predictions were made as of May 1; the board reads the model in December,
and that reading has not been scored (on December 3, 2025 the same procedure ordered the 2026 players within a
position much as the tested predictions did, and nothing more is known).

## 2026-12-07 · CFB portal value index 1.0.0 → 1.0.1, CFB player profile 2.0.2 → 2.0.3, CFB system fit 2.0.9 → 2.0.10 (patches: the value index's clean test; BOARD-VALUE-TEST)
**What.** The value index's test on the 2026 window is registered in its card (`clean_test`) and given a place in the
vault module (`cfb/research/vault.py` `value`, `rehearse_value`; `python -m cfb.research.vault --value`), with its own
record, read once on the regular season and once after the final. `cfb/portal/value_rows.py` `window` can build a
window's rows with no outcome, for the rehearsal. The vault module is in the profile's and the fit model's code
lists, so each takes a patch.

**Why.** Matt, Dec 7: score the index on 2026 now, as the yards test was run. Its weights were fixed on Dec 2, before
the season was opened, and the 2026 window was named its clean test then; the gate is the one it has stated since
(beat last season's yards at every position, 90% interval above zero).

**Metrics.** None change. No weight, row, published index, profile value or fit share changes; the test's result is
recorded when it is read.

## 2026-12-07 · CFB defender profile 1.1.1 → 1.2.0 (a percentile within his level)
**What.** `cfb/defense/publish.py` adds, beside each registered percentile, the same adjusted and shrunk rate ranked
among the regulars at his position who played at his level (`level_percentiles`; Power, Group of Five, FCS), where
that group has 30 regulars. The list can be sorted by either and each defender's page shows both. The engine and
`settings.json` are untouched: every registered value and the registered test are those of 1.0.0.

**Why.** Matt, Dec 7. The registered percentile ranks every level together and the adjustment links levels only
through the games between them; the pages told readers to compare within a level and did not give them the number.

**Registration.** Amended on 2026-12-07 (`cfb/defense/registration.yml`, `amended`): shown, outside the gate, no test
of its own. Nothing was fitted or chosen on an outcome; the minimum of 30 is the backups' rate's.

**Metrics.** None change. The model stays experimental with the same reason.
## 2026-12-07 · CFB player projection 2.0.1 → 2.0.2 (patch: one fill for a missing recruiting rating; PROJ-HS-FILL)
**What.** In the share model (`cfb/proj/pit.py`, `cfb/proj/shares.py`): a recruiting rating under 0.5 is read as
missing (`RATING_FLOOR`), and a missing rating gets one fill, the lowest rating among the training rows, used for
the training, predicted and counterfactual rows alike. `ingest/cfb/checks.py` counts ratings outside 0.5 to 1.0 in
each class and fails a class with more than five (a change of scale).

**Why.** PROJ-1X-2026 (sparvi-site #245): each table took its own lowest rating as the fill, and the source's 2023
class holds one rating of 0.07. That player is in the 2024 season's rows only, so in the 2024 fold the predicted rows
were filled at 0.07 and the training rows at 0.70, and from the 2025 fold on the other way round. Quarterbacks with no
rating were projected for 28.4% of their program's dropbacks in the 2025 fold and got 7.3%.

**Metrics.** Registered folds, r with yards, before → after (runs 47850058116 and 47855294084;
`cfb/proj/output/development_1x_folds.json`, `development_1x_folds_fixed.json`): quarterbacks 2024 0.547 → 0.603, 2025 0.351 → 0.631, all five folds 0.532 → 0.599 (edge over last season's yards +0.106, 90% +0.083 to +0.130); running backs 2024 0.518 → 0.568, 2025 0.380 → 0.447, all five folds 0.514 → 0.536 (edge over last season's yards +0.136, 90% +0.117 to +0.155); wide receivers 2024 0.460 → 0.526, 2025 0.369 → 0.491, all five folds 0.489 → 0.528 (edge over last season's yards +0.098, 90% +0.085 to +0.111); tight ends 2024 0.472 → 0.531, 2025 0.283 → 0.460, all five folds 0.441 → 0.495 (edge over last season's yards +0.049, 90% +0.025 to +0.072). Folds 2021 to 2023
move by at most 0.002 (the fill is now the training rows' lowest rating in every fold). The 2026 result on record (`vault_2026_first.json`, `published`) is the faulty version's and is not
rescored. No number on the site changes: returners' and freshmen's projections are not shown, the 2027 board's yards
use the fit model's share, and the 2026 window's board is frozen.

## 2026-12-07 · CFB system fit 2.0.8 → 2.0.9 (patch: seasons left confirmed by hand; BOARD-ELIG)
**What.** `cfb/portal/export.py` (in the fit card's code list) reads `cfb/portal/eligibility_manual.csv` through the new
`cfb/portal/eligibility.py` and, for a player listed there, writes that count of seasons left on his board row in place
of the estimate, marked `left_by: hand`. The index over his seasons left (`val_all`) uses the same count. The defenders'
file does the same (`cfb/portal/defense_open.py`, not card code). The pages show a confirmed count with a check mark and
the standing check allows a row to differ from the estimate only when the table gives that count.

**Why.** The estimate is the eligibility clock less the seasons a player has in the data, and the data starts at FCS.
Marcus Stokes (three seasons at West Florida in Division II, then one at Memphis) read four seasons left and has one;
he was a named pick in seven outreach emails on that count (found Dec 7, the day of the first send). Matt asked for the
table on the board before sending. One row to start: only what a public report states goes in.

**Before / after.** No fit number changes: the fitted models, the scores, the lists' order and every program's list are
untouched (the version record differs from 2.0.8 only in `export.py`'s hash). On the board, Marcus Stokes's seasons
left go from 4 to 1 and his index over seasons left falls with it, at the next rebuild.

## 2026-12-07 · CFB player projection 2.0.0 → 2.0.1 (patch: the test's average miss for the pages; BOARD-YARDS-NO-RANGE)
**What.** `cfb/proj/rebuilt.py` `test_of_record` also returns, by position, the average size of the miss on the
one-time test (`mae`, read from `cfb/research/output/vault_2026_yards_first.json`). The board and compare pages no
longer print an 80% range beside projected yards; the board's how-to-read note states the average miss instead
(quarterbacks, running backs, wide receivers, tight ends, each beside the position's average yards).

**Why.** Matt, Dec 7: the ranges are wide enough that they read as the projection saying nothing (a quarterback's
range often runs from zero to more than twice the projection). He chose: projected yards only (the fit list's
share, the value index and the projected percentiles keep their ranges), and one plain sentence on the typical miss.

**Metrics.** None change. No projected yards figure, range or ledger record changes: the range is still computed
(`board_yards`), still in the board's data files and still what the forecast ledger records, so the forecasts can
be scored. The standing check on the range's stated coverage is unchanged.

## 2026-12-07 · CFB defender profile 1.1.0 → 1.1.1 (patch: the through-date)
**What.** `cfb/defense/publish.py` states the day the games on record run through as the US day of the last kickoff
(`through_day`). It was the kickoff's UTC date, so after the title games of December 5 the list and every defender's
page said December 6, a day on which no game was played.

**Why.** Found on the live pages after the box tables were refreshed (Dec 7).

**Metrics.** None change: the date is a label in the data file's `profile` head. The engine and `settings.json` are
untouched, so every profile value and the registered test are those of 1.0.0.

## 2026-12-06 · CFB player projection 1.2.4 → 2.0.0 (new spec for a transfer's yards on the board; CFBM-PUBLISH (2)), CFB system fit 2.0.7 → 2.0.8 (patch: shared code)
**What.** From the 2027 window, the yards the portal board shows for an entrant at a program are rebuilt from the
fit model's share (`cfb/proj/rebuilt.py` `board_yards`): the served share for the pair (limited to 0 to 1) x the
program's projected plays x a rate. Quarterbacks: pass plays x yards per dropback. Running backs: run plays x yards
per carry. Wide receivers and tight ends: pass plays x his own yards per target. The plays and the quarterbacks' and
running backs' rates are the 1.x projection's terms; its own share model is not used for these yards. Only players
at last season's backup minimum are shown yards, as before, and a player the fit model has no share for has none.
The 2026 window's board keeps the yards 1.x published. Returners' and freshmen's projections (the registered
backtest's rows, not shown on the site) are computed as in 1.2.4: `cfb/proj/pit.py` changed only to keep each season's
targets beside its other tables, and a run of the 2023 fold before and after gave the same number in every row.

**Why.** Matt, Dec 3 and Dec 6: the fit model's share ranks transfers better than the projection's own. The assembly
was developed on transfers of 2023-2025 (exploratory), registered as a one-time test after the 2026 opening
(`backtest.vault.after_opening`, `rebuilt_yards_v1`) and passed it on Dec 6.

**Metrics.** The one-time test, 2026 regular season, 890 of 896 published transfers: rank correlation with yards
within position 0.4407 against 0.3173 for 1.2.4 and 0.2865 for last season's yards; edge over 1.2.4
+0.1234 (90% interval +0.0707 to +0.175). By position the edge over 1.2.4 is clear of zero for quarterbacks
and running backs and not for wide receivers or tight ends. Mean absolute error 266.1 yards against 286.7;
bias -7.0 against -60.5; tight ends +44.7 on a mean of 98.4.
Development (2023-2025, 1839 transfers): the run of record reproduced exactly (run 47742929343).

**The range.** Outcome minus rebuilt yards on the development transfers, by position and fifth of the projection
(`cfb/proj/output/development_rebuilt_ranges.json`). The rule was set before the table was seen: the table made from
players at the backup minimum unless a band of it has under 30 rows, else the table made from every transfer. The
tight ends' bands had 16 to 17 rows, so the table is from every transfer (1839 rows). On players at the backup minimum
(875), each season against a table made from the other two, the 80% range held 0.7669 of the time: quarterbacks
0.7126, running backs 0.7798, wide receivers 0.7594, tight ends 0.881. The ranges are wide: the median for a
quarterback is 2,554 yards across.

**Known limits, not fixed here.** The share on the board is the refitted fit model's, which no test has scored, at
every program and not only the one he signs with. A receiver's yards per target are pulled toward a position mean
pooled over seasons in which the source named the receiver on few incompletions (2021-2024: 10.0 to 11.5 yards per
recorded target for wide receivers) and seasons in which it names him on most (2025: 8.1), which lifts a low-volume
receiver's rate; it is the tested procedure and is left as tested (a backlog row covers a corrected mean). The 1.x
projection, which still supplies the plays and two of the rates, failed its own registered test on 2026 at
quarterback and tight end (the opening of Dec 3); its card said that test was still to come.

**Fit 2.0.8.** `cfb/portal/board.py` and `cfb/portal/export.py` are in the fit card's code list and changed to call
the rebuilt yards and describe them in the board file. No fit number, list or served file changes.

## 2026-12-06 · CFB system fit 2.0.6 → 2.0.7, CFB player profile 2.0.1 → 2.0.2 (patch: shared code; CFBM-PUBLISH (2))
**What.** `cfb/research/vault.py` and `cfb/research/freeze.py` gained the yards test (rebuilt yards from the fit
candidate's frozen share against the published projection, on the published projection's own 2026 transfers), its
record in the bucket and its dress rehearsal. Both files are in these two cards' code lists. Neither model, its served
files nor any published number changes. The test is registered in the projection's card
(`backtest.vault.after_opening`), which is not a version of the projection: nothing of it is published by this change.

## 2026-12-06 · CFB defender profile 1.1.0 (published; DEF-PROFILE Phase 3)
**What.** `cfb/defense/publish.py` joins the card's code: each portal entrant's record for the defenders' list and his
page (last season's counts, rates, adjusted rates and, where graded at his position, percentiles), what he produced
above a backup, and his nearest seasons. The engine and `settings.json` are not changed, so every profile value and
the registered test are those of 1.0.0.

**Why.** Phase 3 of `PLAN-defense.md`: the profile ships, labelled experimental with the card's reason on every page
that shows it (Matt, Dec 6).

**Choices made here, on no outcome.** A backup is a regular outside his team's starters at the position by tackles
(`settings.json` `starters`, set on the development seasons in Phase 1); the backups' rate is their plays-weighted mean
shrunk rate at a position and level over the five seasons to the profiled one, and a position and level with under 30
backups shows no value. Similar seasons: the three nearest regular seasons at his position in the last three seasons,
on the graded components' shrunk rates, height and weight, from his own level or above. Neither is in the gate
(`registration.yml`, `not_in_the_gate`) and neither has a test of its own.

**Metrics.** Unchanged from 1.0.0: the registered test (outcome season 2025) was not passed, edge +0.011 with a 90%
interval of -0.004 to +0.027.

## 2026-12-06 · CFB defender profile 1.0.0 (new model; DEF-PROFILE)
**What.** A card for the defenders' profile (`cfb_defender_profile`): rates per play faced, adjusted for the offenses
faced, shrunk toward the position's average and ranked within position (`cfb/defense/engine.py`). Its test was
registered before anything was fitted (`cfb/defense/registration.yml`): for players who changed teams, last season's
profile value against last season's plain rate at ordering this season's adjusted rate, outcome season 2025, the
edge's 90% interval above zero.

**Why now.** The card arrives with the registered run: a pull request that adds a card runs the card's last fold.

**Metrics.** Development only (outcome seasons 2017 to 2024, 813 players who changed teams): rank correlation 0.257
against 0.265 for the plain rate, edge -0.008 (90% interval -0.018 to +0.005). **The registered test (outcome season 2025, backtest run 47672083577): not passed.** Rank correlation 0.218; edge
over the plain rate +0.011, 90% interval -0.004 to +0.027, which includes zero. Leakage tests passed. The card
carries an `experimental:` reason that states this, and nothing of the model is published yet.

## 2026-12-06 · CFB system fit 2.0.5 → 2.0.6 (patch: a second portal run in a day no longer stops at the ledger)
**Why.** A ranking record's id carries the day, and the ledger never replaces a record. When the portal job ran twice
in a day and a program's list had changed in between (a new entrant is enough), the second run tried to write the
day's id again, the ledger refused, and the job stopped before the board was committed. The scheduled run of
December 5 and a run by hand on December 6 both failed this way, each after an earlier run that day. The site kept
the morning's board; nothing wrong was written.

**What changed.** `cfb/portal/freeze.py` (`records`) leaves out a list already recorded that day. The change is
recorded by the next day's run, which compares with the last record as before. The ledger stays append-only and
nothing in it is edited; a day still has at most one record a program, position and model.

**Metrics.** None change: no model, list or number is different.

## 2026-12-05 · CFB system fit 2.0.4 → 2.0.5 (patch: the defenders' file is put together outside the fit's code; DEF-PAGES)
**What.** `cfb/portal/export.py`, one of the fit card's code files, no longer decides what the defenders' file holds: it
writes what `cfb/portal/defense_open.py` (`document`) returns. That file now also carries each defender's season lines,
his share of his team's tackles and disruption, his page's path, and every FBS program's defensive openings by room.

**Why a version.** `export.py` is in the card's code list, so its hash changed. No model, input, list or number of the
fit changes: defenders have no model behind them. After this, a change to the defenders' data is not a change to a
file in the card's list.

**Metrics.** None change: the fitted models and the scoring are the same.

## 2026-12-05 · CFB player projection 1.2.3 → 1.2.4 (patch: a range holds its projection; PROJ-RANGE)
**Why.** On the live portal board of December 5, 125 of 9,916 listed projections (quarterbacks and tight ends, every
one a projection under 100 yards) sat above the top of their own 80% range. The range is the projection plus the 10th
and 90th residuals of its projected-yards bin on the development seasons (`cfb/proj/output/interval_bins.json`). In the
smallest bin of four categories the 90th residual is below zero (quarterbacks -5.9 yards, rushing -5.8, tight ends
-1.3, running backs' receiving -1.6, and that last category's second bin too): nine in ten such players finished
under their projection, so the projection plus that residual is below the projection. Not new: 120 of 8,818 rows on
the board before the fit publication. The 2026 window's board has none.

**What changed.** `pit._intervals` keeps the range around the point: the top is never below the projection and the
bottom never above it. Where the top moves it moves up to the projection, so the range holds at least what it held.
No projection changes, and the bins on file are the ones fixed before the test. A standing test
(`plausibility/cfb.py`) requires every listed projection to be inside its range, and no range below zero, on a board
made by 1.2.4 or later.

**Not changed, and not fixed by this.** The cause is the projection, not the range: the smallest projections run high
(most such players play little or not at all, and a product of expected volume, share and efficiency does not say
so). That is row PROJ-HURDLE, and CFBM-PUBLISH (2) rebuilds projected yards. Interval coverage is reported, not gated;
it can only rise in those bins.

**Record.** Registered on the laptop with the same registered metrics as 1.2.3. The committed board changes at the
next portal board refresh.

## 2026-12-04 · CFB system fit 2.0.3 → 2.0.4, CFB player profile 2.0.0 → 2.0.1 (patches: the daily job leaves the record alone)
**What.** `cfb/portal/served.py` writes its run summary to the record in the repository
(`cfb/research/output/served_board_fit.json`) only when asked with `--record`, which the development task `serve-board`
does. The daily portal job no longer writes it. No score, range, list or page changes.

**Why.** The first full portal run on the served models (run 47445783790, December 4) built the board, passed the
plausibility suite, committed the board and the ledger on the runner, and then could not push: the scoring step had
rewritten the tracked summary, which that job does not commit, and the rebase refuses with a changed file. Nothing
reached main. The job now also names any such file itself before it rebases.

**Metrics.** None change: the fitted models and the scoring are the same.

## 2026-12-04 · CFB player profile 1.1.0 → 2.0.0 (major: a forecast beside what he did; CFBM-PUBLISH); CFB system fit 2.0.2 → 2.0.3 (patch)
**What.** A portal player's page now shows, beside last season's percentile in each part of his game, a projected
percentile for next season with an 80% range. The forecast is the procedure registered as vault candidate
`search_profile_v1` on December 2 (60 trials of search space v1 under seed 1, ranked on the two seasons before the one
predicted, the best three averaged), run again with 2026 among the seasons it learns from and kept as fitted models
that score each board player each day. The descriptive profile is unchanged: last season's values, percentiles,
strengths and similar players are what they were, and the projection and value models still read them.

**Why.** The candidate passed its registered gate on the 2026 season's first score, against both baselines and against
the published profile. Matt approved publication on December 3 and its terms on December 4: shown beside the
descriptive values, not in place of them; strengths stay last season's.

| Scored on 2026 (4,763 player-components with the minimum in 2025 and 2026) | Rank correlation with the 2026 value | Candidate's edge (90% interval) |
|---|---|---|
| Candidate (now 2.0.0's forecast) | 0.364 | |
| Version 1.1.0 (last season's adjusted, shrunk value) | 0.292 | +0.071 (+0.049 to +0.093) |
| Three-season average | 0.275 | +0.089 (+0.059 to +0.117) |
| Last season, raw | 0.242 | +0.121 (+0.091 to +0.150) |

Source: `cfb/research/output/vault_2026_first.json`, `candidates.profile`. The same file's `published` entry: 1.1.0 itself
did not pass on 2026 (it beat last season's value; its edge over the three-season average was +0.018, interval -0.002
to +0.036).

**How good it is, plainly.** Better than every alternative and still a weak forecast: a rank correlation of 0.36 leaves
most of next season unexplained. The ranges say so. On 2022 to 2025 (27,482 player-components, each season predicted
without being seen) the middle band of a typical component spans about 2.2 standard deviations, so a forecast at the
median reads roughly "14th to 86th percentile". A season's results fell inside a range made from the other seasons 79%
of the time (78% to 80% by season), against a nominal 80%. The page calls a projected percentile a lean, not a grade.
(`cfb/research/output/serve_ranges_profile.json`)

**What the test does not cover.** The models on the pages are the refit's (trials 13, 0 and 9, seasons 2016 to 2026); the
vault scored the same three trial numbers fitted through 2025. No test has scored the refit. The forecast assumes he
reaches a component's minimum next season; a player who does not play enough has no outcome to compare.

**The percentile.** The model's output is on each component's standardised scale. It is placed on the normal curve to
give a percentile among next season's qualified players, flipped where lower is better (sack rate, interception rate).
That is approximate at the extremes, and the page says so.

**Decisions (Matt, December 4), as for the fit.** Registered as champion by this change, with the card's `eval` moved to
the vault's set and metric (the earlier one, the correlation among players who changed teams, was never computed for
the forecast and stopped being the backtest's primary on December 1). The weekly backtest restates the stored result
of the 2026 opening (`backtest.stored_result`). Experimental until the rescore after the January 25, 2027 final.

**How it runs.** `cfb/portal/served.py` scores the profile after the fit, from the same day's inputs; the board's export
stops before writing anything if the forecast table for that day is missing. A build without the research tables keeps
the published board and pages.

**Fit 2.0.3.** `serve.py`'s range function takes the bounds to keep a range inside (0 and 1 for a share, none for the
profile's scale), and `served.py` and `export.py` gained the profile's step. All three are in the fit card's code list.
The fit's lists, shares and ranges are unchanged.

## 2026-12-04 · CFB system fit 2.0.1 → 2.0.2 (patch: the board's export also writes the defenders' listing; BOARD-DEFENSE)
**What.** `cfb/portal/export.py`, one of the fit card's code files, now also writes `defense_<window>.json`: the window's
edge rushers, defensive backs, linebackers and defensive linemen with last season's counts (`cfb/portal/defense.py`). It
is written before the fit list is built and reads nothing the fit list reads.

**Why a version.** The file is in the card's code list, so its hash changed. No model, input, list or number of the fit
changes: the listing has no model behind it (no ranking, projection or fit for defenders).

## 2026-12-04 · CFB system fit 2.0.0 → 2.0.1 (patch: the board file says its fit list is a projected share)
**What.** `cfb/portal/export.py` added the description of a served fit list (`fit`: what the number is, how the range was
made and how often it held) after the board file had been written, so only the programs file carried it. The page and
the standing test read it from the board file. It is now added before either file is written.

**Why.** Found on December 4 while extending the export, before 2.0.0 had been merged or any board had been made by it.
Without the fix the first refresh would have shown no share column and failed the new plausibility test, which stops
the portal job. No model, list or number changes. 2.0.0's record is kept as registered. A test now builds the export
with a served window and requires `fit` in the board file.

## 2026-12-04 · CFB system fit 1.1.16 → 2.0.0 (major: the vault candidate, refitted and served; CFBM-PUBLISH)
**What.** From the 2027 window a program's fit list is ranked by a new model: the share of the program's work at his
position (dropbacks, carries or targets) projected for an entrant in his first season there, with an 80% range. It is
the procedure registered as vault candidate `search_fit_v1` on December 2 (40 trials of search space v1 under seed 1,
ranked on the two seasons before the one predicted, the best three averaged), run again with 2026 among the seasons
it learns from and kept as fitted models that score every entrant at every FBS program each day. Best landing spots
compare a player's projection at a program with his own average across programs. The 1.x model (a chance of winning
the job within two seasons) no longer ranks anything.

**Why.** The candidate passed its registered gate on the 2026 season's first score, against every baseline and
against the published version (the entry of December 3). Matt approved publication on December 3 and its terms on
December 4.

| Scored on 2026 signed transfers (877 with a frozen prediction) | Rank correlation with year-one share | Candidate's edge (90% interval) |
|---|---|---|
| Candidate (now 2.0.0's procedure) | 0.451 | |
| Version 1.1.x | 0.367 | +0.084 (+0.023 to +0.143) |
| Raw production | 0.298 | +0.153 (+0.093 to +0.210) |
| Profile only | 0.285 | +0.166 (+0.096 to +0.233) |
| Share before the move | 0.282 | +0.169 (+0.111 to +0.226) |
| Transfer rating | 0.159 | +0.292 (+0.223 to +0.364) |

Source: `cfb/research/output/vault_2026_first.json`, `candidates.fit`.

**What the test does not cover, and the label says so.**
- The fitted models on the board are the refit's (trials 25, 2 and 14, on seasons 2021 to 2026), not the three the
  vault scored (2, 7 and 27, on seasons through 2025). Adding a season changed which trials rank best. No test has
  scored the refit; the 2027 season will.
- The test read a window after it closed (May 1). Read on January 15 of the 2025 window, as the board reads one, the
  same procedure's edge over a player's share before the move was +0.021 (90% interval -0.029 to +0.065, 629 signed
  transfers): not distinguishable from zero (`cfb/research/output/serve_early_fit.json`).
- In December a 2027 row lacks many inputs that exist by May (729 of the refit's inputs were missing for every row on
  December 3).

**The range.** From the procedure's own errors on 2023 to 2025 (2,414 transfers, each season predicted without being
seen), by position and band of the prediction. Nominal 80%; a season's results fell inside a range made from the
other seasons 76% of the time (82%, 79% and 71% by season). Quarterback ranges are very wide.
(`cfb/research/output/serve_ranges_fit.json`)

**Decisions (Matt, December 4).**
- Registered as champion by this change, not by `registry promote`: the card's frozen evaluation was recall at 10 on
  the 2021-2024 windows, which the new procedure was never scored on and which stopped being the backtest's primary
  metric on November 30. The card's `eval` now names the vault's set and metric.
- The weekly backtest restates the stored result of the 2026 opening (`backtest.stored_result`; `backtest/runner.py`
  `stored`) and fits nothing: the procedure is a search, and a sealed season is opened once. The block's target,
  metric, baselines and gate are unchanged.
- The 2026 window's board is not rebuilt (`export.FROZEN_WINDOWS`): the new version learned from that season. Its
  files stay as 1.1.16 wrote them and name that version.
- The model stays experimental until the rescore on the finished season, after the January 25, 2027 final.

**How it runs.** `portal.yml` scores the window before the board is built (`cfb/portal/served.py`: the model is read
from the private bucket by the hash in `cfb/research/output/serve_fit.json`) and fails without the scored table. On
December 4 it scored 113 of 116 entrants at 138 programs in about three minutes (run 47359611043). A build without
the research tables (a laptop, a pull request) keeps the published board. Ledger records of a served list carry the
target `year_one_share`, resolve after one season, and hold each player's share and range; earlier records are
untouched.

## 2026-12-03 · CFB system fit 1.1.16: the label's reason states both results (FIT-LABEL; wording only, no version change)
**What.** The card's `experimental:` reason, which the portal board prints above every program's fit list, described
only the first registered test (recall at 10 on 2021-2024, a tie). It now gives the two results on the measure the
gate has used since November 30, the rank correlation of the score with a signee's year-one share of his new team's
work: behind last season's production on the 2021-2024 windows, ahead of every registered baseline on 2026. The fit
column's tooltips on the board and the comparison page say the same in short.

**Why.** The vault's first score (the entry below) is published, and the page a program opens still quoted only the
older test. The model stays experimental: the card's November 30 amendment says 1.1.x does, and one season does not
overturn four windows.

| Windows | Signed transfers | Fit | Raw production | Edge (90% interval) | Source |
|---|---|---|---|---|---|
| 2021-2024 | 1,671 | 0.336 | 0.439 | -0.102 (-0.141 to -0.062) | `models/cfb/system_fit/backtest/1.1.11.json` (the last report on file; version 1.1.11) |
| 2026, regular season | 907 | 0.374 | 0.307 | +0.067 (+0.013 to +0.117) | `cfb/research/output/vault_2026_first.json`, `published` |

No model code, weights or data change. `tests/test_portal_board.py` holds the reason's numbers to those two files.

## 2026-12-03 · CFB player models: the 2026 vault opened, first score (VAULT-1; no version changes yet)
**What.** The sealed 2026 season was read once, on Matt's go, as of December 3 (891 finished games, the last on
November 28; run 47038874761 at `bcbaeae1`). Each candidate's stored file hashed to what its card registered before
anything was scored. Report: `review/cfb-models/vault_2026_first.md`, written from
`cfb/research/output/vault_2026_first.json`.

**Result.** All four candidates passed: the low end of the 90% interval of the edge is above zero against every
registered baseline.

| Candidate | Rows | Score | Best baseline | Smallest edge (90% interval) |
|---|---|---|---|---|
| Profile | 4,763 | 0.3636 | published profile 0.2923 | +0.0713 (+0.0488 to +0.0930) |
| Fit | 877 | 0.4513 | published fit 0.3669 | +0.0844 (+0.0234 to +0.1434) |
| Share | 9,224 | 0.5459 | `translated` 0.3824 | +0.1635 (+0.1525 to +0.1744) |
| Stay | 9,224 | 0.5973 | `no_entry` 0.3794 | +0.2179 (+0.2056 to +0.2294) |

The published versions on the same season, by their own registered tests: the profile 0.2923 (its gate not passed),
the projection 0.5063 against `carry` 0.5152 (not passed), the fit 0.3741 (passed).

**What it does not change yet.** No published model changes with this entry. A pass is for the procedure: each is
refitted with 2026 among the seasons it learns from (`cfb/research/refit.py`) and published under a plan of its own.
One season, the regular season only; the same files are scored again on the finished season after the January 25,
2027 final, and both scores are reported.

## 2026-12-03 · CFB player models: the vault's first score amended to the regular season (VAULT-1; no version changes)
**What.** Matt's decision of Dec 3, before any 2026 outcome was read: the vault's first score reads the 2026 regular
season (games through November 28, read as of December 3), not the season through the conference championship games,
and the vault opens on his go once the amendment is merged, not on December 7 or 8. It opens before the next pull of
2026 data, so every outcome is read from the same games. Each of the four candidates' entries carries the amendment
(`amended`) and keeps what it said before. The frozen files and their hashes, the rows, metrics, baselines, gates and
the rescore on the finished season are unchanged.

**Why.** The board goes to programs before the January window, and the refit and publication follow the opening.
The days gained were judged worth more than the title games.

**Measured first, on 2025.** The same code read that season before its title games (December 3, 2025) and after them
(December 8, 2025): `review/cfb-models/early_reading.md`. Every candidate's gate result is the same at both dates
(profile, share and stay pass; fit leads every baseline without clearing the strict gate), and scores differ in the
third or fourth decimal. The season-long share outcome read before the title games has a rank correlation of 0.9965
with the finished season's, against 0.9966 read after. The fit's rehearsal cannot show the difference: its outcome
is read as held on the day, so the two readings of a finished season are the same reading.

## 2026-12-02 · CFB portal value index 1.0.0 (new, experimental)
**What.** New model `cfb_player_value` (BOARD-VALUE): for a portal entrant over the backup minimum, the yards a program with an
opening should expect next season, from his last two seasons and the change in level of competition, shown as an index where 100
is an average FBS starter at his position. Production only; not a price.

**How it was chosen.** A first form, the player projection alone at programs with an opening, ordered the 2022-2025 windows'
entrants worse than last season's yards at every position (rank correlation QB 0.17 vs 0.38, RB 0.09 vs 0.25, WR 0.09 vs 0.24,
TE 0.21 vs 0.43) and was dropped. The second form's rows, check and gate were committed before any fit
(`cfb/portal/value_fit.py`).

**Results.** Leave one window out, 1,005 players; rank correlation with next-season yards, the model against last season's yards:
QB 0.44 vs 0.39 (edge 90% interval -0.02 to 0.11), RB 0.28 vs 0.20 (0.00 to 0.17), WR 0.31 vs 0.21 (0.03 to 0.17), TE 0.46 vs
0.47 (-0.12 to 0.10). The gate, a clear win at every position, was met only for receivers. A variant with the projection as a
fourth term scored at or below this one at every position. Matt decided (Dec 2) to ship it as experimental with that result
stated on the page. The 2026 window is its clean test. No other model changed.

## 2026-12-02 · NFL: the source revised its expected-points models (NFL-EPA-REVISED; no version changes)
**What.** nflverse recomputed its expected-points and expected-pass models for every season (first seen in the Dec 2
pull): EPA changed on about 85% of plays a season, by a median of about 0.07, and success flipped on about 3%. Same
plays, columns and types. The snapshots record the revision (mass-update override, Matt, Dec 2). No Sparvi code or
setting changed, so no card gets a new version: `nfl_team_efficiency` stays 2.0.0 and the four fourth-down models stay
where they are. The published NFL numbers moved with the Dec 2 refresh (commit `0a4adf1b`).

**How far the published numbers moved.** Finished seasons only (2016 to 2025, 320 team-seasons), where the revision is
the only change; end-of-season values without garbage time, before (`0a4adf1b^`) against after:

| Published number | Correlation, before and after | Team-seasons moving 3+ places in their season |
|---|---|---|
| Offense EPA/play, opponent-adjusted | 0.9984 | 3 |
| Defense EPA/play, opponent-adjusted | 0.9975 | 13 |
| Rushing offense EPA/play, opponent-adjusted | 0.9936 | 25 |
| Offense success rate | 0.9873 | 41 |
| Defense success rate | 0.9743 | 87 |
| Pass rate over expected | 0.9795 | 73 |
| Early-down pass rate | unchanged | 0 |

The headline ratings barely moved. Success rate and pass rate over expected moved more: success is a yes or no on each
play's EPA, so a small shift flips plays near zero, and pass rate over expected rests on the source's expected-pass
model, which was also refit. A past season's success-rate or pass-rate rank on the site can differ by a few places
from what it showed before Dec 2.

**Fourth-down models.** `nfl/fourth/data.py` reads game facts only (down, distance, field position, score, clock,
results), none of the source's model columns, so their training data did not change. The backtests agree to every
digit before (Dec 2, 12:25 UTC) and after (Dec 2, 23:01 UTC, run 46990441064): win probability Brier 0.15839 (baseline
0.16984, passed), conversion ECE 0.01650 (passed), field goal ECE 0.01555 (not passed, as before), net punt MAE 6.5190
(baseline 6.6042, passed). The fourth-down chart changed in 10 of its 945 cells with the Dec 2 refresh, which also
added a week of games: six from go to toss-up, three from kick to toss-up, one from toss-up to kick, none between go
and kick.

**Team efficiency.** `nfl_team_efficiency` has no backtest on record (its card is marked experimental until its
harness port), so there is no backtest before and after. The build chooses its penalties again on every refresh, and
on the revised values it chose the same ones: 3200 for the forecast ratings and 300 and 800 for the schedule
correction. Next-week margin error at that penalty was 10.379 points before and 10.372 after (the later figure also
has one more week of games).

**Frozen articles.** The Jacksonville and offense-or-defense articles' prose values did not change. Their explorers
read the live data, so a chart there can show the revised values next to prose written on the earlier ones.

## 2026-12-02 · CFB player models: four vault candidates registered (CFBM-V; no version changes)
**What.** Matt chose the candidates for the 2026 vault on Dec 2. Each is a search's procedure, not a hand-picked model:
the trials of space v1 under seed 1, ranked on the two seasons before and the best three averaged. They are written in
each card under `backtest.vault.candidates`, with the search of record, the rehearsal and the gate:

- **Profile** (`search_profile_v1`): a candidate for the published profile under the card's test as amended on Dec 1;
  it must beat last season's value, the three-season mean and the published profile.
- **Fit** (`search_fit_v1`): a candidate for the published fit model under the card as it stands (pooled rank
  correlation among signees) against the card's four baselines and the published model. Its edge over three of those
  baselines and over the published model was not computed on the development seasons.
- **Share and stay** (`search_share_v1`, `search_stay_v1`), in the projection's card: component tests with their own
  targets and gates (strict against every baseline, within position group). Neither is a candidate for the published
  projection, whose registered test is unchanged.

**Why under `vault.candidates` and not `candidate:`.** That key makes the weekly backtest refit the candidate, which
here is a search of several hours.

**Not changed.** No published version, no registered gate, no primary metric. No 2026 outcome has been read: each
entry's `frozen` field is filled by the freeze (the sha256 of its predictions file) before the vault opens, on games
through the conference championships, and the same files are scored again after the January 25, 2027 final.

## 2026-12-02 · CFB system fit 1.1.15 → 1.1.16 (patch: similar players come from the entrant's own level or above)

- **What changed:** `board.similar` takes an entrant's nearest player-seasons from his own level or above (Power from
  Power; Group of Five from Group of Five or Power; FCS from any). Matt's decision, Dec 2 (BOARD-SIMILAR-LEVEL).
- **Evidence (last January's board, seasons 2023-2025):** FCS seasons are 2,261 of the pool's 5,121, so at any level a
  Power entrant's similar players were FCS seasons 151 times in 375. Limited to his level or above, the three nearest
  are a median 17% farther for Power entrants (41% at the 90th percentile; 0.42 of the typical distance against 0.35)
  and 5% for Group of Five entrants.
- **Why a version:** `board.py` is in the card's code list. No fit, projection, list or ledger record changes.
- **Metrics:** unchanged.

## 2026-12-02 · CFB system fit 1.1.14 → 1.1.15 (patch: similar players carry their level)

- **What changed:** `cfb/portal/board.py` adds to each similar player the level his team played at that season
  (`labels.tier`: Power, Group of Five or FCS). The board and the player pages show it (BOARD-READ: an SEC starter's
  similar players could be FCS names with nothing saying so). Which players are similar is unchanged.
- **Why a version:** `board.py` is in the card's code list. No fit, projection, list or ledger record changes.
- **Metrics:** unchanged (the fit model and its inputs are untouched).

## 2026-12-02 · CFB system fit 1.1.13 → 1.1.14 (patch: the ledger's lists follow the site's own-program rule)
**Why.** 1.1.13 left a player out of his own program's lists on the site only. The ledger's lists, which began on
Dec 2, were built two ways: from the site's build on a day with no announced-only players, and from a separate build
that still listed a player at his own program on other days. Matt, Dec 2: the ledger matches the site.

**What changed.** `board.build` leaves a player out of the lists of the program he is leaving whoever calls it. The
ledger is append-only: the lines written on Dec 2 stay, and a list that named a player at his own program is recorded
again without him the next day, as any changed list is.

**Not changed.** The fit model, its training rows and its scores; the registered metrics are the same record as
1.1.13.

**Record.** Registered on the laptop.

## 2026-12-02 · CFB system fit 1.1.12 → 1.1.13 (patch: a program's lists leave out its own departing players; BOARD-OWN-TEAM)
**Why.** On the live board, Minnesota's quarterback list ranked the quarterback who is leaving Minnesota, and a
player's best landing spots could include his own team (47 of the 1,352 players on the 2026 board, found Nov 30).
`cfb/portal/board.py` is in the card's code list, so the change needs a version.

**What changed.** On the site's board (`build(announced=True)`, the default), a player is left out of the fit and
projected-yards lists of the program he is leaving, and that program is left out of his best landing spots. On the
page, the yards beside a landing spot are labeled, and the column's note says the spots are ordered by fit (it still
said by projected yards).

**Not changed.** The fit model, its training rows and its scores; the registered metrics are the same record as
1.1.12. The ledger's lists (`build(announced=False)`) are built as they were when their record began on Dec 2: whether
they should also leave out a player's own program is a question for Matt, since it changes what is recorded.

**Record.** Registered on the laptop. The committed board files change at the next portal board refresh.

## 2026-12-02 · CFB system fit 1.1.11 → 1.1.12; CFB player projection 1.2.2 → 1.2.3 (patch: replacement level; BOARD-VOR)
**Why.** Reading the live portal board as a recruiting coordinator would (Dec 2), value over replacement read low for
Power-conference players. The number is a player's shrunk (regressed) adjusted EPA per play, minus the average of
backups at his position and level, times his plays; the backups' average was taken on their unshrunk values. A regressed
player was being compared with an unregressed level. Matt approved the change on Dec 2. `cfb/fit/labels.py` is in both
cards' code lists, so each needs a version.

**What changed.** `labels.value_over_replacement` takes the backups' volume-weighted average on their shrunk values, the
same values the player is measured on. Checked on seasons 2021-2025 only, with a stand-in for "backup" (outside his
team's top one, three or two by volume at QB/RB, WR, TE, with the backup minimum): among Power-conference starters at
or above their position's median, the share above replacement goes from 69% to 85% at running back, 88% to 95% at
receiver and 0% to 66% at tight end; quarterbacks are 99% either way. Among Group of Five starters at or above the
median it is 100% before and after. The board page's wording says both numbers are regressed the same way.

**Not changed.** Either model: neither reads value over replacement or the replacement level (they are carried in the
outcomes table for the board and for reports). The registered metrics of 1.1.12 and 1.2.3 are the same records as
1.1.11 and 1.2.2. The board's market tier 1 rule reads the sign of value over replacement for former four- and
five-star recruits, so a few players' tiers can move with the next board refresh.

**Not explained by this.** On the 2027 board (2026 statistics) a Power-conference starting quarterback at the 70th
percentile reads slightly below replacement. Quarterbacks are unaffected by this change in 2021-2025, so the cause is
the 2026 replacement level itself, which has not been examined: no 2026 row is read by hand before the freeze
(VAULT-EARLY). The level rests on about 25 to 35 backups a level at quarterback and moved between 0.15 and 0.21 across
2019-2025 (stand-in definition). Row BOARD-VOR stays open for it.

**Record.** Registered on the laptop. 1.2.3: 4 of its 87 training-data hashes differ from 1.2.2's, all current-season
files that change with every pull. 1.1.12: none of its 86 differ from 1.1.11's.

## 2026-12-01 · CFB player profile: the gate is judged within component (CFBM-G3). No model changed
Matt's decision of Dec 1, after the first search on the profile (PLAN-cfb-models, CFBM-3a). A second dated `amended`
in the card's block the same day; no version, and no published value of the profile changes.

- **G-PROFILE-WITHIN (`cfb_player_profile`).** The rank correlation is taken inside each component and season and
  averaged by rows, not pooled over all player-feature pairs (`within: [fold, feature]` in the block; the runner
  reports the pooled figure beside it). Rows, the two baselines and the strictness are unchanged.
- **Why.** The first profile search scored +0.07 on outcomes shuffled within component and season, where nothing
  about any player is left to find: components differ in their average among players who qualify two seasons
  running, and the pooled measure pays a model for knowing it. Of the search's pooled edge over the published profile
  (+0.051), about +0.015 was that. The profile ranks players inside a component, so its test is taken there.
- **What was known when it was decided.** In the research build, on outcome seasons 2022 to 2025, the published
  profile scores 0.329 within component against 0.277 for last season's raw value and 0.285 for the three-season
  mean. So it is expected to pass, on seasons already seen; that is not independent evidence, and the profile keeps
  its `experimental` flag until the sealed 2026 season is scored.
- **In the harness.** `backtest.metrics.score_in` and a `within` argument to the paired bootstrap; `runner.evaluate`
  reads the block's `within`. A block without it is scored exactly as before (every other model).

## 2026-12-01 · CFB player profile: the gate asks who will play well next season (CFBM-G2). No model changed
Matt's decision of Dec 1 (PLAN-cfb-models, CFBM-R): the profile answers "who will play well next year". A dated
`amended` in the card's block; no version, and no published value of the profile changes.

- **G-PROFILE-NEXT (`cfb_player_profile`).** Three changes to the registered test: the rows are every player with the
  feature minimum in both seasons, not only those who changed teams; the primary metric is the rank correlation; and a
  second baseline, a fixed three-season weighted mean of his raw values (seasons count by opportunities times 5, 4 and
  3, plus the feature's minimum at the feature's average; no fold was used to choose it), which the profile must also
  beat by a paired edge whose 90% interval is above zero. Movers and stayers are reported as segments on every run;
  the mover test stays in `cfb/profile/validate.py`.
- **Dry run on the registered folds (2021-2025), laptop, no report written:** rank correlation 0.318 on 22,718
  player-feature rows; last season's raw value 0.288, edge +0.030 (90% interval +0.024 to +0.036); the three-season
  mean 0.295, edge +0.023 (+0.014 to +0.032). It passes. Official numbers come from the backtest workflow.
- **What the pass is worth.** Little on its own. The every-player comparison had been a reported secondary since Nov 15
  (Pearson: adjusted 0.324, raw 0.300, edge +0.024), so the direction was known when the gate was amended. The profile
  keeps its `experimental` flag, with the reason rewritten to say so, until the sealed 2026 season is scored.
- **Its limit.** The rows are players who had the opportunities next season: how well he plays if he plays. Whether
  he plays is not scored here.

## 2026-11-30 · CFB player models: three gate decisions registered (CFBM-G). No model changed
Matt's decisions of Nov 30 on Phase 0 of the player models program (PLAN-cfb-models), each a dated `amended` or rule
in the card's block. No version, published number or page changes; every champion keeps its status.

- **G-FIT (`cfb_system_fit`).** The primary metric changes from recall at 10 over successful transfers to the rank
  correlation of the score with a signee's year-one share of the team's work, with his share before the move as a
  fourth baseline. The registered windows (2021-2024), decision dates, training rule and block are unchanged. Reason:
  the recall gate could not detect an edge under about half the model's skill (Phase 0, section 5). Dry run of the
  amended block on the laptop (not the official run): rank correlation 0.336 on 1,671 signees; edges +0.084 over the
  transfer rating (90% interval +0.034 to +0.133), +0.006 over profile only (-0.030 to +0.040), -0.102 under raw
  production (-0.141 to -0.062), -0.108 under share before (-0.148 to -0.067). The champion fails the amended gate,
  as Phase 0 said it would, and stays experimental. Recall at 10 is reported on every run and the card's published
  recall numbers are read from the same report as before (values unchanged). The label-permutation test is now the
  mean rank correlation of shuffled-label models over five seeds (passes).
- **G-CAND (all three player cards).** A block that names a candidate must list the champion's prediction as a
  baseline and in the gate; the runner refuses one that does not. No candidate is registered.
- **G-PROFILE (`cfb_player_profile`).** One secondary added: the movers test with FCS games included, for outcome
  seasons 2023 on. Result: adjusted r 0.236 against raw 0.190 on 5,514 rows, edge +0.045 (90% interval +0.031 to
  +0.059); on FBS games alone for the same seasons the edge is +0.009 (-0.007 to +0.025). A secondary, read after
  the registered folds had been seen: it does not change the profile's gate or its experimental status. Every other
  value in `cfb/profile/output/validation.json` is unchanged.

## 2026-11-30 · CFB system fit 1.1.10 → 1.1.11 (patch: announced transfers on the board; PORTAL-ANNOUNCED)
**Why.** The 2027 board had no players, and won't from CFBD until the window opens, while players are announcing now
(Matt, Nov 30). `cfb/portal/board.py` is in the card's code list, so the change needs a version.

**What changed.** The site's board loader (`UpcomingLoader`) adds players who have said they will transfer
(`ingest/cfb/announced.py`, from On3's transfer wire) to CFBD's portal entries for the coming window
(`board.with_announced`): a player CFBD already lists keeps CFBD's row, a player who withdrew is left out, and each
board player carries a status (announced, or in the portal). Because the entries are what the board reads everywhere,
an announced player also counts as leaving his program in its "open" figure and is ranked in every program's lists.
The ledger's lists are built with `build(announced=False)`: CFBD's entries alone, as before.

**Not changed.** The fit model, its training rows and its scores: `cfb/fit/` is untouched, and the registered metrics
are the same record as 1.1.10 (recall at 10 0.1479 against 0.1425 to 0.1527 for the baselines; still experimental).
The player projection's card does not list `board.py`, so it has no new version.

**Record.** 1.1.11 was registered on the laptop: 4 of its 86 training-data hashes differ from 1.1.10's, all
current-season files that change with every pull.

## 2026-11-25 · College basketball team rating 1.0.0 (new model; CBB-0)
**Why.** The first college basketball model: team strength that forecasts a game's margin, total and winner. Model,
card and backtest only. No pages, no ledger forecasts and no daily job yet.

**What it is.** Each Division I team has an offense, a defense and a tempo, fit by ridge regression on the season's
games before the forecast date and refit for every game date. Efficiency (points per 100 possessions) is the league
mean plus offense minus the opposing defense plus home court; tempo is the league mean plus the two teams' tempos. The
ridge pulls each rating toward last season's final rating with the weight of 5 games. A second stage regresses the
ratings' margin error on four feature groups (three-point luck, availability, continuity, form), each from games
before the forecast date. Code: `cbb/ratings/` (`model.py`, `features.py`, `scoring.py`); development:
`cbb/ratings/develop.py`.

**How it was chosen.** Seasons were given roles before any run: 2021 seeds 2022's prior; 2022 and 2023 choose the
settings and the feature groups; 2024 and 2025 are development seasons (an earlier prototype had already scored them);
2026 is the registered test and cannot be loaded by a development run.
- Settings, 45 combinations on 2022-2023: prior weight 5 games, carry-over 1.0, no recency weighting (margin error
  9.02 points). The surface is flat: seven settings are within 0.05.
- Feature groups, leave-one-group-out on 2022-2023: three-point luck, availability, continuity and form are kept.
  Rest, four factors and portal minutes are dropped; removing the portal group lowered the error by 0.029 points
  (90% interval 0.019 to 0.040). Luck and form are the two whose removal clearly hurts; availability and continuity
  are kept by the rule with intervals that reach zero.

**Development, 2024 and 2025 (11,281 games, walk-forward).** Margin error in points:

| Forecast | MAE | Model minus it (90% interval by game date) |
|---|---|---|
| Home court | 11.32 | -2.33 (-2.48 to -2.18) |
| Last season's ratings, never updated | 10.17 | -1.18 (-1.27 to -1.09) |
| The source's pre-game Elo | 9.70 | -0.71 (-0.83 to -0.60) |
| Ratings alone | 9.07 | -0.08 (-0.10 to -0.05) |
| Ratings with the second stage (the model) | 8.99 | |

Total: 13.16 points against 14.81 for the earlier seasons' mean. Home win probability: log loss 0.529, 72.5% of
winners called, calibration error 0.014. By month the error is largest in November (9.65) and near 8.8 from January
on. The closing line, as an aggregate benchmark on the 93% of games that have one: 8.80 against the model's 8.99.

**Registered test.** Season 2026, one read, in the backtest harness (`models/cbb/team_rating/backtest.py`). Gate
(Matt, Nov 25): margin error below home court, last season's ratings and the source's Elo, each with the 90%
interval of the difference below zero. The module run on 2025 reproduces the development numbers for that season
exactly. Until the report is recorded on main the card is flagged experimental.

**Checked.** Forecasts and features for a date do not change when every later game is changed
(`tests/test_cbb_model.py`); the ratings recover known strengths on synthetic games; a development run cannot load
2026 or any table as of a date after October 31, 2025.

## 2026-11-23 · Stuff+ 2.0.1 → 2.0.2, Location+ 3.0.0 → 3.0.1, Pitching+ 2.0.1 → 2.0.2 (patch: stored models, no model change; MODEL-ARTIFACTS)
**Why.** The refresh refit the bagged models every time its inputs changed, about 65 minutes plus two 25-minute
out-of-sample fits, although the training seasons don't change during a season.

**What changed.** `train.py` and `robustness.py` take their fitted bags from a model store
(`baseball/pitch_quality/artifacts.py`). A fitted set is one bundle of LightGBM text models, named by a key made from
what training reads: `train.py`, `features.py`, the LightGBM version, each training season's raw file and the listed
heights of the batters in those seasons. A bundle is looked up in the local store, then the private bucket, and fitted
only when neither has it. Scoring always uses boosters parsed from the bundle, so numbers don't depend on whether the
model was fitted in the same process. In the refresh, a new fit is uploaded (the bucket is append-only: one object per
key) and its key and sha256 are recorded in `baseball/pitch_quality/model_artifacts.json`, committed with the data; a
bundle that doesn't match that record stops the run. The repeatability check moved with the training: when the
out-of-sample set has to be fitted it is fitted twice and must come out identical. `artifacts.py` is not in the cards'
code lists: it decides which stored fit is used and never changes a fit.

**Checked.** A reloaded booster predicts exactly what the fitted one did, with the same trees and gain importance: on
one real model group (103,330 pitches, max difference 0) and in `tests/test_training.py` for all three families.
On this machine, `train.py` run twice (first fitting, then from the store) wrote identical files, all 117 (grades,
scale reference, importance, the 90 model files, pitch-level predictions), and `robustness.py` likewise (3 files).
The key ignores a batter added to the heights file later and changes with a training season's file, a training
batter's height or the model code.

**Registry.** Patch versions, registered as champions directly: the models are the ones already published. Location+'s
backtest block loses its `candidate: 3.0.0` line (dated `amended` note: 3.0.0 passed and was promoted, so the block
tests the published version). Until the backtest workflow records reports for the new versions on main, Stuff+ and
Location+ show their experimental reason, which says so.

**After merge.** The first refresh finds no stored fit, trains as before, uploads and records. From then on the model
step is a download. Not done here: scoring still runs over every season each refresh (on this machine 38 minutes for
`train.py` and 13 for `robustness.py` with stored models, against 248 and 28 when fitting; CI is about four times
faster), and the backtest workflow still refits its own folds.

## 2026-11-20 · Triple-A → MLB translation 1.0.0 → 2.0.0 (major: a line for 50-149 PA/BF; M5-EB)
**Why.** The translation covered players with 150+ PA or batters faced in Triple-A; the tools showed nothing below
that, which is where most mid-season call-ups are. Stretching the published line down to them treats 60 plate
appearances like 500.

**What changed.** A second line for 50-149 (`baseball/aaa_translation/small_sample.py`): each Triple-A rate is shrunk
toward the Triple-A mean by its reliability, pa / (pa + k), and put through a line fit on every pair down to 50,
weighted by the MLB sample; its 80% range widens as the sample shrinks. Rate metrics only (hitters: chase, zone
swing, zone contact, whiff, K%, BB%, hard-hit, EV90, xwOBA, wOBA; pitchers: K%, BB%, CSW, whiff, chase, xwOBA).
Unchanged: the published line for 150+, and Stuff+, Location+, Pitching+ and RV+, which are not translated below 150.
The pages apply it (`Sparvi.translate`): the Triple-A explorer's translated view lists lines from 50, and player pages
translate a selected line from 50 with a "small sample" note.

**How it was chosen and tested.** Development folds that never read 2026 (`development.json`): shrinking helped only
where the published line doesn't reach (fold 2025: 50-149 hitters +3.7%, pitchers +2.9%; at 150+ −1.0% and +0.2%), age
added nothing, and the combined xwOBA model was no better than xwOBA's own line. Pre-registered Nov 20 (gate, Matt: on
2026 pairs with 50-149 PA/BF, scaled RMSE beats the published line stretched down, strict, hitters and pitchers
each). Two dated amendments are in the card: the label-permutation test runs 20 shuffles (row A5-PERM), and each
metric's sample is taken as PA or BF times its Triple-A-wide count per PA, because the site's files carry PA and BF
only (development folds, 50-149: hitters 0.8629 with exact counts and 0.8629 from PA; pitchers 0.9596 and 0.9598).
Result as amended, local run (CI's is the run of record): scaled RMSE 0.872 against 0.900, edge 0.029 (90% interval
0.017 to 0.041); hitters 0.034 (low end 0.016), pitchers 0.025 (0.010); all leakage tests pass. The first official
run, before the second amendment, gave the same pooled numbers to three decimals.

**Decided with it (Matt, Nov 20).** A hard switch to the published line at 150: a blend from 100 to 200 was no more
accurate on the development folds (everyone with 50+: hitters 0.8338 against 0.8337, pitchers 0.9499 against 0.9507),
and the switch is what was tested. The two lines differ by about 0.15 MLB SDs for a player at 150, and the method note
says so. The constants are fitted by hand on every pair on file (735 hitter and 954 pitcher pairs, 2023-2026; 283 and
525 under 150) and committed in `small_sample.json`, because the refresh has no Triple-A history seasons; the build
reads the file and never refits. Refit each offseason as a minor version.

**Registry.** Registered as champion directly: the card's frozen evaluation (the combined model's cross-validated R²
on 150+ pairs) is untouched by the addition. The card's backtest block now says what it covers (`covers`), and pages
print that beside "validated": the 150+ line predates the harness and its port is still A5-port.

**Reported on 2026, not gated** (`test_report.json`, exact counts): at 150+ the candidate is no better (hitters −0.8%,
pitchers 0.0%); 80% range coverage at 50-149 is 79% and 78% (the published band stretched down: 73% and 75%).

## 2026-11-20 · CFB power rating 1.1.0 → 1.1.1 (patch: week-end Elo skips games against unrated opponents; CFB-AUDIT-NEXT)
**Why.** Checking the first rebuild after AUDIT-CFB, the largest change against the published ratings was Jacksonville
State in 2023 week 1: Elo 1499 → 1300, 5.6 points of power. The new game order is right (the later of its two week-1
games); the value it lands on is not. In the source's games table, a game against a team with no Elo (an FCS opponent)
leaves the rated team's Elo unchanged (pre-game equals post-game in all 605 such games, 2022-2026), and from 2022 on
that value is not the one the team carries: the next rated game starts from the previous rated game's post-game value
(219 of 219 season openers agree with the next game; of the 386 with a rated game before them, 362 differ from it, by
10 points at the median, more than 25 in 87 and up to 342). `elo_by_week` took a team's Elo from its latest game, so a
week in which that game was against an FCS opponent published the off-chain value. This was true before AUDIT-CFB as
well; the stable order only changed which weeks showed it.

**What changed.** `cfb/adjusted_ratings/adjusted.py` `elo_by_week`: games against an opponent with no Elo are skipped,
so such a week keeps the rating from the team's latest rated game (before its first rated game: that game's pre-game
value). A team with no rated game at all keeps the old rule. The fit, the blend and the backtest are untouched: the
backtest reads each game's own pre-game Elo and scores FBS games only.

**Effect** (local raw data pulled Nov 13; ratings rebuilt with 1.1.0 for the comparison). 393 of 26,517 team-weeks get a
different Elo, about 80 a season from 2022 (none earlier): 0.3 points of power at the median, 9.9 at most (Duke, 2023
week 2: Elo 1250 → 1592). In 2026, 76 team-weeks, the largest LSU in week 5 (1736 → 1868, 3.8 points). The latest
published week moves for one team (Wake Forest, 0.2 points). Late November is when most FBS teams with an FCS game
left play it, so without this the current week's ratings would carry these values after the next refresh.

**Also found, not changed here.** (1) The local rebuild of 1.1.0 reproduces the audit's backtest (power 12.547, Elo
12.682, power minus Elo −0.135) but not its count of changed team-weeks against main (2023: largest change 5.6 points
here, 3.6 in the pull request's job). The raw data differs (this machine's pull is two days older than CI's cache), so
this is not evidence that the order still depends on the machine; compare again after the first refresh on main.
(2) Three player-level modules (`cfb/proj/pit.py`, `cfb/profile/events.py`, `cfb/fit/systems.py`) decide garbage time
from the raw score fields. Exchanged score fields don't matter there (they use the absolute margin), but running
scores above a team's final do: 1,107 plays in 57 games (0.06% of plays, 150 to 240 a season from 2021) are dropped as
garbage time that the integrity rule would keep. Left for after VAULT-1: those models' Phase 2 pre-registration is
locked. (3) The 1.1.0 record carries 1.0.0's metrics, and so does this one: the committed outputs are still the last
refresh's (Nov 15), and this machine's raw data is older than that, so nothing rebuilt here is committed. The first
refresh on main writes the outputs these versions describe.

## 2026-11-20 · Location+ 3.0.0: location value given the pitch (LOC-TYPE); Stuff+ and Pitching+ 2.0.1
**Why.** Location+ 2.0.0 was a model on where the pitch crossed the plate and the count, with no knowledge of the pitch. It was steady (split-half 0.70) but did not predict next-season run value (frozen set r 0.008).

**What changed.** Location+ is now what the location adds to the pitch: the Pitching+ model's prediction minus the prediction of the same model without its two location inputs, averaged over a pitcher's pitches. `train.py` fits Stuff+, Pitching+ and the no-location model (`no_loc`) and derives the location value in `predict_all`; the location-only feature set stays in `features.py` because the backtest's baseline refits it. Stuff+ and Pitching+ are byte-identical to 2.0.0 (same model files and pitch-level predictions) and get patch versions only because `train.py` and `features.py` changed.

**How it was chosen and tested.** Four variants were compared on development folds that never read 2026 (`development_location.json`, outcomes 2024 and 2025): only this one predicted (r +0.147 with next-season RV/100, 90% interval +0.077 to +0.210; location alone +0.030, with pitch type -0.006, command spread +0.000). The backtest was then pre-registered as candidate 3.0.0 (gate, Matt: beat the 2.0.0 features on the same fold, strict). Official full run on main, Nov 20: r 0.157 against 0.014, edge +0.143 (+0.076 to +0.203), all leakage tests pass; partial r given Stuff+ +0.129 (+0.040 to +0.223; reported, not gated). The local dry run gave 0.169, which is 0.012 from CI and just outside the ±0.01 cross-machine standard; Matt accepted CI's number (Nov 20). The seed sensitivity below is the likely cause.

**Results.** Frozen eval set (fit on 2024, grade 2025, predict 2026; 324 pitchers): r with next-season run value 0.008 → 0.193 (90% interval 0.091 to 0.285); Stuff+ 0.305 and Pitching+ 0.318 unchanged; last season's results 0.193. Location+ minus Stuff+ -0.112 (-0.228 to -0.001). Year to year 0.68, split-half 0.71, Triple-A to MLB 0.04. Among qualified 2026 MLB pitchers the new grade correlates 0.81 with the old one (mean change 5.4 points, largest 30), 0.09 with Stuff+ (was -0.23) and 0.27 with results (was 0.09).

**Known weakness.** Seed sensitivity (562 MLB pitchers with 300+ pitches, seeds 7 vs 8): mean 0.74 points, max 6.0, 26% of pitchers move more than 1 point and 5% more than 2 (2.0.0: 0.12 / 0.6; Stuff+ 0.35, Pitching+ 0.38). The grade is a difference of two models on a narrower scale, and the no-location models stop after 15 to 190 trees. Matt chose to ship the tested spec (Nov 20) and stabilize it as a follow-up (row LOC-STABLE): any change to how the two models are trained has to be checked on the development folds and retested.

**Pages.** The stuff-or-command article's finding changed with the grade (it had reported that location did not carry forward) and was rewritten from the new intervals; the glossary and the Location+ descriptions on the tools follow.

## 2026-11-20 · Location+ 2.0.0 → 3.0.0 (promoted)
Frozen eval set: Out-of-sample year over year: models refit on the earliest season only, grade the next season, and correlate with the season after's run value (MLB pitchers with enough pitches both years). Same split as the published Stuff+ validation.. r_next_rv: 0.007667 → 0.193. Live: not yet available (no ledger forecasts).

## 2026-11-20 · NFL opponent adjustment 1.0.1 → 2.0.0 (major: the schedule correction gets its own penalty, NFL-SCHED)
**Why.** The "opponent-adjusted" numbers barely differed from raw: across the 32 teams in 2026 (week 10) the largest
|adjusted − raw| was 0.008 EPA/play on offense (sd 0.002) and 0.011 on defense (sd 0.003), against a spread between
teams of 0.087 and 0.069. Cause: one penalty (λ = 3,200 plays) served two uses. It is chosen by next-week margin MAE,
where a free slope on the rating gap absorbs any uniform shrinkage, so that search says little about how large the
strength coefficients should be (MAE 10.380 at 1,600, 10.379 at 3,200, 10.381 at 6,400). The same heavily shrunk
strengths were then subtracted as the schedule correction: with about 520 plays a team by week 10, a coefficient keeps
roughly 520 / (520 + 3,200) = 14% of its size.

**What changed.** `football/common/adjust.py`: `ridge_ratings(..., lam_schedule=)` fits the opponent strengths the
correction subtracts with their own penalty; `off_ridge`/`def_ridge` (forecasting) still use `lam`; `cell_cv` scores a
penalty by held-out-game EPA/play. With `lam_schedule=None` the function is unchanged (college football calls it that
way: `cfb/` outputs are byte-identical on the same data). `nfl/team_efficiency/adjusted.py` chooses the schedule
penalty by leave-one-game-out within each complete season (2016–2025, 294,000 plays): predict each side's EPA/play in
the held-out game as mean + offense + defense + home. Forecast λ stays 3,200. New file `football/common/simulate.py`
(added to the card's code): seasons with known strengths and unequal schedules.

**Results.** Held-out-game skill (1 − squared error / squared error of the league mean) with one penalty for every
strength, by λ: 100 9.9%, 200 11.0%, 300 11.6%, 400 11.8%, 600 11.7%, 800 11.3%, 1,600 9.1%, 3,200 6.3%, 6,400 3.8%.
The forward version (fit on earlier weeks only, weeks 4 on) also peaks at 400 (8.9%; 3,200: 4.1%). With separate
penalties for offense and defense strengths (35 pairs), the best is **300 for offenses and 800 for defenses, 12.2%**
(400/800 12.1%, 300/600 12.1%); an earlier forward-only run of the pairs picked the same one. A moments estimate
agrees: play EPA variance 1.3 over true team variance is about 240 plays for offenses and 400–1,300 for defenses,
because defenses differ less from one another. Chosen: the pair (Matt asked for the recommended option on each open
question in the pull request, Nov 20; this was the recommendation). The build uses the pair whenever it beats the
best single value.
- Size, 2026 week 10: largest correction 0.019 EPA/play on offense (sd 0.006), 0.038 on defense (sd 0.014); before,
  0.008 (0.002) and 0.011 (0.003). That is 7% and 20% of the spread between teams, up from 3% and 4%. An offense's
  correction comes from the defenses it faced, which are the more heavily shrunk, so offenses move less.
- Simulation (40 NFL-sized seasons, division rivals twice): share of each team's true schedule effect recovered, full
  season 73% (slope of estimate on truth 0.71), through week 10 60%; at λ = 3,200, 39% (slope 0.24). Error against a
  team's true strength: raw 0.0400, adjusted 0.0369 (at 3,200: 0.0382).
- Rankings, 2026 week 10, new adjusted vs. old adjusted: offense 12 teams move, none by more than one place; defense
  17 (largest 6: New England 26th → 20th; Philadelphia 24th → 19th, Atlanta 16th → 12th; Carolina 20th → 24th, New
  Orleans 21st → 25th); net 18 (largest 4: Denver 12th → 8th; Detroit 9th → 12th). The top five in net EPA/play are
  unchanged.
- Next-week margins (2,160 games): adjusted 10.478 vs. raw 10.472 (difference +0.007, 90% interval −0.019 to +0.031;
  with the old correction 10.469). No measurable difference from raw either way: the published note already said so,
  and still does. Shrunk ratings 10.379, unchanged.

**Decided with it (Matt, Nov 20: the recommended option on each).** The default view stays opponent-adjusted: the
correction is supported by held-out EPA and by simulation, though not by next-week margins. The two NFL articles
(`nfl/jacksonville`, `nfl/offense_defense`) are frozen analyses that read `adjusted_team_week.csv`; they were not
re-run, and each now cites version 1.0.1 and says the tool has since changed.

Registered as champion by this change rather than by `registry promote`: the card's frozen evaluation (next-week margin
MAE of the shrunk ratings, 10.379) is untouched by it and can't show what the change is for.

## 2026-11-20 · CFB power rating 1.0.0 → 1.1.0 (minor: play-by-play integrity rule, blend parts published; AUDIT-CFB)
**Why.** /status/ listed 58 games whose play-by-play final is 9+ points from the official result, "kept in the ratings"
with no rule. Five reach the official score with home and away exactly exchanged (2020 San José State at New Mexico,
2020 Hawai'i at San José State, 2023 South Carolina at North Carolina, 2023 South Alabama at Eastern Michigan, 2024
Coastal Carolina at UTSA); 36 have a running score above a team's final (e.g. 100-80 for a 41-38 game); 17 stop short.

**What changed.** `football/dbt/models/intermediate/int_cfb_game_integrity.sql` (new, added to the card's code) gives
every completed game a class (match, swapped, over, under) and a decision, with CFBD's games table as the authority;
`stg_cfb_plays.sql` applies it. Swapped: the game's offensive touchdowns and made field goals say whether the team
labels or the two score fields are exchanged (the two readings must differ by 7+ points), and that one is put right:
`repair_teams` exchanges offense and defense, `repair_scores` exchanges the score fields (which only feed the
garbage-time flag); if the scoring plays can't tell, teams stay as labeled and the running score is ignored. Over and
under: kept, because teams, yards and EPA don't depend on the score fields; a play whose running score is above a
team's official final gets no margin and is never garbage time. A play naming a team that isn't one of its game's two
teams is dropped (the build fails above 0.5% of a season's plays). No game is excluded (`cfb_pbp_exclude_gap` is off).
`adjusted.py`: no change to the fit; `power_team_week.csv` gains the rating's two parts in points (`power_epa`,
`power_elo`; they sum to `power`) and `metrics.json` their spread and correlations. The blend is unchanged.

**Not decided here (options in the pull request).** Whether the five swapped games have exchanged team labels (the
audit's reading) or exchanged score fields can't be told from the finals alone; three of the five involve relocated
or neutral-site games, where a flipped home/away designation would exchange the score fields and leave the teams
right. The rule reads it from each game's scoring plays instead of assuming. Whether to exclude the worst games
outright is left off.

**Before/after.** From the pull request's rebuild job (`cfb-rebuild-report`, commit 44b8971, the refresh's cached raw
data, no new pull; 2,917 backtest games both times). The committed outputs are still 1.0.0's until the next refresh on
main, and the 1.1.0 registry record carries 1.0.0's metrics.
- Backtest: power 12.548 → 12.547, Elo 12.682 (unchanged), efficiency alone 13.015 → 13.014, schedule-adjusted EPA
  13.041 → 13.039, raw EPA 13.349 → 13.348; power minus Elo −0.134 → −0.135 (90% interval −0.197 to −0.070). Lambda 50.
  Weights 19.74 → 19.77 points per 1.00 net EPA/play; 0.0290 per Elo point and home 2.62 unchanged.
- Games: 11,074 checked; 10,757 match, 207 over, 102 under, 8 swapped (the five listed plus three under 9 points:
  2021 Navy at Army, 2022 LSU at Florida State, 2024 Texas A&M at USC). **None of the eight has exchanged team labels.**
  In seven the scoring plays fit the official result as labeled, so the two score fields are exchanged
  (`repair_scores`); LSU at Florida State (24-23) can't be told and its running score is ignored. Swapping offense and
  defense in these games would have been wrong. 881 plays are in repaired games. No play names a team outside its game
  (1,508,002 plays), so nothing was dropped.
- Ratings: the change is in which plays count as garbage time. 2026 week 11: power moves for 10 of 138 teams (largest
  0.7 points: Oklahoma +8.7 → +9.4, Ole Miss +14.4 → +13.7), rank for 6 teams, by one place each. Adjusted EPA/play
  changes in 2016, 2017, 2019 and 2021–2026 (largest 0.149, 2025). Power in past seasons can't be compared with main
  cleanly: main's bowl-week ratings carry the ordering problem below.
- Plausibility tests on the rebuilt data: 19 of 19 pass, including the one that needs the plays.

**Also fixed: the power rating depended on the CPU it was built on.** Two runs of the rebuild job on the same code and
data disagreed in past seasons (2023: 353 vs. 235 team-weeks changed against main, largest 5.7 vs. 0.4 points; seasons
with no change in adjusted EPA moved by up to 2.4). `elo_by_week` takes each team's Elo after its latest game, but
ordered games by week with an unstable sort, and every bowl and playoff game shares one week: which game came "last"
for a team that played two was left to the sort, whose order differs between CPUs. It now orders by week, kickoff
time and game id (`tests/test_cfb.py`). The backtest is untouched (it reads each game's own pre-game Elo); published
ratings for bowl weeks, and any week a team played twice, can change at the next rebuild and are then stable. Two
runs of the job on the fixed code agree exactly (against main: 2022 339 team-weeks, largest 4.4 points; 2023 295,
3.6; 2025 285, 2.6).
## 2026-11-20 · Fourth-down chart: standard situations fixed (no model change)
The chart on `/nfl/fourth-downs/` called 4th-and-3 through 4th-and-7 from inside the offense's own 10 a clear go.
Cause: `nfl/fourth/decisions.grid` set `recv_2h = 0.5` ("unknown"). The win-probability model is trees, so 0.5 fell on
the "receives the 2nd-half kickoff" side of every split, and since the flag flips with the ball (1 - 0.5 = 0.5) the
team with the ball next always "received". That added about 2 x P(convert) x (the kickoff's worth) to every
go-minus-kick margin: +1.2 points on average, 290 of 1,380 cells changed sign. The grid's clock was also 15:00 left in
the 2nd quarter, not the 10:00 the page states. Fix: four rows a cell (home/away x receives or not), averaged; clock
at 10:00. Chart, 945 published cells: clear go 199 → 85, clear kick 20 → 194, toss-up 726 → 666; inside the own 10,
clear go 40 → 13 (none on 4th-and-3 or longer). Real plays always had 0/1 flags: all seven seasons were recomputed and
`teams`, `league` and `costly` in `fourth_downs.json` are identical. The possession-change transforms and the punt
model were checked and are right (tests/test_fourth_transforms.py; punts from the own 10 and in, 2016-2025: net 44.0
actual vs. 43.8 modeled, punting team won 44.0% vs. 43.8% modeled, in sample).

Also (Matt, Nov 20): the chart makes no call from the offense's own 20 back (`summary.CHART_NO_CALL_FROM`, applied in
the export: 200 of the 945 cells publish call "none" and no numbers). Teams almost never go for it there (2016-2025:
167 of 7,046 tries, averaging 11 yards to go), so the conversion rate and the value of a first down are extrapolated;
after the fix above the chart still had 4th-and-1 inside the own 10 as a clear go. Of the 745 cells left: 67 clear go,
142 clear kick, 536 toss-up. Real plays from there are still valued and judged.

Known and left as it is (Matt, Nov 20): on 2020-2025 seasons it hadn't seen, win probability 1.0.1 rates a team with
the ball inside its own 6 about 4 points too high (2,200 plays: won 46.6%, rated 51.0%; 90% interval of the gap 2.4 to
6.4 points, resampling games). Field position barely moves it there. The chart no longer makes calls there; on real
plays it touches about 1% of clear-go cost.

A fix was built and not adopted: win probability 2.0.0, the same trees boosted from a logistic baseline with a cubic
in field position (branch `claude/nfl-wp-field-position`, no pull request; 1.0.1 stays champion). It scored better on
the development seasons (Brier 0.1470 vs. 0.1491) and passed the full backtest (0.15838 vs. 0.15843), and roughly
halved the bias (own 1-3: -5.5 → -4.0 points). But 4th-and-1 and 4th-and-2 inside the own 10 stayed a clear go;
calibration error over the judged part of the game rose from 0.016 to 0.019; and the published numbers moved far more
than the bias explains (2020-2025: toss-up share 65% → 51%, clear go calls 3,772 → 4,995, go rate on them 44.9% →
50.5%; 2026 cost ranks: IND 7th → 1st, CIN 3rd → 13th).

Worth remembering from that: the two versions, nearly equal in accuracy, agree on the sign of go-minus-kick for only
79% of judged decisions (34 of 21,081 flip between clear go and clear kick). The 90% interval behind a "clear" call
measures how much one model moves when refit, not how much the answer depends on which model was chosen. Counting a
call as clear only when both agree would give, for 2020-2025, 2,706 clear go calls, a 55.0% go rate and 73% toss-ups.

## 2026-11-19 · Stuff+ 2.0.0: the backtest trains on two seasons (PQ-TEST-2; no model change)
The pre-registered test trained on one season (2024) while the published model trains on two. Development folds that
never read 2026 (outcomes 2024 and 2025, `baseball/pitch_quality/output/development_windows.json`) put a two-season
model +0.040 in r above a one-season one (90% interval +0.020 to +0.063, 635 pitcher-seasons), so the test understated
the published model. Matt, Nov 19: change the test to match. The card's `backtest.splits.train_window` goes 1 → 2
(train 2023 and 2024, grade 2025, score against 2026); target, baseline, metric, strict gate, seed and test season are
unchanged. This amends a pre-registered block after its one-season 2026 result was seen (run 063ae43be446: r 0.307
vs. 0.193 for last season's results, passed); the card's `amended` entry records that. 2023 is an MLB history season:
the backtest workflow restores it from the private snapshots (`ingest/baseball/history.py`). Local dry run on the new
block, before CI's official run (324 pitchers, leakage tests not run): r 0.319 vs. 0.193, edge +0.127, 90% interval
+0.021 to +0.228, gate passed.

## 2026-11-18 · NFL field-goal make probability 1.0.0 → 2.0.0 (major: new spec, F4-V2)
**Why.** 1.0.0 (logistic on distance, every season since 2016) failed its pre-registered calibration gate on 2020-2025
(6,609 kicks): pooled calibration error 0.026 against a noise bar of 0.014. Walk-forward, it predicted 65% from 50-54
yards where 73% were made, and 51% from 55+ where 59% were made; the error grew from 0.024 (2020) to 0.043 (2024).
Long kicks kept improving and the fit averaged over older seasons. Win probability, net punt and fourth-down
conversion passed in the same run.

**What changed.** `nfl/fourth/fg.py`: distance and (distance - 40)^2 / 100, fit on the last three seasons before the
one predicted (Matt, Nov 18). The card's code list swaps `models.py` for `fg.py`, so the other three F4 models are
untouched. The square term bends upward at long range and extrapolates badly (70 yards: 51%), so the decision engine
offers no kick beyond the 99th percentile of attempted distances (61 yards on 2023-2025).

**Results.** Development seasons (2018, 2019): Brier 0.1205 vs. 0.1207, no real difference, as expected: the era effect
isn't in those seasons. On 2020-2025, which were read before this version was specified and so are not a test of it:
calibration error 0.016 (1.0.0 0.026; noise bar 0.013), Brier 0.1128 (0.1133). Other variants tried on the same seen
seasons: last three seasons without the square 0.024, all seasons with a season trend 0.023, all seasons with the
square and a trend 0.016. Every variant still predicts fewer makes than happened (83.9% vs. 85.2%). The clean test is
the 2026 season (February 2027); until then the version is experimental. Registered as champion by Matt's decision,
not by `registry promote`: the frozen development set can't show what the change is for.

## 2026-11-18 · NFL opponent adjustment 1.0.0 → 1.0.1 (patch: lambda grid, NFL-LAMBDA)
The chosen lambda (3200) was the largest value in the search grid, so the search didn't show it was a minimum. The grid
now runs to 12800. Next-week margin MAE, 2,160 games: 1600 10.3797, 3200 10.3789, 6400 10.3814, 12800 10.3839 (an
exploratory sweep to 1e8 levels off at 10.3876). Lambda stays 3200; `adjusted_team_week.csv` is byte-identical and no
published number changes. The curve is nearly flat (0.009 points from 800 up), and at 3200 the adjustment moves a
team's offense by 0.0025 EPA per play on average: in the NFL the opponent adjustment is close to off, as the method
note already says.

## 2026-11-18 · NFL win probability and net punt 1.0.0 → 1.0.1 (leakage test only; the models are unchanged)
The first CI run (fast fold, 2025) failed both models' shuffled-label test, one seed, in the better-than-null direction
(Brier -0.0034, 90% -0.0062 to -0.0006; punt MAE -0.025 yd, -0.041 to -0.009). No leak behind it: (1) win
probability's monotone constraint is a prior that keeps a leading-teams-win tilt on shuffled outcomes (seed 1 AUC 0.574
with it, 0.493 without); (2) single seeds swing widely (punt shuffled-label correlation over five seeds +0.06, +0.02,
+0.17, -0.14, +0.06). Matt (Nov 18): the shuffled-label fit drops the monotone constraint, and the test averages 10
seeds. With 10 seeds both shuffled-label models were significantly *worse* than the null (Brier +0.0055, 90% +0.004 to
+0.007; punts +0.011 yd, +0.001 to +0.022), as noise-fit models should be, so (Matt) the loss-metric test is one-sided:
it fails only if the shuffled-label model is significantly better than the null. Both pass on 2025. Changed before the
full 2020-2025 run; the models, gates and folds are as pre-registered.

## 2026-11-18 · New: NFL win probability, fourth-down conversion, field-goal make, net punt 1.0.0 (F4, pre-registered)
The four inputs to the fourth-down decision tool (F4). Raw game facts only (nflverse's own EPA/WP columns and betting
lines are never inputs); new raw table `state/pbp_state_{season}` for the game state. Development on 2016-2019 only
(`nfl/fourth/develop.py`; validation seasons 2018 and 2019):
- win probability: LightGBM, monotone in margin and strength, Brier 0.1491 vs. 0.1589 for a margin-by-time logistic.
- net punt: LightGBM L1, MAE 6.57 vs. 6.65 yards for a field-position bucket mean.
- fourth-down conversion: nothing beat the yards-to-go rate table (best logistic, with 3rd downs as extra rows, 0.2335
  vs. 0.2327), so the table is the model.
- field goal: a distance spline with roof, temperature, wind and season tied distance alone (0.1209 vs. 0.1207), so
  the distance-only logistic is the model.

Gates (Matt): win probability and punts must beat their baseline with the 90% interval of the edge (by game) above
zero; conversion and field goals pass if pooled ECE is below the 90th percentile of the ECE perfectly calibrated
predictions show on the same plays (a fixed ECE < 0.02 was dropped before registration: at ~550 attempts a season,
noise alone gives ~0.05). Backtest: walk-forward 2020-2025, expanding training from 2016; 2026 sealed. Harness
changes: Brier, log loss and ECE metrics, the calibration gate, fold dates in the next calendar year, an expanding
window that needs `first_train` (it silently trained on one season before; no card used it), and the "too good"
check now respects metrics where lower is better.

## 2026-11-17 · CFB system fit 1.1.9 → 1.1.10; CFB player projection 1.2.1 → 1.2.2 (patch: board openings)
Matt: the 2027 board said about 48% of Kansas's QB dropbacks were leaving with no portal entries; its starter (Isaiah
Marshall, 86% of dropbacks) is an underclassman who hasn't entered. `model.availability` (F0 role availability; the
board's "open" figure and its best-spots filter only, not the fit model or the projection) applied a leave rate by
experience alone, estimated from players in play-by-play who didn't play for the same team the next season. Two
problems: (1) the history included FCS, Division II and NAIA players who appear only in their one game against an FBS
team, nearly doubling the rates (third-year 0.46 vs. 0.27 on FBS programs); (2) for underclassmen the remaining
"departures" are mostly not departures. FBS starting QBs in their second or third year who skipped the portal, 2021-2024:
32 of 147 "gone", of whom about 9 left early for the NFL (elite prospects), about 8 were seniors whose earlier seasons
were outside our rosters, about 6 stayed but lost the job, were hurt or suspended, and about 5 transferred under an
unlinked portal record. Now: rates from FBS programs in both seasons, by position group and experience over the five
seasons before (a cell under 40 falls back to experience only); players in their first three seasons on a roster who
haven't entered the portal count as returning; early NFL entries aren't predicted. Kansas QB 0.483 -> 0.045 (its
fourth-year backup). FBS QB rooms, median open share 0.36 -> 0.12. The roster's class-year field can't replace our count
(2026: 20,030 players listed as year 1). Fit scores and projections unchanged; best landing spots shift with the filter.

## 2026-11-17 · CFB system fit 1.1.8 → 1.1.9; CFB player projection 1.2.0 → 1.2.1 (patch: portal board)
Best landing spots ranked by projected yards gave nearly every entrant the same programs (2026 window: every WR and TE had
San José State · Old Dominion · Troy; UTSA was in every QB's top 3). Projected yards are his share × the program's volume
× his rate, and volume and the level/development terms are the same for every entrant, so the order is the program's,
not his. Ranking by the fit probability instead had the same problem (Air Force/Army/Navy in most WR, TE, and RB lists:
programs where anyone "succeeds", and which signed no QB/RB/WR/TE transfers in 2023-2025). 1.1.9 ranks by relative fit:
his fit logit minus the program's mean logit at his position over all entrants, among programs with at least the median
open share at his position that signed 3+ skill-position transfers in the last three windows (Matt, Nov 17). Distinct
top-3 sets, 2026 window, all entrants: QB 38/245, RB 57/298, WR 83/588, TE 35/221 (before, among entrants at the
backup minimum: 9/88, 5/142, 1/249, 1/66). Players of a similar type still share many spots: fit sees a player through
a few style dimensions. Fit scores, program fit lists, and projections are unchanged (byte-identical program files).
Also: the coming window (2027) is shown before it opens, with programs' openings, styles, and coaching and no entrants
(Matt, Nov 17); teams_2027 falls back to 2026 membership until CFBD lists it. The ledger freeze still records lists
only once the window has entries. 1.2.1: `cfb/fit/portal.link` handles an empty portal; no output change.

## 2026-11-16 · CFB player projection 1.0.3 → 1.1.0 → 1.2.0; CFB system fit 1.1.6 → 1.1.7 → 1.1.8 (portal board)
1.1.0 (minor: a new output). `pit.whatif`: any entrant's projected season yards at any program, scored against that
program's projected room (returners, committed transfers, signees; himself removed if already projected there). For
committed transfers it reproduces project() exactly (share and yards differences 0.0). The board's projection trains on
outcome seasons through 2025 only (2026 is the Phase 2 vault). A program's room scales every entrant's share equally,
so the order at each program is nearly the same; the board shows each entrant's best landing spots as well (Matt).
1.2.0 (minor: training data). The board showed fourth-year backups near the top of program lists (Cole Gonzales, 1.9% of
Pitt's dropbacks, 9th at Boise State). Research (`cfb/proj/lowuse.py`, exploratory, seen seasons 2021-2025): low-usage
veterans win roles 13-25% of the time (other transfers 20-34%); moving down a level doesn't help except slightly at RB;
recruiting rating and size don't separate them (AUC 0.41-0.54; TE recruiting 0.64 on a small sample); last-season
efficiency and volume do (QB AUC 0.70, 0.65). The specific failure: QBs and TEs moving down a level were projected
1.25-1.57x the share they got, in the portal era only (development 2016-2020: QB down 0.92x). A transfer-experience x
last-share term didn't help in development and was dropped. 1.2.0 builds portal-era training seasons (2021 on) the May 1
way, like the projection itself (Matt), chosen with seen seasons; the 2026 vault confirms. Effect (seen data): QB r 0.532
(1.1.0 0.534), RB 0.514 (0.511), WR 0.489 (0.486), TE 0.441 (0.438); QB low-usage veterans moving down 1.28x -> 1.17x.
System fit 1.1.7 / 1.1.8 (patch): `board.py` adds projected yards beside the fit list (1.1.7), then shows projections and
best landing spots only for entrants who reached last season's backup minimum (1.1.8, Matt). Fit lists are unchanged.

## 2026-11-16 · CFB player profile 1.0.4 → 1.1.0 (minor: receiver measures); system fit 1.1.6, projection 1.0.3 (patch)
RECV-MEASURES. A new feature kind, `per_team_play`: a player's total of a value per team pass play in the games he played,
opponent-adjusted and shrunk like the others. New features: WR/TE receiving yards, receiving EPA, and catches per team
pass play; RB receiving yards per team pass play. They need only completions, which name the receiver in 99%+ of plays;
the per-target stats need incompletions, which 2021-2024 play text mostly doesn't attribute, so 12 target-based features
carry `biased_seasons: [2021-2024]` (values kept, not ranked). Year-to-year r for players who stayed (FIT-STABLE): WR
receiving yards per team pass play 0.571 and EPA 0.552 vs. EPA per target 0.279; TE 0.538 / 0.498 vs. -0.103; RB
receiving yards 0.522 vs. EPA per target 0.220. Profile validation: movers r 0.1811 -> 0.2079 (n 505 -> 698), all
players 0.2645 -> 0.3238, split-half 0.2952 -> 0.3261. System fit and the projection list the engine and features
file as code but read none of the new features: their inputs are unchanged (patch). The fit model's labels still use
EPA per target (`labels.py`, pre-registered); exploration reruns with the new measures follow.
The profile's label-permutation hook now also shuffles who got each play (models/cfb/player_profile/backtest.py, not
model code): per-team-play features carry usage, which an outcome-only shuffle keeps, so the 10-seed test failed with
nothing leaking. With both shuffled: mean shuffled-label r +0.014 (90% CI -0.016 to +0.044), passes.

## 2026-11-16 · CFB player projection 1.0.1 → 1.0.2, CFB system fit 1.1.4 → 1.1.5 (patch: DATA-QA part B)
Found by DATA-QA's new range assertions and id audit (Matt, Nov 16: ML best practice):
- Team play counts came from the event table, which only has a row when someone on the play was matched, so an unmatched
  lead back removed his team's runs (Mississippi State 8 run plays a game in 2020-2022). Counts now come straight from the
  play-by-play (same garbage-time rule): Mississippi State 2021 16 run and 51 pass plays a game.
- Receiving shares used a team total that wasn't clipped like each player's, so a team's shares summed to as much as 1.8.
- Roster positions of '?' (all of 2014) or blank (many FCS rosters) dropped players from every position pool (2-5% of FBS
  touches in 2014-2017, starters such as Javorius Allen and Nick Chubb). `cfb/fit/data.py` now infers the group from the
  role he played most when the listed position is unusable: lost FBS touches 5.1% -> 1.2% in 2014.
- Range assertions on team and player tables and on the projection fail the build; every season 2014-2025 passes.
- Convergence asserted: the share logit and the fit model's logistic regressions raise instead of warning.
Projection, 2021-2025 rerun locally (seen data; the official run is in CI on merge): QB 0.534, RB 0.511, WR 0.486, TE
0.438 (1.0.1: 0.534, 0.508, 0.487, 0.438); same gate outcome. System fit's backtest reruns in CI.

## 2026-11-16 · CFB player projection 1.0.0 → 1.0.1 (patch: receiving rate)
1.0.0's official pre-registered run (2021-2025): QB r 0.534 and RB 0.508 passed the strict per-position gate; WR 0.025
and TE 0.038 failed, near zero in the 2023 and 2024 folds. Cause: team receiving yards per dropback divided by matched
dropbacks, and UL Monroe 2022 (passers 3% matched; CFB-MATCH-FIX) had 1 matched dropback against 1,980 receiving yards,
so its rate was 1,980 and it corrupted the receiving-rate regression for every team in the folds that train on 2022.
1.0.1 divides by the team's pass plays (192 for UL Monroe 2022), independent of passer matching. QB and RB projections
are unchanged (they don't use the rate). Local rerun of 1.0.1 (the official one runs in CI on merge): QB 0.534, RB
0.508, WR 0.487 (vs. last-season yards 0.430, gain 90% CI +0.040 to +0.073), TE 0.438 (vs. 0.445, CI -0.045 to +0.031).
These seasons were looked at while debugging, so 1.0.1's 2021-2025 numbers are not a clean test; the 2026 vault is.
Tried while debugging and not adopted (both lowered QB and RB): training rosters built the May 1 way in the portal era,
and the roster's class year in experience (inconsistent with the departure rates' experience count).

## 2026-11-16 · CFB player projection 1.0.0 (new, pre-registered)
CFB-PROJ (PLAN-fit). Season yards for every QB, RB, WR, TE on an FBS team's projected roster as of May 1: team volume x
share x efficiency, with 80% intervals. Developed on 2016-2020 only (leave one season out): projected-yards r QB 0.531,
RB 0.550, WR 0.500, TE 0.488, each beating last-season yards and share-only with 90% intervals above zero. The
pre-registered backtest (2021-2025, strict in every position group, Matt) runs once in CI when this merges; until it
passes the model is experimental. Change from development: team receiving yards per dropback no longer uses the
projected QBs (changed development receiving r by under 0.001; the point-in-time version would need projected QBs for
every training season).

## 2026-11-15 · CFB player profile 1.0.3 → 1.0.4, CFB system fit 1.1.3 → 1.1.4 (patch: roster matching)
CFB-MATCH-FIX. `ingest/cfb/play_players.py` gave up whenever a name matched several roster entries. CFBD lists
placeholder entries (negative ids) through 2019 and sometimes two ids for one player, so whole teams went unmatched
(Iowa's passers 1-3% matched in 2017-2019, Kansas State 2% in 2019). Now, among same-name candidates: the real id,
then the one with stats that season, then with stats in the role's category, then a position that fits the role, then
offense, then the one with at least twice the role's volume; plus a shortened hyphenated name ("Zeon Chriss") and the
last word of a multi-word last name ("M.Van Buren Jr."). PARSER_VERSION 3 re-parses every cached season. Matched,
2014-2019: passers 97.8-99.7% -> 99.5-99.8%, rushers 95.4-97.2% -> 97.9-98.5%, targets 95.9-98.2% -> 99.2-99.7%.
FBS team-seasons with under 80% of passers matched: 17 -> 2 (2015-2025). Left unmatched: nicknames (Jo'quavious vs.
Woody Marks) and a player CFBD split evenly across two ids (UL Monroe's Chandler Rogers, 2022). Profile validation:
movers r 0.1795 -> 0.1811 (n 494 -> 505), all players 0.2651 -> 0.2645, split-half 0.2958 -> 0.2952. Found by CFB-PROJ
P4 (team pass totals near zero for Iowa and Kansas State). System fit's backtest was not rerun.

## 2026-11-15 · Backtest harness: label permutation over several seeds (CFB player profile)
No model changed. The player profile's fast backtest failed its label-permutation leakage test on sparvi-site #62
(r -0.134, row-bootstrap 90% CI -0.18 to -0.09) though nothing leaks: across 10 seeds the shuffled-label model averages
r -0.008 with a seed-to-seed sd of 0.071, wider than any bootstrap of one shuffle shows (about 150 players, ~7
correlated features each), so a single seed fails about 40% of the time. Matt (2026-11-15): average 10 seeds. The spec's
new `permutation_seeds` (default 1) runs that many shuffles and passes when the 90% interval of their mean (t, n-1 df)
includes zero; a leak present in every seed still fails (tests/test_backtest.py). The profile card sets 10. Stuff+ keeps 1:
each shuffle retrains its bagged model.

## 2026-11-15 · CFB player profile 1.0.2 → 1.0.3, CFB system fit 1.1.2 → 1.1.3 (patch: re-parse trigger)
`ingest/cfb/play_players.py` records a PARSER_VERSION per season and re-parses any cached season parsed by an older
one, so CI's cached 2025 file picks up the receiver fix. Parsing and every output are identical to 1.0.2 / 1.1.2;
metrics unchanged.

## 2026-11-15 · CFB player profile 1.0.1 → 1.0.2, CFB system fit 1.1.1 → 1.1.2 (patch: receiver parsing)
CFB-RECV-FIX. `ingest/cfb/play_players.py` (in both cards' code) missed the receiver in 2025's jersey-style play text
("to #81 X.Phipps caught at ASU49"), in "pass complete. Catch made by X", and in "A pass to B for 80 yds". Completions
naming a receiver: 2025 57.8% → 99.9%, 2026 3.4% → 99.9%, 2024 98.7% → 99.9%; 2014-2020 byte-identical. Found by
FIT-STABLE (receivers' yards per target fell from 11.2 in 2024 to 5.8 in 2025). A new data check requires >= 95% of
completions to name a receiver in every season. Profile validation: movers r 0.1818 → 0.1795 (n 480 → 494), all
players 0.2636 → 0.2651, split-half 0.2876 → 0.2958. On the portal board, WR entrants' total receiving yards rise
70,550 → 119,052. System fit's backtest was not rerun (its windows' outcomes are 2021-2025 and its inputs before 2025
are unchanged except a few hundred 2021-2024 rows). Not fixed (a source gap): CFBD's text names the receiver on only
21-54% of incompletions in 2021-2024, so target-based receiver stats are biased in those seasons.

## 2026-11-15 · CFB system fit 1.1.0 → 1.1.1 (patch: board display)
`cfb/portal/board.py` (in the card's code) also builds each program's top 25 among entrants who reached last season's
backup minimum, shown only when a viewer turns on the "Backup minimum" filter (Matt). The model's own list stays the
default and is the one frozen in the ledger; predictions are unchanged.

## 2026-11-15 · CFB system fit 1.0.1 → 1.1.0 (minor: the portal board's training data)
SC-3a. For the public portal board the model trains on transfer cohorts through 2024 only, so no 2026 outcome is used
before the Phase 2 vault opens (PLAN-fit); system and type dimensions are fit on complete seasons (through 2025), and a
live loader may read the season just played as of the board's date. `cfb/portal/board.py` joins the card's code. The
backtest path (fit_fold with no cap) is unchanged; still experimental on 1.0.0's result.

## 2026-11-15 · CFB system fit 1.0.0 → 1.0.1 (patch)
`cfb/fit/labels.py` (in the card's code) gains value over replacement (SYSTEM-FIT-EXPLORE, Matt: replacement = backups'
volume-weighted adjusted EPA/play per position, level, season). New columns only: the success labels, the model's
features, and its predictions are unchanged, so 1.0.0's backtest result stands; still experimental.

## 2026-11-15 · CFB system fit 1.0.0 (new, experimental: failed its pre-registered gate)
SYSTEM-FIT F4/F5. Pre-registered the same day before any model code (commit 7f3c350): recall at 10 on each FBS
program's portal board, windows 2021-2024, success within two years; must beat transfer rating, raw production, and
profile only, each with the 90% interval above zero (Matt). Run once (run 070d3961c0ba): fit 0.148 vs. 0.142 / 0.153 /
0.151 (random 0.045), n 311; edges +0.005, -0.005, -0.003, intervals about ±0.04. Failed. Secondary (cfb/fit/output/
f4.json): recall at 25 behind raw production (0.302 vs. 0.351); AUC among signees 0.644 vs. 0.628 / 0.668 / 0.611;
calibration overconfident at the top. The label-permutation leakage check also failed in that run (shuffled-label models beat
uniform random by +0.027 on average over 20 seeds): with a board-recall metric, any linear ranker puts players with real
production at the extremes. Matt approved a fair null: the mean credit of 20 random-direction rankers on the same
features. Rerun 28ef15e46370 (same code and data): primary identical (0.1479), every leakage check passes
(permutation edge over the null +0.028, 90% interval -0.013 to +0.072).

## 2026-11-15 · CFB player profile 1.0.0 → 1.0.1 (patch)
Share features (target share, carry share, dropback share, runs per dropback) now divide by the team's pass or run plays counted by play id instead of matched dropbacks, capped at 1. Found in SYSTEM-FIT F2: teams whose passers weren't matched to rosters (mostly FCS) produced shares up to 74. The opponent-adjusted features the pre-registered gate tests are unaffected.

## 2026-11-14 · Stuff+, Location+, Pitching+ 2.0.0: bagged training (PQ-STABLE)
**Why.** Checking free-agent grades (MLB-FA) against the published ones found per-pitcher Stuff+ up to 15 points apart between a local build and CI. Experiments (same data and code): Windows and Linux gave byte-identical models, so neither the OS nor floating point was the cause; changing only the seed (7 → 8) moved Stuff+ by 3.0 points on average and up to 64 (Pitching+ 2.1, up to 42). Each regressor was one LightGBM model early-stopped on a single 15% pitcher slice; the Stuff+ models stopped after 12–100 trees, and which pitchers fell in the slice (or a tiny data revision, which is how CI's cached raw data differed from the local copy) moved the stopping point and with it the grades. This corrects the 2026-11-13 entry below, which put cross-machine differences down to CPU models: the instability, not the hardware, made them large.

**What changed.** Each pitch-group regressor is now a bag of 10: pitchers split into 10 folds by a seeded shuffle, model f trains on the other nine folds and early-stops on fold f (member seed 700 + f), and predictions are the bag average. Stuff+ learning rate 0.03 → 0.005 (its models now run 130–650 trees). Model files are no longer committed (90 files; the version records keep their hashes). New `baseball/pitch_quality/stability.py` retrains with another seed and reports the per-pitcher differences.

**Results.** Seed sensitivity (562 MLB pitchers with 300+ pitches, seeds 7 vs 8): Stuff+ mean 0.35, max 3.5 (was 3.0 / 64); Pitching+ 0.38 / 2.7 (was 2.1 / 42); Location+ 0.12 / 0.6. For scale, a typical pitcher's 90% sampling interval is about ±2 points for Stuff+ and ±6 for Pitching+. Frozen eval set (r with next-season run value): Stuff+ 0.297 → 0.305, Pitching+ 0.318 → 0.318, Location+ 0.012 → 0.008. Split-half reliability unchanged (Stuff+ 0.994). Training takes about 64 minutes on 4 cores (was about 4); robustness.py about 25.

## 2026-11-14 · Pitching+ 1.0.1 → 2.0.0 (promoted by exception, Matt)
Frozen eval set: r_next_rv 0.3183 → 0.3179, lower by less than the ±0.01 reproduction tolerance, so `registry promote` declined. Matt approved promotion anyway (2026-11-14): 1.0.1's value was itself seed noise, and the shared training code (bagging) is what makes the grades stable. Live: not yet available (no ledger forecasts).

## 2026-11-14 · Location+ 1.0.1 → 2.0.0 (promoted by exception, Matt)
Frozen eval set: r_next_rv 0.01156 → 0.007667, lower by less than the ±0.01 reproduction tolerance, so `registry promote` declined. Matt approved promotion anyway (2026-11-14): 1.0.1's value was itself seed noise, and the shared training code (bagging) is what makes the grades stable. Live: not yet available (no ledger forecasts).

## 2026-11-14 · Stuff+ 1.0.1 → 2.0.0 (promoted)
Frozen eval set: Out-of-sample year over year: models refit on the earliest season only, grade the next season, and correlate with the season after's run value (MLB pitchers with enough pitches both years). Same split as the published Stuff+ validation.. r_next_rv: 0.297 → 0.3046. Live: not yet available (no ledger forecasts).

## 2026-11-13 · Stuff+ through the backtest harness (A5): reproduction
The harness reproduces `robustness.py` exactly on the same machine (n 324; r 0.3014 vs last-season RV 0.1926). The published 0.2970 was trained on a different CPU model: LightGBM trees differ slightly across hardware (also the cause of the refresh drift fixed in OPS-0). Not a leak or a harness bug. Reproduction standard (Matt): exact on one machine, ±0.01 in r across machines; official backtests run in CI. Pass gate pre-registered as strict (Matt): the edge over last season's run value must have a 90% interval excluding zero.

## 2026-11-13 · Stuff+, Location+, Pitching+ 1.0.0 → 1.0.1 (patch)
`build_features()` now takes batter heights as an argument instead of always reading the raw file, so the backtest harness (A5) can supply them through the point-in-time loader. With no argument it reads the same file as before: identical features and models; validation metrics unchanged (r_next_rv 0.297, 0.012, 0.318).

## 2026-11-13 · Registry started (A2): six models at v1.0.0
Registered as published: Stuff+, Location+, Pitching+ (out-of-sample r with next-season run value
0.297, 0.012, 0.318), Triple-A → MLB translation (hitter CV R² 0.046), NFL opponent adjustment
(next-week margin MAE 10.39), CFB power rating (MAE 12.55 vs. Elo 12.68). Records:
`models/<sport>/<model>/versions/1.0.0.json`. No model changed.

## 2026-11-13 · Stage layout (A0)
No model changed. Ingest moved to `ingest/`, data checks and contracts added; published outputs
verified byte-identical before and after on the same machine and data.
