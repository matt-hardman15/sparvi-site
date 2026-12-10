"""Make sure both fitted sets are in the model store before the build: load each from the store, or train it when its
model code or training data changed (artifacts.py). Then the same for the past seasons' predictions (scored.py,
SCORE-CUR): each is downloaded from the bucket, or scored and uploaded when the models or its pitches changed. The
refresh runs this as its own step, with the bucket's keys, so a run that had to train or score shows it there and the
build that follows scores only the current season.

    python baseball/pitch_quality/ensure_models.py
"""
import artifacts
from train import CFG, fitted, load, past_seasons, score_season

production = fitted("production")
oos = fitted("oos", verify=True)

if artifacts.official():
    from ingest.common.snapshots import store_from_env
    store = store_from_env()
else:
    store = None
for level, year in past_seasons():
    score_season("production", production, level, year, load(level, year), store=store)
score_season("oos", oos, "mlb", CFG.prev, load("mlb", CFG.prev), store=store)
