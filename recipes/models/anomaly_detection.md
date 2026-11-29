---
id: anomaly_detection
title: Flag unusual rows with an isolation forest
stage: 4
category: models
use_when: Few or no labels for the rare event (fraud, faulty sensor, odd expense claims). Ranks rows for human review.
entry: anomaly_detection
inputs:
  - X_train: numeric features describing normal operation (mostly normal rows)
  - X_score: rows to score, or None to score X_train
  - contamination: expected share of anomalies, or auto
  - seed: random seed
returns: dict with scores (higher = more unusual), flags, share_flagged, model
prechecks:
  - features encoded and numeric
requires: [numpy, scikit-learn]
source: [general practice]
---
## Read it
An anomaly is unusual. Whether it's bad is the reviewer's call. Send the top-scoring rows to a reviewer and record their verdicts: within weeks you have labels, and a supervised model (with threshold_from_cost) will beat this one.

If a few labels exist, check them: confirmed fraud should sit in the top deciles of the score (lift_gains on the labels).

## Report as
"{n_flagged} of {n} rows ({share:.1%}) look unusual enough to review."

## Common mistakes
- Treating every flag as fraud.
- Setting contamination to whatever share the team can review, then calling that the anomaly rate.

## Code
```python
import numpy as np
from sklearn.ensemble import IsolationForest


def anomaly_detection(X_train, X_score=None, contamination="auto", seed=1):
    model = IsolationForest(n_estimators=300, contamination=contamination,
                            random_state=seed).fit(X_train)
    X = X_train if X_score is None else X_score
    scores = -model.score_samples(X)
    flags = model.predict(X) == -1
    return {"scores": scores, "flags": flags, "share_flagged": float(flags.mean()),
            "model": model}
```
