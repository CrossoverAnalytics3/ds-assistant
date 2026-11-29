---
id: calibration_check
title: Do the probabilities mean what they say?
stage: 5
category: validate
use_when: The probability itself drives a decision or a forecast (expected losses, capacity planning, pricing), not only a ranking.
entry: calibration_check
inputs:
  - y_true: true 0/1 labels on validation
  - y_prob: predicted probabilities on validation
  - n_bins: number of probability bins
  - ece_flag: expected calibration error above which recalibration is suggested
returns: dict with brier, brier_baseline (always predicting the base rate), ece, bins (mean predicted vs observed per bin), needs_recalibration
prechecks:
  - probabilities come from validation data
requires: [numpy, pandas, scikit-learn]
source: [general practice]
---
## Read it
In a well-calibrated model, rows given 30% have the event about 30% of the time. Boosted trees, SMOTE and class weights usually break calibration even when ranking is good. Fix with `sklearn.calibration.CalibratedClassifierCV` fit on train folds, then recheck here.

Brier below the baseline means the probabilities carry real information.

## Report as
"When the model says 30%, it happens {observed:.0%} of the time; average calibration error is {ece:.1%}."

## Common mistakes
- Summing probabilities from a resampled model to forecast volumes.

## Code
```python
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


def calibration_check(y_true, y_prob, n_bins=10, ece_flag=0.05):
    y, p = np.asarray(y_true).astype(int), np.asarray(y_prob, float)
    obs, pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
              for b in np.unique(idx))
    return {"brier": float(brier_score_loss(y, p)),
            "brier_baseline": float(brier_score_loss(y, np.full_like(p, y.mean()))),
            "ece": float(ece), "bins": pd.DataFrame({"mean_predicted": pred, "observed": obs}),
            "needs_recalibration": bool(ece > ece_flag)}
```
