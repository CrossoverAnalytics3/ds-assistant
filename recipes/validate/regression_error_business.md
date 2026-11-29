---
id: regression_error_business
title: Regression error in business units
stage: 5
category: validate
use_when: Any numeric prediction (price, demand, spend), on validation data.
entry: regression_error_business
inputs:
  - y_true: actual values
  - y_pred: predicted values
  - segments: segment label per row to break errors down by, or None
  - tolerance: share within which a prediction counts as "close" (0.10 = within 10%)
returns: dict with mae, rmse, median_ae, mape (zeros skipped), bias (mean of pred - actual), within_tolerance, by_segment
prechecks:
  - if the model predicted a logged target, back-transform before calling this
requires: [numpy, pandas]
source: [ReCell]
---
## Read it
MAE is the typical miss in the target's own units, the easiest number for the business. RMSE punishes big misses more. Bias above 0 means the model over-predicts on average. The segment table shows where the model is weakest; that's often more useful than the overall number.

## Report as
"Predictions miss by {mae:,.2f} {units} on a typical row; {within_tolerance:.0%} land within {tolerance:.0%} of the actual."

## Common mistakes
- Reporting errors in log units.
- Quoting R² to a business audience instead of an error in their units.

## Code
```python
import numpy as np
import pandas as pd


def regression_error_business(y_true, y_pred, segments=None, tolerance=0.10):
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = p - y
    nz = y != 0

    def summary(e, yy):
        nzz = yy != 0
        return {"n": len(e), "mae": float(np.mean(np.abs(e))),
                "rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(np.mean(e)),
                "mape": float(np.mean(np.abs(e[nzz] / yy[nzz]))) if nzz.any() else float("nan")}

    out = summary(err, y)
    out["median_ae"] = float(np.median(np.abs(err)))
    out["within_tolerance"] = float(np.mean(np.abs(err[nz]) <= tolerance * np.abs(y[nz])))
    if segments is not None:
        seg = np.asarray(segments)
        out["by_segment"] = pd.DataFrame({s: summary(err[seg == s], y[seg == s])
                                          for s in pd.unique(seg)}).T.sort_values("mae", ascending=False)
    return out
```
