---
id: logit_linearity_check
title: Is one coefficient enough for this feature?
stage: 4
category: models
use_when: Before trusting a logistic regression coefficient on a continuous feature (lead time, price, age).
entry: logit_linearity_check
inputs:
  - x: continuous feature values (training data)
  - y: 0/1 target (training data)
  - n_bins: quantile bins
returns: dict with table (bin midpoint, rate, log-odds, n), linear_r2, monotonic, suggestion
prechecks:
  - x has at least n_bins distinct values
requires: [numpy, pandas, scipy]
source: [INN Hotels]
---
## Read it
Logistic regression assumes the log-odds move in a straight line with each continuous feature. This bins the feature, computes the observed log-odds per bin, and fits a line. `linear_r2` near 1 means one coefficient describes it well.

- Monotonic but curved (low R², `monotonic` True): try `log1p(x)`.
- Not monotonic (rises then falls): bin the feature or use splines, or let a tree handle it.

On INN Hotels, lead time was monotonic but flattening (log helps), and price rose to about 110 euros then fell, which is part of why the decision tree beat the logistic regression.

## Report as
"The odds of {outcome} rise steadily with {feature} (R² {linear_r2:.2f} for a straight line)" or "{feature} has a peak near {x}; one coefficient can't describe it."

## Common mistakes
- Interpreting "each extra euro raises the odds by 2%" when the effect reverses above 110 euros.

## Code
```python
import numpy as np
import pandas as pd
from scipy import stats


def logit_linearity_check(x, y, n_bins=10):
    x, y = pd.Series(np.asarray(x, float)), pd.Series(np.asarray(y, float))
    bins = pd.qcut(x, n_bins, duplicates="drop")
    g = pd.DataFrame({"x": x, "y": y}).groupby(bins, observed=True).agg(
        mid=("x", "mean"), rate=("y", "mean"), n=("y", "size"))
    g["log_odds"] = np.log(g["rate"].clip(0.005, 0.995) / (1 - g["rate"].clip(0.005, 0.995)))
    slope, intercept = np.polyfit(g["mid"], g["log_odds"], 1, w=np.sqrt(g["n"]))
    resid = g["log_odds"] - (slope * g["mid"] + intercept)
    r2 = float(1 - np.sum(g["n"] * resid ** 2) / np.sum(g["n"] * (g["log_odds"] - np.average(g["log_odds"], weights=g["n"])) ** 2))
    monotonic = bool(abs(stats.spearmanr(g["mid"], g["log_odds"]).statistic) >= 0.9)
    if r2 >= 0.9:
        suggestion = "linear is fine"
    elif monotonic:
        suggestion = "monotonic but curved: try log1p(x)"
    else:
        suggestion = "not monotonic: bin it, use splines, or use a tree"
    return {"table": g.reset_index(drop=True), "linear_r2": r2, "monotonic": monotonic,
            "suggestion": suggestion}
```
