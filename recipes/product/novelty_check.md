---
id: novelty_check
title: Is the effect wearing off?
stage: 7
category: product
use_when: A visible change (new layout, new feature) where users may react to newness at first. Run before calling a test.
entry: novelty_check
inputs:
  - df: one row per user per day (or per user and day since exposure)
  - day_col: day of the test, or days since the user's first exposure
  - group_col: arm column
  - metric_col: metric column
  - control: control arm label
  - treatment: treatment arm label
  - alpha: significance level for the trend
returns: dict with daily (lift per day), slope (change in lift per day), slope_p, early_lift, late_lift, wearing_off
prechecks:
  - at least 1 to 2 weeks of data (fewer days can't separate a trend from noise)
requires: [numpy, pandas, scipy]
source: [general practice]
---
## Read it
A novelty effect shows as a lift that starts high and shrinks day by day; a learning effect shows the opposite. `wearing_off` is True when the trend is significantly downward and the late lift is under half the early one. If it is, use the late days (or users exposed for several weeks) to estimate the lasting effect, which is the one the forecast should carry.

Days since each user's first exposure separate novelty from calendar effects better than calendar days.

## Report as
"The lift fell from {early:+.1%} in the first week to {late:+.1%} in the last; the lasting effect is closer to the late number."

## Common mistakes
- Shipping on a 3-day test of a visible change.
- Reading a weekend dip as decay (look at the trend across weeks).

## Code
```python
import numpy as np
import pandas as pd
from scipy import stats


def novelty_check(df, day_col, group_col, metric_col, control, treatment, alpha=0.05):
    m = df.groupby([day_col, group_col])[metric_col].mean().unstack(group_col)
    daily = pd.DataFrame({"control": m[control], "treatment": m[treatment]})
    daily["lift"] = daily["treatment"] / daily["control"] - 1
    x = np.arange(len(daily))
    fit = stats.linregress(x, daily["lift"].to_numpy())
    half = len(daily) // 2
    early, late = daily["lift"].iloc[:half].mean(), daily["lift"].iloc[half:].mean()
    wearing = bool(fit.slope < 0 and fit.pvalue < alpha and early > 0 and late < early / 2)
    return {"daily": daily, "slope": float(fit.slope), "slope_p": float(fit.pvalue),
            "early_lift": float(early), "late_lift": float(late), "wearing_off": wearing}
```
