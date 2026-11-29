---
id: univariate_profile
title: What shape is each variable?
stage: 2
category: eda
use_when: Every numeric column.
entry: univariate_profile
inputs:
  - df: the table
  - cols: numeric columns to profile, or None for all numeric
  - skew_flag: absolute skew above which a log transform is suggested
  - iqr_k: IQR multiplier for outlier fences (1.5 is the usual choice)
returns: DataFrame, one row per column, with mean, median, std, skew, outlier count and share, suggest_log
prechecks:
  - run on the full data in EDA, but any treatment it suggests must be fit on train only in Stage 4
requires: [pandas, numpy]
source: [FoodHub, ReCell, EasyVisa]
---
## Read it
A mean far from the median means skew. `suggest_log` is True when |skew| is above the flag and the column has no negatives, so `log1p` is safe.

IQR outliers can be real. A $40,000 order may be your best customer. Check them against domain_rules first.

## Report as
"'{col}' is right-skewed (skew {skew:.1f}); {outlier_pct:.1%} of values sit past the IQR fences."

## Common mistakes
- Capping outliers that are real and are your best rows.
- Log-transforming a column with zeros or negatives using `log` instead of `log1p`.

## Code
```python
import numpy as np
import pandas as pd


def univariate_profile(df, cols=None, skew_flag=1.0, iqr_k=1.5):
    cols = cols or df.select_dtypes("number").columns.tolist()
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - iqr_k * iqr, q3 + iqr_k * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        skew = float(s.skew())
        rows.append({
            "col": c, "n": int(len(s)), "mean": s.mean(), "median": s.median(),
            "std": s.std(), "min": s.min(), "max": s.max(), "skew": skew,
            "lower_fence": lo, "upper_fence": hi,
            "outliers": n_out, "outlier_pct": n_out / max(len(s), 1),
            "suggest_log": bool(abs(skew) > skew_flag and s.min() >= 0),
        })
    return pd.DataFrame(rows).set_index("col")
```
