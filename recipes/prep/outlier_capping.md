---
id: outlier_capping
title: Cap extreme values with fences learned on train
stage: 4
category: prep
use_when: Outliers are real but would dominate a linear model, and the business agrees capping is acceptable.
entry: outlier_capping
inputs:
  - train: training DataFrame
  - others: list of other DataFrames to cap with train's fences
  - cols: columns to cap
  - k: IQR multiplier for the fences
returns: dict with train, others (capped copies), fences per column, capped counts
prechecks:
  - split done; fences learned on train only
requires: [pandas]
source: [ReCell, EasyVisa]
---
## Read it
Capping keeps the row and its other information while limiting its pull. Check `capped` counts: capping 15% of a column reshapes it, and that's a bigger call than outlier treatment.

## Report as
"Capped '{col}' at {hi:,.0f} (train IQR fence); {n} train rows affected."

## Common mistakes
- Capping the target.
- Capping fraud amounts or failure readings, which are often the signal.

## Code
```python
import pandas as pd


def outlier_capping(train, others, cols, k=1.5):
    fences, capped = {}, {}
    for c in cols:
        q1, q3 = train[c].quantile([0.25, 0.75])
        fences[c] = (q1 - k * (q3 - q1), q3 + k * (q3 - q1))
        capped[c] = int(((train[c] < fences[c][0]) | (train[c] > fences[c][1])).sum())

    def cap(df):
        df = df.copy()
        for c, (lo, hi) in fences.items():
            df[c] = df[c].clip(lo, hi)
        return df

    return {"train": cap(train), "others": [cap(o) for o in others],
            "fences": fences, "capped": capped}
```
