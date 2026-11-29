---
id: log_transform
title: Pull in a long right tail
stage: 4
category: prep
use_when: univariate_profile flagged suggest_log, mainly for linear and logistic models (trees don't need it).
entry: log_transform
inputs:
  - df: table to transform (apply the same call to train, val and test)
  - cols: columns to transform
  - suffix: suffix for new columns, or empty string to replace in place
returns: transformed copy of df
prechecks:
  - no negative values in cols
requires: [numpy, pandas]
source: [ReCell]
---
## Read it
`log1p` handles zeros. A coefficient on a logged feature reads as "a 1% rise in X goes with a {coef/100} change in y" for a linear model.

## Report as
"Used log(1 + {col}) so a few huge values don't drive the fit."

## Common mistakes
- Logging the target and then reporting errors in log units instead of back-transforming.

## Code
```python
import numpy as np
import pandas as pd


def log_transform(df, cols, suffix="_log"):
    df = df.copy()
    for c in cols:
        if (df[c] < 0).any():
            raise ValueError(f"{c} has negative values; log1p is not safe")
        df[c + suffix] = np.log1p(df[c])
    return df
```
