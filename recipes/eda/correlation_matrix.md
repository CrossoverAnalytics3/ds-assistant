---
id: correlation_matrix
title: Which features move together?
stage: 2
category: eda
use_when: Two or more numeric features. Flags redundancy before regression (see vif_loop).
entry: correlation_matrix
inputs:
  - df: the table
  - cols: numeric columns, or None for all numeric
  - method: pearson or spearman
  - flag: absolute correlation above which a pair is flagged
returns: dict with matrix (DataFrame) and pairs (list of col_a, col_b, r above the flag)
prechecks:
  - none
requires: [pandas, numpy]
source: [ReCell, Trade&Ahead]
---
## Read it
Highly correlated pairs make linear and logistic coefficients unstable, and the "importance" of each gets split between them. Trees don't mind for prediction, but their importances still get split.

## Report as
"'{a}' and '{b}' move together (r={r:.2f}). Keep one, or let the VIF loop decide."

## Common mistakes
- Reading correlation as cause.
- Using Pearson on heavily skewed columns (one outlier can drive r).

## Code
```python
import numpy as np
import pandas as pd


def correlation_matrix(df, cols=None, method="spearman", flag=0.8):
    cols = cols or df.select_dtypes("number").columns.tolist()
    m = df[cols].corr(method=method)
    upper = m.where(np.triu(np.ones(m.shape, dtype=bool), k=1))
    pairs = [
        (a, b, float(r)) for (a, b), r in upper.stack().items() if abs(r) > flag
    ]
    pairs.sort(key=lambda t: -abs(t[2]))
    return {"matrix": m, "pairs": pairs}
```
