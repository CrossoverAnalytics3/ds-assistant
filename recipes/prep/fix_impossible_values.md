---
id: fix_impossible_values
title: Fix values that can't be real
stage: 4
category: prep
use_when: domain_rules found violations and their cause is understood.
entry: fix_impossible_values
inputs:
  - df: the table
  - rules: "dict of column -> {min, max, action}; action is 'nan' (set to missing, impute later) or 'clip'; min or max may be omitted"
returns: dict with df (fixed copy) and log (rows changed per column)
prechecks:
  - each rule's bounds come from the business, not from the data's own percentiles
requires: [pandas, numpy]
source: [ReCell, INN Hotels]
---
## Read it
'nan' is the safer default: it hands the value to the imputer and keeps a trace. 'clip' suits sensor ceilings and caps that the business defines.

## Report as
"Set {n} impossible '{col}' values to missing; they'll be imputed with train medians."

## Common mistakes
- Clipping to bounds learned from the full data (that's outlier treatment, and it belongs after the split).

## Code
```python
import numpy as np
import pandas as pd


def fix_impossible_values(df, rules):
    df = df.copy()
    log = {}
    for col, r in rules.items():
        lo, hi = r.get("min", -np.inf), r.get("max", np.inf)
        bad = (df[col] < lo) | (df[col] > hi)
        log[col] = int(bad.sum())
        if r.get("action", "nan") == "clip":
            df[col] = df[col].clip(lo, hi)
        else:
            df.loc[bad, col] = np.nan
    return {"df": df, "log": log}
```
