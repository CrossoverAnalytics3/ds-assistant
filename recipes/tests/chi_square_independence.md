---
id: chi_square_independence
title: Are two categorical variables related?
stage: 3
category: tests
use_when: Two categorical columns (language preference vs converted, region vs plan).
entry: chi_square_independence
inputs:
  - df: the table
  - col_a: first categorical column
  - col_b: second categorical column
  - alpha: significance level
returns: dict with table, chi2, dof, p_value, cramers_v, min_expected, expected_ok, reject
prechecks:
  - every expected cell count is 5 or more (expected_ok); otherwise merge rare levels
requires: [pandas, numpy, scipy]
source: [E-news]
---
## Read it
The test says whether the two are related. Cramér's V says how strongly (0 is none, 1 is perfect); with big data almost everything is "significant", so read V. Look at the table itself to see which cells drive it.

## Report as
"Conversion depends on language (chi2={chi2:.1f}, p={p_value:.3f}), but the link is {strength} (Cramér's V={cramers_v:.2f})."

## Common mistakes
- Ignoring expected counts below 5.
- Running it on percentages instead of counts.

## Code
```python
import numpy as np
import pandas as pd
from scipy import stats


def chi_square_independence(df, col_a, col_b, alpha=0.05):
    table = pd.crosstab(df[col_a], df[col_b])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    v = float(np.sqrt(chi2 / (n * k))) if k > 0 else float("nan")
    return {
        "table": table, "chi2": float(chi2), "dof": int(dof), "p_value": float(p),
        "cramers_v": v, "min_expected": float(expected.min()),
        "expected_ok": bool(expected.min() >= 5), "reject": bool(p < alpha),
    }
```
