---
id: metric_tree_decomposition
title: Which input metric drove the change in the top-line number?
stage: 9
category: product
use_when: A top-line metric is a product of inputs (revenue = active customers x orders per customer x average order value) and it moved.
entry: metric_tree_decomposition
inputs:
  - base: "dict of factor name -> value in the earlier period, in multiplication order"
  - current: "dict of factor name -> value in the later period, same keys"
returns: DataFrame per factor with base, current, change %, contribution (in top-line units, summing exactly to the total change) and share of the change
prechecks:
  - the product of the factors equals the top-line metric in both periods
requires: [numpy, pandas]
source: [general practice]
---
## Read it
Each factor's contribution is its share of the change in log terms, scaled to the top-line change, so the contributions add up exactly with no leftover term and no dependence on the order of the factors. Writing the metric as a tree is itself the useful step: it turns "revenue is down" into "fewer customers came back" or "they bought less per order", which point at different teams.

## Report as
"Revenue fell {total:,.0f}. Fewer active customers explain {share_1:.0%}; smaller orders explain {share_2:.0%}; order frequency barely moved."

## Common mistakes
- Decomposing additively when the metric multiplies (the pieces then don't sum).
- A tree whose factors don't multiply back to the top line.

## Code
```python
import numpy as np
import pandas as pd


def metric_tree_decomposition(base, current):
    names = list(base)
    b = np.array([base[k] for k in names], float)
    c = np.array([current[k] for k in names], float)
    if (b <= 0).any() or (c <= 0).any():
        raise ValueError("factors must be positive for a log decomposition")
    T0, T1 = b.prod(), c.prod()
    logs = np.log(c / b)
    total_log = np.log(T1 / T0)
    contrib = logs / total_log * (T1 - T0) if total_log != 0 else np.zeros_like(logs)
    out = pd.DataFrame({"base": b, "current": c, "change_pct": c / b - 1, "contribution": contrib}, index=names)
    out["share_of_change"] = out["contribution"] / (T1 - T0) if T1 != T0 else np.nan
    out.loc["TOTAL"] = [T0, T1, T1 / T0 - 1, T1 - T0, 1.0 if T1 != T0 else np.nan]
    return out
```
