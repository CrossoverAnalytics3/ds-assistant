---
id: mann_whitney
title: Do two groups differ when the data is skewed?
stage: 3
category: tests
use_when: Two independent groups, small and skewed, or ordinal data (ratings 1 to 5).
entry: mann_whitney
inputs:
  - a: values for group A
  - b: values for group B
  - alpha: significance level
  - alternative: two-sided, less or greater (direction is b relative to a)
returns: dict with median_a, median_b, U, p_value, rank_biserial, reject
prechecks:
  - groups are independent
requires: [numpy, scipy]
source: [E-news]
---
## Read it
Strictly, this tests whether values in B tend to run larger than values in A. Medians are still the right summary to report next to it. Rank-biserial runs from -1 to 1; positive means B tends higher.

## Report as
"B tends to score higher than A (median {median_b} vs {median_a}, p={p_value:.3f}, rank-biserial {rank_biserial:.2f})."

## Common mistakes
- Describing the result as "the medians differ" without checking the shapes match.

## Code
```python
import numpy as np
from scipy import stats


def mann_whitney(a, b, alpha=0.05, alternative="two-sided"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    res = stats.mannwhitneyu(b, a, alternative=alternative)
    rb = 2 * res.statistic / (len(a) * len(b)) - 1
    return {"median_a": float(np.median(a)), "median_b": float(np.median(b)),
            "U": float(res.statistic), "p_value": float(res.pvalue),
            "rank_biserial": float(rb), "reject": bool(res.pvalue < alpha)}
```
