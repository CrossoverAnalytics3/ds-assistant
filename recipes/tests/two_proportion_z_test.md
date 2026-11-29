---
id: two_proportion_z_test
title: Do two groups differ in a rate?
stage: 3
category: tests
use_when: Yes/no outcome, two independent groups (conversion, churn, cancellation rate).
entry: two_proportion_z_test
inputs:
  - success_a: number of yes in group A
  - n_a: size of group A
  - success_b: number of yes in group B
  - n_b: size of group B
  - alpha: significance level
  - alternative: two-sided, smaller (b < a) or larger (b > a)
returns: dict with rate_a, rate_b, diff, relative_lift, ci_low, ci_high (Newcombe), z, p_value, reject
prechecks:
  - at least ~10 successes and ~10 failures in each group, or use Fisher's exact test
requires: [numpy, statsmodels]
source: [E-news]
---
## Read it
Report the absolute difference with its CI first. Relative lift sounds bigger ("+25%!") and is easy to oversell when the base rate is 2%.

## Report as
"B converts at {rate_b:.1%} vs {rate_a:.1%} for A: {diff:+.1%} points (95% CI {ci_low:+.1%} to {ci_high:+.1%}, p={p_value:.3f})."

## Common mistakes
- Stopping the test the first day p dips under 0.05 (peeking inflates false positives).
- Using this on the same users measured twice.

## Code
```python
import numpy as np
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest


def two_proportion_z_test(success_a, n_a, success_b, n_b, alpha=0.05,
                          alternative="two-sided"):
    z, p = proportions_ztest([success_b, success_a], [n_b, n_a], alternative=alternative)
    lo, hi = confint_proportions_2indep(success_b, n_b, success_a, n_a,
                                        method="newcomb", alpha=alpha)
    ra, rb = success_a / n_a, success_b / n_b
    return {
        "rate_a": ra, "rate_b": rb, "diff": rb - ra,
        "relative_lift": (rb - ra) / ra if ra > 0 else float("nan"),
        "ci_low": float(lo), "ci_high": float(hi),
        "z": float(z), "p_value": float(p), "reject": bool(p < alpha),
    }
```
