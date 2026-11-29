---
id: cuped_adjustment
title: Cut the noise in a test with pre-experiment data (CUPED)
stage: 7
category: product
use_when: A test on a mean metric where each user's value before the test is known (last month's spend, sessions or minutes).
entry: cuped_adjustment
inputs:
  - y_a: metric during the test, control
  - x_a: same metric before the test, control
  - y_b: metric during the test, treatment
  - x_b: same metric before the test, treatment
  - alpha: significance level
returns: dict with diff (adjusted), ci_low, ci_high, p_value, diff_unadjusted, se_unadjusted, se_adjusted, variance_reduction, theta
prechecks:
  - the covariate is measured entirely before assignment (otherwise the treatment can leak into it)
requires: [numpy, scipy]
source: [general practice]
---
## Read it
CUPED subtracts the part of each user's result that their pre-period behavior already predicted. The estimate stays unbiased because the pre-period can't be affected by the treatment, and the confidence interval narrows by roughly the square root of `1 - variance_reduction`. A 40% variance reduction is like running the test with 1.7 times the users.

Users with no pre-period history can use 0 for x plus a "new user" flag, or be analyzed separately.

## Report as
"Adjusting for pre-test behavior cut variance by {vr:.0%}: the effect is {diff:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}), against a CI of ±{half_unadj:.2f} without the adjustment."

## Common mistakes
- Using a covariate measured after the test started.
- Estimating theta separately per arm (use the pooled estimate).

## Code
```python
import numpy as np
from scipy import stats


def cuped_adjustment(y_a, x_a, y_b, x_b, alpha=0.05):
    ya, xa, yb, xb = (np.asarray(v, float) for v in (y_a, x_a, y_b, x_b))
    x_all, y_all = np.concatenate([xa, xb]), np.concatenate([ya, yb])
    theta = np.cov(x_all, y_all, ddof=1)[0, 1] / x_all.var(ddof=1)
    adj_a, adj_b = ya - theta * (xa - x_all.mean()), yb - theta * (xb - x_all.mean())
    se = lambda a, b: np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    diff, s = adj_b.mean() - adj_a.mean(), se(adj_a, adj_b)
    z = stats.norm.ppf(1 - alpha / 2)
    return {"diff": float(diff), "ci_low": float(diff - z * s), "ci_high": float(diff + z * s),
            "p_value": float(2 * stats.norm.sf(abs(diff / s))),
            "diff_unadjusted": float(yb.mean() - ya.mean()), "se_unadjusted": float(se(ya, yb)),
            "se_adjusted": float(s),
            "variance_reduction": float(1 - np.concatenate([adj_a, adj_b]).var(ddof=1) / y_all.var(ddof=1)),
            "theta": float(theta)}
```
