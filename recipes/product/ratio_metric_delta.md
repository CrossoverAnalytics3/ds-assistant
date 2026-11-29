---
id: ratio_metric_delta
title: Compare a ratio metric (clicks per session, revenue per order) correctly
stage: 7
category: product
use_when: The metric is a ratio of two sums and users are randomized (click-through rate across sessions, average order value across orders).
entry: ratio_metric_delta
inputs:
  - num_a: numerator per user, control (e.g. clicks per user)
  - den_a: denominator per user, control (e.g. sessions per user)
  - num_b: numerator per user, treatment
  - den_b: denominator per user, treatment
  - alpha: significance level
returns: dict with ratio_a, ratio_b, diff, relative_lift, ci_low, ci_high, p_value, se_delta, se_naive
prechecks:
  - one row per randomized user, with both sums for that user
requires: [numpy, scipy]
source: [general practice]
---
## Read it
Sessions from the same user aren't independent, so treating each session as a separate trial (`se_naive`) understates the uncertainty and produces false wins. The delta method computes the variance of the ratio from per-user sums, which respects the unit that was randomized. If `se_delta` is much bigger than `se_naive`, a session-level analysis would have been overconfident.

## Report as
"Clicks per session moved from {ratio_a:.3f} to {ratio_b:.3f} ({lift:+.1%}, 95% CI {lo:+.3f} to {hi:+.3f} absolute)."

## Common mistakes
- Running a two-proportion test on sessions when users were randomized.
- Averaging each user's ratio (that's a different metric: it weights light users like heavy ones).

## Code
```python
import numpy as np
from scipy import stats


def _ratio_and_var(num, den):
    x, y = np.asarray(num, float), np.asarray(den, float)
    n, mx, my = len(x), x.mean(), y.mean()
    vx, vy, cxy = x.var(ddof=1), y.var(ddof=1), np.cov(x, y, ddof=1)[0, 1]
    var = (vx / my ** 2 - 2 * mx * cxy / my ** 3 + mx ** 2 * vy / my ** 4) / n
    return mx / my, var, y.sum()


def ratio_metric_delta(num_a, den_a, num_b, den_b, alpha=0.05):
    ra, va, sa = _ratio_and_var(num_a, den_a)
    rb, vb, sb = _ratio_and_var(num_b, den_b)
    diff, se = rb - ra, np.sqrt(va + vb)
    naive = np.sqrt(ra * (1 - ra) / sa + rb * (1 - rb) / sb) if 0 < ra < 1 and 0 < rb < 1 else float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    return {"ratio_a": float(ra), "ratio_b": float(rb), "diff": float(diff), "relative_lift": float(diff / ra),
            "ci_low": float(diff - z * se), "ci_high": float(diff + z * se),
            "p_value": float(2 * stats.norm.sf(abs(diff / se))), "se_delta": float(se), "se_naive": float(naive)}
```
