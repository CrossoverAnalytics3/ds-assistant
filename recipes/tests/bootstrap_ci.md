---
id: bootstrap_ci
title: How uncertain is this number?
stage: 3
category: tests
use_when: Any statistic without a textbook formula (median, ratio, a difference in medians, revenue per user), or to check a formula's CI.
entry: bootstrap_ci
inputs:
  - a: values (one sample), or group A
  - b: group B, or None for a one-sample interval
  - stat: mean, median, or a function of an array
  - n_boot: number of resamples
  - ci: interval level, e.g. 0.95
  - seed: random seed
returns: dict with estimate (stat(b) - stat(a) when b is given), ci_low, ci_high, n_boot
prechecks:
  - rows are independent (resample customers, not their orders, if orders cluster by customer)
requires: [numpy]
source: [E-news]
---
## Read it
A percentile bootstrap. If the interval for a difference excludes 0, that's evidence of a real gap at about the chosen level. Wide intervals mean you need more data before deciding.

## Report as
"Median basket is {estimate:+.2f} higher in B (95% bootstrap CI {ci_low:+.2f} to {ci_high:+.2f})."

## Common mistakes
- Resampling rows when the real unit is a customer with many rows (intervals come out too narrow).
- Bootstrapping a sample of 10 and trusting the interval.

## Code
```python
import numpy as np


def bootstrap_ci(a, b=None, stat="mean", n_boot=2000, ci=0.95, seed=0):
    f = {"mean": np.mean, "median": np.median}.get(stat, stat)
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    if b is None:
        est = f(a)
        boots = [f(rng.choice(a, len(a))) for _ in range(n_boot)]
    else:
        b = np.asarray(b, float)
        est = f(b) - f(a)
        boots = [f(rng.choice(b, len(b))) - f(rng.choice(a, len(a))) for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot}
```
