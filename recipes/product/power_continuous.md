---
id: power_continuous
title: How big an effect can this test detect on an average metric?
stage: 7
category: product
use_when: Planning a test on a mean metric (revenue per user, sessions, time spent). For conversion rates, use power_sample_size.
entry: power_continuous
inputs:
  - std: standard deviation of the metric per user (from recent data)
  - n_per_group: users per arm, or None to solve for it
  - mde: absolute minimum detectable effect, or None to solve for it
  - alpha: two-sided significance level
  - power: chance of detecting a true effect of size mde
  - variance_reduction: share of variance removed by CUPED or another adjustment (0 to 1)
  - baseline_mean: current mean, to report the MDE as a relative lift; or None
returns: dict with n_per_group and mde (one of them solved), relative_mde if baseline_mean is given
prechecks:
  - std measured per randomization unit (per user, not per session)
requires: [numpy, scipy]
source: [general practice]
---
## Read it
Revenue-type metrics are heavy-tailed, so their standard deviation is large and so is the MDE. Two levers shrink it without more traffic: CUPED (a 30 to 50% variance reduction is common when last month's value predicts this month's; measure yours) and capping extreme values. Halving the variance halves the users needed.

## Report as
"With {n:,} users per arm we can detect a change of {mde:.2f} ({rel:.1%}) in {metric}; with CUPED that falls to {mde_cuped:.2f}."

## Common mistakes
- Using the per-session standard deviation for a per-user randomization.
- Planning on the effect you hope for instead of the smallest effect worth shipping.

## Code
```python
import numpy as np
from scipy import stats


def power_continuous(std, n_per_group=None, mde=None, alpha=0.05, power=0.8, variance_reduction=0.0,
                     baseline_mean=None):
    if (n_per_group is None) == (mde is None):
        raise ValueError("give exactly one of n_per_group or mde")
    sd = std * np.sqrt(1 - variance_reduction)
    k = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    if n_per_group is None:
        n_per_group = int(np.ceil(2 * (k * sd / mde) ** 2))
    else:
        mde = float(k * sd * np.sqrt(2 / n_per_group))
    out = {"n_per_group": int(n_per_group), "mde": float(mde), "effective_std": float(sd)}
    if baseline_mean:
        out["relative_mde"] = float(mde / baseline_mean)
    return out
```
