---
id: power_sample_size
title: How many users does the test need?
stage: 3
category: tests
use_when: Before launching an A/B test, or to check whether a finished test could have found the effect.
entry: sample_size_for_ab
inputs:
  - baseline_rate: current conversion rate (0 to 1)
  - min_detectable_effect: smallest change worth detecting
  - relative: True if min_detectable_effect is relative (0.10 = +10%), False if absolute points
  - alpha: significance level
  - power: chance of detecting the effect if it's real (0.8 is common)
  - ratio: size of B divided by size of A
returns: dict with n_per_group_a, n_per_group_b, total, target_rate
prechecks:
  - the minimum effect comes from the business (what change pays for the work), not from what the data happens to show
requires: [numpy, statsmodels]
source: [general practice]
---
## Read it
Small effects on small base rates need huge samples. If the total is bigger than your traffic over the test window, raise the minimum effect, run longer, or pick a more frequent metric.

## Report as
"To detect a move from {baseline_rate:.1%} to {target_rate:.1%} with 80% power, we need {n_per_group_a:,} users per group ({total:,} total)."

## Common mistakes
- Skipping this, running a tiny test, and reading "not significant" as "no effect".
- Using the effect seen in a pilot as the minimum effect (pilots overestimate).

## Code
```python
import math
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def sample_size_for_ab(baseline_rate, min_detectable_effect, relative=True,
                       alpha=0.05, power=0.8, ratio=1.0):
    target = baseline_rate * (1 + min_detectable_effect) if relative else baseline_rate + min_detectable_effect
    if not 0 < target < 1:
        raise ValueError("target rate must be between 0 and 1")
    es = abs(proportion_effectsize(target, baseline_rate))
    n_a = NormalIndPower().solve_power(effect_size=es, alpha=alpha, power=power,
                                       ratio=ratio, alternative="two-sided")
    n_a = math.ceil(n_a)
    n_b = math.ceil(n_a * ratio)
    return {"n_per_group_a": n_a, "n_per_group_b": n_b, "total": n_a + n_b,
            "target_rate": target}
```
