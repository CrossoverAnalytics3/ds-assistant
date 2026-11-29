---
id: sequential_boundaries
title: Can we look at results before the test ends?
stage: 7
category: product
use_when: Stakeholders want to check a running test, or stop early for a big win or a harmful effect.
entry: sequential_boundaries
inputs:
  - n_looks: planned number of equally spaced looks, the final one included
  - alpha: overall two-sided false-positive rate to keep
  - kind: obrien_fleming (strict early, close to fixed-sample at the end) or pocock (same bar at every look)
  - n_sims: simulations used to calibrate the bar
  - seed: random seed
returns: dict with boundaries (z bar per look), nominal_p per look, naive_alpha (false-positive rate if you test at 1.96 at every look)
prechecks:
  - looks planned in advance, at the stated information fractions
requires: [numpy, scipy]
source: [general practice]
---
## Read it
Checking a test 5 times at the usual 1.96 bar raises the false-positive rate from 5% to around 14%. Group-sequential bars fix that: O'Brien-Fleming demands overwhelming evidence early (z above 4 at the first of 5 looks) and lands near 2.04 at the end, so a test that runs its course loses almost no power. Pocock uses one bar (about 2.41 for 5 looks), which stops more easily early but costs more at the end.

The bars are found by simulation, so they carry Monte Carlo noise of about ±0.01 at the default number of simulations.

## Report as
"We'll look {k} times. To stop early at look 1 the result needs z above {z1:.2f}; at the final look, {zk:.2f}. Peeking without this would raise our false-positive rate to {naive:.0%}."

## Common mistakes
- Adding looks that weren't planned.
- Stopping for a win with the first big number on a dashboard.

## Code
```python
import numpy as np
from scipy import stats


def sequential_boundaries(n_looks, alpha=0.05, kind="obrien_fleming", n_sims=200_000, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(1, n_looks + 1)
    # z statistic at each look = cumulative sum of standard normal increments / sqrt(looks so far)
    z = np.cumsum(rng.standard_normal((n_sims, n_looks)), axis=1) / np.sqrt(k)
    shape = np.sqrt(n_looks / k) if kind == "obrien_fleming" else np.ones(n_looks)
    c = np.quantile(np.max(np.abs(z) / shape, axis=1), 1 - alpha)  # bar = c * shape
    bars = c * shape
    return {"boundaries": bars.tolist(), "nominal_p": (2 * stats.norm.sf(bars)).tolist(),
            "naive_alpha": float(np.mean(np.any(np.abs(z) > stats.norm.ppf(1 - alpha / 2), axis=1)))}
```
