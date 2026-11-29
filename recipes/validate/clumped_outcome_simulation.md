---
id: clumped_outcome_simulation
title: How wide is the range when outcomes arrive together?
stage: 5
category: validate
use_when: A decision uses the expected count of events (cancellations, defaults, failures, churn) and some units share a cause, such as rooms of one group booking, loans to one employer, machines on one line.
entry: clumped_outcome_simulation
inputs:
  - p: predicted probability of the event for each unit in the decision window (one night, one month)
  - groups: group label for each unit; units that share a label can move together (use a unique label for a unit with no group)
  - agreement: probability that a group decides as one (1.0 = always together, 0.0 = fully independent)
  - risk: chance you accept of getting fewer events than you planned for (0.05 = wrong 1 time in 20)
  - n_sims: simulated windows
  - seed: random seed
returns: dict with expected, sd_independent, sd_clumped, variance_ratio, share_in_groups, safe_count_independent and safe_count_clumped (the count you'll reach or beat with probability 1 - risk), and shortfall_rate_if_independent_assumed (how often the independent plan falls short when outcomes are clumped)
prechecks:
  - probabilities are calibrated (calibration_check)
  - groups were found before modeling (duplicate_groups), with the same definition used for the split
requires: [numpy]
source: [INN Hotels]
---
## Read it
The expected count is the same whether units decide alone or together. The spread isn't. 10 rooms that cancel as one behave like a single coin flip worth 10 rooms, so quiet nights and heavy nights both happen more often than the independent math says.

That matters whenever you plan against the count: overbooking, staffing, loan-loss reserves, spare parts. `safe_count_independent` is what the usual formula would let you plan for. `safe_count_clumped` is what the data supports. `shortfall_rate_if_independent_assumed` is the price of the gap: how often the first plan fails when the promise was `risk`.

Multiplying or adding probabilities as if they were independent is the same error at any scale. It's what turned 1 in 8,543 into 1 in 73 million in the Sally Clark trial.

Set `agreement` from data: the share of groups whose members all share an outcome, checked against what chance alone would give. Then backtest: across past windows, the actual count should fall below the safe count about `risk` of the time.

## Report as
"We expect {expected:.0f} events. Treating units as independent, we'd plan on at least {safe_count_independent}; with {share_in_groups:.0%} of units in groups that move together, the safe number is {safe_count_clumped}. Planning on the first would fall short {shortfall_rate_if_independent_assumed:.0%} of the time, against a promise of {risk:.0%}."

## Common mistakes
- Planning on the expected count alone. Half the windows come in below it.
- Using the standard deviation from a binomial formula when units share a cause.
- Modeling only the groups you can see. A storm, a strike or a canceled event moves unrelated bookings together too, so backtest the safe count on real windows.

## Code
```python
import numpy as np


def clumped_outcome_simulation(p, groups, agreement=1.0, risk=0.05, n_sims=5000, seed=0):
    p = np.asarray(p, float)
    if len(p) != len(groups):
        raise ValueError("p and groups must have the same length")
    if not 0 <= agreement <= 1 or not 0 < risk < 1:
        raise ValueError("agreement must be in [0, 1] and risk in (0, 1)")
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    size = np.bincount(codes)
    group_p = np.bincount(codes, weights=p) / size
    rng = np.random.default_rng(seed)
    indep, clumped = np.empty(n_sims), np.empty(n_sims)
    for start in range(0, n_sims, 500):
        k = min(500, n_sims - start)
        unit = rng.random((k, len(p))) < p
        indep[start:start + k] = (rng.random((k, len(p))) < p).sum(axis=1)
        together = (rng.random((k, len(size))) < agreement)[:, codes]
        as_group = (rng.random((k, len(size))) < group_p)[:, codes]
        clumped[start:start + k] = np.where(together, as_group, unit).sum(axis=1)
    safe_i = int(np.floor(np.quantile(indep, risk)))
    safe_c = int(np.floor(np.quantile(clumped, risk)))
    return {"expected": float(p.sum()),
            "sd_independent": float(indep.std(ddof=1)), "sd_clumped": float(clumped.std(ddof=1)),
            "variance_ratio": float(clumped.var(ddof=1) / indep.var(ddof=1)) if indep.var() > 0 else float("nan"),
            "share_in_groups": float((size[codes] > 1).mean()),
            "safe_count_independent": safe_i, "safe_count_clumped": safe_c,
            "shortfall_rate_if_independent_assumed": float((clumped < safe_i).mean())}
```
