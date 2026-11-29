---
id: synthetic_control
title: Measure a change to one market with a synthetic twin
stage: 8
category: product
use_when: One unit got a change (a country, a city, one app) and several comparable units didn't. Difference-in-differences needs a group of treated units; this works with one.
entry: synthetic_control
inputs:
  - panel: DataFrame, one row per period (sorted), one column per unit
  - treated_unit: column name of the treated unit
  - treatment_start: first period after the change (an index label of panel)
returns: dict with weights (donor -> weight), gap (actual - synthetic per period), effect_post (average gap after), pre_rmspe, ratio (post/pre RMSPE), placebo_p
prechecks:
  - several donors unaffected by the change
  - a long enough pre-period for the twin to learn the treated unit's pattern
requires: [numpy, pandas, scipy]
source: [general practice]
---
## Read it
The synthetic twin is a weighted average of untreated units (weights are non-negative and sum to 1) chosen to match the treated unit before the change. After the change, the gap between the two is the effect. A good twin has a small `pre_rmspe`; if it can't match the past, don't trust the gap.

`placebo_p` repeats the exercise pretending each donor was treated: if many fake treatments show gaps as large as the real one (relative to their pre-period fit), the effect could be noise.

## Report as
"A synthetic {unit} built from {top_donors} tracked the real one closely before launch; after launch the real one ran {effect:+.1f} per period ahead (placebo p={p:.2f})."

## Common mistakes
- Using donors that were also affected (spillover).
- Reporting the gap when the pre-period fit is poor.

## Code
```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _fit_weights(y_pre, donors_pre):
    k = donors_pre.shape[1]
    res = minimize(lambda w: np.sum((y_pre - donors_pre @ w) ** 2), np.full(k, 1 / k),
                   bounds=[(0, 1)] * k, constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})
    return res.x


def _gap(panel, unit, pre_mask):
    donors = [c for c in panel.columns if c != unit]
    w = _fit_weights(panel.loc[pre_mask, unit].to_numpy(float), panel.loc[pre_mask, donors].to_numpy(float))
    gap = panel[unit] - panel[donors].to_numpy(float) @ w
    rmspe = lambda g: float(np.sqrt(np.mean(g ** 2)))
    return pd.Series(w, index=donors), gap, rmspe(gap[pre_mask]), rmspe(gap[~pre_mask])


def synthetic_control(panel, treated_unit, treatment_start):
    pre = panel.index < treatment_start
    weights, gap, pre_rmspe, post_rmspe = _gap(panel, treated_unit, pre)
    ratio = post_rmspe / pre_rmspe if pre_rmspe > 0 else float("inf")
    placebo = []
    for donor in [c for c in panel.columns if c != treated_unit]:
        _, _, a, b = _gap(panel.drop(columns=treated_unit), donor, pre)
        placebo.append(b / a if a > 0 else float("inf"))
    p = (1 + sum(r >= ratio for r in placebo)) / (1 + len(placebo))
    return {"weights": weights.sort_values(ascending=False), "gap": gap,
            "effect_post": float(gap[~pre].mean()), "pre_rmspe": pre_rmspe,
            "ratio": float(ratio), "placebo_p": float(p)}
```
