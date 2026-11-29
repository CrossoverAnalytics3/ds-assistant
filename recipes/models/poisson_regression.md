---
id: poisson_regression
title: Model a count (claims, orders, tickets)
stage: 4
category: models
use_when: Target is a non-negative count per unit, possibly over different exposure (policies held for different months).
entry: poisson_regression
inputs:
  - X_train: numeric training features
  - y_train: non-negative integer counts
  - exposure: time or size each row was observed for (months, units), or None
  - alpha: significance level
returns: dict with model, rate_ratios (exp(coef), CI, p-value), dispersion, overdispersed, suggestion
prechecks:
  - y_train has no negatives
requires: [numpy, pandas, statsmodels]
source: [general practice]
---
## Read it
A rate ratio of 1.15 means each one-unit rise multiplies the expected count by 1.15. Dispersion well above 1 (more spread than Poisson allows) makes p-values too small; switch to a negative binomial GLM, as the suggestion says.

## Report as
"Each extra {unit} of {feature} goes with {pct:+.0%} more {events} per {exposure_unit}."

## Common mistakes
- Using linear regression on counts (it predicts negative counts).
- Ignoring exposure, so long-tenure customers look riskier only because they were watched longer.

## Code
```python
import numpy as np
import pandas as pd
import statsmodels.api as sm


def poisson_regression(X_train, y_train, exposure=None, alpha=0.05):
    y = np.asarray(y_train, float)
    if (y < 0).any():
        raise ValueError("counts must be non-negative")
    Xc = sm.add_constant(X_train.astype(float), has_constant="add")
    res = sm.GLM(y, Xc, family=sm.families.Poisson(),
                 exposure=None if exposure is None else np.asarray(exposure, float)).fit()
    ci = res.conf_int(alpha)
    rr = pd.DataFrame({"rate_ratio": np.exp(res.params), "ci_low": np.exp(ci[0]),
                       "ci_high": np.exp(ci[1]), "p_value": res.pvalues})
    dispersion = float(res.pearson_chi2 / res.df_resid)
    over = dispersion > 1.5
    return {"model": res, "rate_ratios": rr, "dispersion": dispersion, "overdispersed": over,
            "suggestion": "refit with sm.families.NegativeBinomial()" if over else "Poisson is fine"}
```
