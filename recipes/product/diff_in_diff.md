---
id: diff_in_diff
title: Measure a launch that wasn't A/B tested (difference-in-differences)
stage: 8
category: product
use_when: A change reached some units (countries, stores, user groups) and not others, at a known time, and an experiment wasn't possible.
entry: diff_in_diff
inputs:
  - df: panel with one row per unit per period
  - unit_col: unit column (country, store)
  - time_col: numeric or date period column
  - treated_col: 1 for units that got the change, 0 otherwise
  - post_col: 1 for periods after the change, 0 before
  - outcome_col: outcome column
returns: dict with effect, ci_low, ci_high, p_value (errors clustered by unit), means (2x2 table), pretrend_p
prechecks:
  - treated and control units followed parallel trends before the change (pretrend_p is the check)
  - nothing else changed for the treated units at the same time
requires: [numpy, pandas, statsmodels]
source: [general practice]
---
## Read it
The effect is (treated after - treated before) - (control after - control before): the control group's change stands in for what would have happened anyway. It's only as good as that stand-in, so check `pretrend_p`. A small p means the groups were already drifting apart before the change, and the estimate mixes that drift with the effect.

Errors are clustered by unit because periods from the same unit are correlated; with fewer than about 20 units, treat the p-value as rough.

## Report as
"Compared with similar markets that didn't get it, the launch moved {outcome} by {effect:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}); the two groups tracked each other before launch (pre-trend p={pre:.2f})."

## Common mistakes
- Picking control units after seeing the results.
- Ignoring a failed pre-trend check.
- Calling it causal when something else launched in the same markets at the same time.

## Code
```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def diff_in_diff(df, unit_col, time_col, treated_col, post_col, outcome_col):
    d = df.rename(columns={unit_col: "_u", time_col: "_t", treated_col: "_tr", post_col: "_post", outcome_col: "_y"}).copy()
    d["_uid"] = pd.factorize(d["_u"])[0]
    fit = smf.ols("_y ~ _tr * _post", data=d).fit(cov_type="cluster", cov_kwds={"groups": d["_uid"]})
    lo, hi = fit.conf_int().loc["_tr:_post"]
    means = d.groupby(["_tr", "_post"])["_y"].mean().unstack()
    means.index, means.columns = ["control", "treated"], ["before", "after"]
    pre = d[d["_post"] == 0].copy()
    pre["_tn"] = pd.factorize(pre["_t"], sort=True)[0]  # period order as a number
    trend = smf.ols("_y ~ _tr * _tn", data=pre).fit(cov_type="cluster", cov_kwds={"groups": pre["_uid"]})
    return {"effect": float(fit.params["_tr:_post"]), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(fit.pvalues["_tr:_post"]), "means": means,
            "pretrend_p": float(trend.pvalues["_tr:_tn"])}
```
