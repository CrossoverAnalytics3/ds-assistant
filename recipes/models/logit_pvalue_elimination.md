---
id: logit_pvalue_elimination
title: Logistic regression that converges, with only features that matter
stage: 4
category: models
use_when: Before logistic_regression_odds, whenever the encoded features include rare categories or the first fit doesn't converge.
entry: logit_pvalue_elimination
inputs:
  - X_train: numeric training features (encoded with drop='first')
  - y_train: 0/1 training target
  - alpha: p-value above which a feature is dropped
  - max_se: standard error above which a coefficient counts as unstable
returns: dict with model, kept, dropped (feature, reason) in order, converged, odds (odds ratio table), predict_proba
prechecks:
  - split done; this runs on train only
requires: [numpy, pandas, statsmodels]
source: [INN Hotels]
---
## Read it
Three kinds of feature get removed, one at a time and in this order:
1. **Separation:** a 0/1 column where every row with a 1 has the same outcome (INN Hotels: Complementary stays, 391 bookings, none canceled). Its coefficient runs off toward infinity and the fit doesn't converge.
2. **Unstable coefficients:** standard error above `max_se`, usually a category with a handful of rows (Meal Plan 3, 5 bookings).
3. **Not significant:** the highest p-value above `alpha`, refitting after each drop because p-values shift as features leave.

A separated category isn't useless: it's perfectly predictable. Report it as a business rule ("complementary stays never cancel") rather than through the model.

## Report as
"Dropped {n} features ({reasons}); the final model converges with {k} features, all significant at {alpha}."

## Common mistakes
- Dropping every feature above alpha at once.
- Reading coefficients from a fit that didn't converge.
- Treating a dropped dummy level's group as gone: it merges into the reference category, so the remaining levels now compare against that pooled group.

## Code
```python
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning


def logit_pvalue_elimination(X_train, y_train, alpha=0.05, max_se=10.0):
    y = np.asarray(y_train, float)
    cols, dropped = list(X_train.columns), []
    for c in list(cols):
        x = X_train[c].to_numpy()
        on = x != 0
        if set(np.unique(x)) <= {0, 1} and on.any() and len(np.unique(y[on])) == 1:
            dropped.append((c, f"separation: every row with {c}=1 has outcome {int(y[on][0])}"))
            cols.remove(c)
    while True:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            res = sm.Logit(y, sm.add_constant(X_train[cols].astype(float), has_constant="add")).fit(
                disp=0, maxiter=300)
        se, p = res.bse.drop("const"), res.pvalues.drop("const")
        if len(cols) and se.max() > max_se:
            worst, reason = se.idxmax(), f"unstable: std error {se.max():.0f}"
        elif len(cols) and p.max() > alpha:
            worst, reason = p.idxmax(), f"p = {p.max():.3f}"
        else:
            break
        dropped.append((worst, reason))
        cols.remove(worst)
    ci = np.exp(res.conf_int())
    odds = pd.DataFrame({"odds_ratio": np.exp(res.params), "ci_low": ci[0], "ci_high": ci[1],
                         "p_value": res.pvalues}).drop(index="const")

    def predict_proba(X):
        return np.asarray(res.predict(sm.add_constant(X[cols].astype(float), has_constant="add")))

    return {"model": res, "kept": cols, "dropped": dropped,
            "converged": bool(res.mle_retvals["converged"]), "odds": odds,
            "predict_proba": predict_proba}
```
