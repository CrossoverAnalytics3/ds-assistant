---
id: logistic_regression_odds
title: Logistic regression with odds ratios
stage: 4
category: models
use_when: Yes/no target and the business wants the drivers explained (what raises cancellation odds), not only a score.
entry: logistic_regression_odds
inputs:
  - X_train: numeric training features (encoded with drop='first', VIF-checked)
  - y_train: 0/1 training target
  - alpha: significance level for intervals
returns: dict with model, odds (odds_ratio, CI, p-value per feature), pseudo_r2, predict_proba (function of a feature table)
prechecks:
  - vif_loop ran on X_train
  - no feature perfectly separates the classes (leakage_scan)
requires: [numpy, pandas, statsmodels]
source: [INN Hotels]
---
## Read it
An odds ratio of 1.30 means each one-unit rise in the feature multiplies the odds by 1.30 (+30%), holding the rest fixed. Below 1 lowers the odds. If the CI crosses 1, the direction isn't settled.

Odds aren't probabilities. At a 10% base rate, +30% odds is roughly +2.5 points of probability.

## Report as
"Each extra {unit} of {feature} raises the odds of {outcome} by {pct:.0%} (95% CI {lo:.0%} to {hi:.0%})."

## Common mistakes
- Saying "30% more likely" for an odds ratio of 1.3.
- Using the default 0.5 threshold on an imbalanced target (use threshold_from_cost).
- Fitting with a feature that separates the classes perfectly (coefficients explode).

## Code
```python
import numpy as np
import pandas as pd
import statsmodels.api as sm


def logistic_regression_odds(X_train, y_train, alpha=0.05):
    Xc = sm.add_constant(X_train.astype(float), has_constant="add")
    res = sm.Logit(np.asarray(y_train, float), Xc).fit(disp=0, maxiter=200)
    ci = res.conf_int(alpha)
    odds = pd.DataFrame({"odds_ratio": np.exp(res.params), "ci_low": np.exp(ci[0]),
                         "ci_high": np.exp(ci[1]), "p_value": res.pvalues}).drop(index="const")
    odds = odds.reindex((odds["odds_ratio"].apply(np.log).abs()).sort_values(ascending=False).index)

    def predict_proba(X):
        return np.asarray(res.predict(sm.add_constant(X.astype(float), has_constant="add")))

    return {"model": res, "odds": odds, "pseudo_r2": float(res.prsquared),
            "predict_proba": predict_proba}
```
