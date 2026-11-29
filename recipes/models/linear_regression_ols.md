---
id: linear_regression_ols
title: Linear regression you can explain, with its assumptions tested
stage: 4
category: models
use_when: Numeric target and the business wants to know how much each driver moves it (price of a used phone, spend per customer).
entry: linear_regression_ols
inputs:
  - X_train: numeric training features (encoded with drop='first', VIF-checked)
  - y_train: numeric training target
  - X_val: validation features, or None
  - y_val: validation target, or None
  - alpha: significance level for intervals and checks
returns: dict with model, coefs (coef, CI, p-value), r2, adj_r2, checks (linearity, homoscedasticity, normality, independence) and val metrics
prechecks:
  - vif_loop ran on X_train
  - X_val is validation data, not test
requires: [numpy, pandas, statsmodels]
source: [ReCell]
---
## Read it
Check the assumptions before reading coefficients:
- **Linearity** (Rainbow test): a small p means curvature; try logs or splines.
- **Equal variance** (Breusch-Pagan): a small p means errors grow with the prediction; intervals are off, so use robust errors (`res.get_robustcov_results("HC3")`) or log the target.
- **Normal errors** (Jarque-Bera): matters for small samples and prediction intervals; at large n it flags tiny departures.
- **Independence** (Durbin-Watson near 2): far from 2 means time or group structure in the errors.

A coefficient is "holding the other features fixed". Its CI is the honest range.

## Report as
"Each extra {unit} of {feature} goes with {coef:+.2f} in {target} (95% CI {ci_low:+.2f} to {ci_high:+.2f}), holding the rest fixed. The model explains {adj_r2:.0%} of the variation; validation RMSE is {rmse:.2f} {units}."

## Common mistakes
- Reading coefficients as causal effects.
- Ignoring a failed Breusch-Pagan and trusting the p-values anyway.
- Reporting R² on train only.

## Code
```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_rainbow
from statsmodels.stats.stattools import durbin_watson, jarque_bera


def linear_regression_ols(X_train, y_train, X_val=None, y_val=None, alpha=0.05):
    Xc = sm.add_constant(X_train.astype(float), has_constant="add")
    res = sm.OLS(np.asarray(y_train, float), Xc).fit()
    ci = res.conf_int(alpha)
    coefs = pd.DataFrame({"coef": res.params, "ci_low": ci[0], "ci_high": ci[1],
                          "p_value": res.pvalues})
    rainbow_p = float(linear_rainbow(res)[1])
    bp_p = float(het_breuschpagan(res.resid, Xc)[1])
    jb_p = float(jarque_bera(res.resid)[1])
    dw = float(durbin_watson(res.resid))
    checks = {
        "linearity_rainbow_p": rainbow_p, "linearity_ok": rainbow_p >= alpha,
        "equal_variance_bp_p": bp_p, "equal_variance_ok": bp_p >= alpha,
        "normal_errors_jb_p": jb_p, "normal_errors_ok": jb_p >= alpha,
        "durbin_watson": dw, "independence_ok": 1.5 <= dw <= 2.5,
    }
    out = {"model": res, "coefs": coefs, "r2": res.rsquared, "adj_r2": res.rsquared_adj,
           "checks": checks}
    if X_val is not None:
        pred = np.asarray(res.predict(sm.add_constant(X_val.astype(float), has_constant="add")))
        y = np.asarray(y_val, float)
        err = y - pred
        out["val"] = {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
                      "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}
    return out
```
