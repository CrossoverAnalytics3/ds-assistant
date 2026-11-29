---
id: regularized_regression
title: Linear regression that resists overfitting
stage: 4
category: models
use_when: Many features relative to rows, correlated features, or you want automatic feature selection (lasso).
entry: regularized_regression
inputs:
  - X_train: numeric training features
  - y_train: numeric training target
  - kind: lasso (zeros out weak features), ridge (shrinks all), or elasticnet (a mix)
  - cv: folds used to pick the penalty
  - seed: random seed
returns: dict with model (scaler + estimator pipeline), alpha (chosen penalty), coefs (on the scaled features), n_zero
prechecks:
  - features encoded; the pipeline scales them itself
requires: [numpy, pandas, scikit-learn]
source: [general practice]
---
## Read it
Coefficients are per standard deviation of each feature (the pipeline standardizes), so their sizes are comparable. Treat lasso's nonzero features as a shortlist. A zero can still hide a feature that matters, because with correlated features it picks one somewhat arbitrarily.

## Report as
"Lasso kept {n_kept} of {n_total} features; the strongest is {top} ({coef:+.2f} per standard deviation)."

## Common mistakes
- Reading the p-values you'd get from OLS into a penalized model (it has none in the usual sense).
- Forgetting to scale (the penalty then punishes features by their units).

## Code
```python
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def regularized_regression(X_train, y_train, kind="lasso", cv=5, seed=1):
    if kind == "lasso":
        est = LassoCV(cv=cv, random_state=seed, max_iter=10000)
    elif kind == "ridge":
        est = RidgeCV(alphas=np.logspace(-3, 3, 50))
    elif kind == "elasticnet":
        est = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 0.95, 1.0], cv=cv, random_state=seed,
                           max_iter=10000)
    else:
        raise ValueError("kind must be lasso, ridge or elasticnet")
    pipe = make_pipeline(StandardScaler(), est).fit(X_train, y_train)
    coefs = pd.Series(est.coef_, index=X_train.columns)
    coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
    return {"model": pipe, "alpha": float(est.alpha_), "coefs": coefs,
            "n_zero": int((coefs == 0).sum())}
```
