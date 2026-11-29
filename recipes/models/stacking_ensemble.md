---
id: stacking_ensemble
title: Stack tuned models into one
stage: 4
category: models
use_when: Two or more tuned models with similar scores that make different mistakes.
entry: stacking_ensemble
inputs:
  - base_estimators: "list of (name, unfitted tuned estimator)"
  - X_train: training features
  - y_train: training target
  - task: classification or regression
  - final_estimator: meta-model, or None for logistic / ridge regression
  - cv: folds for the out-of-fold predictions the meta-model learns from
returns: fitted StackingClassifier or StackingRegressor
prechecks:
  - base models were tuned on train only
requires: [scikit-learn]
source: [ReneWind]
---
## Read it
The meta-model learns how to weight the base models from out-of-fold predictions, so it doesn't just trust whichever overfit most. Compare it to the best single model on validation; keep it only if the gain is worth the extra complexity in production.

## Report as
"Stacking {names} adds {gain:+.3f} {scoring} on validation over the best single model."

## Common mistakes
- Stacking near-identical models (three boosted trees), which adds cost without new information.

## Code
```python
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV


def stacking_ensemble(base_estimators, X_train, y_train, task="classification",
                      final_estimator=None, cv=5):
    if task == "classification":
        model = StackingClassifier(base_estimators,
                                   final_estimator=final_estimator or LogisticRegression(max_iter=1000),
                                   cv=cv, n_jobs=-1)
    else:
        model = StackingRegressor(base_estimators, final_estimator=final_estimator or RidgeCV(),
                                  cv=cv, n_jobs=-1)
    return model.fit(X_train, y_train)
```
