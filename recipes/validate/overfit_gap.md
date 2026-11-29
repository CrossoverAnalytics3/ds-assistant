---
id: overfit_gap
title: Is the model memorizing?
stage: 5
category: validate
use_when: Every fitted model, before it's compared or shipped.
entry: overfit_gap
inputs:
  - model: fitted estimator
  - X_train: training features
  - y_train: training target
  - X_val: validation features
  - y_val: validation target
  - scoring: sklearn scorer name
  - gap_flag: train minus validation gap above which the model is flagged
returns: dict with train, val, gap, overfit
prechecks:
  - same scorer for both sets
requires: [scikit-learn]
source: [INN Hotels, EasyVisa, ReneWind]
---
## Read it
A big gap means the model learned noise specific to train. Fixes: prune or regularize (smaller depth, larger leaves, fewer rounds), more data, fewer features.

Small validation sets make the gap noisy. In this library's own tests, a 6-feature logistic regression showed a 0.056 AUC gap on 450 validation rows, which is split luck rather than memorizing. So before acting on a flag, compare the gap with the fold spread from cross_validation_stability: a gap within about 2 fold standard deviations is noise. The 0.05 default is an example rule; set yours in the case file.

## Report as
"Train {train:.3f} vs validation {val:.3f}: a gap of {gap:.3f}, {verdict}."

## Common mistakes
- Comparing train to test (test is only for the final read).

## Code
```python
from sklearn.metrics import get_scorer


def overfit_gap(model, X_train, y_train, X_val, y_val, scoring="f1", gap_flag=0.05):
    s = get_scorer(scoring)
    tr, va = float(s(model, X_train, y_train)), float(s(model, X_val, y_val))
    return {"train": tr, "val": va, "gap": tr - va, "overfit": (tr - va) > gap_flag}
```
