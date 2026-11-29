---
id: leakage_scan
title: Is any feature too good to be true?
stage: 2
category: eda
use_when: Binary classification, before any model. Also rerun if a model scores suspiciously well.
entry: leakage_scan
inputs:
  - X: feature table (raw, any dtypes)
  - y: binary target (0/1)
  - auc_flag: single-feature AUC at or above which a column is flagged
  - seed: random seed
returns: DataFrame with one row per feature, single-feature cross-validated AUC, flagged
prechecks:
  - y is 0/1
requires: [pandas, numpy, scikit-learn]
source: [general practice]
---
## Read it
A single column that predicts the target with AUC above 0.95 is almost always leakage: it's recorded after the outcome (a cancellation fee, a "days late" field) or it's the target in disguise. Ask "would I know this value at the moment I need to predict?" for every flagged column.

## Report as
"'{col}' alone predicts the target with AUC {auc:.2f}. Confirm it's known before the decision, or drop it."

## Common mistakes
- Celebrating a 0.99 AUC instead of investigating it.
- Keeping columns filled in after the outcome (status updates, refund amounts).

## Code
```python
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier


def leakage_scan(X, y, auc_flag=0.95, seed=0):
    y = pd.Series(y).astype(int).to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows = []
    for c in X.columns:
        col = X[[c]]
        if col[c].dtype.kind in "biuf":
            feat = col.fillna(col[c].median()).to_numpy(dtype=float)
        else:  # plain arrays: dummy columns can include a NaN name, which sklearn rejects
            feat = pd.get_dummies(col[c].astype(str), dummy_na=True).to_numpy(dtype=float)
        p = cross_val_predict(DecisionTreeClassifier(max_depth=3, random_state=seed),
                              feat, y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, p)
        rows.append({"col": c, "auc": float(max(auc, 1 - auc))})
    out = pd.DataFrame(rows).set_index("col").sort_values("auc", ascending=False)
    out["flagged"] = out["auc"] >= auc_flag
    return out
```
