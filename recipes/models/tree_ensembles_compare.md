---
id: tree_ensembles_compare
title: Compare bagging, random forest and boosting
stage: 4
category: models
use_when: Prediction accuracy matters more than a readable formula (visa approval, turbine failure, demand).
entry: tree_ensembles_compare
inputs:
  - X_train: encoded training features
  - y_train: training target
  - X_val: validation features
  - y_val: validation target
  - task: classification or regression
  - scoring: sklearn scorer name, or None for f1 (classification) / neg_root_mean_squared_error (regression)
  - seed: random seed
returns: dict with table (train, val, gap, fit_seconds per model) and models (fitted)
prechecks:
  - selection uses validation data; test stays closed
  - for imbalance, consider resample_in_pipeline or class weights before reading f1
requires: [pandas, scikit-learn, xgboost (optional)]
source: [EasyVisa, ReneWind]
---
## Read it
Read `val` for skill and `gap` for overfitting. A model with slightly lower val but a much smaller gap is often the safer pick. Take the top 2 or 3 into hyperparameter_search; default settings understate boosting most.

XGBoost is skipped silently if it isn't installed.

## Report as
"Gradient boosting leads on validation ({val:.3f} {scoring}) with a train-val gap of {gap:.3f}; we'll tune it and the random forest."

## Common mistakes
- Picking the model with the best train score.
- Comparing models tuned unequally (one tuned, one default).

## Code
```python
import time

import pandas as pd
from sklearn import ensemble
from sklearn.metrics import get_scorer


def tree_ensembles_compare(X_train, y_train, X_val, y_val, task="classification",
                           scoring=None, seed=1):
    clf = task == "classification"
    scoring = scoring or ("f1" if clf else "neg_root_mean_squared_error")
    scorer = get_scorer(scoring)
    if clf:
        models = {
            "bagging": ensemble.BaggingClassifier(random_state=seed),
            "random_forest": ensemble.RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
            "adaboost": ensemble.AdaBoostClassifier(random_state=seed),
            "gradient_boosting": ensemble.GradientBoostingClassifier(random_state=seed),
        }
    else:
        models = {
            "bagging": ensemble.BaggingRegressor(random_state=seed),
            "random_forest": ensemble.RandomForestRegressor(n_estimators=300, random_state=seed,
                                                            n_jobs=-1),
            "adaboost": ensemble.AdaBoostRegressor(random_state=seed),
            "gradient_boosting": ensemble.GradientBoostingRegressor(random_state=seed),
        }
    try:
        import xgboost as xgb
        models["xgboost"] = (xgb.XGBClassifier(n_estimators=300, eval_metric="logloss",
                                               random_state=seed, n_jobs=-1) if clf
                             else xgb.XGBRegressor(n_estimators=300, random_state=seed, n_jobs=-1))
    except ImportError:
        pass
    rows = []
    for name, m in models.items():
        t0 = time.time()
        m.fit(X_train, y_train)
        tr, va = scorer(m, X_train, y_train), scorer(m, X_val, y_val)
        rows.append({"model": name, "train": tr, "val": va, "gap": tr - va,
                     "fit_seconds": round(time.time() - t0, 2)})
    table = pd.DataFrame(rows).set_index("model").sort_values("val", ascending=False)
    return {"table": table, "models": models, "scoring": scoring}
```
