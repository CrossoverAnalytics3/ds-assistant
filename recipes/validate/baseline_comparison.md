---
id: baseline_comparison
title: Does the model beat a dumb rule?
stage: 5
category: validate
use_when: Every model, before anyone sees its score.
entry: baseline_comparison
inputs:
  - model: fitted estimator
  - X_train: training features
  - y_train: training target
  - X_val: validation features
  - y_val: validation target
  - scoring: sklearn scorer name
  - task: classification or regression
returns: DataFrame with the validation score for the model and each dummy baseline, and lift over the best baseline
prechecks:
  - same scorer as model selection
requires: [pandas, scikit-learn]
source: [general practice]
---
## Read it
Classification baselines: always predict the majority class, and guess at the class rates. Regression: predict the train mean or median. A model that barely beats these isn't worth deploying. Also compare against the business's current rule if there is one (from the case file).

## Report as
"The model scores {model:.3f} {scoring} vs {baseline:.3f} for the best simple rule."

## Common mistakes
- Comparing only against other models, never against "do the obvious thing".

## Code
```python
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import get_scorer


def baseline_comparison(model, X_train, y_train, X_val, y_val, scoring,
                        task="classification"):
    s = get_scorer(scoring)
    if task == "classification":
        dummies = {"majority_class": DummyClassifier(strategy="most_frequent"),
                   "class_rate_guess": DummyClassifier(strategy="stratified", random_state=0)}
    else:
        dummies = {"train_mean": DummyRegressor(strategy="mean"),
                   "train_median": DummyRegressor(strategy="median")}
    scores = {"model": float(s(model, X_val, y_val))}
    for name, d in dummies.items():
        scores[name] = float(s(d.fit(X_train, y_train), X_val, y_val))
    out = pd.Series(scores, name="val_score").to_frame()
    best_base = max(v for k, v in scores.items() if k != "model")
    out.attrs["lift_over_best_baseline"] = scores["model"] - best_base
    return out
```
