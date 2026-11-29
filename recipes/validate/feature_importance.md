---
id: feature_importance
title: Which features does the model actually rely on?
stage: 5
category: validate
use_when: Any model, to explain it and to catch leakage or nonsense drivers.
entry: feature_importance
inputs:
  - model: fitted estimator or Pipeline
  - X_val: validation features (the raw columns the model takes)
  - y_val: validation target
  - scoring: sklearn scorer name
  - n_repeats: shuffles per feature
  - seed: random seed
returns: DataFrame with importance_mean, importance_std, and uncertain (the importance band crosses zero), sorted
prechecks:
  - run on validation data, not train (train importance rewards memorized noise)
requires: [pandas, scikit-learn]
source: [INN Hotels, EasyVisa, ReneWind]
---
## Read it
Permutation importance is how much the score drops when a feature's values are shuffled. It works for any model. The built-in tree importances favor high-cardinality features, so skip them. Two correlated features share importance, so each can look weak while the pair matters.

If the top feature is something only known after the outcome, go back to leakage_scan.

## Report as
"The model leans most on {f1} (shuffling it costs {d1:.3f} {scoring}), then {f2} and {f3}."

## Common mistakes
- Reading importance as causal effect ("raise lead time to raise cancellations").
- Using tree `feature_importances_` as the explanation.

## Code
```python
import pandas as pd
from sklearn.inspection import permutation_importance


def feature_importance(model, X_val, y_val, scoring, n_repeats=10, seed=1):
    r = permutation_importance(model, X_val, y_val, scoring=scoring, n_repeats=n_repeats,
                               random_state=seed, n_jobs=-1)
    out = pd.DataFrame({"importance_mean": r.importances_mean,
                        "importance_std": r.importances_std}, index=X_val.columns)
    out["uncertain"] = out["importance_mean"] - 2 * out["importance_std"] <= 0
    return out.sort_values("importance_mean", ascending=False)
```
