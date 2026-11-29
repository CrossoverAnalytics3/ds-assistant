---
id: vif_loop
title: Drop features until none is redundant
stage: 4
category: prep
use_when: Linear or logistic regression where you'll interpret coefficients.
entry: vif_loop
inputs:
  - X: numeric training features (already encoded, no target)
  - threshold: VIF above which the worst feature is dropped (5 is common, 10 is lenient)
  - keep: columns never to drop (business-critical features)
returns: dict with kept columns, dropped (in order, with their VIF), final VIF table
prechecks:
  - run on train only
  - dummies were made with drop='first'
requires: [pandas, numpy, statsmodels]
source: [ReCell, INN Hotels]
---
## Read it
VIF says how much a coefficient's variance is inflated by correlation with other features. Dropping one at a time matters: removing the worst often fixes the others.

Check each drop with the business. If they care about a dropped feature, keep it and drop its partner instead (add it to `keep`).

Dummy levels of one categorical variable inflate each other's VIF because they nearly add up to 1 (on INN Hotels, the Online and Offline segment levels scored 65 to 75). Dropping one silently changes what the remaining levels compare against. Put the levels of a variable you want to keep in `keep`, and let logit_pvalue_elimination decide on the levels instead.

## Report as
"Dropped {dropped} because they repeat information in other features (VIF above {threshold})."

## Common mistakes
- Dropping all high-VIF columns at once.
- Running VIF for a tree model (it doesn't need it).

## Code
```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def vif_loop(X, threshold=5.0, keep=()):
    cols = list(X.columns)
    dropped = []

    def vifs(cs):
        Xc = sm.add_constant(X[cs].astype(float), has_constant="add").to_numpy()
        return pd.Series([variance_inflation_factor(Xc, i + 1) for i in range(len(cs))], index=cs)

    while len(cols) > 1:
        v = vifs(cols)
        cand = v.drop([c for c in keep if c in v.index])
        if cand.empty or cand.max() <= threshold:
            break
        worst = cand.idxmax()
        dropped.append((worst, float(cand.max())))
        cols.remove(worst)
    return {"kept": cols, "dropped": dropped, "vif": vifs(cols).sort_values(ascending=False)}
```
