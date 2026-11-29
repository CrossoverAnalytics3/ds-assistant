---
id: build_preprocessor
title: Impute, encode and scale inside one pipeline
stage: 4
category: prep
use_when: Every sklearn model. Putting prep inside the pipeline means cross-validation refits it on each fold, so nothing leaks.
entry: build_preprocessor
inputs:
  - num_cols: numeric column names
  - cat_cols: categorical column names
  - scale: True for distance or gradient models (logistic, KNN, SVM, K-means); trees don't need it
  - drop: OneHotEncoder drop option; 'first' for unregularized linear models, None for trees
returns: unfitted sklearn ColumnTransformer
prechecks:
  - fit it on train only, or as the first step of a Pipeline
requires: [scikit-learn]
source: [INN Hotels, EasyVisa, ReneWind]
---
## Read it
Numeric: median fill, then optional scaling. Categorical: most-frequent fill, then one-hot with unknown levels ignored (new categories at prediction time won't crash it).

## Report as
"Prep runs inside the model pipeline: median fill, one-hot encoding{scaling}."

## Common mistakes
- Calling fit_transform on the whole dataset before the split.
- `drop='first'` with a tree model (harmless but needless) or no drop with plain OLS (perfect collinearity).

## Code
```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(num_cols, cat_cols, scale=True, drop=None):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop=drop, sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(num_cols)),
        ("cat", Pipeline(cat_steps), list(cat_cols)),
    ])
```
