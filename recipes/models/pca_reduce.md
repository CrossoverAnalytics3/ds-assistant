---
id: pca_reduce
title: Compress correlated features with PCA
stage: 4
category: models
use_when: Many correlated numeric features (sensor readings, financial ratios) before clustering or plotting, or to see the main axes of variation.
entry: pca_reduce
inputs:
  - X_scaled: scaled numeric features
  - variance_target: share of variance to keep (0.9 keeps 90%)
returns: dict with explained (per component and cumulative), n_components, loadings, components (transformed data), model
prechecks:
  - features scaled
requires: [numpy, pandas, scikit-learn]
source: [Trade&Ahead, ReneWind]
---
## Read it
Loadings say what each component is made of. Name a component from its biggest loadings ("overall size", "risk vs return"). Components are hard to explain in a model that the business must understand, so use PCA for clustering and visuals more than for explained models.

## Report as
"{n_components} components keep {kept:.0%} of the variation in {n_features} features."

## Common mistakes
- Running PCA on unscaled data.
- Fitting PCA on all data before the split when the result feeds a supervised model.

## Code
```python
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def pca_reduce(X_scaled, variance_target=0.9):
    full = PCA().fit(X_scaled)
    cum = np.cumsum(full.explained_variance_ratio_)
    n = int(np.searchsorted(cum, variance_target) + 1)
    model = PCA(n_components=n).fit(X_scaled)
    names = [f"PC{i + 1}" for i in range(n)]
    cols = X_scaled.columns if hasattr(X_scaled, "columns") else [f"x{i}" for i in range(np.shape(X_scaled)[1])]
    return {
        "explained": pd.DataFrame({"ratio": full.explained_variance_ratio_, "cumulative": cum},
                                  index=[f"PC{i + 1}" for i in range(len(cum))]),
        "n_components": n,
        "loadings": pd.DataFrame(model.components_.T, index=cols, columns=names),
        "components": pd.DataFrame(model.transform(X_scaled), columns=names),
        "model": model,
    }
```
