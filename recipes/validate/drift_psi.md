---
id: drift_psi
title: Has the incoming data shifted?
stage: 5
category: validate
use_when: Before scoring a new batch with a trained model, and on a schedule after launch.
entry: drift_psi
inputs:
  - expected: training-time feature table
  - actual: new feature table with the same columns
  - cols: columns to check, or None for all shared columns
  - n_bins: quantile bins for numeric columns
returns: DataFrame with psi and status (stable, watch, shifted) per column
prechecks:
  - same feature definitions in both tables
requires: [numpy, pandas]
source: [general practice]
---
## Read it
PSI compares the share of rows in each bin. The common convention is under 0.1 stable, 0.1 to 0.25 worth watching, above 0.25 a real shift. That convention comes from credit scoring; PSI has no p-value. A shifted top feature is a reason to recheck model performance before trusting new scores.

## Report as
"{n_shifted} features shifted since training; the biggest is {col} (PSI {psi:.2f})."

## Common mistakes
- Retraining automatically on every alert without checking whether the shift is a data bug.

## Code
```python
import numpy as np
import pandas as pd


def drift_psi(expected, actual, cols=None, n_bins=10):
    cols = cols or [c for c in expected.columns if c in actual.columns]
    eps = 1e-4
    rows = []
    for c in cols:
        e, a = expected[c].dropna(), actual[c].dropna()
        if pd.api.types.is_numeric_dtype(e) and e.nunique() > n_bins:
            edges = np.unique(np.quantile(e, np.linspace(0, 1, n_bins + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            pe = pd.cut(e, edges).value_counts(normalize=True, sort=False)
            pa = pd.cut(a, edges).value_counts(normalize=True, sort=False)
        else:
            levels = sorted(set(e.astype(str)) | set(a.astype(str)))
            pe = e.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0)
            pa = a.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0)
        pe, pa = pe.to_numpy() + eps, pa.to_numpy() + eps
        psi = float(np.sum((pa - pe) * np.log(pa / pe)))
        status = "stable" if psi < 0.1 else "watch" if psi < 0.25 else "shifted"
        rows.append({"col": c, "psi": psi, "status": status})
    return pd.DataFrame(rows).set_index("col").sort_values("psi", ascending=False)
```
