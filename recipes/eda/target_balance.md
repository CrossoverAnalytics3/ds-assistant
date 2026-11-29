---
id: target_balance
title: How is the target split?
stage: 2
category: eda
use_when: Classification target (binary or multiclass).
entry: target_balance
inputs:
  - y: the target column (Series)
  - minority_flag: share below which the smallest class counts as imbalanced
returns: dict with counts, shares, minority_class, minority_share, imbalanced
prechecks:
  - y has no missing values
requires: [pandas]
source: [INN Hotels, EasyVisa, ReneWind]
---
## Read it
Imbalanced means accuracy is a useless metric. A model that always says "no failure" scores 95% when 5% of machines fail. Stage 4 then needs class weights or resampling, and Stage 5 needs recall, precision and a cost-based threshold.

The default 20% cutoff is an example rule. Set your own in the case file.

## Report as
"{minority_share:.1%} of rows are '{minority_class}'. Accuracy will mislead; we'll judge on recall and cost."

## Common mistakes
- Reporting accuracy on an imbalanced target.
- Resampling before the split, which puts synthetic copies of test rows into training.

## Code
```python
import pandas as pd


def target_balance(y, minority_flag=0.20):
    y = pd.Series(y)
    if y.isna().any():
        raise ValueError("target has missing values; resolve them first")
    counts = y.value_counts()
    shares = counts / counts.sum()
    return {
        "counts": counts.to_dict(),
        "shares": shares.round(4).to_dict(),
        "minority_class": shares.idxmin(),
        "minority_share": float(shares.min()),
        "imbalanced": bool(shares.min() < minority_flag),
    }
```
