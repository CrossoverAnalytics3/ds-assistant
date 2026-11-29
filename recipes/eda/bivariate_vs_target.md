---
id: bivariate_vs_target
title: What moves with the target?
stage: 2
category: eda
use_when: After the target is defined. Gives the candidate hypotheses for Stage 3.
entry: bivariate_vs_target
inputs:
  - df: the table
  - target: target column name
  - positive_label: for a classification target, the class to compute rates for; None for a numeric target
  - cat_cols: categorical columns, or None to infer
  - num_cols: numeric columns, or None to infer
  - max_levels: skip categoricals with more levels than this
returns: dict with by_category (target rate or mean per level, with counts) and numeric (Spearman correlation with the target)
prechecks:
  - target column has no missing values
requires: [pandas]
source: [INN Hotels, EasyVisa, FoodHub]
---
## Read it
Big gaps in target rate between levels are hypotheses for Stage 3 to test. Small levels (n under 30 or so) produce noisy rates, so read `n` next to every rate.

Spearman catches monotonic links that aren't straight lines. A correlation near 0 doesn't rule out a U-shape.

## Report as
"Bookings with '{level}' cancel at {rate:.0%} vs {overall:.0%} overall (n={n}). We'll test this in Stage 3."

## Common mistakes
- Calling a pattern real before testing it (that's Stage 3's job).
- Reading a rate from a level with 8 rows.
- Including columns that are only known after the outcome (leakage). See leakage_scan.

## Code
```python
import pandas as pd


def bivariate_vs_target(df, target, positive_label=None, cat_cols=None,
                        num_cols=None, max_levels=30):
    y = df[target]
    if positive_label is not None:
        y = (y == positive_label).astype(float)
    feats = df.drop(columns=[target])
    cat_cols = cat_cols if cat_cols is not None else feats.select_dtypes(exclude="number").columns.tolist()
    num_cols = num_cols if num_cols is not None else feats.select_dtypes("number").columns.tolist()
    by_cat = {}
    for c in cat_cols:
        if df[c].nunique() > max_levels:
            continue
        g = y.groupby(df[c]).agg(["mean", "count"]).rename(columns={"mean": "target", "count": "n"})
        by_cat[c] = g.sort_values("target", ascending=False)
    numeric = {c: float(df[c].corr(y, method="spearman")) for c in num_cols}
    numeric = dict(sorted(numeric.items(), key=lambda kv: -abs(kv[1]) if pd.notna(kv[1]) else 0))
    return {"overall": float(y.mean()), "by_category": by_cat, "numeric": numeric}
```
