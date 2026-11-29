---
id: group_median_impute
title: Fill gaps with the median of similar rows
stage: 4
category: prep
use_when: A numeric column has gaps and a grouping explains much of its variation (screen size by brand, price by room type).
entry: group_median_impute
inputs:
  - train: training DataFrame
  - others: list of DataFrames to fill with train's medians (val, test, new data)
  - col: column to fill
  - group_cols: list of grouping columns, most specific first
returns: dict with train, others (filled copies), and medians used
prechecks:
  - split already done; medians come from train only
requires: [pandas]
source: [ReCell]
---
## Read it
Each row gets the median of its most specific group that has data in train, then falls back to coarser groups, then to the overall train median.

## Report as
"Filled {n} missing '{col}' values with the train median for the same {group_cols}."

## Common mistakes
- Computing medians on the full data before splitting.
- Filling the target column (never impute the target; drop those rows).

## Code
```python
import pandas as pd


def group_median_impute(train, others, col, group_cols):
    levels = [group_cols[:i] for i in range(len(group_cols), 0, -1)]
    medians = {tuple(g): train.groupby(g)[col].median() for g in levels}
    overall = train[col].median()

    def fill(df):
        df = df.copy()
        for g in levels:
            m = df[g].merge(medians[tuple(g)].rename("_m").reset_index(), on=g, how="left")["_m"]
            m.index = df.index
            df[col] = df[col].fillna(m)
        df[col] = df[col].fillna(overall)
        return df

    return {"train": fill(train), "others": [fill(o) for o in others],
            "medians": {"by_group": medians, "overall": overall}}
```
