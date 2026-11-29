---
id: missing_and_duplicates
title: Anything missing or duplicated?
stage: 2
category: eda
use_when: Every dataset, right after data_overview.
entry: missing_and_duplicates
inputs:
  - df: the raw table
  - id_col: ID column to check for repeats, or None
  - flag_pct: null share (0 to 1) above which a column is flagged
returns: dict with null_pct per column (sorted), flagged columns, duplicate_rows, duplicate_ids, duplicate_rows_ignoring_id
prechecks:
  - none
requires: [pandas]
source: [FoodHub, ReCell, EasyVisa]
---
## Read it
Columns above `flag_pct` need a decision in Stage 4: impute, add a "was missing" flag, or drop. Missing values that cluster in one group (one store, one month) usually mean a pipeline problem, not randomness.

Duplicate rows inflate counts and leak between train and test if they land on both sides.

Read `duplicate_rows_ignoring_id` whenever there's an ID column. A unique ID makes every row look distinct, so `duplicate_rows` alone reports 0. On INN Hotels it reported 0 while 10,275 rows (28%) were copies of another booking: rooms of group bookings. When that number is large, run duplicate_groups.

## Report as
"{n_flagged} columns are more than {flag_pct:.0%} empty. {duplicate_rows} rows are exact duplicates."

## Common mistakes
- Filling missing values before the train/test split (the fill then uses test data).
- Dropping every row with a null, which can silently remove a whole segment.

## Code
```python
import pandas as pd


def missing_and_duplicates(df, id_col=None, flag_pct=0.05):
    null_pct = df.isna().mean().sort_values(ascending=False)
    out = {
        "null_pct": null_pct.round(4).to_dict(),
        "flagged": null_pct[null_pct > flag_pct].index.tolist(),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    if id_col is not None:
        out["duplicate_ids"] = int(df[id_col].duplicated().sum())
        out["duplicate_rows_ignoring_id"] = int(df.drop(columns=[id_col]).duplicated().sum())
    return out
```
