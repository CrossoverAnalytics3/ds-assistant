---
id: data_overview
title: What is one row?
stage: 2
category: eda
use_when: First look at any new table, before anything else.
entry: data_overview
inputs:
  - df: the raw table (pandas DataFrame)
  - id_col: column that should identify one row, or None
returns: dict with rows, columns, dtype counts, unique_ids, one_row_per_id, constant_cols, id_like_cols
prechecks:
  - none, this is the first recipe that runs
requires: [pandas]
source: [all 9 projects]
---
## Read it
If `one_row_per_id` is False, a row is not what you think it is (an order line, not an order). Settle that before any count means anything.

Constant columns carry no information. ID-like columns (unique on every row) will let a tree memorize the data, so drop them before modeling.

## Report as
"The table has {rows} rows and {columns} columns. One row is one {unit}: {unique_ids} unique IDs."

## Common mistakes
- Treating an ID column as a numeric feature.
- Assuming one row per customer when the table is one row per transaction.

## Code
```python
import pandas as pd


def data_overview(df, id_col=None):
    out = {
        "rows": len(df),
        "columns": df.shape[1],
        "dtypes": df.dtypes.astype(str).value_counts().to_dict(),
        "numeric_cols": df.select_dtypes("number").columns.tolist(),
        "other_cols": df.select_dtypes(exclude="number").columns.tolist(),
        "constant_cols": [c for c in df.columns if df[c].nunique(dropna=False) <= 1],
        "id_like_cols": [
            c for c in df.columns
            if c != id_col and len(df) > 0 and df[c].nunique() == len(df)
            and not pd.api.types.is_float_dtype(df[c])
        ],
    }
    if id_col is not None:
        n_unique = int(df[id_col].nunique())
        out["unique_ids"] = n_unique
        out["one_row_per_id"] = n_unique == len(df)
    return out
```
