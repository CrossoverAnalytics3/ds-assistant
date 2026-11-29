---
id: time_coverage
title: Does the data cover time evenly?
stage: 2
category: eda
use_when: Any table with a date column, and always before forecasting or a time-based split.
entry: time_coverage
inputs:
  - df: the table
  - date_col: date column name
  - freq: pandas period alias (D, W, MS, M)
returns: dict with start, end, periods_expected, periods_present, missing_periods, rows_per_period stats
prechecks:
  - date column parses as datetime
requires: [pandas]
source: [general practice]
---
## Read it
Missing periods break forecasts and seasonal models. A sudden jump in rows per period usually means a system change (new tracking, a merged source), and models will learn it as a real change.

## Report as
"Data runs from {start} to {end}. {n_missing} of {periods_expected} periods have no rows."

## Common mistakes
- Forecasting across a gap without filling or flagging it.
- Using a random split on time-ordered data.

## Code
```python
import pandas as pd


def time_coverage(df, date_col, freq="D"):
    d = pd.to_datetime(df[date_col])
    counts = d.dt.to_period(freq).value_counts().sort_index()
    full = pd.period_range(counts.index.min(), counts.index.max(), freq=freq)
    missing = full.difference(counts.index)
    per = counts.reindex(full, fill_value=0)
    return {
        "start": d.min(), "end": d.max(),
        "periods_expected": len(full), "periods_present": int((per > 0).sum()),
        "missing_periods": [str(p) for p in missing],
        "rows_per_period": per.describe().to_dict(),
    }
```
