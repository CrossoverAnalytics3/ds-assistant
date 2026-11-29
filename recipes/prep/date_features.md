---
id: date_features
title: Turn dates into usable features
stage: 4
category: prep
use_when: A date column feeds a model (booking date, signup date).
entry: date_features
inputs:
  - df: the table
  - date_col: date column name
  - reference_col: second date column to compute days between (e.g. arrival vs booking), or None
  - drop_original: drop the raw date column afterwards
returns: copy of df with year, month, dayofweek, is_weekend, dayofyear (and days_between) added
prechecks:
  - the date is known at prediction time
requires: [pandas]
source: [INN Hotels]
---
## Read it
Month and day-of-week catch seasonality. `days_between` (lead time) is often the strongest single feature in booking and order data.

## Report as
"Added month, weekday and lead time from '{date_col}'."

## Common mistakes
- Feeding year as a feature to a model that will score future years it has never seen.

## Code
```python
import pandas as pd


def date_features(df, date_col, reference_col=None, drop_original=True):
    df = df.copy()
    d = pd.to_datetime(df[date_col])
    df[f"{date_col}_year"] = d.dt.year
    df[f"{date_col}_month"] = d.dt.month
    df[f"{date_col}_dayofweek"] = d.dt.dayofweek
    df[f"{date_col}_is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    df[f"{date_col}_dayofyear"] = d.dt.dayofyear
    if reference_col is not None:
        df[f"days_{reference_col}_to_{date_col}"] = (d - pd.to_datetime(df[reference_col])).dt.days
    if drop_original:
        df = df.drop(columns=[date_col])
    return df
```
