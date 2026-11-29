---
id: time_based_split
title: Split by time, not at random
stage: 4
category: prep
use_when: The model will predict the future (demand, churn next month, failures next week), or rows are ordered in time.
entry: time_based_split
inputs:
  - df: the table
  - date_col: date column name
  - val_start: first date of validation
  - test_start: first date of test
returns: dict with train, val, test DataFrames and their date ranges
prechecks:
  - features are computed only from data before each row's date
requires: [pandas]
source: [general practice]
---
## Read it
Train is the past, validation the near future, test the latest period. If validation scores drop a lot versus a random split, the random split was leaking the future.

## Report as
"Trained on {train_range}, tuned on {val_range}, tested on {test_range}."

## Common mistakes
- Rolling features (30-day averages) that peek past the row's date.

## Code
```python
import pandas as pd


def time_based_split(df, date_col, val_start, test_start):
    d = pd.to_datetime(df[date_col])
    val_start, test_start = pd.Timestamp(val_start), pd.Timestamp(test_start)
    if not val_start < test_start:
        raise ValueError("val_start must be before test_start")
    train, val, test = df[d < val_start], df[(d >= val_start) & (d < test_start)], df[d >= test_start]
    rng = lambda part: (str(pd.to_datetime(part[date_col]).min()),
                        str(pd.to_datetime(part[date_col]).max())) if len(part) else None
    return {"train": train, "val": val, "test": test,
            "ranges": {"train": rng(train), "val": rng(val), "test": rng(test)}}
```
