---
id: group_comparison
title: How do groups differ?
stage: 2
category: eda
use_when: Comparing a metric across segments (cuisine, region, channel). Descriptive only; the test lives in Stage 3.
entry: group_comparison
inputs:
  - df: the table
  - group_col: segment column
  - value_cols: list of numeric columns to summarize
  - stats: list of aggregations, e.g. [count, mean, median]
returns: DataFrame of stats per group, sorted by the first value column's first stat
prechecks:
  - none
requires: [pandas]
source: [FoodHub, E-news]
---
## Read it
Look at `count` first. A segment with the highest mean and 6 rows is a story about 6 rows.

## Report as
"'{group}' leads on {value_col} ({stat}={value}) with {n} rows."

## Common mistakes
- Comparing means of skewed values (use median).
- Treating a descriptive gap as proven before Stage 3.

## Code
```python
import pandas as pd


def group_comparison(df, group_col, value_cols, stats=("count", "mean", "median")):
    out = df.groupby(group_col)[list(value_cols)].agg(list(stats))
    key = next((s for s in stats if s != "count"), stats[0])
    return out.sort_values((value_cols[0], key), ascending=False)
```
