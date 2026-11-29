---
id: new_vs_returning
title: How many customers are really new?
stage: 6
category: product
use_when: Reporting new vs returning customers or users, especially when comparing periods with different amounts of history behind them.
entry: new_vs_returning
inputs:
  - df: activity rows (orders, sessions)
  - customer_col: customer ID column
  - time_col: timestamp column
  - value_col: value to total per group (revenue), or None to count only
  - start: first day of the period
  - end: last day of the period (inclusive)
  - lookback_days: a customer is "new" if not seen in this many days before the period
returns: dict with table (customers and value for new vs returning), and history_ok (False when the log doesn't reach back the full lookback, so "new" is overstated)
prechecks:
  - use the same lookback for every period you compare
requires: [pandas]
source: [Online Retail II product case]
---
## Read it
"New" only means "not seen in the window you can see". If one period has 4 months of history behind it and another has 16, the first one counts far more customers as new, because some of them last bought before the log began. A fixed lookback makes periods comparable, and `history_ok` says whether the log is long enough for it.

On Online Retail II, counting "never seen before" made new-customer revenue look like it fell from 123k to 40k between April 2010 and April 2011. With the same 4-month lookback in both years it went from 123k to 120k: the collapse was an artifact.

## Report as
"{new:,} customers in {period} hadn't ordered in the previous {lookback} days ({value_share:.0%} of revenue)."

## Common mistakes
- Comparing "first ever seen" counts across periods with different history.
- Calling every customer in the first months of a log "new".

## Code
```python
import pandas as pd


def new_vs_returning(df, customer_col, time_col, value_col, start, end, lookback_days=120):
    t = pd.to_datetime(df[time_col])
    start, end = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    window_start = start - pd.Timedelta(days=lookback_days)
    seen = set(df.loc[(t >= window_start) & (t < start), customer_col])
    period = df[(t >= start) & (t < end)]
    is_new = ~period[customer_col].isin(seen)
    rows = {}
    for label, part in (("new", period[is_new]), ("returning", period[~is_new])):
        rows[label] = {"customers": part[customer_col].nunique()}
        if value_col is not None:
            rows[label]["value"] = float(part[value_col].sum())
    table = pd.DataFrame(rows).T
    return {"table": table, "history_ok": bool(t.min() <= window_start)}
```
