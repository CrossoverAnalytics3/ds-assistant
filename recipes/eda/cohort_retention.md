---
id: cohort_retention
title: Do customers come back?
stage: 2
category: eda
use_when: Transaction or activity data with a customer ID and a date. Subscription, e-commerce, apps.
entry: cohort_retention
inputs:
  - df: one row per activity (order, login)
  - customer_col: customer ID column
  - date_col: activity date column
  - freq: period for cohorts (M for month, W for week)
returns: dict with counts (customers active by cohort x period number) and retention (share of cohort still active)
prechecks:
  - dates parse; one customer can appear many times
requires: [pandas]
source: [general practice]
---
## Read it
Read across a row: how a cohort decays. Read down a column: whether newer cohorts retain better at the same age. The diagonal edge is the data cutoff, not churn.

## Report as
"Of customers who started in {cohort}, {r1:.0%} were active a period later and {r3:.0%} after 3 periods."

## Common mistakes
- Comparing young cohorts' incomplete columns to old cohorts' full ones.
- Defining "active" differently from how the business does.

## Code
```python
import pandas as pd


def cohort_retention(df, customer_col, date_col, freq="M"):
    d = df[[customer_col]].copy()
    d["period"] = pd.to_datetime(df[date_col]).dt.to_period(freq)
    d["cohort"] = d.groupby(customer_col)["period"].transform("min")
    d["age"] = (d["period"] - d["cohort"]).apply(lambda x: x.n)
    counts = d.groupby(["cohort", "age"])[customer_col].nunique().unstack(fill_value=0)
    retention = counts.div(counts[0], axis=0)
    return {"counts": counts, "retention": retention}
```
