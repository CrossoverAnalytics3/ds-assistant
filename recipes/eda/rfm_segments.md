---
id: rfm_segments
title: Who are the best and the slipping customers?
stage: 2
category: eda
use_when: Transaction data with customer, date and amount. A fast rules-based segmentation before clustering.
entry: rfm_segments
inputs:
  - df: one row per transaction
  - customer_col: customer ID column
  - date_col: transaction date column
  - amount_col: transaction amount column
  - as_of: reference date (defaults to the day after the last transaction)
  - q: number of score bins (5 is usual)
returns: DataFrame, one row per customer, with recency_days, frequency, monetary, R, F, M scores and an RFM code
prechecks:
  - returns and refunds handled (negative amounts) before scoring
requires: [pandas]
source: [general practice]
---
## Read it
High scores are good on all three (R is flipped so recent buyers score high). "555" is your best group; high F and M with low R is the slipping-loyal group worth a win-back offer.

## Report as
"{n_top} customers ({share_top:.0%}) score 5 on all three and bring {rev_share:.0%} of revenue."

## Common mistakes
- Scoring with refunds left in.
- Using an as_of date in the future, which makes everyone look lapsed.

## Code
```python
import pandas as pd


def rfm_segments(df, customer_col, date_col, amount_col, as_of=None, q=5):
    d = df[[customer_col, amount_col]].copy()
    d["date"] = pd.to_datetime(df[date_col])
    as_of = pd.Timestamp(as_of) if as_of is not None else d["date"].max() + pd.Timedelta(days=1)
    g = d.groupby(customer_col).agg(
        last=("date", "max"), frequency=("date", "count"), monetary=(amount_col, "sum"))
    g["recency_days"] = (as_of - g["last"]).dt.days
    rank = lambda s: pd.qcut(s.rank(method="first"), q, labels=range(1, q + 1)).astype(int)
    g["R"] = q + 1 - rank(g["recency_days"])
    g["F"] = rank(g["frequency"])
    g["M"] = rank(g["monetary"])
    g["RFM"] = g["R"].astype(str) + g["F"].astype(str) + g["M"].astype(str)
    return g.drop(columns="last")
```
