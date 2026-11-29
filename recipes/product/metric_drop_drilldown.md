---
id: metric_drop_drilldown
title: Which segments explain the change?
stage: 9
category: product
use_when: An additive metric (revenue, active users, orders) changed between two periods and you need to know where.
entry: metric_drop_drilldown
inputs:
  - df: rows with a period label, the metric and the dimensions
  - period_col: period column
  - base: label of the earlier period
  - current: label of the later period
  - metric_col: additive metric column
  - dimensions: list of columns to drill into (country, platform, channel)
  - top_n: rows to keep per dimension
returns: dict with total_change, and per dimension a table of base, current, change and share_of_change, sorted by contribution
prechecks:
  - the metric adds up across rows (counts and sums, not rates; for rates use mix_rate_decomposition)
requires: [pandas]
source: [general practice]
---
## Read it
Each segment's share of the total change says where the movement happened. A dimension where one value carries most of the change (one country, one app version) points to a specific cause; a change spread evenly across every value points to something global (seasonality, a pricing change, a tracking change).

Shares can exceed 100% when other segments moved the other way.

## Report as
"Revenue fell {total:,.0f}; {segment} accounts for {share:.0%} of the drop, and no other {dimension} explains more than {next_share:.0%}."

## Common mistakes
- Drilling into rates with this recipe (mix shifts mislead; use mix_rate_decomposition).
- Stopping at the first dimension that looks interesting.

## Code
```python
import pandas as pd


def metric_drop_drilldown(df, period_col, base, current, metric_col, dimensions, top_n=5):
    d = df[df[period_col].isin([base, current])]
    totals = d.groupby(period_col)[metric_col].sum()
    total_change = float(totals.get(current, 0) - totals.get(base, 0))
    out = {"total_change": total_change}
    for dim in dimensions:
        t = d.pivot_table(index=dim, columns=period_col, values=metric_col, aggfunc="sum", fill_value=0)
        t = t.reindex(columns=[base, current], fill_value=0)
        t.columns = ["base", "current"]
        t["change"] = t["current"] - t["base"]
        t["share_of_change"] = t["change"] / total_change if total_change else float("nan")
        out[dim] = t.reindex(t["change"].abs().sort_values(ascending=False).index).head(top_n)
    return out
```
