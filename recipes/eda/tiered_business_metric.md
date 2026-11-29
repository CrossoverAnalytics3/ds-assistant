---
id: tiered_business_metric
title: Compute a tiered fee or commission
stage: 2
category: eda
use_when: The business question needs a derived amount with tiers (FoodHub's commission, shipping bands, discount tiers).
entry: tiered_business_metric
inputs:
  - values: Series of amounts (order cost, weight)
  - tiers: "list of (threshold, rate): a value strictly above the threshold gets that rate; the highest matching threshold wins, e.g. [(20, 0.25), (5, 0.15)]"
  - default_rate: rate when no tier matches
returns: dict with per_row (Series of charges), total, by_rate (count and total per rate)
prechecks:
  - tier rules are confirmed with the business owner, not guessed
requires: [pandas, numpy]
source: [FoodHub]
---
## Read it
Check the `by_rate` table against intuition: if 90% of revenue sits in one tier, the tier boundaries matter more than anything else in the analysis.

## Report as
"At these tiers, the company earns {total:,.2f} in total; {top_tier_share:.0%} comes from the top tier."

## Common mistakes
- Using >= where the business rule says >, which shifts every boundary order.
- Applying the rate to the whole basket when the rule is marginal (like tax brackets). This recipe is not marginal; write a different one if yours is.

## Code
```python
import numpy as np
import pandas as pd


def tiered_business_metric(values, tiers, default_rate=0.0):
    values = pd.Series(values, dtype=float)
    rate = pd.Series(default_rate, index=values.index, dtype=float)
    for threshold, r in sorted(tiers, key=lambda t: t[0]):
        rate = rate.mask(values > threshold, r)
    charge = values * rate
    by_rate = charge.groupby(rate).agg(["count", "sum"])
    return {"per_row": charge, "total": float(charge.sum()), "by_rate": by_rate}
```
