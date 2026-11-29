---
id: market_basket_pairs
title: Which products sell together?
stage: 4
category: models
use_when: Order lines (order ID, item) and the question is cross-sell, bundles or shelf placement.
entry: market_basket_pairs
inputs:
  - df: one row per order line
  - order_col: order ID column
  - item_col: item column
  - min_support: minimum share of orders containing the pair
  - min_lift: minimum lift to keep a rule
returns: DataFrame of rules (antecedent, consequent, support, confidence, lift) sorted by lift
prechecks:
  - items are at the level the business acts on (category, not SKU, if SKUs are sparse)
requires: [pandas, numpy]
source: [general practice]
---
## Read it
Confidence: of orders with A, the share that also have B. Lift: how much more often A and B appear together than chance; 1 is independence, 2 is twice as often. High-confidence rules into a best-seller (milk) are usually low lift and useless; sort by lift and check support so the pair is common enough to matter.

Pairs only. For 3+ item sets, use a dedicated association-rules library.

## Report as
"{support:.1%} of orders contain both {a} and {b}; buyers of {a} add {b} {lift:.1f}x more often than average."

## Common mistakes
- Ranking by confidence and recommending the most popular item to everyone.

## Code
```python
import numpy as np
import pandas as pd


def market_basket_pairs(df, order_col, item_col, min_support=0.01, min_lift=1.0):
    basket = (pd.crosstab(df[order_col], df[item_col]) > 0).astype(np.int32)
    n = len(basket)
    support = basket.mean()
    co = (basket.T @ basket) / n
    items = co.columns
    rows = []
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            s = co.loc[a, b]
            if s < min_support:
                continue
            lift = s / (support[a] * support[b])
            if lift < min_lift:
                continue
            rows.append({"antecedent": a, "consequent": b, "support": s,
                         "confidence": s / support[a], "lift": lift})
            rows.append({"antecedent": b, "consequent": a, "support": s,
                         "confidence": s / support[b], "lift": lift})
    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    return pd.DataFrame(rows, columns=cols).sort_values(["lift", "confidence"], ascending=False,
                                                        ignore_index=True)
```
