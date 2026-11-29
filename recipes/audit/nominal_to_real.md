---
id: nominal_to_real
title: Is the money figure adjusted for prices?
stage: 10
category: audit
use_when: A revenue, cost, salary or spend figure is compared across years or across places with different price levels.
entry: nominal_to_real
inputs:
  - values: the money series, indexed by period (or by place)
  - price_index: a price index on the same index (CPI by year, or a price level by place)
  - base: the period or place whose prices everything is restated in; None uses the last one
returns: dict with real (the restated series), nominal_change, real_change and price_change (first to last entry, as fractions)
prechecks:
  - the price index covers every period in the series and matches what the money buys (consumer prices for wages, a sector index for input costs)
requires: [pandas]
source: [general practice]
---
## Read it
A figure in raw currency is "nominal". Restated in one period's prices it's "real". Revenue up 12% over three years with prices up 15% is a business that shrank.

The same logic applies across places: a salary in one city against another means little until both are in the same price level. And it applies to any metric with a drifting unit, such as revenue per order when the product mix shifted to pricier items (use `mix_rate_decomposition` for that one).

When someone compares money across time or place without saying which kind it is, assume nominal and ask.

## Report as
"{metric} rose {nominal_change:+.1%} in raw terms from {first} to {last}. Prices rose {price_change:+.1%} over the same span, so the real change is {real_change:+.1%}."

## Common mistakes
- Celebrating nominal growth that's below inflation.
- Deflating with an index that doesn't match the spend (consumer prices for cloud costs).
- Mixing nominal and real figures in one chart.

## Code
```python
import pandas as pd


def nominal_to_real(values, price_index, base=None):
    s = pd.Series(values, dtype=float)
    idx = pd.Series(price_index, dtype=float).reindex(s.index)
    if idx.isna().any():
        raise ValueError(f"price_index is missing for: {list(idx[idx.isna()].index)}")
    base_level = idx.iloc[-1] if base is None else idx.loc[base]
    real = s * base_level / idx
    return {"real": real,
            "nominal_change": float(s.iloc[-1] / s.iloc[0] - 1),
            "real_change": float(real.iloc[-1] / real.iloc[0] - 1),
            "price_change": float(idx.iloc[-1] / idx.iloc[0] - 1)}
```
