---
id: price_volume_mix
title: Was the revenue change price, volume or mix?
stage: 14
category: strategy
use_when: Revenue moved between two periods and you have units and price per product (or per segment, region or channel) for both.
entry: price_volume_mix
inputs:
  - start: first-period rows, one per product
  - end: second-period rows, one per product
  - product_col: column that identifies the product in both tables
  - quantity_col: units sold
  - price_col: average selling price per unit
returns: dict with revenue_start, revenue_end, volume_effect, mix_effect, price_effect (they sum to the revenue change), and by_product (each product's mix and price contribution)
prechecks:
  - one row per product per period, same product definitions in both
  - price is revenue divided by units for the period, after discounts
requires: [pandas]
source: [general practice]
---
## Read it
Three effects that add up exactly to the revenue change:
- **Volume:** more or fewer units in total, at the old average price.
- **Mix:** the same number of units, shifted toward dearer or cheaper products.
- **Price:** each product's own price change, on the units sold now.

They call for different responses. A volume drop is a demand or share question. A negative mix effect means customers are trading down. A price effect is the result of your own pricing and discounting.

Average selling price can rise while every product's price falls, when sales shift to the expensive lines. That's the mix effect, and it's why "ASP is up" needs this split before anyone calls it pricing power.

A product sold in only one period has no price to compare, so its whole effect lands in mix.

## Report as
"Revenue moved {change:+,.0f}: volume {volume_effect:+,.0f}, mix {mix_effect:+,.0f}, price {price_effect:+,.0f}. The largest mix shift was toward {product}."

## Common mistakes
- Reading a higher average price as a price increase.
- List prices in place of realized prices.
- Splitting at too coarse a level. Mix inside a product family shows up as "price" at family level.

## Code
```python
import pandas as pd


def price_volume_mix(start, end, product_col, quantity_col, price_col):
    a = start.set_index(product_col)[[quantity_col, price_col]].rename(columns={quantity_col: "q0", price_col: "p0"})
    b = end.set_index(product_col)[[quantity_col, price_col]].rename(columns={quantity_col: "q1", price_col: "p1"})
    if a.index.has_duplicates or b.index.has_duplicates:
        raise ValueError("one row per product per period")
    d = a.join(b, how="outer")
    d[["q0", "q1"]] = d[["q0", "q1"]].fillna(0.0)
    d["p0"] = d["p0"].fillna(d["p1"])  # new product: no earlier price, so no price effect
    d["p1"] = d["p1"].fillna(d["p0"])  # dropped product: same
    r0, r1 = float((d["q0"] * d["p0"]).sum()), float((d["q1"] * d["p1"]).sum())
    q0, q1 = d["q0"].sum(), d["q1"].sum()
    avg_p0 = r0 / q0
    d["mix"] = (d["q1"] - q1 * d["q0"] / q0) * (d["p0"] - avg_p0)
    d["price"] = (d["p1"] - d["p0"]) * d["q1"]
    return {"revenue_start": r0, "revenue_end": r1,
            "volume_effect": float((q1 - q0) * avg_p0), "mix_effect": float(d["mix"].sum()),
            "price_effect": float(d["price"].sum()),
            "by_product": d[["mix", "price"]].sort_values("mix")}
```
