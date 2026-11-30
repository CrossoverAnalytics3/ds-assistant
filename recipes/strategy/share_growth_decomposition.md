---
id: share_growth_decomposition
title: Did we grow, or did the market?
stage: 14
category: strategy
use_when: Explaining a change in revenue or units for a product, region or segment when the size of its market is known for both periods.
entry: share_growth_decomposition
inputs:
  - own_start: our sales in the first period
  - own_end: our sales in the second period
  - market_start: total market in the first period, same unit
  - market_end: total market in the second period
returns: dict with share_start, share_end, share_change (in points), market_growth, own_growth, market_effect (change we'd have had at constant share), share_effect (change from gaining or losing share), and each as a share of the total change
prechecks:
  - our sales and the market use the same definition (units or revenue, same segment, same geography, same calendar)
requires: [none]
source: [general practice]
---
## Read it
Our change in sales = the market's change at our old share + our share change applied to the new market.

"We grew 6%" is good news in a flat market and a share loss in a market that grew 15%. The split tells you which conversation to have: a market effect is about where to play, a share effect is about how well you're playing there.

Run it per segment before trusting the total. A company can lose share in every segment and still hold share overall if its strong segments grew fastest, which is `mix_rate_decomposition`'s territory.

## Report as
"Sales went from {own_start:,.0f} to {own_end:,.0f} ({own_growth:+.1%}). The market grew {market_growth:+.1%}; holding share would have added {market_effect:+,.0f}. Share moved from {share_start:.1%} to {share_end:.1%}, worth {share_effect:+,.0f}."

## Common mistakes
- Celebrating growth that trails the market.
- A market figure with a different scope from ours (it includes a category we don't sell, or a channel our sales exclude).
- Reading share lost as a competitor's win when the segment definition changed between periods.

## Code
```python
def share_growth_decomposition(own_start, own_end, market_start, market_end):
    if min(market_start, market_end) <= 0:
        raise ValueError("market sizes must be positive")
    share_start, share_end = own_start / market_start, own_end / market_end
    market_effect = share_start * (market_end - market_start)
    share_effect = (share_end - share_start) * market_end
    total = own_end - own_start
    return {"share_start": share_start, "share_end": share_end, "share_change": share_end - share_start,
            "market_growth": market_end / market_start - 1,
            "own_growth": own_end / own_start - 1 if own_start else float("nan"),
            "market_effect": market_effect, "share_effect": share_effect, "total_change": total,
            "market_effect_share": market_effect / total if total else float("nan"),
            "share_effect_share": share_effect / total if total else float("nan")}
```
