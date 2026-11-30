---
id: business_case_range
title: What is the investment worth, and how often does it lose money?
stage: 14
category: strategy
use_when: Judging an investment with an upfront cost and uncertain yearly returns, for a decision memo.
entry: business_case_range
inputs:
  - investment: upfront cost, as a positive number
  - cash_flows: list with one (low, likely, high) net cash flow per year
  - discount_rate: yearly rate used to bring future cash to today's value
  - shared_luck: how much the years move together, from 0 (each year independent) to 1 (a bad year 1 means a bad year 5)
  - n_sims: simulated futures
  - seed: random seed
returns: dict with npv_p10, npv_p50, npv_p90, npv_likely (every year at its likely value), prob_loss, payback_year_p50 (median year the cumulative cash turns positive, None if it usually doesn't) and prob_no_payback
prechecks:
  - cash flows are incremental (what happens with the investment minus what happens without it)
  - the three values per year come from the people who'd deliver them, with the reasoning written down
requires: [numpy, scipy]
source: [general practice]
---
## Read it
`npv_likely` is the number most business cases show. `prob_loss` and `npv_p10` are the ones the decision should rest on when the investment is large or hard to undo (Stage 13, question 1).

`shared_luck` matters more than any single input. Years of one initiative share their causes: if adoption is slow in year 1, it's slow in year 3. Treating years as independent lets good and bad years cancel, which narrows the range and hides the bad path. Start at 0.7 or higher unless you can say why the years would be unrelated, and show the result at 0 and 1 so the room sees how much rests on it.

Discounting uses end-of-year cash flows.

## Report as
"On likely values the case is worth {npv_likely:,.0f}. Across the range it runs from {npv_p10:,.0f} to {npv_p90:,.0f}, and it loses money in {prob_loss:.0%} of futures. Payback comes in year {payback_year_p50}."

## Common mistakes
- One scenario, labeled "base", with no range.
- Low, likely and high cases where "low" is 5% under likely.
- Independent years. It's the same error as treating rooms of one group booking as separate decisions.
- Counting revenue the business would have had anyway.

## Code
```python
import numpy as np
from scipy.stats import norm, triang


def business_case_range(investment, cash_flows, discount_rate=0.10, shared_luck=0.7, n_sims=20000, seed=0):
    if not 0 <= shared_luck <= 1:
        raise ValueError("shared_luck must be between 0 and 1")
    rng = np.random.default_rng(seed)
    years = len(cash_flows)
    common = rng.standard_normal((n_sims, 1))
    own = rng.standard_normal((n_sims, years))
    u = norm.cdf(np.sqrt(shared_luck) * common + np.sqrt(1 - shared_luck) * own)
    flows = np.empty((n_sims, years))
    for t, (low, likely, high) in enumerate(cash_flows):
        if not low <= likely <= high:
            raise ValueError(f"year {t + 1}: need low <= likely <= high")
        if low == high:
            flows[:, t] = likely
        else:
            flows[:, t] = triang.ppf(u[:, t], (likely - low) / (high - low), loc=low, scale=high - low)
    disc = (1 + discount_rate) ** -np.arange(1, years + 1)
    npv = flows @ disc - investment
    cum = np.cumsum(flows, axis=1) - investment
    paid = cum >= 0
    payback = np.where(paid.any(axis=1), paid.argmax(axis=1) + 1, np.nan)
    no_payback = float(np.isnan(payback).mean())
    return {"npv_p10": float(np.quantile(npv, 0.1)), "npv_p50": float(np.quantile(npv, 0.5)),
            "npv_p90": float(np.quantile(npv, 0.9)),
            "npv_likely": float(np.array([c[1] for c in cash_flows]) @ disc - investment),
            "prob_loss": float((npv < 0).mean()),
            "payback_year_p50": int(np.nanmedian(payback)) if no_payback < 0.5 else None,
            "prob_no_payback": no_payback}
```
