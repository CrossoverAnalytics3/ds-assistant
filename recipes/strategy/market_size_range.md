---
id: market_size_range
title: How big is the opportunity, as a range?
stage: 14
category: strategy
use_when: Sizing a market, a segment or an initiative from a chain of estimates (buyers x share reachable x purchases x price), where each estimate is uncertain.
entry: market_size_range
inputs:
  - drivers: dict of driver name to (low, likely, high); the size is the product of all drivers
  - top_down: an independent estimate of the same quantity (an analyst figure, a share of a known total), or None
  - n_sims: simulated draws
  - seed: random seed
returns: dict with p10, p50, p90, mean, likely_product (all drivers at their likely values), driver_share_of_spread (which driver the range depends on most) and, when top_down is given, top_down_percentile and agrees (True when it falls inside the p10 to p90 range)
prechecks:
  - every driver has a source or a named owner for its three values
  - low and high are values you'd be surprised to see beaten, about 1 chance in 10 each side
requires: [numpy]
source: [general practice]
---
## Read it
A single number hides how much is guesswork. Three values per driver, multiplied through, give a range that says how sure you can be.

Two things to read before the total:
- **`driver_share_of_spread`** names the driver that makes the range wide. That's where an hour of research buys the most. Tightening a driver that's already narrow changes nothing.
- **`agrees`** compares the build-up with an estimate reached another way. Two routes that land close deserve more trust than either alone. Two routes that disagree mean one of them counts something the other doesn't, and finding out which is the work.

`p50` usually sits above `likely_product` when the highs stretch further than the lows. Report the range, and say which one the plan is built on.

## Report as
"The opportunity is {p50:,.0f} (range {p10:,.0f} to {p90:,.0f}). Most of the uncertainty comes from {top_driver}. A top-down estimate of {top_down:,.0f} falls {inside / outside} that range."

## Common mistakes
- Multiplying likely values and presenting the product as the answer.
- Ranges that are too narrow. First-instinct ranges miss the truth far more often than people expect, so widen yours and check past estimates against what happened.
- Building the top-down check from the same sources as the build-up. Then it isn't a second route.

## Code
```python
import numpy as np


def market_size_range(drivers, top_down=None, n_sims=20000, seed=0):
    rng = np.random.default_rng(seed)
    draws, logs = np.ones(n_sims), {}
    for name, (low, likely, high) in drivers.items():
        if not low <= likely <= high or low <= 0:
            raise ValueError(f"{name}: need 0 < low <= likely <= high")
        x = np.full(n_sims, float(likely)) if low == high else rng.triangular(low, likely, high, n_sims)
        draws *= x
        logs[name] = 0.0 if low == high else float(np.log(x).var())
    total_var = sum(logs.values())
    out = {"p10": float(np.quantile(draws, 0.1)), "p50": float(np.quantile(draws, 0.5)),
           "p90": float(np.quantile(draws, 0.9)), "mean": float(draws.mean()),
           "likely_product": float(np.prod([v[1] for v in drivers.values()])),
           "driver_share_of_spread": {k: float(v / total_var) if total_var else 0.0 for k, v in logs.items()}}
    if top_down is not None:
        out["top_down_percentile"] = float((draws < top_down).mean())
        out["agrees"] = bool(out["p10"] <= top_down <= out["p90"])
    return out
```
