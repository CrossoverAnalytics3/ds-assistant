---
id: lift_gains
title: How much better than random is targeting?
stage: 5
category: validate
use_when: The model ranks customers or cases for limited action (call the top 10%, inspect the riskiest 500).
entry: lift_gains
inputs:
  - y_true: true 0/1 labels on validation
  - y_score: model scores or probabilities
  - n_bins: number of bins (10 gives deciles)
returns: dict with table (per bin, count, positives, rate, lift, cumulative capture) and ks (Kolmogorov-Smirnov statistic)
prechecks:
  - scores come from validation data
requires: [numpy, pandas, scipy]
source: [general practice]
---
## Read it
Bin 1 is the highest-scored 10%. Lift 3.0 there means it holds 3x the positives that random picking would. Cumulative capture answers the planning question: "if we act on the top 20%, we reach {x}% of all positives."

KS is the largest gap between the score distributions of positives and negatives; credit-risk teams often report it.

## Report as
"Calling the top {pct}% of customers reaches {capture:.0%} of churners, {lift:.1f}x better than random."

## Common mistakes
- Quoting the top-decile lift when the team can only act on the top 2%.

## Code
```python
import numpy as np
import pandas as pd
from scipy import stats


def lift_gains(y_true, y_score, n_bins=10):
    d = pd.DataFrame({"y": np.asarray(y_true).astype(int), "s": np.asarray(y_score, float)})
    d = d.sort_values("s", ascending=False, kind="mergesort").reset_index(drop=True)
    d["bin"] = np.floor(np.arange(len(d)) * n_bins / len(d)).astype(int) + 1
    t = d.groupby("bin").agg(n=("y", "size"), positives=("y", "sum"), min_score=("s", "min"))
    base = d["y"].mean()
    t["rate"] = t["positives"] / t["n"]
    t["lift"] = t["rate"] / base if base > 0 else np.nan
    t["cum_capture"] = t["positives"].cumsum() / max(d["y"].sum(), 1)
    ks = stats.ks_2samp(d.loc[d.y == 1, "s"], d.loc[d.y == 0, "s"]).statistic
    return {"table": t, "ks": float(ks), "base_rate": float(base)}
```
