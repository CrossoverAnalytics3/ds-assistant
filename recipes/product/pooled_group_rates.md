---
id: pooled_group_rates
title: Which group rates are real, and which are small-sample noise?
stage: 6
category: product
use_when: Comparing a rate (attach, conversion, defect rate) across many groups (countries, stores, reps) of very different sizes, before ranking them or setting group targets.
entry: pooled_group_rates
inputs:
  - df: one row per group (or per group and period; rows are summed by group)
  - group_col: the group column
  - successes_col: count of successes (units attached, conversions)
  - trials_col: count of trials (systems, sessions)
  - level: width of the interval (0.9 for 90%)
  - min_trials: groups under this many trials are flagged low sample
returns: dict with prior_strength (how many trials the overall rate counts as), overall_rate, and table (per group, trials, raw rate, pooled rate, interval low and high, low_sample, raw and pooled rank)
prechecks:
  - successes can't exceed trials (cap or drop bundles that ship with every unit)
requires: [pandas, numpy, scipy]
source: [general practice]
---
## Read it
A group with 9 trials and 3 successes shows 33%, and that says very little. Pooling pulls each group's rate toward the overall rate, by an amount that depends on its size and on how much real spread the large groups show. Big groups barely move, small groups move a lot.

Use the pooled rate for ranking and target-setting, and the interval to judge whether two groups really differ. Overlapping intervals mean the ranking between them isn't settled. Groups that move the most between the raw and pooled ranks are the ones a raw league table misleads about.

`prior_strength` is estimated from the data: large when groups are alike, small when they really differ.

## Report as
"{group} shows {raw:.1%} on {trials:,} trials; pooled, it's {pooled:.1%} (90% range {lo:.1%} to {hi:.1%}). {n_low} groups have too few trials to rank."

## Common mistakes
- Ranking groups by raw rate when sizes differ by 100 times.
- Setting a target from the best small group ("scale like the top country").
- Pooling groups that differ for a known reason (a bundle in one country); split those out first.

## Code
```python
import numpy as np
import pandas as pd
from scipy.stats import beta


def pooled_group_rates(df, group_col, successes_col, trials_col, level=0.9, min_trials=100):
    g = df.groupby(group_col)[[successes_col, trials_col]].sum()
    g = g[g[trials_col] > 0]
    s, n = g[successes_col].astype(float), g[trials_col].astype(float)
    if (s > n).any():
        raise ValueError("successes exceed trials in: " + ", ".join(map(str, g.index[s > n])))
    p = s.sum() / n.sum()
    raw = s / n
    between = np.average((raw - p) ** 2, weights=n) - np.average(p * (1 - p) / n, weights=n)
    k = p * (1 - p) / between - 1 if between > 0 else 1e9
    k = float(min(max(k, 1.0), 1e9))
    a, b = s + k * p, n - s + k * (1 - p)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    t = pd.DataFrame({"trials": n, "raw": raw, "pooled": a / (a + b),
                      "low": beta.ppf(lo, a, b), "high": beta.ppf(hi, a, b),
                      "low_sample": n < min_trials})
    t["raw_rank"] = t["raw"].rank(ascending=False, method="min").astype(int)
    t["pooled_rank"] = t["pooled"].rank(ascending=False, method="min").astype(int)
    return {"prior_strength": k, "overall_rate": float(p), "table": t.sort_values("trials", ascending=False)}
```
