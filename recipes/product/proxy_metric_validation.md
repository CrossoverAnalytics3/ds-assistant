---
id: proxy_metric_validation
title: Does the short-term metric stand for the outcome we care about?
stage: 6
category: product
use_when: A quick metric (day-1 retention, clicks, a satisfaction score) is used in place of a slow or unmeasurable outcome (long-term retention, revenue, "users like it"), before goals or experiments are judged on it.
entry: proxy_metric_validation
inputs:
  - df: one row per user (or account), with the proxy and the later outcome
  - proxy_col: the short-term metric
  - outcome_col: the long-term outcome, numeric or 0/1
  - segment_col: a column to repeat the check within (platform, country, cohort), or None
  - n_bins: number of proxy bands for the table
returns: dict with n, spearman, p_value, table (outcome mean and count per proxy band), monotonic (outcome rises or falls steadily across bands), by_segment (correlation per segment) and sign_consistent (every segment agrees with the overall direction)
prechecks:
  - the outcome is measured after the proxy, on the same users
  - both have written definitions (Stage 6 gate)
requires: [pandas, scipy]
source: [general practice]
---
## Read it
Names like "engagement", "satisfaction" and "health" describe things nobody can measure directly. The metric on the dashboard is a stand-in, and this card asks what evidence ties it to the real outcome.

Three checks, in order of strength:
1. **Do they move together across users?** `spearman` and the band table. A proxy that doesn't even correlate with the outcome is a label and nothing more.
2. **Does that hold inside every segment?** `sign_consistent`. A link that exists only because one platform is high on both is a mix effect.
3. **When an experiment moved the proxy, did the outcome follow?** This card can't answer that. Put the proxy and the outcome side by side in `experiment_scorecard` for past tests. A user-level link is necessary and not sufficient: users who click more may differ in a hundred ways, and pushing clicks up needn't push the outcome up.

Also strip the label and reread the result. "Factor X rose 3%" gets a cooler reading than "customer happiness rose 3%", and the cooler reading is usually the accurate one.

## Report as
"Across {n:,} users, {proxy} and {outcome} have a rank correlation of {spearman:.2f}; the outcome goes from {low:.1%} in the lowest {proxy} band to {high:.1%} in the highest, and the direction holds in {every / not every} segment. Experiment evidence: {n} past tests, {agree} moved both the same way."

## Common mistakes
- Setting a goal on a proxy that was never checked against the outcome.
- Reading a user-level correlation as proof that moving the proxy moves the outcome.
- Validating once. When a team is rewarded on the proxy, the cheap ways to move it are the first to be found, and the link weakens. Recheck after every goal cycle.

## Code
```python
import pandas as pd
from scipy.stats import spearmanr


def proxy_metric_validation(df, proxy_col, outcome_col, segment_col=None, n_bins=5):
    cols = [proxy_col, outcome_col] + ([segment_col] if segment_col else [])
    d = df[cols].dropna()
    rho, pval = spearmanr(d[proxy_col], d[outcome_col])
    if d[proxy_col].nunique() <= n_bins:
        bands = d[proxy_col]
    else:
        bands = pd.qcut(d[proxy_col], n_bins, duplicates="drop")
    table = d.groupby(bands, observed=True)[outcome_col].agg(["mean", "size"])
    monotonic = bool(table["mean"].is_monotonic_increasing or table["mean"].is_monotonic_decreasing)
    by_segment, consistent = None, None
    if segment_col:
        by_segment = d.groupby(segment_col, observed=True).apply(
            lambda g: spearmanr(g[proxy_col], g[outcome_col])[0] if len(g) > 2 else float("nan"))
        valid = by_segment.dropna()
        consistent = bool(((valid > 0) == (rho > 0)).all())
    return {"n": len(d), "spearman": float(rho), "p_value": float(pval), "table": table,
            "monotonic": monotonic, "by_segment": by_segment, "sign_consistent": consistent}
```
