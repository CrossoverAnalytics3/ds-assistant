---
id: cluster_randomized_readout
title: Read out a test randomized by group (cities, schools, friend clusters)
stage: 7
category: product
use_when: Users affect each other (marketplaces, social features, messaging), so whole clusters were randomized, or a test was randomized by region.
entry: cluster_randomized_readout
inputs:
  - df: one row per user
  - cluster_col: cluster (randomization unit) column
  - group_col: arm column
  - metric_col: metric column
  - control: control arm label
  - treatment: treatment arm label
returns: dict with diff, ci_low, ci_high, p_value, se_cluster, se_naive, icc, design_effect, n_clusters
prechecks:
  - assignment was by cluster; users in a cluster all share one arm
  - at least about 20 to 30 clusters per arm (cluster-robust errors are unreliable with fewer)
requires: [numpy, pandas, statsmodels]
source: [general practice]
---
## Read it
Users in the same cluster resemble each other (ICC above 0), so 10,000 users in 40 clusters carry far less information than 10,000 independent users. The design effect, 1 + (average cluster size - 1) x ICC, says how much the variance is inflated. `se_cluster` accounts for it; `se_naive` doesn't, and a result that's significant only with the naive error is not significant.

## Report as
"Analyzed at the cluster level (ICC {icc:.2f}, design effect {deff:.1f}), the effect is {diff:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}); a user-level analysis would have overstated the precision {ratio:.1f}x."

## Common mistakes
- Randomizing by city and analyzing by user.
- Running a cluster test with 6 clusters and trusting the p-value.

## Code
```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def cluster_randomized_readout(df, cluster_col, group_col, metric_col, control, treatment):
    d = df[df[group_col].isin([control, treatment])].copy()
    d["_t"] = (d[group_col] == treatment).astype(float)
    d["_y"] = d[metric_col].astype(float)
    d["_c"] = pd.factorize(d[cluster_col])[0]
    naive = smf.ols("_y ~ _t", data=d).fit()
    robust = smf.ols("_y ~ _t", data=d).fit(cov_type="cluster", cov_kwds={"groups": d["_c"]})
    # one-way ANOVA estimate of the intraclass correlation
    sizes = d.groupby("_c").size()
    k, n = len(sizes), len(d)
    grand = d["_y"].mean()
    cm = d.groupby("_c")["_y"].mean()
    msb = (sizes * (cm - grand) ** 2).sum() / (k - 1)
    msw = ((d["_y"] - d["_c"].map(cm)) ** 2).sum() / (n - k)
    m0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    icc = max(0.0, (msb - msw) / (msb + (m0 - 1) * msw))
    lo, hi = robust.conf_int().loc["_t"]
    return {"diff": float(robust.params["_t"]), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(robust.pvalues["_t"]), "se_cluster": float(robust.bse["_t"]),
            "se_naive": float(naive.bse["_t"]), "icc": float(icc),
            "design_effect": float(1 + (sizes.mean() - 1) * icc), "n_clusters": int(k)}
```
