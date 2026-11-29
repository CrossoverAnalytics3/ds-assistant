---
id: cluster_profiles
title: Describe each cluster in plain words
stage: 4
category: models
use_when: After any clustering, before anyone sees the segments.
entry: cluster_profiles
inputs:
  - df: original (unscaled) features, same rows as the clustering
  - labels: cluster label per row
  - cols: numeric columns to profile, or None for all numeric
  - top_n: number of most distinctive features to list per cluster
returns: dict with sizes (count and share), means (per cluster, original units), z (cluster mean vs overall, in standard deviations), distinctive (top features per cluster)
prechecks:
  - df is unscaled so means read in business units
requires: [pandas]
source: [Trade&Ahead]
---
## Read it
Name each cluster from its `distinctive` list: "high volatility, low dividend" is a name a portfolio manager can use. A cluster under ~5% of rows may be outliers rather than a segment.

## Report as
"Cluster {c} ({share:.0%} of rows): {feature_1} is {z1:+.1f} SD vs average, {feature_2} {z2:+.1f} SD."

## Common mistakes
- Profiling on scaled data (means near 0 mean nothing to the business).

## Code
```python
import pandas as pd


def cluster_profiles(df, labels, cols=None, top_n=3):
    cols = cols or df.select_dtypes("number").columns.tolist()
    d = df[cols].copy()
    d["_cluster"] = list(labels)
    means = d.groupby("_cluster")[cols].mean()
    z = (means - df[cols].mean()) / df[cols].std(ddof=0).replace(0, 1)
    sizes = d["_cluster"].value_counts().sort_index()
    distinctive = {c: z.loc[c].abs().sort_values(ascending=False).head(top_n)
                   .index.map(lambda f: (f, round(float(z.loc[c, f]), 2))).tolist()
                   for c in z.index}
    return {"sizes": pd.DataFrame({"n": sizes, "share": sizes / sizes.sum()}),
            "means": means, "z": z, "distinctive": distinctive}
```
