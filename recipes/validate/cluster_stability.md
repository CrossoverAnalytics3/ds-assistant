---
id: cluster_stability
title: Would the segments survive new data?
stage: 5
category: validate
use_when: After K-means, before segments go into a CRM or a strategy deck.
entry: cluster_stability
inputs:
  - X_scaled: scaled features used for clustering
  - k: number of clusters
  - n_boot: bootstrap resamples
  - min_share: smallest acceptable cluster share
  - seed: random seed
returns: dict with ari_mean, ari_min (agreement of bootstrap refits with the reference), sizes, small_clusters, stable
prechecks:
  - same features and scaling as the clustering itself
requires: [numpy, pandas, scikit-learn]
source: [Trade&Ahead]
---
## Read it
Each resample refits K-means and labels all rows; the adjusted Rand index compares that to the reference labels (1 is identical, 0 is chance). Mean ARI above about 0.8 suggests stable segments; below about 0.6 the segments depend on which rows you happened to have (rough guides). Tiny clusters often won't reappear.

## Report as
"Segments reappear consistently on resampled data (ARI {ari_mean:.2f}); the smallest holds {min_share_seen:.0%} of rows."

## Common mistakes
- Shipping segments nobody checked for stability, then re-clustering next quarter and finding different ones.

## Code
```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


def cluster_stability(X_scaled, k, n_boot=20, min_share=0.05, seed=1):
    X = np.asarray(X_scaled, float)
    ref = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(len(X), len(X), replace=True)
        m = KMeans(n_clusters=k, n_init=10, random_state=seed + b + 1).fit(X[idx])
        aris.append(adjusted_rand_score(ref.labels_, m.predict(X)))
    shares = pd.Series(ref.labels_).value_counts(normalize=True).sort_index()
    small = shares[shares < min_share].index.tolist()
    return {"ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris)),
            "sizes": shares, "min_share_seen": float(shares.min()), "small_clusters": small,
            "stable": bool(np.mean(aris) >= 0.8 and not small)}
```
