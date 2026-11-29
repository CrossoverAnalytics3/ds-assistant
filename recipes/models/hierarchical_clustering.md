---
id: hierarchical_clustering
title: Hierarchical clustering with cophenetic correlation
stage: 4
category: models
use_when: Segmenting a few thousand rows or fewer, when you want to see the nested structure, or as a check on K-means.
entry: hierarchical_clustering
inputs:
  - X_scaled: scaled numeric features
  - methods: linkage methods to try (ward, average, complete, single)
  - metrics: distance metrics to try (euclidean, cityblock, cosine); ward uses euclidean only
  - k: number of clusters to cut into, or None
returns: dict with table (method, metric, cophenetic), best (method, metric), linkage matrix, labels (if k given)
prechecks:
  - features scaled
  - fewer than ~10,000 rows (memory grows with n squared)
requires: [pandas, scipy]
source: [Trade&Ahead]
---
## Read it
Cophenetic correlation says how faithfully the tree keeps the original distances (closer to 1 is better). It doesn't say the clusters are useful; Ward often scores lower but gives the most even, actionable groups. Plot the dendrogram with `scipy.cluster.hierarchy.dendrogram(Z)` to pick k.

## Report as
"{method} linkage with {metric} distance preserves the structure best (cophenetic {c:.2f})."

## Common mistakes
- Picking single linkage for its high cophenetic score, then getting one giant cluster and a few singletons.

## Code
```python
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist


def hierarchical_clustering(X_scaled, methods=("ward", "average", "complete", "single"),
                            metrics=("euclidean", "cityblock", "cosine"), k=None):
    rows, links = [], {}
    for metric in metrics:
        D = pdist(X_scaled, metric=metric)
        for method in methods:
            if method == "ward" and metric != "euclidean":
                continue
            Z = linkage(X_scaled, method=method, metric=metric)
            c, _ = cophenet(Z, D)
            rows.append({"method": method, "metric": metric, "cophenetic": float(c)})
            links[(method, metric)] = Z
    table = pd.DataFrame(rows).sort_values("cophenetic", ascending=False)
    best = (table.iloc[0]["method"], table.iloc[0]["metric"])
    out = {"table": table, "best": best, "linkage": links[best], "all_linkages": links}
    if k is not None:
        out["labels"] = fcluster(links[best], k, criterion="maxclust")
    return out
```
