---
id: kmeans_clustering
title: K-means with elbow and silhouette
stage: 4
category: models
use_when: Segmenting customers, stocks or stores into groups with no label to predict.
entry: kmeans_clustering
inputs:
  - X_scaled: scaled numeric features (StandardScaler), no IDs
  - k_range: list of k values to try
  - seed: random seed
returns: dict with table (k, inertia, silhouette), best_k (by silhouette), elbow_k, model and labels for best_k
prechecks:
  - features are scaled (otherwise the biggest-unit column decides the clusters)
  - outliers handled (K-means chases them)
requires: [numpy, pandas, scikit-learn]
source: [Trade&Ahead]
---
## Read it
Silhouette runs from -1 to 1; above about 0.5 is clear structure, 0.25 to 0.5 is weak but usable, below 0.25 is mostly noise (rough guides). The elbow is where adding clusters stops buying much. When they disagree, pick the k the business can act on, then check it with cluster_profiles and cluster_stability.

## Report as
"{best_k} segments give the cleanest split (silhouette {silhouette:.2f})."

## Common mistakes
- Clustering unscaled data.
- Choosing k by silhouette alone when the segments can't be told apart in plain words.

## Code
```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def kmeans_clustering(X_scaled, k_range=range(2, 11), seed=1):
    rows, models = [], {}
    n = len(X_scaled)
    for k in k_range:
        m = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_scaled)
        sil = silhouette_score(X_scaled, m.labels_, sample_size=min(n, 5000), random_state=seed)
        rows.append({"k": k, "inertia": m.inertia_, "silhouette": sil})
        models[k] = m
    table = pd.DataFrame(rows).set_index("k")
    best_k = int(table["silhouette"].idxmax())
    inertia = table["inertia"].to_numpy()
    elbow_k = int(table.index[1 + int(np.argmax(np.diff(inertia, 2)))]) if len(inertia) >= 3 else best_k
    return {"table": table, "best_k": best_k, "elbow_k": elbow_k,
            "model": models[best_k], "labels": models[best_k].labels_}
```
