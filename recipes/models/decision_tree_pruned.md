---
id: decision_tree_pruned
title: A decision tree, pre-pruned and post-pruned
stage: 4
category: models
use_when: Classification where the business wants readable rules ("lead time over 150 days and no special requests -> likely cancel").
entry: decision_tree_pruned
inputs:
  - X_train: encoded training features
  - y_train: training target
  - X_val: validation features
  - y_val: validation target
  - scoring: sklearn scorer name used to pick the tree (f1, recall, roc_auc)
  - class_weight: balanced for imbalanced targets, or None
  - seed: random seed
returns: dict with full (unpruned), pre (best depth/leaf grid), post (best cost-complexity alpha), table of train vs val scores, chosen, and rules (one row per sizable leaf of the chosen tree, with its conditions, size and target rate on train)
prechecks:
  - selection uses validation data; test stays closed
requires: [numpy, pandas, scikit-learn]
source: [INN Hotels]
---
## Read it
The full tree nearly always overfits (train near 1.0, val much lower). Pre-pruning limits depth and leaf size up front; post-pruning grows the full tree and trims branches that don't pay for their complexity. The chosen tree has the best validation score; ties go to the smaller tree.

`rules` lists every leaf holding at least 1% of training rows, as plain conditions with its size and target rate, sorted riskiest first. The top and bottom few are the ones to show the business. If the validation set shares groups with train (see duplicate_groups), the chosen tree will be too big; use a grouped split.

## Report as
"A {n_leaves}-leaf tree scores {val:.2f} {scoring} on validation (train {train:.2f}). Top rule: {rule}."

## Common mistakes
- Tuning on recall alone: a tree that flags everyone gets recall 1.0. Use f1, or a cost via threshold_from_cost.
- Showing the business a 300-leaf tree as "interpretable".

## Code
```python
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer
from sklearn.tree import DecisionTreeClassifier


def decision_tree_pruned(X_train, y_train, X_val, y_val, scoring="f1",
                         class_weight="balanced", seed=1):
    scorer = get_scorer(scoring)
    mk = lambda **kw: DecisionTreeClassifier(class_weight=class_weight, random_state=seed,
                                             **kw).fit(X_train, y_train)
    rows = []

    def record(kind, model, **params):
        rows.append({"kind": kind, **params, "leaves": model.get_n_leaves(),
                     "train": scorer(model, X_train, y_train),
                     "val": scorer(model, X_val, y_val), "model": model})

    full = mk()
    record("full", full)
    for d, leaf in product([2, 3, 4, 5, 6, 8, 10, None], [1, 5, 10, 25, 50]):
        record("pre", mk(max_depth=d, min_samples_leaf=leaf), max_depth=d, min_samples_leaf=leaf)
    alphas = np.unique(full.cost_complexity_pruning_path(X_train, y_train).ccp_alphas)[:-1]
    if len(alphas) > 40:
        alphas = np.unique(np.quantile(alphas, np.linspace(0, 1, 40)))
    for a in alphas:
        record("post", mk(ccp_alpha=a), ccp_alpha=float(a))
    table = pd.DataFrame(rows)
    best = lambda t: t.sort_values(["val", "leaves"], ascending=[False, True]).iloc[0]
    pre, post = best(table[table.kind == "pre"]), best(table[table.kind == "post"])
    chosen = best(pd.DataFrame([pre, post]))
    return {"full": full, "pre": pre["model"], "post": post["model"],
            "chosen": chosen["model"], "chosen_kind": chosen["kind"],
            "table": table.drop(columns="model"),
            "rules": _leaf_rules(chosen["model"], X_train, y_train)}


def _leaf_rules(model, X, y, min_share=0.01):
    t, names = model.tree_, list(X.columns)
    parent = {c: (n, "<=") for n, c in enumerate(t.children_left) if c != -1}
    parent.update({c: (n, ">") for n, c in enumerate(t.children_right) if c != -1})
    stats = pd.DataFrame({"leaf": model.apply(X), "y": np.asarray(y)}).groupby("leaf")["y"].agg(["size", "mean"])
    rows = []
    for leaf, (size, rate) in stats[stats["size"] >= min_share * len(X)].iterrows():
        conds, node = [], leaf
        while node in parent:
            n, op = parent[node]
            conds.append(f"{names[t.feature[n]]} {op} {t.threshold[n]:.2f}")
            node = n
        rows.append({"rule": " AND ".join(reversed(conds)), "rows": int(size), "target_rate": float(rate)})
    return pd.DataFrame(rows).sort_values("target_rate", ascending=False, ignore_index=True)
```
