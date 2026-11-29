---
id: stratified_split
title: Split into train, validation and test
stage: 4
category: prep
use_when: Any supervised model on data without a time order. Run this before any fitting, imputing or scaling.
entry: stratified_split
inputs:
  - df: the cleaned table, target included
  - target: target column name
  - val_size: share for validation
  - test_size: share for test
  - stratify: True for classification (keeps class shares equal across splits)
  - seed: random seed
  - group_col: "column (or Series aligned with df) of group IDs whose rows must stay on one side, e.g. duplicate_groups' group_id; None for a plain split"
returns: dict with train, val, test DataFrames, target_shares per split, and groups_across_splits (0 when grouped)
prechecks:
  - no fitted step (imputer, scaler, encoder, resampler) has touched df yet
  - rows are independent; if one customer or group has many rows, pass group_col
requires: [pandas, scikit-learn]
source: [INN Hotels, EasyVisa, ReneWind]
---
## Read it
Train fits. Validation picks models, hyperparameters and the threshold. Test is opened once, at the end (holdout_final_eval). `target_shares` should match across splits within a point or so.

**Grouped split.** When rows belong to groups that share an outcome (rooms of one group booking, orders of one customer), pass `group_col`. All rows of a group then land in one split, sizes come out close to the requested shares (in steps of 5%), and the test score reflects new groups. On INN Hotels a random split let a tree score 0.97 F1 on rooms whose group it had seen and 0.64 on new groups.

## Report as
"Split {n_train}/{n_val}/{n_test} rows; the positive rate is {share:.1%} in every split."

## Common mistakes
- Imputing or scaling before the split.
- Tuning on test, which makes the reported score optimistic.
- Random splits when rows from one customer or group land on both sides.

## Code
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def _group_cut(df, y, groups, share, seed):
    folds = list(StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed).split(df, y, groups))
    k = max(1, int(round(share * 20)))
    out_idx = np.concatenate([f[1] for f in folds[:k]])
    keep = np.setdiff1d(np.arange(len(df)), out_idx)
    return df.iloc[keep], df.iloc[out_idx]


def stratified_split(df, target, val_size=0.2, test_size=0.2, stratify=True, seed=42, group_col=None):
    if group_col is not None:
        g = df[group_col] if isinstance(group_col, str) else pd.Series(np.asarray(group_col), index=df.index)
        rest, test = _group_cut(df, df[target], g, test_size, seed)
        train, val = _group_cut(rest, rest[target], g.loc[rest.index], val_size / (1 - test_size), seed)
        sets = [set(g.loc[p.index]) for p in (train, val, test)]
        shares = {name: part[target].value_counts(normalize=True).round(4).to_dict()
                  for name, part in [("train", train), ("val", val), ("test", test)]}
        return {"train": train, "val": val, "test": test, "target_shares": shares,
                "groups_across_splits": len((sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2]))}
    strat = df[target] if stratify else None
    rest, test = train_test_split(df, test_size=test_size, stratify=strat, random_state=seed)
    strat = rest[target] if stratify else None
    train, val = train_test_split(rest, test_size=val_size / (1 - test_size),
                                  stratify=strat, random_state=seed)
    shares = {name: part[target].value_counts(normalize=True).round(4).to_dict()
              for name, part in [("train", train), ("val", val), ("test", test)]}
    return {"train": train, "val": val, "test": test, "target_shares": shares, "groups_across_splits": None}
```
