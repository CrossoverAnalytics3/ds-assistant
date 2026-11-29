---
id: duplicate_groups
title: Are identical rows really one event?
stage: 2
category: eda
use_when: missing_and_duplicates found many rows identical once the ID is ignored. Typical causes are group bookings, multi-item orders and batch imports.
entry: duplicate_groups
inputs:
  - df: the table
  - target: target column name
  - id_col: ID column to ignore, or None
  - agreement_flag: outcome agreement above which groups count as one event
returns: dict with group_id (Series to pass to stratified_split as group_col), share_rows_in_groups, n_groups, outcome_agreement, target_rate_grouped, target_rate_single, split_by_group
prechecks:
  - target has no missing values
requires: [pandas]
source: [INN Hotels]
---
## Read it
If most groups share one outcome, the rows are one decision made once (a tour operator canceling 8 rooms together). A random split then puts rooms of one group on both sides, and the model gets credit for remembering the group. `split_by_group` is True when that risk is real; pass `group_id` to stratified_split and to the cross-validation recipes.

On INN Hotels: 37.4% of rows sat in groups, 95.8% of groups shared one outcome, and a random split overstated an unpruned tree's F1 (0.78) against unseen groups (0.64).

## Report as
"{share:.0%} of rows belong to groups of identical bookings, and {agreement:.0%} of groups share one outcome. We split by group so the test score reflects new groups."

## Common mistakes
- Deleting the copies (they're real bookings; the revenue counts are wrong without them).
- Keeping a random split and reporting a score inflated by memorized groups.

## Code
```python
import pandas as pd


def duplicate_groups(df, target, id_col=None, agreement_flag=0.9):
    feats = df.drop(columns=[c for c in (target, id_col) if c is not None])
    gid = feats.groupby(list(feats.columns), sort=False, dropna=False).ngroup()
    counts = gid.value_counts()
    multi = gid.map(counts) > 1
    per_group = df[target].groupby(gid).nunique()
    agreement = float(per_group[counts[counts > 1].index].eq(1).mean()) if multi.any() else float("nan")
    share = float(multi.mean())
    return {
        "group_id": gid.rename("group_id"),
        "share_rows_in_groups": share,
        "n_groups": int((counts > 1).sum()),
        "outcome_agreement": agreement,
        "target_rate_grouped": float(df.loc[multi, target].mean()) if multi.any() else float("nan"),
        "target_rate_single": float(df.loc[~multi, target].mean()),
        "split_by_group": bool(share > 0.05 and agreement > agreement_flag),
    }
```
