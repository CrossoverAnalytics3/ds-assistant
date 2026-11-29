---
id: value_capture
title: How much of the money at stake does the model catch?
stage: 5
category: validate
use_when: Each row carries a value (booking revenue, order size, loan amount) and the costs of errors aren't agreed yet. Translates a classifier into money without assuming costs.
entry: value_capture
inputs:
  - y_true: true 0/1 labels
  - y_pred: predicted 0/1 labels at the chosen threshold
  - value: money per row (e.g. price x nights)
returns: dict with value_at_risk (sum over actual positives), captured_share, missed_value, wrongly_flagged_share (of the value of actual negatives), flag_rate
prechecks:
  - predictions use the final threshold
requires: [numpy]
source: [INN Hotels]
---
## Read it
Recall weights every case equally; this weights them by money. If a model catches 77% of cancellations but 85% of canceled revenue, it's better at the expensive ones. `wrongly_flagged_share` is the matching risk: the share of good revenue the model would treat as at risk.

## Report as
"Of {value_at_risk:,.0f} in canceled revenue, the model flags {captured_share:.0%} in advance, while flagging {wrongly_flagged_share:.0%} of revenue from guests who show up."

## Common mistakes
- Quoting captured value without the wrongly flagged share next to it.
- Planning against the captured total when rows share a cause (rooms of one group booking). The total holds on average; a single night can miss it badly. Run clumped_outcome_simulation.

## Code
```python
import numpy as np


def value_capture(y_true, y_pred, value):
    y, p, v = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int), np.asarray(value, float)
    pos, neg = v[y == 1].sum(), v[y == 0].sum()
    return {"value_at_risk": float(pos),
            "captured_share": float(v[(y == 1) & (p == 1)].sum() / pos) if pos else float("nan"),
            "missed_value": float(v[(y == 1) & (p == 0)].sum()),
            "wrongly_flagged_share": float(v[(y == 0) & (p == 1)].sum() / neg) if neg else float("nan"),
            "flag_rate": float(p.mean())}
```
