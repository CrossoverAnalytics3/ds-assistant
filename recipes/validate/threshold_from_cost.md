---
id: threshold_from_cost
title: Pick the threshold from business costs
stage: 5
category: validate
use_when: Yes/no prediction, and Stage 1 gave a cost for a miss and a cost for a false alarm.
entry: pick_threshold
inputs:
  - y_val: true 0/1 labels on validation
  - p_val: predicted probabilities on validation
  - cost_fn: cost of a missed positive (false negative)
  - cost_fp: cost of a false alarm (false positive)
returns: dict with best (t, cost, tp, fp, fn, tn) and curve (cost at every threshold tried)
prechecks:
  - probabilities come from validation data, never test
  - each case is a small, repeated decision, so summing costs is fair; one-off or irreversible decisions need ensemble_vs_time_average first
requires: [numpy, scikit-learn]
source: [ReneWind, INN Hotels]
---
## Read it
The lowest total cost wins. If the costs are 40:1 (a missed turbine failure vs an extra inspection), the best threshold will sit well below 0.5, and that's correct. Look at the curve too: if it's flat near the minimum, any threshold in that range is fine and the business can pick by capacity.

## Report as
"At threshold {t:.2f} we catch {tp} of {tp+fn} failures and send {fp} extra inspections, for a total cost of {cost:,.0f}."

## Common mistakes
- Picking the threshold on the test set (INN Hotels).
- Using 0.5 because it's the default.
- Using costs nobody in the business agreed to.

## Code
```python
import numpy as np
from sklearn.metrics import confusion_matrix


def pick_threshold(y_val, p_val, cost_fn, cost_fp):
    best, curve = None, []
    for t in np.linspace(0.05, 0.95, 91):
        pred = (np.asarray(p_val) >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        cost = fn * cost_fn + fp * cost_fp
        curve.append((float(t), float(cost)))
        if best is None or cost < best["cost"]:
            best = {"t": float(t), "cost": float(cost), "tp": int(tp), "fp": int(fp),
                    "fn": int(fn), "tn": int(tn)}
    return {"best": best, "curve": curve}
```
