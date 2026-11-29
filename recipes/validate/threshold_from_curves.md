---
id: threshold_from_curves
title: Pick a threshold when nobody has given you costs
stage: 5
category: validate
use_when: Yes/no model and the business hasn't put a price on misses and false alarms (yet). If it has, use threshold_from_cost.
entry: threshold_from_curves
inputs:
  - y_true: true 0/1 labels on training or validation data
  - y_prob: predicted probabilities on the same rows
returns: dict with youden (threshold maximizing recall minus false positive rate), best_f1, precision_equals_recall; each with t, precision, recall, f1
prechecks:
  - never test data
requires: [numpy, scikit-learn]
source: [INN Hotels]
---
## Read it
Three standard choices:
- **Youden (ROC):** the point furthest above the ROC diagonal. Treats both errors as equally bad per actual case.
- **Best F1:** balances precision and recall.
- **Precision = recall:** the course-style crossover point.

They usually land close together (INN Hotels: 0.31 and 0.33 from a 0.5 default, raising recall from 67% to 80%). Present the trade to the business in their units, then ask for costs so threshold_from_cost can replace this.

## Report as
"At threshold {t:.2f} we catch {recall:.0%} of {positives} and {precision:.0%} of our flags are right; at the default 0.5 we'd catch {recall_default:.0%}."

## Common mistakes
- Choosing on the test set.
- Reporting the best-F1 threshold as "optimal" when the costs of the two errors are very different.

## Code
```python
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def threshold_from_curves(y_true, y_prob):
    y, p = np.asarray(y_true).astype(int), np.asarray(y_prob, float)
    fpr, tpr, roc_t = roc_curve(y, p)
    j = int(np.argmax(tpr[1:] - fpr[1:])) + 1  # index 0 is the "flag nobody" point
    prec, rec, pr_t = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)

    def at(t):
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        precision = tp / max(pred.sum(), 1)
        recall = tp / max((y == 1).sum(), 1)
        return {"t": float(t), "precision": float(precision), "recall": float(recall),
                "f1": float(2 * precision * recall / (precision + recall)) if tp else 0.0}

    return {"youden": at(roc_t[j]), "best_f1": at(pr_t[int(np.argmax(f1))]),
            "precision_equals_recall": at(pr_t[int(np.argmin(np.abs(prec - rec)))])}
```
