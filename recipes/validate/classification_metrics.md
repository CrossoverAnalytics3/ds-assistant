---
id: classification_metrics
title: Confusion matrix and the metrics that come from it
stage: 5
category: validate
use_when: Any binary classifier, on validation data.
entry: classification_metrics
inputs:
  - y_true: true 0/1 labels
  - y_prob: predicted probability of class 1, or None
  - y_pred: predicted 0/1 labels, or None (then y_prob >= threshold is used)
  - threshold: cutoff applied to y_prob when y_pred is None
returns: dict with tn, fp, fn, tp, base_rate, accuracy, precision, recall, specificity, f1, roc_auc, pr_auc
prechecks:
  - inputs come from validation data during selection, and from test only in holdout_final_eval
requires: [numpy, scikit-learn]
source: [INN Hotels, EasyVisa, ReneWind]
---
## Read it
- **Recall**: of the real positives, how many we caught.
- **Precision**: of the ones we flagged, how many were real.
- **ROC AUC**: ranking quality across all thresholds. It looks good on imbalanced data even when the model is weak in the top ranks.
- **PR AUC**: ranking quality focused on the positives; compare it to `base_rate`, which is what random ranking scores.

Pick the threshold with threshold_from_cost, then report precision and recall at that threshold.

## Report as
"At this threshold we catch {recall:.0%} of {positives} and {precision:.0%} of our flags are right."

## Common mistakes
- Reporting accuracy on imbalanced data.
- Reporting ROC AUC alone when positives are under 5%.

## Code
```python
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def classification_metrics(y_true, y_prob=None, y_pred=None, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    if y_pred is None:
        if y_prob is None:
            raise ValueError("give y_prob or y_pred")
        y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else float("nan")
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    out = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
           "base_rate": float(y_true.mean()), "accuracy": div(tp + tn, len(y_true)),
           "precision": precision, "recall": recall, "specificity": div(tn, tn + fp),
           "f1": div(2 * precision * recall, precision + recall)}
    if y_prob is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    return out
```
