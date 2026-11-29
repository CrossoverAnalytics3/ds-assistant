---
id: segment_performance
title: Does the model work equally well for every group?
stage: 5
category: validate
use_when: Before shipping any model that treats people or regions differently. Also the basic fairness check.
entry: segment_performance
inputs:
  - y_true: true labels (or values for regression)
  - y_pred: predicted labels (or values)
  - segments: segment label per row (region, age band, channel)
  - metric: recall, precision, f1, accuracy (classification) or mae (regression)
  - min_n: segments smaller than this are reported but not flagged
  - gap_flag: absolute gap from the overall metric that gets a segment flagged
returns: DataFrame with n, metric, gap_vs_overall, flagged per segment, plus the overall value
prechecks:
  - predictions use the final threshold
requires: [numpy, pandas, scikit-learn]
source: [general practice]
---
## Read it
A model with 80% recall overall can have 50% recall for one region. Flagged segments need a decision: more data for them, a separate threshold, or a documented limitation. For decisions about people (credit, hiring, pricing), check the rules that apply to you before choosing per-group thresholds.

## Report as
"Recall is {overall:.0%} overall but {worst:.0%} for {segment} (n={n}); we'll {action}."

A segment with no actual positives has no recall (and one with no flagged rows has no precision); those show as NaN. On INN Hotels, Complementary stays never cancel, so their recall is undefined, and an earlier version of this card wrongly reported it as 0.

## Common mistakes
- Flagging a segment of 12 rows.
- Reading recall 0 for a segment that has no positives at all.
- Checking only the overall score.

## Code
```python
import numpy as np
import pandas as pd
from sklearn import metrics as M


def segment_performance(y_true, y_pred, segments, metric="recall", min_n=30, gap_flag=0.10):
    fns = {"recall": lambda a, b: M.recall_score(a, b, zero_division=0),
           "precision": lambda a, b: M.precision_score(a, b, zero_division=0),
           "f1": lambda a, b: M.f1_score(a, b, zero_division=0),
           "accuracy": M.accuracy_score, "mae": M.mean_absolute_error}
    f = fns[metric]
    y, p, s = np.asarray(y_true), np.asarray(y_pred), np.asarray(segments)
    overall = float(f(y, p))
    rows = []
    for g in pd.unique(s):
        m = s == g
        # recall needs actual positives, precision needs predicted positives; otherwise undefined
        undefined = (metric == "recall" and y[m].sum() == 0) or (metric == "precision" and p[m].sum() == 0)
        v = float("nan") if undefined else float(f(y[m], p[m]))
        rows.append({"segment": g, "n": int(m.sum()), "positives": int(np.sum(y[m] == 1)), metric: v,
                     "gap_vs_overall": v - overall,
                     "flagged": bool(not undefined and m.sum() >= min_n and abs(v - overall) > gap_flag)})
    out = pd.DataFrame(rows).set_index("segment").sort_values(metric)
    out.attrs["overall"] = overall
    return out
```
