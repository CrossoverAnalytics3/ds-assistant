---
id: before_after_placebo
title: Is the before-and-after change bigger than an ordinary week?
stage: 8
category: product
use_when: Someone reads the effect of a launch, a site change or a policy from the periods before and after it, with no control group.
entry: before_after_placebo
inputs:
  - df: one row per period, in order
  - period_col: column that orders the periods
  - numerator_col: the metric, or the numerator of a ratio
  - denominator_col: the ratio's denominator, or None to compare plain averages
  - event_period: first period after the change
  - min_side: fewest periods allowed on either side of any split
returns: dict with change (after minus before at the event), placebo (the same change at every other split point), rank (1 = the event's change is the largest in size), share_as_large (placebo splits at least as large as the event), n_splits and verdict
prechecks:
  - the event date was fixed before looking at the series
  - no other known change (a promotion, a season start, a definition change) sits at the same split
requires: [pandas, numpy]
source: [general practice]
---
## Read it
A before-and-after always shows some change. The question is whether the split at the event stands out from splits at dates when nothing happened. The card makes the same comparison at every other allowed date and ranks the real one among them.

If a third or more of the placebo dates give a change as large, the series simply drifts that much, and the before-and-after says nothing about the event. Ranking first doesn't prove the event caused it: a trend or a season can also peak at one split. For a causal read, find a group the change didn't touch and use `diff_in_diff` or `synthetic_control`.

With few periods the ranking is coarse: 8 possible splits can't show anything rarer than 1 in 8.

## Report as
"After {event} the metric moved {change:+.2f}. Splitting the same series at any other date moves it as much {share_as_large:.0%} of the time, so {verdict}."

## Common mistakes
- Reading the effect of a change from before-and-after averages.
- Picking the split date after seeing the chart.
- Ignoring a volume change at the same date when the metric is a ratio (see `untied_numerator_check`).

## Code
```python
import numpy as np
import pandas as pd


def before_after_placebo(df, period_col, numerator_col, denominator_col, event_period, min_side=3):
    d = df.sort_values(period_col).reset_index(drop=True)
    periods = list(d[period_col])
    if event_period not in periods:
        raise ValueError("event_period is not in the data")
    k_event = periods.index(event_period)
    num = d[numerator_col].astype(float).to_numpy()
    den = d[denominator_col].astype(float).to_numpy() if denominator_col else np.ones(len(d))

    def change(k):
        return num[k:].sum() / den[k:].sum() - num[:k].sum() / den[:k].sum()

    if k_event < min_side or len(d) - k_event < min_side:
        raise ValueError(f"need at least {min_side} periods on each side of the event")
    splits = [k for k in range(min_side, len(d) - min_side + 1) if k != k_event]
    real = float(change(k_event))
    placebo = pd.Series({periods[k]: float(change(k)) for k in splits}, name="change")
    as_large = int((placebo.abs() >= abs(real)).sum())
    share = as_large / len(placebo) if len(placebo) else float("nan")
    if len(placebo) < 4:
        verdict = "too few periods to tell the event from an ordinary split"
    elif share >= 1 / 3:
        verdict = "an ordinary split moves the series as much; this isn't evidence of an effect"
    elif as_large == 0:
        verdict = "the largest change of any split; worth a controlled comparison"
    else:
        verdict = "larger than most splits, but not the largest; weak evidence"
    return {"change": real, "placebo": placebo, "rank": as_large + 1, "share_as_large": share,
            "n_splits": len(placebo) + 1, "verdict": verdict}
```
