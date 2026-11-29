---
id: survival_curves
title: How long until churn (or failure)?
stage: 4
category: models
use_when: Time-to-event data where some units haven't had the event yet (active customers, running machines).
entry: survival_curves
inputs:
  - durations: time each unit was observed (days, months)
  - events: 1 if the event happened, 0 if still active (censored)
  - groups: group label per unit to compare (plan, channel), or None
  - at_times: list of times to report survival at, e.g. [30, 90, 365]
returns: dict with per-group curve (time, survival), median time, survival at_times, and log-rank p-value if groups given
prechecks:
  - censored units are kept, not dropped
requires: [numpy, pandas, statsmodels]
source: [general practice]
---
## Read it
Kaplan-Meier curves use the still-active customers correctly: they count as "survived so far". Dropping them, or averaging tenure of churned customers only, makes churn look faster than it is. The log-rank test asks whether curves differ anywhere along the way.

A median of NaN means fewer than half have had the event yet.

## Report as
"{survival_90:.0%} of {group} customers are still active at 90 days vs {other:.0%} for {other_group} (log-rank p={p:.3f})."

## Common mistakes
- Dropping active customers from a churn analysis.
- Treating "churned" as a plain yes/no target when the observation windows differ.

## Code
```python
import numpy as np
import pandas as pd
from statsmodels.duration.survfunc import SurvfuncRight, survdiff


def survival_curves(durations, events, groups=None, at_times=(30, 90, 365)):
    durations = np.asarray(durations, float)
    events = np.asarray(events, int)
    labels = np.asarray(groups) if groups is not None else np.array(["all"] * len(durations))
    out = {"curves": {}, "median": {}, "at_times": {}}
    for g in pd.unique(labels):
        m = labels == g
        sf = SurvfuncRight(durations[m], events[m])
        curve = pd.DataFrame({"time": sf.surv_times, "survival": sf.surv_prob})
        out["curves"][g] = curve
        out["median"][g] = float(sf.quantile(0.5))
        out["at_times"][g] = {
            t: float(curve.loc[curve.time <= t, "survival"].iloc[-1]) if (curve.time <= t).any() else 1.0
            for t in at_times
        }
    if groups is not None and len(pd.unique(labels)) > 1:
        chisq, p = survdiff(durations, events, labels)
        out["logrank_chisq"], out["logrank_p"] = float(chisq), float(p)
    return out
```
