---
id: paired_t_test
title: Did the same units change, before vs after?
stage: 3
category: tests
use_when: Same customers, stores or machines measured twice (before and after a change).
entry: paired_t_test
inputs:
  - before: values before, matched row by row with after
  - after: values after
  - alpha: significance level
returns: dict with mean_diff (after - before), ci_low, ci_high, t, p_value, wilcoxon_p, reject
prechecks:
  - before and after are matched on the same unit
  - no other change happened at the same time (or the comparison needs a control group)
requires: [numpy, scipy]
source: [general practice]
---
## Read it
Pairing removes the unit-to-unit noise, so it detects smaller changes than a two-sample test. But before/after alone can't separate your change from seasonality; a control group can.

`wilcoxon_p` is the rank-based backup for small, skewed differences.

## Report as
"After the change, the same {units} averaged {mean_diff:+.2f} (95% CI {ci_low:+.2f} to {ci_high:+.2f}, p={p_value:.3f})."

## Common mistakes
- Using a two-sample test on paired data (throws away the pairing).
- Crediting the change for a seasonal lift.

## Code
```python
import numpy as np
from scipy import stats


def paired_t_test(before, after, alpha=0.05):
    before, after = np.asarray(before, float), np.asarray(after, float)
    keep = ~(np.isnan(before) | np.isnan(after))
    before, after = before[keep], after[keep]
    d = after - before
    res = stats.ttest_rel(after, before)
    se = d.std(ddof=1) / np.sqrt(len(d))
    tcrit = stats.t.ppf(1 - alpha / 2, len(d) - 1)
    return {"n": len(d), "mean_diff": d.mean(), "ci_low": d.mean() - tcrit * se,
            "ci_high": d.mean() + tcrit * se, "t": float(res.statistic),
            "p_value": float(res.pvalue), "wilcoxon_p": float(stats.wilcoxon(d).pvalue),
            "reject": bool(res.pvalue < alpha)}
```
