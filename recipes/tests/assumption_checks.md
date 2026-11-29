---
id: assumption_checks
title: Are the test's assumptions safe?
stage: 3
category: tests
use_when: Before a t-test or ANOVA on small or skewed groups.
entry: assumption_checks
inputs:
  - groups: "dict of group name -> array of values"
  - alpha: significance level for the checks
returns: dict with shapiro_p per group, levene_p, normal_ok, equal_var_ok, recommendation
prechecks:
  - none
requires: [numpy, scipy]
source: [E-news]
---
## Read it
Shapiro tests normality per group; Levene tests equal variances. With large groups (n above ~30 to 50) the t-test holds up well even if Shapiro rejects, because Shapiro flags tiny departures at big n. The recommendation reflects that.

## Report as
"Groups look {normal_word} and variances are {var_word}; we'll use {recommendation}."

## Common mistakes
- Switching to a rank test at n=5,000 because Shapiro said p<0.05.
- Skipping the check at n=12 per group, where it matters most.

## Code
```python
import numpy as np
from scipy import stats


def assumption_checks(groups, alpha=0.05):
    arrays = {k: np.asarray(v, float)[~np.isnan(np.asarray(v, float))] for k, v in groups.items()}
    shapiro = {k: float(stats.shapiro(v[:5000]).pvalue) for k, v in arrays.items()}
    levene_p = float(stats.levene(*arrays.values()).pvalue)
    small = min(len(v) for v in arrays.values()) < 30
    normal_ok = all(p >= alpha for p in shapiro.values()) or not small
    equal_var_ok = levene_p >= alpha
    k = len(arrays)
    if not normal_ok:
        rec = "mann_whitney" if k == 2 else "one_way_anova (read kruskal_p)"
    elif k == 2:
        rec = "welch_t_test"
    else:
        rec = "one_way_anova" if equal_var_ok else "one_way_anova (read kruskal_p)"
    return {"shapiro_p": shapiro, "levene_p": levene_p, "normal_ok": normal_ok,
            "equal_var_ok": equal_var_ok, "recommendation": rec}
```
